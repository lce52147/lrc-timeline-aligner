"""Run the reviewer steps (HUBP_PLAN, HUBP, WX, XLSR[, HUB]) in one process.

r2_pipeline used to start one Python process per step, each paying for the
torch import and CUDA context. This runner imports each step script by path
and calls its ``main()`` with the argv the standalone command would get, so
arguments, output files, exit codes and log text are the same.

It reports progress as JSON lines (``--progress``); r2_pipeline owns the
per-step timeout, kills this process on a timeout and starts a new runner for
the steps that are left.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

PLAN_STEP = "HUBP_PLAN"
DEPENDENT_STEP = "HUBP"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--steps", required=True, help="JSON list of {name, script, argv}")
    result.add_argument("--progress", required=True, help="JSON-lines progress file")
    return result


def emit(progress: Path, event: dict[str, object]) -> None:
    with progress.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        handle.flush()


def exit_code_of(exc: SystemExit) -> int:
    code = exc.code
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    print(code, file=sys.stderr)
    return 1


def release_step_memory(module_name: str) -> None:
    sys.modules.pop(module_name, None)
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - cleanup must never change a step's result
            pass


def close_helper_pools() -> None:
    """Do what the standalone process's atexit hook did when a step ended."""
    runtime_base = sys.modules.get("runtime_base")
    if runtime_base is None:
        return
    try:
        runtime_base._close_persistent_helper_pools()
    except Exception:  # noqa: BLE001 - cleanup must never change a step's result
        traceback.print_exc()


def run_step(name: str, script: str, argv: list[str]) -> int:
    """Call ``main()`` of ``script`` like ``python script *argv`` would."""
    module_name = f"_reviewer_step_{Path(script).stem}"
    saved_argv = sys.argv
    saved_environ = dict(os.environ)
    sys.argv = [script, *argv]
    try:
        spec = importlib.util.spec_from_file_location(module_name, script)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {script}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        code = module.main()
        return 0 if code is None else int(code)
    except SystemExit as exc:
        return exit_code_of(exc)
    except BaseException:  # noqa: BLE001 - same as an uncaught exception in its own process
        traceback.print_exc()
        return 1
    finally:
        sys.argv = saved_argv
        close_helper_pools()
        os.environ.clear()
        os.environ.update(saved_environ)
        release_step_memory(module_name)


def main() -> int:
    args = parser().parse_args()
    steps = json.loads(Path(args.steps).read_text(encoding="utf-8"))
    progress = Path(args.progress)
    plan_ok = True
    for step in steps:
        name = str(step["name"])
        script = str(step["script"])
        argv = [str(item) for item in step.get("argv", [])]
        if name == DEPENDENT_STEP and not plan_ok:
            emit(progress, {"event": "skipped", "name": name})
            continue
        print("\n$ " + json.dumps([sys.executable, script, *argv], ensure_ascii=False), flush=True)
        emit(progress, {"event": "start", "name": name})
        started = time.perf_counter()
        code = run_step(name, script, argv)
        seconds = time.perf_counter() - started
        sys.stdout.flush()
        sys.stderr.flush()
        if name == PLAN_STEP:
            plan_ok = code == 0
        emit(progress, {"event": "done", "name": name, "exit_code": code, "seconds": seconds})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
