"""CPU-only tests for reviewers/run_all.py and r2_pipeline's single-process driver.

The "steps" here are tiny stub scripts; no model, torch or GPU is touched.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for path in (SCRIPTS, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import r2_pipeline  # noqa: E402
from test_r2_pipeline import R2PipelineTests  # noqa: E402

RUN_ALL = HERE / "run_all.py"

STUBS = {
    "ok": "def main():\n    print('ok-step')\n    return 0\n",
    "none": "def main():\n    return None\n",
    "ret2": "def main():\n    return 2\n",
    "exit3": "import sys\ndef main():\n    sys.exit(3)\n",
    "exit_text": "import sys\ndef main():\n    sys.exit('bad news')\n",
    "boom": "def main():\n    raise RuntimeError('boom')\n",
    "hang": "import time\ndef main():\n    time.sleep(600)\n    return 0\n",
    "crash": "import os\ndef main():\n    os._exit(7)\n",
    "argv": (
        "import sys, pathlib\n"
        "def main():\n"
        "    pathlib.Path(sys.argv[-1]).write_text(' '.join(sys.argv[1:]), encoding='utf-8')\n"
        "    return 0\n"
    ),
}


class StubCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name, body in STUBS.items():
            (self.root / f"{name}.py").write_text(body, encoding="utf-8")

    def command(self, stub: str, *argv: str) -> list[str]:
        return [sys.executable, str(self.root / f"{stub}.py"), *argv]


class RunAllRunnerTests(StubCase):
    def run_runner(self, steps: list[tuple[str, str]]) -> tuple[subprocess.CompletedProcess, list[dict]]:
        steps_path = self.root / "steps.json"
        progress = self.root / "progress.jsonl"
        steps_path.write_text(json.dumps([
            {"name": name, "script": str(self.root / f"{stub}.py"), "argv": []} for name, stub in steps
        ]), encoding="utf-8")
        done = subprocess.run(
            [sys.executable, str(RUN_ALL), "--steps", str(steps_path), "--progress", str(progress)],
            capture_output=True, text=True, timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        events = [json.loads(line) for line in progress.read_text(encoding="utf-8").splitlines()]
        return done, events

    def test_exit_codes_match_standalone_semantics(self) -> None:
        done, events = self.run_runner([
            ("A", "ok"), ("B", "none"), ("C", "ret2"), ("D", "exit3"), ("E", "exit_text"), ("F", "boom"),
        ])
        self.assertEqual(done.returncode, 0)
        codes = {event["name"]: event["exit_code"] for event in events if event["event"] == "done"}
        self.assertEqual(codes, {"A": 0, "B": 0, "C": 2, "D": 3, "E": 1, "F": 1})
        self.assertIn("ok-step", done.stdout)
        self.assertIn("bad news", done.stderr)
        self.assertIn("RuntimeError: boom", done.stderr)
        self.assertTrue(all(event["seconds"] >= 0 for event in events if event["event"] == "done"))

    def test_hubp_is_skipped_after_plan_failure(self) -> None:
        _, events = self.run_runner([("HUBP_PLAN", "ret2"), ("HUBP", "ok"), ("WX", "ok")])
        self.assertEqual(
            [(event["event"], event["name"]) for event in events],
            [("start", "HUBP_PLAN"), ("done", "HUBP_PLAN"), ("skipped", "HUBP"), ("start", "WX"), ("done", "WX")],
        )

    def test_step_receives_its_own_argv(self) -> None:
        target = self.root / "argv.out"
        steps_path = self.root / "steps.json"
        progress = self.root / "progress.jsonl"
        steps_path.write_text(json.dumps([
            {"name": "A", "script": str(self.root / "argv.py"), "argv": ["--x", "1", str(target)]},
        ]), encoding="utf-8")
        subprocess.run(
            [sys.executable, str(RUN_ALL), "--steps", str(steps_path), "--progress", str(progress)],
            check=True, timeout=120, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.assertEqual(target.read_text(encoding="utf-8"), f"--x 1 {target}")


class StepIsolationTests(StubCase):
    def load_run_all(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("_run_all_under_test", RUN_ALL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_env_is_restored_and_helper_pools_closed_after_each_step(self) -> None:
        import runtime_base
        closed: list[str] = []

        class FakePool:
            def close(self) -> None:
                closed.append("closed")

        key = ("a", "b", "whisperx", "c")
        runtime_base.FAKE_POOL_FOR_TEST = FakePool()
        self.addCleanup(lambda: delattr(runtime_base, "FAKE_POOL_FOR_TEST"))
        self.addCleanup(runtime_base._PERSISTENT_HELPER_POOLS.pop, key, None)
        (self.root / "leak.py").write_text(
            "import os, runtime_base\n"
            "def main():\n"
            "    os.environ['HF_HUB_OFFLINE'] = '1'\n"
            "    runtime_base._PERSISTENT_HELPER_POOLS[('a', 'b', 'whisperx', 'c')] = runtime_base.FAKE_POOL_FOR_TEST\n"
            "    return 0\n",
            encoding="utf-8",
        )
        run_all = self.load_run_all()
        cleanup = mock.patch.object(runtime_base, "_cleanup_managed_temp_dirs_since", lambda *a, **k: None)
        with mock.patch.dict(os.environ, {}, clear=False), cleanup:
            os.environ.pop("HF_HUB_OFFLINE", None)
            self.assertEqual(run_all.run_step("WX", str(self.root / "leak.py"), []), 0)
            self.assertNotIn("HF_HUB_OFFLINE", os.environ)
            self.assertEqual(closed, ["closed"])
            self.assertNotIn(key, runtime_base._PERSISTENT_HELPER_POOLS)

    def test_env_is_restored_when_the_step_raises(self) -> None:
        (self.root / "leakboom.py").write_text(
            "import os\n"
            "def main():\n"
            "    os.environ['LRC_LEAK_TEST'] = '1'\n"
            "    raise RuntimeError('x')\n",
            encoding="utf-8",
        )
        run_all = self.load_run_all()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LRC_LEAK_TEST", None)
            self.assertEqual(run_all.run_step("WX", str(self.root / "leakboom.py"), []), 1)
            self.assertNotIn("LRC_LEAK_TEST", os.environ)


class SingleProcessDriverTests(StubCase):
    def drive(self, steps: list[tuple[str, str]], timeout: float | None = 60.0):
        results: list[tuple[str, int, float]] = []
        skipped: list[str] = []
        work = self.root / "work"
        work.mkdir(exist_ok=True)
        commands = [(name, self.command(stub)) for name, stub in steps]
        r2_pipeline.run_reviewer_steps_single_process(
            commands, work / "reviewers.log", work,
            on_step=lambda name, code, seconds: results.append((name, code, seconds)),
            on_skip=skipped.append, timeout=timeout, poll_seconds=0.05,
        )
        return results, skipped, (work / "reviewers.log").read_text(encoding="utf-8", errors="replace")

    def test_statuses_and_exit_codes(self) -> None:
        results, skipped, log = self.drive([("HUBP_PLAN", "ok"), ("HUBP", "ok"), ("WX", "ret2"), ("XLSR", "boom")])
        self.assertEqual([(n, c) for n, c, _ in results], [("HUBP_PLAN", 0), ("HUBP", 0), ("WX", 2), ("XLSR", 1)])
        self.assertEqual(skipped, [])
        self.assertIn("ok-step", log)
        self.assertIn("RuntimeError: boom", log)
        self.assertEqual(
            [r2_pipeline.reviewer_step_status(n, c) for n, c, _ in results], ["OK", "OK", "FAILED", "FAILED"],
        )

    def test_plan_failure_skips_hubp_and_runs_the_rest(self) -> None:
        results, skipped, _ = self.drive([("HUBP_PLAN", "ret2"), ("HUBP", "ok"), ("WX", "ok")])
        self.assertEqual([(n, c) for n, c, _ in results], [("HUBP_PLAN", 2), ("WX", 0)])
        self.assertEqual(skipped, ["HUBP"])

    def test_timeout_kills_runner_and_continues_with_next_steps(self) -> None:
        results, skipped, log = self.drive([("WX", "ok"), ("XLSR", "hang"), ("HUB", "ok")], timeout=3.0)
        self.assertEqual([(n, c) for n, c, _ in results], [("WX", 0), ("XLSR", r2_pipeline.EXIT_TIMEOUT), ("HUB", 0)])
        self.assertEqual(r2_pipeline.reviewer_step_status("XLSR", results[1][1]), "TIMEOUT")
        self.assertGreaterEqual(results[1][2], 3.0)
        self.assertIn("timeout: killed pid", log)

    def test_plan_timeout_skips_hubp_in_the_next_runner(self) -> None:
        results, skipped, _ = self.drive([("HUBP_PLAN", "hang"), ("HUBP", "ok"), ("WX", "ok")], timeout=3.0)
        self.assertEqual([(n, c) for n, c, _ in results], [("HUBP_PLAN", r2_pipeline.EXIT_TIMEOUT), ("WX", 0)])
        self.assertEqual(skipped, ["HUBP"])

    def test_runner_crash_reports_its_exit_code_and_continues(self) -> None:
        results, _, _ = self.drive([("WX", "crash"), ("XLSR", "ok")])
        self.assertEqual([(n, c) for n, c, _ in results], [("WX", 7), ("XLSR", 0)])

    def test_launch_error_is_reported_per_step(self) -> None:
        commands = [("WX", [str(self.root / "no-such-python.exe"), str(self.root / "ok.py")])]
        results: list[tuple[str, int]] = []
        work = self.root / "work"
        work.mkdir()
        r2_pipeline.run_reviewer_steps_single_process(
            commands, work / "reviewers.log", work,
            on_step=lambda name, code, seconds: results.append((name, code)), on_skip=lambda name: None,
        )
        self.assertEqual(results, [("WX", r2_pipeline.EXIT_LAUNCH_ERROR)])

    def test_env_switch(self) -> None:
        self.assertTrue(r2_pipeline.reviewers_single_process({}))
        self.assertTrue(r2_pipeline.reviewers_single_process({"LRC_REVIEWERS_SINGLE_PROCESS": "1"}))
        for value in ("0", "false", "off", " No "):
            self.assertFalse(r2_pipeline.reviewers_single_process({"LRC_REVIEWERS_SINGLE_PROCESS": value}))


class AcquireIntegrationTests(StubCase):
    def acquire(self, single: str, commands, run_logged=None):
        lyrics = self.root / "song.lyrics.txt"
        vocal = self.root / "vocals.wav"
        lyrics.write_text("\n".join(f"歌詞{n}" for n in range(1, 9)) + "\n", encoding="utf-8")
        vocal.write_bytes(b"fake audio")
        report_path = self.root / "baseline.json"
        report_path.write_text(
            json.dumps(R2PipelineTests()._baseline_report(lyrics, vocal), ensure_ascii=False), encoding="utf-8",
        )
        work = self.root / f"work-{single}"
        patches = [
            mock.patch.dict(os.environ, {"LRC_REVIEWERS_SINGLE_PROCESS": single}),
            mock.patch.object(r2_pipeline, "build_reviewer_commands", return_value=commands),
        ]
        if run_logged is not None:
            patches.append(mock.patch.object(r2_pipeline, "_run_logged", side_effect=run_logged))
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        summary = r2_pipeline.acquire_reviewer_evidence(
            report_path, self.root / f"evidence-{single}.json", work,
            cache_policy=r2_pipeline.model_cache.ModelCachePolicy(enabled=False),
        )
        return summary, work

    def test_exception_path_records_elapsed_seconds(self) -> None:
        def slow_boom(*args, **kwargs):
            time.sleep(0.2)
            raise RuntimeError("driver broke")

        plan = [("WX", self.command("ok"))]
        with mock.patch.object(r2_pipeline, "run_reviewer_steps_single_process", side_effect=slow_boom):
            with self.assertRaises(RuntimeError):
                self.acquire("1", plan)
        status = json.loads((self.root / "work-1" / "reviewer-status.json").read_text(encoding="utf-8"))
        entry = status["steps"]["WX"]
        self.assertEqual(entry["status"], "error:RuntimeError")
        self.assertGreaterEqual(entry["seconds"], 0.15)

    def test_single_process_statuses_equal_per_process_statuses(self) -> None:
        plan = [("HUBP_PLAN", self.command("ret2")), ("HUBP", self.command("ok", "hubp")),
                ("WX", self.command("ok", "wx")), ("XLSR", self.command("ret2", "xlsr"))]
        summary, work = self.acquire("1", plan)
        codes = {n: (s.get("status"), s.get("exit_code")) for n, s in summary["statuses"].items()}
        self.assertEqual(codes, {
            "HUBP_PLAN": ("FAILED", 2), "HUBP": ("SKIPPED_DEPENDENCY", None),
            "WX": ("OK", 0), "XLSR": ("FAILED", 2),
        })
        self.assertTrue(all("seconds" in s for n, s in summary["statuses"].items() if n != "HUBP"))
        self.assertTrue(json.loads((work / "reviewer-status.json").read_text(encoding="utf-8"))["steps"])
        self.assertIn("ok-step", (work / "reviewers.log").read_text(encoding="utf-8"))

        by_name = dict(plan)
        fallback_codes = {"HUBP_PLAN": 2, "WX": 0, "XLSR": 2}
        called: list[str] = []

        def fake_run(command, log, **kwargs):
            name = next(n for n, c in by_name.items() if c == list(command))
            called.append(name)
            return fallback_codes[name]

        old, _ = self.acquire("0", plan, run_logged=fake_run)
        self.assertEqual(called, ["HUBP_PLAN", "WX", "XLSR"])
        norm = lambda st: {n: (s.get("status"), s.get("exit_code")) for n, s in st.items()}  # noqa: E731
        self.assertEqual(norm(old["statuses"]), codes)


if __name__ == "__main__":
    unittest.main()
