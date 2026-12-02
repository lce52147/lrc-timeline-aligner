"""Single source of truth for project-relative runtime paths (LRC 1.5 W2).

Every path that the pipeline derives from the repository location or from the
environment is resolved here, so that ``auto_lrc.py``, ``r2_pipeline.py``,
``doctor.py``, ``multimodel_consensus.py`` and the helper scripts agree on one
rule per path.

Environment overrides (each is passed through ``expandvars``, ``expanduser``
and ``resolve``):

``LRC_VENV_PYTHON``     interpreter for WhisperX / CTC helpers and reviewers
``LRC_WHISPER_CLI``     whisper.cpp ``whisper-cli`` executable
``LRC_WHISPER_MODEL``   whisper.cpp GGML model file
``LRC_FFMPEG``          ffmpeg executable (default: ``ffmpeg`` on PATH)
``HF_HUB_CACHE`` / ``HF_HOME``  Hugging Face hub cache (see ``hf_hub_cache``)
``LRC_MODEL_CACHE_DIR`` overrides ``cache_root()`` (``outputs/cache``); the
                        model-output, vocal and GPU-lock directories follow it
``LRC_REPORT_DIR``      default alignment report directory
``LRC_PEAKS_CACHE_DIR``  where the review server keeps its precomputed waveform peaks (default ``<install>/review_peaks_cache``)
``LRC_EXPORT_ARCHIVE_DIR``  where the review page moves a song's ``.lrc`` after a verified
                        "export to audio": a folder (default ``<install>/checked``), empty
                        or ``off`` to keep the file, ``delete`` to send it to the Recycle Bin

With no environment set, every function returns exactly the path the 1.4
code computed from ``Path(__file__).resolve().parents[1]``, so cache
identities derived from ``str(path)`` are unchanged.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

ENV_VENV_PYTHON = "LRC_VENV_PYTHON"
ENV_WHISPER_CLI = "LRC_WHISPER_CLI"
ENV_WHISPER_MODEL = "LRC_WHISPER_MODEL"
ENV_FFMPEG = "LRC_FFMPEG"
ENV_HF_HUB_CACHE = "HF_HUB_CACHE"
ENV_HF_HOME = "HF_HOME"
ENV_MODEL_CACHE_DIR = "LRC_MODEL_CACHE_DIR"
ENV_REPORT_DIR = "LRC_REPORT_DIR"
ENV_EXPORT_ARCHIVE_DIR = "LRC_EXPORT_ARCHIVE_DIR"
ENV_PEAKS_CACHE_DIR = "LRC_PEAKS_CACHE_DIR"

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env_path(
    name: str,
    environ: "os._Environ[str] | dict[str, str] | None" = None,
    *,
    resolve: bool = True,
) -> Path | None:
    env = os.environ if environ is None else environ
    raw = env.get(name)
    if raw is None:
        return None
    raw = str(raw).strip()
    if not raw:
        return None
    path = Path(os.path.expandvars(raw)).expanduser()
    return path.resolve() if resolve else path


# Audio inputs the pipeline accepts. ffmpeg decodes every one of them; keep this
# the only list (align-lrc.ps1 mirrors it because PowerShell cannot import it).
AUDIO_EXTENSIONS: tuple[str, ...] = (".flac", ".m4a")


def is_audio_file(path: "Path | str") -> bool:
    return Path(path).suffix.casefold() in AUDIO_EXTENSIONS


def project_root() -> Path:
    return _PROJECT_ROOT


def peaks_cache_dir() -> Path:
    override = _env_path(ENV_PEAKS_CACHE_DIR)
    return override if override is not None else _PROJECT_ROOT / "review_peaks_cache"


def venv_python() -> Path:
    override = _env_path(ENV_VENV_PYTHON)
    if override is not None:
        return override
    return _PROJECT_ROOT / ".venv-asr" / "Scripts" / "python.exe"


def whisper_cli() -> Path:
    override = _env_path(ENV_WHISPER_CLI)
    if override is not None:
        return override
    return _PROJECT_ROOT / "tools" / "whisper.cpp" / "Release" / "whisper-cli.exe"


def whisper_model() -> Path:
    override = _env_path(ENV_WHISPER_MODEL)
    if override is not None:
        return override
    return _PROJECT_ROOT / "models" / "whisper.cpp" / "ggml-large-v3.bin"


def export_archive_setting(environ: "os._Environ[str] | dict[str, str] | None" = None) -> tuple[str, Path | None]:
    """What to do with the .lrc after a verified export: ("off", None), ("delete", None) or ("move", folder)."""
    env = os.environ if environ is None else environ
    raw = env.get(ENV_EXPORT_ARCHIVE_DIR)
    if raw is None:
        return "move", _PROJECT_ROOT / "checked"
    raw = str(raw).strip()
    if not raw or raw.casefold() == "off":
        return "off", None
    if raw.casefold() == "delete":
        return "delete", None
    path = Path(os.path.expandvars(raw)).expanduser()
    return "move", path if path.is_absolute() else _PROJECT_ROOT / path


def ffmpeg() -> str:
    """ffmpeg executable: an absolute override, otherwise ``"ffmpeg"`` on PATH."""
    override = _env_path(ENV_FFMPEG)
    if override is not None:
        return str(override)
    return "ffmpeg"


_TOLERANT_CACHE: "dict[tuple[str, int, int], Path | None]" = {}
_TOLERANT_DIR: "list[Path]" = []


def _flac_layout(path: Path) -> "tuple[int, int] | None":
    """(offset of the first byte after the metadata chain, STREAMINFO total samples)."""
    with path.open("rb") as handle:
        head = handle.read(4)
        if head[:3] == b"ID3":
            rest = handle.read(6)
            if len(rest) < 6:
                return None
            skip = 10 + ((rest[2] & 0x7F) << 21 | (rest[3] & 0x7F) << 14 | (rest[4] & 0x7F) << 7 | (rest[5] & 0x7F))
            if rest[1] & 0x10:  # ID3v2.4 footer flag: a 10-byte footer follows the tag
                skip += 10
            handle.seek(skip)
            head = handle.read(4)
        else:
            skip = 0
        if head != b"fLaC":
            return None
        pos = skip + 4
        total = 0
        while True:
            header = handle.read(4)
            if len(header) < 4:
                return None
            kind, length = header[0] & 0x7F, int.from_bytes(header[1:4], "big")
            if kind == 0 and length >= 18:
                body = handle.read(length)
                total = int.from_bytes(body[10:18], "big") & 0xFFFFFFFFF
            else:
                handle.seek(length, 1)
            pos += 4 + length
            if header[0] & 0x80:
                return pos, total


def _flac_chain_clean(path: Path) -> bool:
    """True when a frame sync follows the metadata chain (the normal, ffmpeg-readable layout)."""
    layout = _flac_layout(path)
    if layout is None:
        return False
    with path.open("rb") as handle:
        handle.seek(layout[0])
        sync = handle.read(2)
    return len(sync) == 2 and sync[0] == 0xFF and sync[1] in (0xF8, 0xF9)


def _ffmpeg_decodes(path: Path) -> bool:
    import subprocess

    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            [ffmpeg(), "-v", "error", "-t", "1", "-i", str(path), "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
            check=False, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
            timeout=60, creationflags=flags,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0 and bool(proc.stdout)


_TOLERANT_PARENT_NAME = "lrc-tolerant-decode"
_TOLERANT_MAX_AGE_S = 24 * 3600


def _pid_alive(pid: int) -> bool:
    """Whether a process with this pid exists (never signals it)."""
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return True
        return True
    import ctypes

    kernel32 = ctypes.windll.kernel32
    kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return kernel32.GetLastError() == 5  # access denied: the process exists
    try:
        code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code)):
            return True
        return code.value == 259  # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))


def sweep_tolerant_folders(parent: "Path | str", now: "float | None" = None) -> "list[Path]":
    """Remove stale ``<pid>-<rand>`` folders directly under ``parent``.

    A folder is stale when its owning pid is gone or it is older than 24 h.
    Only real directories named ``<digits>-<alnum>`` that are direct children of
    ``parent`` are touched; the caller's own pid is never swept.
    """
    import re
    import shutil
    import time

    parent = Path(parent)
    removed: "list[Path]" = []
    if now is None:
        now = time.time()
    try:
        children = list(parent.iterdir())
    except OSError:
        return removed
    for child in children:
        match = re.fullmatch(r"(\d+)-[0-9a-z_]+", child.name)
        try:
            if not match or child.is_symlink() or not child.is_dir():
                continue
            pid = int(match.group(1))
            if pid == os.getpid():
                continue
            old = now - child.stat().st_mtime > _TOLERANT_MAX_AGE_S
            if old or not _pid_alive(pid):
                shutil.rmtree(child, ignore_errors=True)
                removed.append(child)
        except (OSError, ValueError):
            continue
    return removed


def _tolerant_work_dir() -> Path:
    if not _TOLERANT_DIR:
        import atexit
        import secrets
        import shutil
        import tempfile

        parent = Path(tempfile.gettempdir()) / _TOLERANT_PARENT_NAME
        parent.mkdir(parents=True, exist_ok=True)
        sweep_tolerant_folders(parent)
        folder = parent / f"{os.getpid()}-{secrets.token_hex(4)}"
        folder.mkdir(parents=True, exist_ok=True)
        atexit.register(shutil.rmtree, str(folder), True)
        _TOLERANT_DIR.append(folder)
    return _TOLERANT_DIR[0]


def tolerant_decode_source(path: "Path | str", work_dir: "Path | str | None" = None) -> Path:
    """Path to decode instead of ``path`` when ffmpeg cannot read a FLAC that libFLAC can.

    A FLAC with stray bytes between its metadata chain and the first frame
    (old cover residue) decodes to zero samples in ffmpeg but completely in
    libsndfile.  For such a file this returns a temporary PCM WAV under
    ``work_dir`` (default: a folder removed at exit), after checking that its
    frame count equals STREAMINFO.  Every other input, and any failure, returns
    ``path`` unchanged.  The source file is only read.  The verdict is cached
    per path + mtime + size.
    """
    source = Path(path)
    if source.suffix.casefold() != ".flac":
        return source
    try:
        stat = source.stat()
        key = (str(source), int(stat.st_mtime_ns), int(stat.st_size))
    except OSError:
        return source
    if key in _TOLERANT_CACHE:
        cached = _TOLERANT_CACHE[key]
        if cached is None:
            return source
        if cached.is_file():
            return cached
    try:
        if _flac_chain_clean(source) or _ffmpeg_decodes(source):
            _TOLERANT_CACHE[key] = None
            return source
        layout = _flac_layout(source)
        # Without a known STREAMINFO total the decoded length cannot be verified: keep the original path.
        wav = None
        if layout is not None and layout[1] > 0:
            wav = _sndfile_to_wav(source, Path(work_dir) if work_dir is not None else _tolerant_work_dir(), layout[1])
    except Exception:  # noqa: BLE001 - any failure keeps the old (ffmpeg) behaviour
        wav = None
    _TOLERANT_CACHE[key] = wav
    return wav if wav is not None else source


def _sndfile_to_wav(source: Path, folder: Path, expected_frames: int) -> "Path | None":
    import hashlib

    import soundfile as sf

    folder.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha256(str(source).encode("utf-8", "replace")).hexdigest()[:12]
    target = folder / f"tolerant_{name}.wav"
    with sf.SoundFile(str(source)) as reader:
        subtype = "PCM_24" if reader.subtype == "PCM_24" else "PCM_16"
        # A plain sequential read stops at the stray bytes (libsndfile error 158);
        # seeking to the start re-synchronizes on the first real frame.
        reader.seek(0)
        frames = 0
        with sf.SoundFile(str(target), "w", samplerate=reader.samplerate, channels=reader.channels,
                          subtype=subtype, format="WAV") as writer:
            while True:
                block = reader.read(1 << 20, dtype="int32")
                if not len(block):
                    break
                writer.write(block)
                frames += len(block)
    if frames <= 0 or frames != expected_frames:
        target.unlink(missing_ok=True)
        return None
    return target


def hf_hub_cache(
    environ: "os._Environ[str] | dict[str, str] | None" = None,
    *,
    resolve: bool = True,
) -> Path:
    """The Hugging Face hub cache directory.

    ``HF_HUB_CACHE`` is used as given; otherwise ``HF_HOME/hub``; otherwise
    ``~/.cache/huggingface/hub``.  A value that already ends in ``hub`` is not
    suffixed again, so ``.../huggingface`` and ``.../huggingface/hub`` map to
    the same directory.  ``resolve=False`` keeps the path exactly as the
    environment spelled it (no symlink or 8.3 short-name expansion), which is
    what snapshot lookups use so results match the 1.4 behaviour.
    """
    env = os.environ if environ is None else environ
    hub = _env_path(ENV_HF_HUB_CACHE, env, resolve=resolve)
    if hub is not None:
        return hub
    home = _env_path(ENV_HF_HOME, env, resolve=resolve)
    if home is not None:
        return home if home.name == "hub" else home / "hub"
    default = Path.home() / ".cache" / "huggingface" / "hub"
    return default.resolve() if resolve else default


def hf_hub_cache_candidates() -> list[Path]:
    """Lookup roots for snapshots: the configured hub first, then the user default.

    Unresolved on purpose (see ``hf_hub_cache``).
    """
    candidates = [hf_hub_cache(resolve=False), Path.home() / ".cache" / "huggingface" / "hub"]
    return list(dict.fromkeys(candidates))


def cache_root() -> Path:
    override = _env_path(ENV_MODEL_CACHE_DIR)
    if override is not None:
        return override
    return _PROJECT_ROOT / "outputs" / "cache"


def model_cache_dir() -> Path:
    return cache_root() / "model-outputs"


def vocal_cache_dir() -> Path:
    return cache_root() / "vocals"


def gpu_lock_dir() -> Path:
    """Directory holding ``.whispercpp_gpu.lock`` and ``.gpu_compute/``.

    Follows ``cache_root()`` so that a run pointed at another cache does not
    contend with (or depend on) the formal install's lock files.
    """
    return cache_root()


def reports_dir() -> Path:
    override = _env_path(ENV_REPORT_DIR)
    if override is not None:
        return override
    return _PROJECT_ROOT / "outputs" / "reports"


def probes_dir() -> Path:
    return _PROJECT_ROOT / "outputs" / "probes"


def _is_junction(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        if os.name == "nt" and path.exists():
            # Junctions report as reparse points without being symlinks.
            attrs = os.lstat(path).st_file_attributes  # type: ignore[attr-defined]
            return bool(attrs & 0x400)
    except OSError:
        return False
    return False


def describe() -> list[dict[str, object]]:
    """Rows for ``doctor.py``: name, value, source, exists, junction."""
    rows: list[dict[str, object]] = []
    specs: Iterable[tuple[str, object, str | None]] = (
        ("project_root", project_root(), None),
        ("venv_python", venv_python(), ENV_VENV_PYTHON),
        ("whisper_cli", whisper_cli(), ENV_WHISPER_CLI),
        ("whisper_model", whisper_model(), ENV_WHISPER_MODEL),
        ("ffmpeg", ffmpeg(), ENV_FFMPEG),
        ("hf_hub_cache", hf_hub_cache(), ENV_HF_HUB_CACHE),
        ("cache_root", cache_root(), ENV_MODEL_CACHE_DIR),
        ("model_cache_dir", model_cache_dir(), ENV_MODEL_CACHE_DIR),
        ("vocal_cache_dir", vocal_cache_dir(), ENV_MODEL_CACHE_DIR),
        ("gpu_lock_dir", gpu_lock_dir(), ENV_MODEL_CACHE_DIR),
        ("reports_dir", reports_dir(), ENV_REPORT_DIR),
    )
    for name, value, env_name in specs:
        source = "default"
        if name == "hf_hub_cache":
            if os.environ.get(ENV_HF_HUB_CACHE, "").strip():
                source = f"env:{ENV_HF_HUB_CACHE}"
            elif os.environ.get(ENV_HF_HOME, "").strip():
                source = f"env:{ENV_HF_HOME}"
        elif env_name and os.environ.get(env_name, "").strip():
            source = f"env:{env_name}"
        path = Path(str(value))
        exists = path.exists() if os.path.isabs(str(value)) else bool(__import__("shutil").which(str(value)))
        rows.append({
            "name": name,
            "value": str(value),
            "source": source,
            "exists": bool(exists),
            "junction": _is_junction(path) if os.path.isabs(str(value)) else False,
        })
    return rows
