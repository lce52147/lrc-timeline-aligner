"""Second copy of the human work in Review LRC: every LRC the reports point at, the review sidecars, the .bak files and the shared reading dictionary.

    python scripts/review_backup.py --report-dir outputs/reports --dest E:\\lrc-backup [--keep-days 30]

Each run writes ``<dest>/YYYYMMDD/`` (a complete snapshot with ``manifest.json``: path, size, sha256 of every file). A file that did not change since
the previous snapshot is a hard link to it (a plain copy where the file system cannot link), so a snapshot is complete without storing a file twice.
Snapshots older than ``--keep-days`` are removed, only directories this script made (recognised by their manifest) and never the newest one.
A source that cannot be read is never dropped: the copy the previous snapshot holds is hard-linked (or copied) into the new one and its manifest entry says
``kept-previous`` with the error; with no previous copy the entry says ``missing-error``. Either way the run exits 1.
Sources are only ever opened for reading. Exit code 0 = done (warnings are in the log and manifest), 1 = something could not be backed up, 2 = bad arguments.
Runs under ``pythonw``: nothing is written to stdout/stderr unless they exist; the log is ``<dest>/review_backup.log``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import time
from datetime import datetime, timedelta

MARKER = "review_backup.py"
MANIFEST = "manifest.json"
TMP_MARK = ".review_backup_tmp"
REPORT_SUFFIX = ".align-report.json"
SIDECAR_SUFFIXES = (".review-edits.json", ".review-decisions.jsonl", ".review-deleted-fallback.jsonl", ".review-flags.jsonl", ".auto.lrc", ".romaji-overrides.json")
_DAY_RE = re.compile(r"^\d{8}$")
_MAX_BYTES = 256 * 1024 * 1024
COPY_STATUSES = ("copied", "linked", "kept-previous")


class BackupError(Exception):
    pass


def default_reading_dict():
    env = os.environ.get("LRC_READING_OVERRIDES", "").strip()
    return pathlib.Path(env) if env else pathlib.Path(__file__).with_name("reading_overrides.tsv")


def _log(dest, text):
    line = datetime.now().isoformat(timespec="seconds") + " " + text
    try:
        with open(pathlib.Path(dest) / "review_backup.log", "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        pass
    stream = sys.stdout
    if stream is not None:  # pythonw has no stdout
        try:
            print(line, file=stream, flush=True)
        except (OSError, ValueError, UnicodeError):
            pass


def _relative(path, report_dir):
    """Layout inside a snapshot: under the report folder -> as it is; anywhere else -> ``_external/<drive>/<path>``."""
    path = pathlib.Path(os.path.abspath(path))
    try:
        return pathlib.PurePosixPath("reports", *path.relative_to(report_dir).parts)
    except ValueError:
        parts = list(path.parts)
        anchor = parts[0].rstrip("\\/:").replace(":", "") or "root"
        if parts[0].startswith("\\\\"):
            anchor = "UNC_" + parts[0].strip("\\").replace("\\", "_")
        return pathlib.PurePosixPath("_external", anchor.replace("\\", "_").replace("/", "_"), *[part for part in parts[1:] if part not in ("\\", "/")])


def collect_sources(report_dir, reading_dict, warnings, errors):
    """{absolute path: relative snapshot path} for everything worth a second copy."""
    report_dir = pathlib.Path(os.path.abspath(report_dir))
    found = {}

    def add(path):
        path = pathlib.Path(os.path.abspath(path))
        if path.is_file():
            found.setdefault(str(path), _relative(path, report_dir))
            return True
        return False

    for report in sorted(report_dir.glob("*" + REPORT_SUFFIX)):
        add(report)
        stem = report.name[:-len(REPORT_SUFFIX)]
        for suffix in SIDECAR_SUFFIXES:
            add(report.with_name(stem + suffix))
        try:
            data = json.loads(report.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            errors.append(f"cannot read report {report.name}: {exc}")
            continue
        value = data.get("output_path") if isinstance(data, dict) else None
        if not isinstance(value, str) or not value:
            warnings.append(f"{report.name}: no output_path")
            continue
        output = pathlib.Path(value)
        if not add(output):
            beside = report.with_name(output.name)  # a report that was copied or moved with its LRC
            if not add(beside):
                warnings.append(f"{report.name}: LRC not found ({value})")
                continue
            output = beside
        for pattern in (output.name + ".orig-*.bak", output.name + ".pre-s2tw-*.bak"):
            for backup in sorted(output.parent.glob(pattern)):
                add(backup)
    if reading_dict is not None:
        reading_dict = pathlib.Path(reading_dict)
        if reading_dict.is_file():
            found.setdefault(str(pathlib.Path(os.path.abspath(reading_dict))), pathlib.PurePosixPath("shared", reading_dict.name))
        else:
            warnings.append(f"reading dictionary not found ({reading_dict})")
    return found


def _read(path):
    size = os.path.getsize(path)
    if size > _MAX_BYTES:
        raise BackupError(f"{path} is larger than {_MAX_BYTES} bytes")
    with open(path, "rb") as handle:  # sources are opened for reading only
        return handle.read()


def _manifest_of(directory):
    try:
        data = json.loads((pathlib.Path(directory) / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("created_by") == MARKER and isinstance(data.get("files"), list) else None


def snapshots(dest):
    """[(day, directory, manifest)] of the snapshots this script made, oldest first."""
    result = []
    try:
        names = sorted(os.listdir(dest))
    except OSError:
        return result
    for name in names:
        directory = pathlib.Path(dest) / name
        if _DAY_RE.match(name) and directory.is_dir():
            manifest = _manifest_of(directory)
            if manifest is not None:
                result.append((name, directory, manifest))
    return result


def _put(source_bytes, target, link_from):
    """Create ``target`` as a hard link to ``link_from`` when given and possible, else write the bytes. Returns "linked" or "copied"."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if link_from is not None:
        try:
            os.link(link_from, target)
            return "linked"
        except OSError:
            try:
                shutil.copyfile(link_from, target)  # no hard links here: still a complete copy, without re-reading the source
                return "linked"
            except OSError:
                pass
    with open(target, "wb") as handle:
        handle.write(source_bytes)
        handle.flush()
        os.fsync(handle.fileno())
    return "copied"


def _keep_previous(temp, relative, source, old, previous_dir, error):
    """Manifest entry for a source that could not be read: carry the previous snapshot's copy forward (hard link, else copy) or record that none exists."""
    entry = {"path": str(relative), "source": source, "error": error}
    old_path = previous_dir / relative if previous_dir is not None and old and old.get("status") in COPY_STATUSES else None
    if old_path is not None and old_path.is_file():
        target = temp / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            try:
                os.link(old_path, target)
            except OSError:
                shutil.copyfile(old_path, target)
            return {**entry, "size": old.get("size"), "sha256": old.get("sha256"), "status": "kept-previous"}
        except OSError as exc:
            entry["error"] += f"; previous copy could not be carried forward: {exc}"
    return {**entry, "size": None, "sha256": None, "status": "missing-error"}


def _protected(found):
    """Snapshot directories prune must keep: for every path, the newest snapshot that holds a copy written for it (``copied`` / ``linked``).
    The newest snapshot of all is always kept; this adds the older one that holds the last good copy of a file whose newer entries are only
    ``kept-previous`` / ``missing-error`` (a source that keeps failing), so aging out the days between can never remove its last good copy."""
    newest = {}
    for day, _directory, manifest in found:  # oldest first, so a later snapshot overwrites
        for item in manifest["files"]:
            if item.get("status") in ("copied", "linked"):
                newest[item.get("path")] = day
    return set(newest.values())


def _remove_tree(path):
    def retry(function, target, _info):
        os.chmod(target, 0o700)
        function(target)
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=retry)
    else:
        shutil.rmtree(path, onerror=retry)


def prune(dest, keep_days, today, log=lambda text: None):
    """Remove this script's snapshots older than ``keep_days`` (never the newest) and its abandoned temp folders."""
    removed = []
    found = snapshots(dest)
    cutoff = (today - timedelta(days=keep_days)).strftime("%Y%m%d")
    protected = _protected(found)
    for day, directory, _manifest in found[:-1]:
        if day < cutoff and day not in protected:
            _remove_tree(directory)
            removed.append(day)
            log(f"pruned {day}")
    try:
        names = os.listdir(dest)
    except OSError:
        names = []
    for name in names:
        directory = pathlib.Path(dest) / name
        if ".tmp-" in name and (directory / TMP_MARK).exists() and time.time() - directory.stat().st_mtime > 86400:
            _remove_tree(directory)
            log(f"removed abandoned {name}")
    return removed


def run(report_dir, dest, keep_days=30, reading_dict="default", day=None):
    """Make today's snapshot. Returns (exit code, stats)."""
    report_dir, dest = pathlib.Path(os.path.abspath(report_dir)), pathlib.Path(os.path.abspath(dest))
    today = datetime.strptime(day, "%Y%m%d") if day else datetime.now()
    day = today.strftime("%Y%m%d")
    stats = {"day": day, "files": 0, "copied": 0, "linked": 0, "bytes_copied": 0, "kept": 0, "warnings": [], "errors": [], "pruned": []}
    if not report_dir.is_dir():
        stats["errors"].append(f"report folder not found: {report_dir}")
        return 1, stats
    try:
        dest.mkdir(parents=True, exist_ok=True)
        probe = dest / ".write-test"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as exc:
        stats["errors"].append(f"destination is not writable: {dest} ({exc})")
        return 1, stats
    log = lambda text: _log(dest, text)
    reading = default_reading_dict() if reading_dict == "default" else reading_dict
    sources = collect_sources(report_dir, reading, stats["warnings"], stats["errors"])
    report_unreadable = bool(stats["errors"])  # a report that cannot be read hides its LRC and baks from the collection, not only itself
    previous = snapshots(dest)
    previous_dir, previous_files = (previous[-1][1], {item["path"]: item for item in previous[-1][2]["files"]}) if previous else (None, {})
    final = dest / day
    temp = dest / f"{day}.tmp-{os.getpid()}"
    try:
        temp.mkdir()
        (temp / TMP_MARK).write_text("temporary snapshot of review_backup.py; safe to delete when no backup is running\n", encoding="ascii")
        entries = []
        for source, relative in sorted(sources.items(), key=lambda pair: str(pair[1])):
            try:
                data = _read(source)
            except (OSError, BackupError) as exc:
                stats["errors"].append(f"cannot read {source}: {exc}")
                entry = _keep_previous(temp, relative, source, previous_files.get(str(relative)), previous_dir, str(exc))
                stats["kept"] += entry["status"] == "kept-previous"
                entries.append(entry)
                continue
            sha = hashlib.sha256(data).hexdigest()
            old = previous_files.get(str(relative))
            old_path = previous_dir / relative if previous_dir is not None else None
            same = bool(old and old.get("sha256") == sha and old.get("size") == len(data) and old_path is not None and old_path.is_file() and old_path.stat().st_size == len(data))
            outcome = _put(data, temp / relative, old_path if same else None)
            if outcome == "copied":
                try:  # a hard link shares its inode with the older snapshot: only a fresh copy takes the source's modification time
                    info = os.stat(source)
                    os.utime(temp / relative, ns=(info.st_atime_ns, info.st_mtime_ns))
                except OSError:
                    pass
            stats[outcome] += 1
            if outcome == "copied":
                stats["bytes_copied"] += len(data)
            entries.append({"path": str(relative), "source": source, "size": len(data), "sha256": sha, "status": outcome})
        if report_unreadable:
            collected = {str(relative) for relative in sources.values()}
            for path, old in sorted(previous_files.items()):
                if path not in collected and old.get("status") in COPY_STATUSES:
                    entry = _keep_previous(temp, pathlib.PurePosixPath(path), old.get("source", ""), old, previous_dir, "not collected: a report could not be read")
                    stats["kept"] += entry["status"] == "kept-previous"
                    entries.append(entry)
        stats["files"] = len(entries)
        manifest = {"created_by": MARKER, "version": 1, "created": datetime.now().isoformat(timespec="seconds"), "day": day, "report_dir": str(report_dir),
                    "files": entries, "copied": stats["copied"], "linked": stats["linked"], "kept": stats["kept"], "warnings": stats["warnings"], "errors": stats["errors"]}
        (temp / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        (temp / TMP_MARK).unlink()
        replaced = None
        if final.exists():
            replaced = dest / f"{day}.tmp-replaced-{os.getpid()}"
            os.rename(final, replaced)
        os.rename(temp, final)
        if replaced is not None:
            _remove_tree(replaced)
    except Exception as exc:  # any failure leaves the previous snapshots as they were
        stats["errors"].append(f"snapshot failed: {exc}")
        if temp.exists():
            try:
                _remove_tree(temp)
            except OSError:
                pass
        return 1, stats
    try:
        stats["pruned"] = prune(dest, keep_days, today, log)
    except OSError as exc:
        stats["errors"].append(f"prune failed: {exc}")
    return (1 if stats["errors"] else 0), stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--report-dir", required=True, type=pathlib.Path)
    parser.add_argument("--dest", required=True, type=pathlib.Path)
    parser.add_argument("--keep-days", type=int, default=30)
    parser.add_argument("--reading-dict", type=pathlib.Path, default=None, help="shared reading dictionary (default: LRC_READING_OVERRIDES or scripts/reading_overrides.tsv)")
    parser.add_argument("--date", default=None, help=argparse.SUPPRESS)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_:
        return 2 if exit_.code else 0
    if args.keep_days < 1 or (args.date and not _DAY_RE.match(args.date)):
        return 2
    code, stats = run(args.report_dir, args.dest, args.keep_days, args.reading_dict or "default", args.date)
    summary = {key: stats[key] for key in ("day", "files", "copied", "linked", "kept", "bytes_copied", "pruned")}
    if os.path.isdir(args.dest):
        _log(args.dest, ("OK " if code == 0 else "FAILED ") + json.dumps(summary))
        for text in stats["warnings"]:
            _log(args.dest, "warning: " + text)
        for text in stats["errors"]:
            _log(args.dest, "error: " + text)
    return code


if __name__ == "__main__":
    sys.exit(main())
