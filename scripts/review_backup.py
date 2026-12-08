"""Second copy of the human work in Review LRC: every LRC the reports point at, the review sidecars, the .bak files and the shared reading dictionary.

    python scripts/review_backup.py --report-dir outputs/reports --dest E:\\lrc-backup [--keep-days 30]

Each run writes ``<dest>/YYYYMMDD/`` (a complete snapshot with ``manifest.json``: path, size, sha256 of every file). A file that did not change since
the previous snapshot is a hard link to it (a plain copy where the file system cannot link), so a snapshot is complete without storing a file twice.
Snapshots older than ``--keep-days`` are removed, only directories this script made (recognised by their manifest) and never the newest one.
A source that cannot be read or written is never dropped: the copy the previous snapshot holds is hard-linked (or copied) into the new one and its manifest entry says
``kept-previous`` with the error; with no previous copy the entry says ``missing-error``. Either way the run exits 1.
An older copy that cannot be read (as opposed to one that was read and does not match its manifest) is never judged damaged: a vanished file whose old copy stays
unreadable after a few retries gets the entry ``unverified`` (no file in the new snapshot), every snapshot that holds a copy of it is kept from pruning, and every run
warns and exits 1 until the copy can be read again. An ``unverified`` entry keeps the real ``vanished_since`` (when the source was first missing), also through the
recovery to ``vanished``. Pinning has no time bound while the copy stays unreadable: past ``--keep-days`` the run still pins and escalates the warning (``ESCALATION``);
an unverified copy is never deleted automatically, only once it reads back is the normal ``--keep-days`` rule applied to it.
A read error on a source whose old copy is itself unreadable gives the same ``unverified`` entry (never ``missing-error``). A ``missing-error`` entry whose older snapshots
still hold a copy is searched like an ``unverified`` one when its source is gone. For a vanished file (or a source that cannot be read) the versions its snapshots hold are walked
newest first, the version the previous manifest entry names first: the first version with a holder that reads back to its own manifest sha256 is carried; a version whose every
holder was read and does not match is skipped; a version that has a holder that could only not be read (and none that reads ok) stops the walk: the entry is ``unverified`` for
THAT version, every snapshot holding a copy of the file stays pinned, and no older version is carried. Carrying anything but the newest version warns naming every skipped version
and exits 1; only when every version was read and damaged is the file dropped with a warning.
A source that is no longer found (a deleted song, an offline drive) is carried forward the same way with status ``vanished`` and ``vanished_since``, a warning and
exit 0 (exit 1 when an older version was carried, see above), until ``vanished_since`` is older than ``--keep-days``. A folder named like today's snapshot that this script did not make is never touched: the new
snapshot goes to ``YYYYMMDD-HHMMSS`` and the run exits 1.
Sources are only ever opened for reading. Exit code 0 = done (warnings are in the log and manifest), 1 = something could not be backed up, 2 = bad arguments.
Runs under ``pythonw``: nothing is written to stdout/stderr unless they exist; the log is ``<dest>/review_backup.log``.
"""
from __future__ import annotations

import argparse
import glob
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
_SNAPSHOT_RE = re.compile(r"^\d{8}(-\d{6})?$")
_MAX_BYTES = 256 * 1024 * 1024
COPY_STATUSES = ("copied", "linked", "kept-previous", "vanished")
REAL_STATUSES = ("copied", "linked")
LOST_STATUSES = ("kept-previous", "missing-error", "vanished", "unverified")
READ_RETRY_DELAYS = (0.05, 0.25, 1.0)  # seconds between re-reads of an old copy that could not be read (antivirus / indexer sharing violations are brief)


class BackupError(Exception):
    pass


def default_reading_dict():
    env = os.environ.get("LRC_READING_OVERRIDES", "").strip()
    return pathlib.Path(env) if env else pathlib.Path(__file__).with_name("reading_overrides.tsv")


def _lp(path):
    """Windows extended-length form (the question-mark prefix) for a path near MAX_PATH; any other path as it is."""
    text = str(path)
    if os.name != "nt" or len(text) < 240 or text.startswith("\\\\?\\"):
        return text
    text = os.path.abspath(text)
    return "\\\\?\\UNC\\" + text[2:] if text.startswith("\\\\") else "\\\\?\\" + text


def _extended(path):
    """The extended-length form whatever the length: removing a tree meets paths longer than the root it was given."""
    text = str(path)
    if os.name != "nt" or text.startswith("\\\\?\\"):
        return text
    text = os.path.abspath(text)
    return "\\\\?\\UNC\\" + text[2:] if text.startswith("\\\\") else "\\\\?\\" + text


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
    """Layout inside a snapshot: under the report folder -> as it is; anywhere else -> ``_external/<sha1 of the full path, 12 hex>/<file name>``
    (short and stable, so a deep source path never overruns MAX_PATH; the full source path is in the manifest)."""
    path = pathlib.Path(os.path.abspath(path))
    try:
        return pathlib.PurePosixPath("reports", *path.relative_to(report_dir).parts)
    except ValueError:
        key = hashlib.sha1(os.path.normcase(str(path)).encode("utf-8", "surrogatepass")).hexdigest()[:12]
        return pathlib.PurePosixPath("_external", key, path.name)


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
        extras = []
        audio_value = data.get("audio_path")
        if isinstance(audio_value, str) and audio_value:
            audio = pathlib.Path(audio_value)
            sidecar = audio.with_suffix(".lrc")
            if (os.path.normcase(os.path.normpath(str(output.parent))).casefold() != os.path.normcase(os.path.normpath(str(audio.parent))).casefold()
                    and sidecar.is_file()):
                extras.append(sidecar)   # the Review page serves the sidecar beside the audio; the raw output stays too (the page edits it when the user opened its folder)
        if not add(output):
            beside = report.with_name(output.name)  # a report that was copied or moved with its LRC
            if not add(beside):
                if not extras:
                    warnings.append(f"{report.name}: LRC not found ({value})")
                    continue
            else:
                output = beside
        for lrc in [output] + extras:
            add(lrc)
            for pattern in (glob.escape(lrc.name) + ".orig-*.bak", glob.escape(lrc.name) + ".pre-s2tw-*.bak"):  # [Live] is a name, not a character class
                for backup in sorted(lrc.parent.glob(pattern)):
                    add(backup)
    if reading_dict is not None:
        reading_dict = pathlib.Path(reading_dict)
        if reading_dict.is_file():
            found.setdefault(str(pathlib.Path(os.path.abspath(reading_dict))), pathlib.PurePosixPath("shared", reading_dict.name))
        else:
            warnings.append(f"reading dictionary not found ({reading_dict})")
    return found


def _read(path):
    path = _lp(path)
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


def _key(path):
    """Snapshot paths compare the way the file system does (case-insensitive on Windows)."""
    return os.path.normcase(str(path))


def _snapshot_time(name, manifest):
    """When a snapshot was made: the manifest ``created`` stamp, else the time in its folder name (a plain ``YYYYMMDD`` folder is not older than ``YYYYMMDD-HHMMSS``)."""
    try:
        return datetime.fromisoformat(manifest["created"])
    except (KeyError, TypeError, ValueError):
        pass
    try:
        return datetime.strptime(name, "%Y%m%d-%H%M%S" if "-" in name else "%Y%m%d")
    except ValueError:
        return datetime.min


def snapshots(dest):
    """[(day, directory, manifest)] of the snapshots this script made, oldest first (by the manifest ``created`` time, then by name)."""
    result = []
    try:
        names = sorted(os.listdir(dest))
    except OSError:
        return result
    for name in names:
        directory = pathlib.Path(dest) / name
        if _SNAPSHOT_RE.match(name) and directory.is_dir():
            manifest = _manifest_of(directory)
            if manifest is not None:
                result.append((name, directory, manifest))
    result.sort(key=lambda item: (_snapshot_time(item[0], item[2]), item[0]))
    return result


def _carry(old_path, target):
    """Hard link ``old_path`` as ``target`` (a plain copy where the file system cannot link). Never replaces an existing ``target``: FileExistsError."""
    pathlib.Path(_lp(target.parent)).mkdir(parents=True, exist_ok=True)
    if os.path.lexists(_lp(target)):
        raise FileExistsError(f"{target} already exists in the new snapshot")
    try:
        os.link(_lp(old_path), _lp(target))
    except FileExistsError:
        raise
    except OSError:
        with open(_lp(old_path), "rb") as src, open(_lp(target), "xb") as out:  # "x": a target that appeared meanwhile is an error, not overwritten
            shutil.copyfileobj(src, out)


def _put(source_bytes, target, link_from):
    """Create ``target`` as a hard link to ``link_from`` when given and possible, else write the bytes. Returns "linked" or "copied"."""
    pathlib.Path(_lp(target.parent)).mkdir(parents=True, exist_ok=True)
    if link_from is not None:
        try:
            _carry(link_from, target)  # no hard links here: still a complete copy, without re-reading the source
            return "linked"
        except FileExistsError:
            raise
        except OSError:
            pass
    with open(_lp(target), "xb") as handle:  # never replaces a file already in the new snapshot
        handle.write(source_bytes)
        handle.flush()
        os.fsync(handle.fileno())
    return "copied"


def _sha_of(path):
    """sha256 of the file at ``path`` as it is now, or None when it cannot be read."""
    try:
        with open(_lp(path), "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except OSError:
        return None


def _check(old_path, old):
    """"ok" (read, sha256 matches the manifest), "damaged" (read, does not match) or "unreadable" (still cannot be read after the retries: says nothing about the bytes)."""
    if not old.get("sha256"):
        return "ok"
    for delay in (*READ_RETRY_DELAYS, None):
        found = _sha_of(old_path)
        if found is not None:
            return "ok" if found == old["sha256"] else "damaged"
        if delay is not None:
            time.sleep(delay)
    return "unreadable"


def _intact(old_path, old, warnings):
    """True when the older snapshot's file still has the sha256 its manifest says. A damaged one is left where it is (it belongs to that snapshot) and named in ``warnings``; one that cannot be read is named too."""
    state = _check(old_path, old)
    if state == "damaged":
        warnings.append(f"{old_path}: the older snapshot's copy no longer matches its manifest (damaged); it was left untouched and not carried into the new snapshot")
    elif state == "unreadable":
        warnings.append(f"{old_path}: the older snapshot's copy could not be read to check it (read error, the bytes are not known to be bad); it was left untouched and not carried into the new snapshot")
    return state == "ok"


def _old_copy(old, previous_dir, relative, warnings=None):
    """The previous snapshot's copy of ``relative`` when its manifest entry says one exists (and, with ``warnings``, still matches it), else None."""
    if previous_dir is None or not old or old.get("status") not in COPY_STATUSES:
        return None
    old_path = previous_dir / relative
    if not pathlib.Path(_lp(old_path)).is_file():
        return None
    return old_path if warnings is None or _intact(old_path, old, warnings) else None


def _holders(found, relative):
    """[(path, manifest item)] of every older snapshot file that holds ``relative``, newest first. Used for an entry whose own snapshot holds no file."""
    result = []
    for _day, directory, manifest in reversed(found):
        for item in manifest["files"]:
            if _key(item.get("path")) == _key(relative) and item.get("status") in COPY_STATUSES and pathlib.Path(_lp(directory / relative)).is_file():
                result.append((directory / relative, item))
    return result


def _carry_vanished(old, found, relative):
    """(path, item, state, skipped) for a source that is gone: walk the versions (one sha256 each) the older snapshots hold, newest first, the version ``old`` names first.
    A version with a holder that reads back to its own manifest sha256 is carried (``skipped`` lists the shas of the newer versions passed over, all read and damaged). A version
    whose every holder was read and does not match is skipped. A version with a holder that was only unreadable (and none ok) stops the walk (an unreadable copy says nothing
    about its bytes): state "unreadable", ``item`` is a holder of that version, no older version is tried.
    state is "ok", "damaged" (every holder of every version read and none matched), "unreadable" or "none" (no holder)."""
    versions = {}
    for pair in _holders(found, relative):
        versions.setdefault(pair[1].get("sha256"), []).append(pair)
    wanted = old.get("sha256")
    order = [wanted] + [sha for sha in versions if sha != wanted] if wanted and wanted in versions else list(versions)
    skipped = []
    for sha in order:
        unreadable = None
        for path, item in versions[sha]:
            state = _check(path, item)
            if state == "ok":
                return path, item, "ok", skipped
            if state == "unreadable" and unreadable is None:
                unreadable = item
        if unreadable is not None:
            return None, unreadable, "unreadable", skipped
        skipped.append(sha)
    return None, None, "damaged" if skipped else "none", skipped


def _skipped_text(relative, old, item, skipped):
    """The warning for a carried version that is not the newest one, or None when it is the one ``old`` names."""
    if not skipped or not item or old.get("sha256") == item.get("sha256"):
        return None
    names = ", ".join(str(sha)[:12] for sha in skipped)
    return f"{relative}: every copy of the newer version(s) ({names}) was read and found damaged; an older version ({str(item.get('sha256'))[:12]}) was carried instead"


def _keep_previous(temp, relative, source, old, found, error, warnings):
    """Manifest entry for a source that could not be read or written: carry the newest intact older copy forward; a copy that cannot be read is pinned
    (``unverified``, no file in this snapshot), never dropped; ``missing-error`` only when no older snapshot holds a copy that could be good."""
    entry = {"path": str(relative), "source": source, "error": error}
    old = old or {}
    path, item, state, skipped = _carry_vanished(old, found, relative)
    lost = {"size": old.get("size"), "sha256": old.get("sha256")}
    if state == "unreadable" and item:  # the version that could not be read is the one pinned
        lost = {"size": item.get("size"), "sha256": item.get("sha256")}
    if state == "ok":
        text = _skipped_text(relative, old, item, skipped)
        if text:
            warnings.append(text)
        try:
            _carry(path, temp / relative)
            return {**entry, "size": item.get("size"), "sha256": item.get("sha256"), "status": "kept-previous"}
        except OSError as exc:
            entry["error"] += f"; previous copy could not be carried forward: {exc}"
            state = "unreadable"
            warnings.append(f"{path}: the older snapshot's copy could not be carried forward ({exc}); it stays pinned")
    elif state == "unreadable":
        warnings.append(f"{relative}: the older snapshot's copy could not be read to check it (read error, the bytes are not known to be bad); it was left untouched and stays pinned")
    elif state == "damaged":
        warnings.append(f"{relative}: every older snapshot's copy no longer matches its manifest (damaged); none was carried into the new snapshot")
    if state == "unreadable":
        if old.get("vanished_since"):
            entry["vanished_since"] = old["vanished_since"]
        return {**entry, **lost, "status": "unverified"}
    return {**entry, "size": None, "sha256": None, "status": "missing-error"}


def _protected(found):
    """Snapshot directories prune must keep besides the newest one: for every path whose entry in the NEWEST snapshot is ``kept-previous``,
    ``missing-error`` or ``vanished``, the newest snapshot holding a real copy (``copied`` / ``linked``) of it; for an ``unverified`` one (its copy could not
    be read) every snapshot that holds a copy of it. A path absent from the newest snapshot pins nothing, so retention stays bounded by ``--keep-days``."""
    if not found:
        return set()
    last_real, holding = {}, {}
    for day, _directory, manifest in found:  # oldest first, so a later snapshot overwrites
        for item in manifest["files"]:
            key = _key(item.get("path"))
            if item.get("status") in REAL_STATUSES:
                last_real[key] = day
            if item.get("status") in COPY_STATUSES:
                holding.setdefault(key, set()).add(day)
    pinned = set()
    for item in found[-1][2]["files"]:
        key = _key(item.get("path"))
        if item.get("status") == "unverified":
            pinned |= holding.get(key, set())
        elif item.get("status") in LOST_STATUSES and key in last_real:
            pinned.add(last_real[key])
    return pinned


def _verify(temp, entries):
    """Problems found re-reading every file the new snapshot holds against the sha256 in its manifest entry."""
    problems = []
    for entry in entries:
        if not entry.get("sha256") or entry.get("status") == "unverified":  # unverified: no file in this snapshot
            continue
        target = temp / entry["path"]
        try:
            with open(_lp(target), "rb") as handle:
                found = hashlib.sha256(handle.read()).hexdigest()
        except OSError as exc:
            problems.append(f"verify: cannot read {entry['path']}: {exc}")
            continue
        if found != entry["sha256"]:
            problems.append(f"verify: {entry['path']} holds {found} but the manifest says {entry['sha256']}")
    return problems


def _remove_tree(path):
    def retry(function, target, _info):
        os.chmod(target, 0o700)
        function(target)
    path = _extended(path)  # a snapshot can hold paths past MAX_PATH (every file operation of the copy goes through _lp)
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
        if day[:8] < cutoff and day not in protected:
            _remove_tree(directory)
            removed.append(day)
            log(f"pruned {day}")
    try:
        names = os.listdir(dest)
    except OSError:
        names = []
    for name in names:
        directory = pathlib.Path(dest) / name
        if ".tmp-" in name and (directory / TMP_MARK).exists() and (".tmp-replaced-" in name or time.time() - directory.stat().st_mtime > 86400):  # a replaced folder is finished business
            try:
                _remove_tree(directory)
            except OSError as exc:  # left for the next run; a stuck leftover is no reason to fail the snapshot
                log(f"warning: could not remove abandoned {name} ({exc})")
                continue
            log(f"removed abandoned {name}")
    return removed


def run(report_dir, dest, keep_days=30, reading_dict="default", day=None):
    """Make today's snapshot. Returns (exit code, stats)."""
    report_dir, dest = pathlib.Path(os.path.abspath(report_dir)), pathlib.Path(os.path.abspath(dest))
    today = datetime.strptime(day, "%Y%m%d") if day else datetime.now()
    day = today.strftime("%Y%m%d")
    stats = {"day": day, "files": 0, "copied": 0, "linked": 0, "bytes_copied": 0, "kept": 0, "vanished": 0, "warnings": [], "errors": [], "pruned": []}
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
    previous_dir, previous_files = (previous[-1][1], {_key(item["path"]): item for item in previous[-1][2]["files"]}) if previous else (None, {})
    final = dest / day
    if final.exists() and _manifest_of(final) is None:  # not ours (or its manifest is damaged): never replaced, never deleted
        final = dest / (day + datetime.now().strftime("-%H%M%S"))
        stats["errors"].append(f"{dest / day} already exists and was not made by {MARKER} (no readable manifest); it was left alone and this snapshot is {final.name}")
        if final.exists():
            stats["errors"].append(f"{final} exists too; no snapshot was made")
            return 1, stats
        stats["day"] = final.name
    temp = dest / f"{day}.tmp-{os.getpid()}"
    try:
        temp.mkdir()
        (temp / TMP_MARK).write_text("temporary snapshot of review_backup.py; safe to delete when no backup is running\n", encoding="ascii")
        entries = []
        made = set()  # normcased snapshot paths already in the new snapshot
        for source, relative in sorted(sources.items(), key=lambda pair: str(pair[1])):
            if _key(relative) in made:  # two sources that differ in case only share one file name on this file system
                stats["errors"].append(f"{source}: snapshot path {relative} collides with another source (case-insensitive); not copied")
                continue
            made.add(_key(relative))
            try:
                data = _read(source)
            except (OSError, BackupError) as exc:
                stats["errors"].append(f"cannot read {source}: {exc}")
                entry = _keep_previous(temp, relative, source, previous_files.get(_key(relative)), previous, str(exc), stats["warnings"])
                stats["kept"] += entry["status"] == "kept-previous"
                entries.append(entry)
                continue
            sha = hashlib.sha256(data).hexdigest()
            old = previous_files.get(_key(relative))
            old_path = previous_dir / relative if previous_dir is not None else None
            same = bool(old and old.get("sha256") == sha and old.get("size") == len(data) and old_path is not None and pathlib.Path(_lp(old_path)).is_file() and os.stat(_lp(old_path)).st_size == len(data))
            if same and not _intact(old_path, old, stats["warnings"]):  # a file damaged in place (same size), or one that cannot be read to check it, is never linked: this snapshot gets a fresh copy of the source
                same = False
            try:
                outcome = _put(data, temp / relative, old_path if same else None)
            except OSError as exc:  # one file that cannot be written must not stop the others
                stats["errors"].append(f"cannot write {relative}: {exc}")
                if not isinstance(exc, FileExistsError):  # a file that was already there is not ours to remove
                    try:
                        os.unlink(_lp(temp / relative))
                    except OSError:
                        pass
                entry = _keep_previous(temp, relative, source, old, previous, f"write failed: {exc}", stats["warnings"])
                stats["kept"] += entry["status"] == "kept-previous"
                entries.append(entry)
                continue
            if outcome == "copied":
                try:  # a hard link shares its inode with the older snapshot: only a fresh copy takes the source's modification time
                    info = os.stat(_lp(source))
                    os.utime(_lp(temp / relative), ns=(info.st_atime_ns, info.st_mtime_ns))
                except OSError:
                    pass
            stats[outcome] += 1
            if outcome == "copied":
                stats["bytes_copied"] += len(data)
            entries.append({"path": str(relative), "source": source, "size": len(data), "sha256": sha, "status": outcome})
        collected = {_key(relative) for relative in sources.values()}
        expiry = (today - timedelta(days=keep_days)).strftime("%Y%m%d")
        for old in sorted(previous_files.values(), key=lambda item: item["path"]):
            path = old["path"]
            if _key(path) in collected or _key(path) in made or old.get("status") not in COPY_STATUSES + ("unverified", "missing-error"):
                continue
            relative = pathlib.PurePosixPath(path)
            if report_unreadable and old.get("status") != "unverified":  # the report that names it could not be read: not a deletion, an error
                entry = _keep_previous(temp, relative, old.get("source", ""), old, previous, "not collected: a report could not be read", stats["warnings"])
                stats["kept"] += entry["status"] == "kept-previous"
                entries.append(entry)
                continue
            since = old.get("vanished_since") if old.get("status") in ("vanished", "unverified") and old.get("vanished_since") else day
            expired = since < expiry
            if expired and old.get("status") != "unverified":  # an unverified copy is never expired unread: it is checked below
                stats["warnings"].append(f"{path}: gone since {since}, no longer kept (older than {keep_days} days)")
                continue
            old_path, item, state, skipped = _carry_vanished(old, previous, relative)
            if state == "unreadable":  # not "damaged": nothing was read, so the only copy stays where it is and is pinned against pruning
                text = f"{path}: gone since {since} and its previous copy could not be read to verify it; no file was carried, the older snapshot(s) holding it are kept"
                if expired:
                    text = f"ESCALATION: {path}: gone since {since}, past --keep-days {keep_days}, and its previous copy STILL could not be read; it is never deleted automatically, the older snapshot(s) holding it stay pinned until it reads back or you remove it by hand"
                stats["warnings"].append(text)
                stats["errors"].append(text)
                made.add(_key(path))
                pinned = item or old
                entries.append({"path": path, "source": old.get("source", ""), "size": pinned.get("size"), "sha256": pinned.get("sha256"), "status": "unverified", "vanished_since": since})
                continue
            if expired:  # readable (or gone) again: the normal rule
                stats["warnings"].append(f"{path}: gone since {since}, no longer kept (older than {keep_days} days)")
                continue
            if state == "none" and old.get("status") == "missing-error":  # it never had a copy: nothing to carry, nothing lost
                continue
            if state == "damaged":
                stats["warnings"].append(f"{path}: every older snapshot's copy no longer matches its manifest (damaged); it was left untouched and not carried into the new snapshot")
            try:
                if old_path is None:
                    raise OSError("no previous copy")
                _carry(old_path, temp / relative)
            except OSError as exc:
                stats["warnings"].append(f"{path}: gone since {since} and its previous copy could not be carried forward ({exc})")
                continue
            text = _skipped_text(path, old, item, skipped)
            if text:
                stats["warnings"].append(text)
                stats["errors"].append(text)
            old = {**old, "size": item.get("size"), "sha256": item.get("sha256")}
            made.add(_key(path))
            stats["warnings"].append(f"{path}: source not found (gone since {since}); keeping the previous copy")
            stats["vanished"] += 1
            entries.append({"path": path, "source": old.get("source", ""), "size": old.get("size"), "sha256": old.get("sha256"), "status": "vanished", "vanished_since": since})
        stats["files"] = len(entries)
        bad = _verify(temp, entries)
        if bad:  # not published; the folders already there (the previous snapshots, a same-day one) stay as they are
            stats["errors"].extend(bad)
            for text in bad:
                log("error: " + text)
            raise BackupError(f"{len(bad)} file(s) do not match the manifest; snapshot not published")
        manifest = {"created_by": MARKER, "version": 1, "created": datetime.combine(today.date(), datetime.now().time()).isoformat(timespec="seconds"), "day": day, "report_dir": str(report_dir),
                    "files": entries, "copied": stats["copied"], "linked": stats["linked"], "kept": stats["kept"], "vanished": stats["vanished"], "warnings": stats["warnings"], "errors": stats["errors"]}
        (temp / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        (temp / TMP_MARK).unlink()
        replaced = None
        if final.exists():
            replaced = dest / f"{day}.tmp-replaced-{os.getpid()}"
            os.rename(final, replaced)
        os.rename(temp, final)
        if replaced is not None:  # the new snapshot is published; failing to clear the old folder is a warning, never a failed run
            try:
                with open(_lp(replaced / TMP_MARK), "w", encoding="ascii") as mark:  # _lp: a long --dest is the case this folder is left behind in
                    mark.write("replaced snapshot of review_backup.py; safe to delete when no backup is running\n")
                _remove_tree(replaced)
            except OSError as exc:
                warning = f"could not remove the replaced folder {replaced.name} ({exc}); the next run removes it"
                stats["warnings"].append(warning)
                log("warning: " + warning)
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
    summary = {key: stats[key] for key in ("day", "files", "copied", "linked", "kept", "vanished", "bytes_copied", "pruned")}
    if os.path.isdir(args.dest):
        _log(args.dest, ("OK " if code == 0 else "FAILED ") + json.dumps(summary))
        for text in stats["warnings"]:
            _log(args.dest, "warning: " + text)
        for text in stats["errors"]:
            _log(args.dest, "error: " + text)
    return code


if __name__ == "__main__":
    sys.exit(main())
