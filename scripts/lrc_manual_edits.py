"""Detect and archive files edited through the local review page."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil

import runtime_paths

_REPORT_SUFFIX = ".align-report.json"
_TAG_RE = re.compile(r"\[(\d+:\d+(?:\.\d+)?)\]")
_LINE_MARKS_RE = re.compile(r"^[*\s]*(?:\[[^\]]*\][*\s]*)*")   # timestamps and the page's * marks

def review_artifact_paths(report_path: Path) -> tuple[Path, Path]:
    if not report_path.name.endswith(_REPORT_SUFFIX):
        raise ValueError(f"Unsupported alignment report path: {report_path}")
    stem = report_path.name[:-len(_REPORT_SUFFIX)]
    return (
        report_path.with_name(stem + ".auto.lrc"),
        report_path.with_name(stem + ".review-edits.json"),
    )

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def _empty_skeleton_matches(output_path: Path, edits_path: Path, auto_path: Path) -> bool:
    if not (edits_path.is_file() and auto_path.is_file()):
        return False
    try:
        payload = json.loads(edits_path.read_text(encoding="utf-8-sig"))
        return (
            isinstance(payload, dict)
            and payload.get("edits") == []
            and payload.get("auto_lrc_sha256") == sha256_file(output_path)
        )
    except (OSError, TypeError, ValueError):
        return False

def _own_edit_reason(output_path: Path, report_path: Path) -> str | None:
    auto_path, edits_path = review_artifact_paths(report_path)
    if _empty_skeleton_matches(output_path, edits_path, auto_path):
        return None
    if auto_path.exists() or edits_path.exists():
        return "review-edits-present"
    published = _read_json(report_path).get("published_lrc_sha256")
    if isinstance(published, str) and sha256_file(output_path) != published:
        return "lrc-differs-from-published"
    return None

def _read_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, TypeError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}

def _report_folders(report_path: Path) -> list[Path]:
    """This run's report folder, the default one, and what archive_stale_reports.py moved out of either."""
    folders: list[Path] = []
    for base in (report_path.parent, runtime_paths.reports_dir()):
        archive = base / "_archive"
        for folder in (base, *(sorted(archive.glob("*/")) if archive.is_dir() else ())):
            if folder.is_dir() and folder.resolve() not in folders:
                folders.append(folder.resolve())
    return folders

def _saved_by_review_page(digest: str, folders: list[Path]) -> bool:
    """True when a review log (live, orphaned or discarded, of any song path) recorded a save with exactly these bytes."""
    for folder in folders:
        for log_path in folder.glob("*.review-edits*.json"):   # archive_stale_reports.py may add ".dupN" before .json
            log = _read_json(log_path)
            if log.get("auto_lrc_sha256") == digest:
                continue
            rows = [row for key in ("edits", "deleted_lines") if isinstance(log.get(key), list) for row in log[key]]
            saved = {row.get("lrc_sha256_after") for row in rows if isinstance(row, dict)}
            if rows and digest in saved | {log.get("last_lrc_sha256")}:
                return True
    return False

def _lyric_lines(text: str) -> set[str]:
    return {line for line in (_LINE_MARKS_RE.sub("", raw).strip() for raw in text.splitlines()) if line}

def _same_song(output_path: Path, report_path: Path, report: dict) -> bool:
    """At least half of what the old run published is still in the LRC: its lyrics (the page's baseline, the review TSV) or
    its line times. Hand edits change some lines; another song of the same name shares almost none."""
    auto_path, _edits_path = review_artifact_paths(report_path)
    text = _read_text(output_path)
    current = _lyric_lines(text)
    rows = _read_text(report_path.with_name(report_path.name[:-len(_REPORT_SUFFIX)] + ".review.tsv")).splitlines()[2:]
    assignments = report.get("assignments") if isinstance(report.get("assignments"), list) else []
    return any(before and len(before & now) * 2 >= len(before) for before, now in (
        (_lyric_lines(_read_text(auto_path)), current),
        ({cells[2].split(" / ")[0].strip() for cells in (row.split("\t") for row in rows) if len(cells) > 2}, current),
        ({str(row["lrc_tag"]).strip("[]") for row in assignments if isinstance(row, dict) and row.get("lrc_tag")},
         set(_TAG_RE.findall(text))),
    ))

def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return ""

def _exists(value: object) -> bool:
    try:
        return isinstance(value, str) and bool(value) and Path(value).exists()
    except (OSError, ValueError):
        return False

def _same_path(value: object, path: Path) -> bool:
    try:
        return isinstance(value, str) and bool(value) and str(Path(value).resolve()).casefold() == str(path.resolve()).casefold()
    except (OSError, ValueError):
        return False

def _earlier_reports(output_path: Path, report_path: Path, digest: str, folders: list[Path]) -> list[tuple[Path, dict]]:
    """Reports of the same LRC under another identity: the report name hashes the absolute audio and LRC paths, so a moved or
    renamed folder, or the .m4a beside the .flac, gets a new one and the old report's review files are never looked at.

    It published exactly these bytes, or names the same LRC path, or has the same file name while its LRC and audio are gone
    (moved) and most of the content is the same. A track of the same name that still exists elsewhere is another song.
    """
    stems = {output_path.stem.casefold(), report_path.name[:-len(_REPORT_SUFFIX)].rsplit("--", 1)[0].casefold()}
    found = []
    for folder in folders:
        for candidate in folder.glob("*" + _REPORT_SUFFIX):
            if (candidate.name[:-len(_REPORT_SUFFIX)].rsplit("--", 1)[0].casefold() not in stems
                    or candidate.resolve() == report_path.resolve()):
                continue
            report = _read_json(candidate)
            old_output = report.get("output_path")
            if report.get("published_lrc_sha256") == digest or _same_path(old_output, output_path) or (
                    isinstance(old_output, str) and not _exists(old_output) and not _exists(report.get("audio_path"))
                    and _same_song(output_path, candidate, report)):
                found.append((candidate, report))
    return found

def overwrite_state(output_path: Path, report_path: Path, *, own_only: bool = False) -> tuple[str | None, bool]:
    """(reason to refuse, known to be machine output) for the LRC an overwrite is about to replace.

    (None, False) means there is no sign of a hand edit but no proof of the opposite either: the caller keeps a copy.
    ``own_only`` is for probes, which write their own file in the probes folder and never the song's LRC.
    """
    if not output_path.is_file():
        return None, True
    reason = _own_edit_reason(output_path, report_path)
    if reason or own_only:
        return reason, not reason
    digest = sha256_file(output_path)
    if _read_json(report_path).get("published_lrc_sha256") == digest:
        return None, True
    folders = _report_folders(report_path)
    if _saved_by_review_page(digest, folders):
        return "saved-in-review-page-under-another-path", False
    earlier = _earlier_reports(output_path, report_path, digest, folders)
    if any(report.get("published_lrc_sha256") == digest for _path, report in earlier):
        return None, True
    for candidate, _report in earlier:
        reason = _own_edit_reason(output_path, candidate)
        if reason:
            return f"{reason} in {candidate.name}", False
    return None, False

def manual_edit_reason(output_path: Path, report_path: Path) -> str | None:
    return overwrite_state(output_path, report_path)[0]

def retire_orphaned_review_artifacts(output_path: Path, report_path: Path) -> list[Path]:
    """Rename the review sidecars of an LRC that is no longer there (exported and archived, or deleted).

    Without this the next run's fresh LRC looks hand-edited ("review-edits-present") and the review page's
    "auto" column shows the previous run. Nothing is deleted: ``<stem>.auto.lrc`` and ``<stem>.review-edits.json``
    become ``<stem>.orphaned-<UTC stamp>.auto.lrc`` / ``.review-edits.json`` beside the report. Returns the new paths.
    """
    if output_path.exists():
        return []
    auto_path, edits_path = review_artifact_paths(report_path)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = report_path.name[:-len(_REPORT_SUFFIX)]
    retired: list[Path] = []
    for source, suffix in ((auto_path, ".auto.lrc"), (edits_path, ".review-edits.json")):
        if not source.exists():
            continue
        destination = report_path.with_name(stem + f".orphaned-{stamp}" + suffix)
        number = 1
        while destination.exists():
            number += 1
            destination = report_path.with_name(stem + f".orphaned-{stamp}-{number}" + suffix)
        os.replace(source, destination)
        retired.append(destination)
    return retired

def archive_manual_edits(output_path: Path, report_path: Path) -> list[Path]:
    auto_path, edits_path = review_artifact_paths(report_path)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = report_path.name[:-len(_REPORT_SUFFIX)]
    archived: list[Path] = []
    lrc_archive = report_path.with_name(stem + f".discarded-{stamp}.lrc")
    shutil.copy2(output_path, lrc_archive)
    archived.append(lrc_archive)
    for source, suffix in ((auto_path, ".auto.lrc"), (edits_path, ".review-edits.json")):
        if source.exists():
            destination = report_path.with_name(stem + f".discarded-{stamp}" + suffix)
            os.replace(source, destination)
            archived.append(destination)
    return archived

def archive_unproven_lrc(output_path: Path, report_path: Path) -> Path:
    """Copy an LRC of unknown origin (no report proves the tool wrote it) beside the report before it is replaced."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = report_path.name[:-len(_REPORT_SUFFIX)]
    destination = report_path.with_name(stem + f".discarded-{stamp}.lrc")
    number = 1
    while destination.exists():
        number += 1
        destination = report_path.with_name(stem + f".discarded-{stamp}-{number}.lrc")
    shutil.copy2(output_path, destination)
    return destination
