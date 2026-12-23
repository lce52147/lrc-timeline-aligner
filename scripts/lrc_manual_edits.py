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

_REPORT_NAME_RE = re.compile(r"(?P<stem>.*)\.align-report(?P<dup>\.dup\d+)?\.json", re.DOTALL)
_TAG_RE = re.compile(r"\[(\d+:\d+(?:\.\d+)?)\]")
_CJK_SPACE_RE = re.compile(r"(?<=[^\x00-\x7f])\s+|\s+(?=[^\x00-\x7f])")
_LINE_MARKS_RE = re.compile(r"^[*\s]*(?:\[[^\]]*\][*\s]*)*")   # timestamps and the page's * marks

def _sidecar(report_path: Path, suffix: str) -> Path:
    """The file of the same alignment beside the report; archive_stale_reports.py may have put ".dupN" before every extension."""
    match = _REPORT_NAME_RE.fullmatch(report_path.name)
    if match is None:
        raise ValueError(f"Unsupported alignment report path: {report_path}")
    base, extension = suffix.rsplit(".", 1)
    return report_path.with_name(f"{match['stem']}{base}{match['dup'] or ''}.{extension}")

def review_artifact_paths(report_path: Path) -> tuple[Path, Path]:
    return _sidecar(report_path, ".auto.lrc"), _sidecar(report_path, ".review-edits.json")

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
            if rows and (log.get("last_lrc_sha256") == digest
                         or any(isinstance(row, dict) and row.get("lrc_sha256_after") == digest for row in rows)):
                return True
    return False

def _lyric_pieces(text: str) -> set[str]:
    """Lyric lines cut at the spaces next to Japanese/Chinese text, without inner spaces: joining or splitting lines, a frequent
    hand edit, keeps them. Pieces of three characters or fewer say nothing about the song."""
    lines = (_LINE_MARKS_RE.sub("", raw) for raw in text.splitlines())
    pieces = ("".join(piece.split()) for line in lines for piece in _CJK_SPACE_RE.split(line))
    return {piece for piece in pieces if len(piece) > 3}

def _shared_lyrics(output_path: Path, report_path: Path) -> int:
    """How many pieces of the lyrics kept beside the old report (the page's baseline, the review TSV) are still in the LRC;
    0 when that is less than half of them."""
    current = "".join(_LINE_MARKS_RE.sub("", raw) for raw in _read_text(output_path).splitlines())
    current = "".join(current.split())
    rows = (row.split("\t") for row in _read_text(_sidecar(report_path, ".review.tsv")).splitlines()[2:])
    listed = "\n".join(cells[2].split(" / ")[0] for cells in rows if len(cells) > 2)
    best = 0
    for before in (_lyric_pieces(_read_text(_sidecar(report_path, ".auto.lrc"))), _lyric_pieces(listed)):
        shared = sum(piece in current for piece in before)
        if shared * 2 >= len(before):
            best = max(best, shared)
    return best

def _same_times(output_path: Path, report: dict) -> bool:
    """At least half of the line times the old run wrote are still in the LRC (to 0.01 s: another song shares almost none)."""
    rows = report.get("assignments") if isinstance(report.get("assignments"), list) else []
    before = {str(row["lrc_tag"]).strip("[]") for row in rows if isinstance(row, dict) and row.get("lrc_tag")}
    return bool(before) and len(before & set(_TAG_RE.findall(_read_text(output_path)))) * 2 >= len(before)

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

def _earlier_reports(output_path: Path, report_path: Path, digest: str, folders: list[Path], *,
                     same_name_only: bool = False) -> list[tuple[Path, dict]]:
    """Reports of the same LRC under another identity: the report name hashes the absolute audio and LRC paths, so a moved or
    renamed folder, or the .m4a beside the .flac, gets a new one and the old report's review files are never looked at.

    It published exactly these bytes, or names the same LRC path, or its LRC and audio are gone (moved or renamed) and most
    of the content is the same. A track of the same name that still exists elsewhere is another song.
    """
    stems = {output_path.stem.casefold(), _audio_stem(report_path)}
    own_report = report_path.resolve()
    found = []
    for folder in folders:
        for candidate in folder.glob("*.align-report*.json"):
            if not _REPORT_NAME_RE.fullmatch(candidate.name) or candidate == own_report:   # the folders are resolved
                continue
            if same_name_only and _audio_stem(candidate) not in stems:
                continue
            shared = _shared_lyrics(output_path, candidate)
            # Reports are megabytes each: under another file name only one with the same lyrics is worth opening (one or two
            # common lines are no evidence).
            if shared < 3 and _audio_stem(candidate) not in stems:
                continue
            report = _read_json(candidate)
            old_output = report.get("output_path")
            if report.get("published_lrc_sha256") == digest or _same_path(old_output, output_path) or (
                    isinstance(old_output, str) and not _exists(old_output) and not _exists(report.get("audio_path"))
                    and (shared or _same_times(output_path, report))):
                found.append((candidate, report))
    return found

def _audio_stem(report_path: Path) -> str:
    return _REPORT_NAME_RE.fullmatch(report_path.name)["stem"].rsplit("--", 1)[0].casefold()

def overwrite_state(output_path: Path, report_path: Path, *, own_only: bool = False) -> tuple[str | None, bool]:
    """(reason to refuse, known to be machine output) for the LRC an overwrite is about to replace.

    (None, False) means there is no sign of a hand edit but no proof of the opposite either: the caller keeps a copy.
    ``own_only`` is for probes, which write their own file in the probes folder and never the song's LRC.
    """
    if not output_path.is_file():
        return None, True
    reason = _own_edit_reason(output_path, report_path)
    if own_only or reason == "review-edits-present":
        return reason, not reason
    digest = sha256_file(output_path)
    if not reason and _proves_machine_output(output_path, report_path, _read_json(report_path), digest):
        return None, True
    folders = _report_folders(report_path)
    if not reason and _saved_by_review_page(digest, folders):
        return "saved-in-review-page-under-another-path", False
    earlier = _earlier_reports(output_path, report_path, digest, folders, same_name_only=bool(reason))
    # With a reason, only a sibling audio file's run that wrote this very LRC after our own report can lift it.
    if any(_proves_machine_output(output_path, path, report, digest) for path, report in earlier
           if not reason or (_same_path(report.get("output_path"), output_path)
                             and path.stat().st_mtime_ns > report_path.stat().st_mtime_ns)):
        return None, True
    if reason:
        return reason, False
    # A run (or apply_start_lead.py after it) recorded exactly these bytes: that an older run wrote others is no sign of an edit.
    recorded = any(report.get("published_lrc_sha256") == digest for report in (_read_json(report_path), *(report for _, report in earlier)))
    for candidate, _report in earlier:
        reason = _own_edit_reason(output_path, candidate)
        if reason and not (recorded and reason == "lrc-differs-from-published"):
            return f"{reason} in {candidate.name}", False
    return None, False

def _proves_machine_output(output_path: Path, report_path: Path, report: dict, digest: str) -> bool:
    """The report recorded exactly these bytes. Not enough while it has review files, nor after apply_start_lead.py, which
    records a new hash over an LRC that keeps its hand edits."""
    return (report.get("published_lrc_sha256") == digest and not report.get("start_lead_retrofit")
            and _own_edit_reason(output_path, report_path) is None)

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
    retired: list[Path] = []
    for source, suffix in ((auto_path, ".auto.lrc"), (edits_path, ".review-edits.json")):
        if not source.exists():
            continue
        destination = _unused_name(report_path, "orphaned", suffix)
        os.replace(source, destination)
        retired.append(destination)
    return retired

def _unused_name(report_path: Path, kind: str, suffix: str) -> Path:
    """``<stem>.<kind>-<UTC stamp>[-N]<suffix>`` beside the report, never an existing file."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = _sidecar(report_path, f".{kind}-{stamp}{suffix}")
    number = 1
    while destination.exists():
        number += 1
        destination = _sidecar(report_path, f".{kind}-{stamp}-{number}{suffix}")
    return destination

def archive_unproven_lrc(output_path: Path, report_path: Path) -> Path:
    """Copy an LRC of unknown origin (no report proves the tool wrote it) beside the report before it is replaced."""
    destination = _unused_name(report_path, "discarded", ".lrc")
    shutil.copy2(output_path, destination)
    return destination

def archive_manual_edits(output_path: Path, report_path: Path) -> list[Path]:
    """Copy the edited LRC and retire its review files, also those a sibling audio file's report holds for this same LRC
    (left live they would refuse that audio's next rerun). Reports of other paths are only evidence and stay untouched."""
    archived = [archive_unproven_lrc(output_path, report_path)]
    siblings = [path for path, report in _earlier_reports(output_path, report_path, sha256_file(output_path), _report_folders(report_path))
                if _same_path(report.get("output_path"), output_path)]
    for report in (report_path, *siblings):
        for source, suffix in zip(review_artifact_paths(report), (".auto.lrc", ".review-edits.json")):
            if source.exists():
                destination = _unused_name(report, "discarded", suffix)
                os.replace(source, destination)
                archived.append(destination)
    return archived
