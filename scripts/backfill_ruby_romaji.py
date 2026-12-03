"""Recompute `romaji_display` for rows whose lyric text has a kana-only ruby bracket (dry run unless --apply).

    python scripts/backfill_ruby_romaji.py --report FILE [FILE ...] [--report-list LIST.txt] [--backup-dir DIR] [--apply]

Only rows whose stored `romaji_display_text` has a bracket that ruby_for_alignment swaps (君(きみ), 足早(あしばや)) are
recomputed; every other row and every other field of the report stays byte-for-byte what it was.  Rows with human
edits are never touched: an entry listed in the song's .review-edits.json, and a line with a hand-typed romaji in the
per-song override sidecar the Review page reads.  Dry run prints old -> new per row; --apply needs --backup-dir (each
changed report is copied there first and rewritten atomically).  The global reading-system version is left alone.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lrc_reading
import lrc_manual_edits
import review_server
from ruby_reading import ruby_for_alignment


def _edited_entries(report_path: Path) -> set[int]:
    try:
        _, edits_path = lrc_manual_edits.review_artifact_paths(report_path)
        data = json.loads(edits_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    edits = data.get("edits") if isinstance(data, dict) else None
    return {e["entry"] for e in edits if isinstance(e, dict) and isinstance(e.get("entry"), int)} if isinstance(edits, list) else set()


def backfill_report(report_path: Path, apply: bool, backup_dir: Path | None, out=print) -> str:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assignments = report.get("assignments")
    if not isinstance(assignments, list) or not assignments:
        return "skip:no-assignments"
    edited = _edited_entries(report_path)
    manual = review_server._load_romaji_overrides(report_path)
    furigana = lrc_reading.load_furigana(review_server._report_stem(report_path))
    changed = 0
    for assignment in assignments:
        if not isinstance(assignment, dict):
            continue
        text, old = assignment.get("romaji_display_text"), assignment.get("romaji_display")
        if not isinstance(text, str) or not isinstance(old, str) or ruby_for_alignment(text) == text:
            continue
        if assignment.get("entry") in edited or text in manual:
            continue
        new = lrc_reading.romanize_line(text, furigana=furigana.get(lrc_reading.line_key(text)))
        if new and new != old:
            out(f"{report_path.name} #{assignment.get('entry')}: {text} | {old} -> {new}")
            assignment["romaji_display"] = new
            changed += 1
    if not changed:
        return "skip:nothing"
    if apply:
        if backup_dir is not None:
            backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(report_path, backup_dir / report_path.name)
        temporary = report_path.with_name(report_path.name + ".tmp-romaji")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, report_path)
    return f"{'wrote' if apply else 'would-write'}:{changed}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", nargs="*", default=[], type=Path)
    parser.add_argument("--report-list", type=Path, help="text file, one report path per line")
    parser.add_argument("--backup-dir", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    if args.apply and args.backup_dir is None:
        parser.error("--apply requires --backup-dir")
    paths = list(args.report)
    if args.report_list:
        paths += [Path(line.strip()) for line in args.report_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not paths:
        parser.error("give --report and/or --report-list")
    for path in paths:
        try:
            print(path.name, backfill_report(path, args.apply, args.backup_dir))
        except Exception as exc:
            print(path.name, f"error:{type(exc).__name__}:{exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
