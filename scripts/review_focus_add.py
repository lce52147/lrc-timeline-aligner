"""Add songs to outputs/review_focus.txt, the list of audio files the Review page shows whatever the checklist says.

    python scripts/review_focus_add.py "D:\\Music\\Album\\01. Song.flac" [more paths ...] [--file <focus file>]

The file is the one writer contract the Review server reads: UTF-8, no BOM, one absolute audio path per line, LF. A path that is already listed (same
normalised key) is skipped, a missing file is created, and the file is replaced atomically (temp file in the same folder, then os.replace) so the server
never reads a half-written list. Nothing here starts a process or opens a window.
"""
import argparse
import os
import pathlib
import sys
import tempfile
import time

import review_checklist

DEFAULT_FILE = pathlib.Path(__file__).resolve().parent.parent / "outputs" / review_checklist.FOCUS_NAME


def merged_bytes(existing, paths):
    """(new file bytes, added paths, already listed paths, rejected paths) for ``existing`` (the old bytes, or None) plus ``paths``."""
    keys = set()
    body = b""
    if existing:
        keys, _ = review_checklist.parse_focus(existing)
        if review_checklist.focus_encoding(existing) == "utf-8-sig":
            body = existing  # UTF-8 stays byte for byte, the old lines included
        else:
            try:  # a whole UTF-16 file is converted, so the file never mixes encodings
                text = existing.decode(review_checklist.focus_encoding(existing)).lstrip("\ufeff")
                body = text.replace("\r\n", "\n").encode("utf-8")
            except UnicodeError:
                body = existing
    added, listed, rejected = [], [], []
    out = bytearray(body)
    if out and not out.endswith(b"\n"):
        out += b"\n"
    for path in paths:
        line = str(path).strip()
        key = review_checklist.focus_key(line)
        if key is None:
            rejected.append(path)
        elif key in keys:
            listed.append(path)
        else:
            keys.add(key)
            added.append(path)
            out += line.encode("utf-8") + b"\n"
    return bytes(out), added, listed, rejected


def write_atomic(path, data):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        for attempt in range(5):  # the Review server may be reading the file at this instant
            try:
                os.replace(temp, path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.2)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def add(paths, focus_file=DEFAULT_FILE):
    """Add ``paths`` to the focus file -> (added, already listed, rejected)."""
    focus_file = pathlib.Path(focus_file)
    try:
        existing = focus_file.read_bytes()
    except FileNotFoundError:
        existing = None
    data, added, listed, rejected = merged_bytes(existing, paths)
    if added or existing is None:
        write_atomic(focus_file, data)
    return added, listed, rejected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="+", help="absolute path of an audio file")
    parser.add_argument("--file", default=str(DEFAULT_FILE), help="the focus file (default: outputs/review_focus.txt)")
    args = parser.parse_args(argv)
    sys.stderr.reconfigure(errors="replace")
    added, listed, rejected = add(args.paths, args.file)
    for path in rejected:
        print("rejected (not an absolute audio file path): %s" % path, file=sys.stderr)
    print("added %d, already listed %d, rejected %d" % (len(added), len(listed), len(rejected)))
    return 2 if rejected else 0


if __name__ == "__main__":
    sys.exit(main())
