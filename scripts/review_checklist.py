"""DF_checklist.md -> which songs the Review list shows.

The checklist is a Markdown table ``| # | 完成 | 狀態 | 歌曲 | 專輯資料夾 | 備註 |``. A report belongs to a row by
(audio folder name, audio file stem), both normalised (NFKC, casefold, blanks collapsed), so a full-width ``？`` or a trailing
space on either side still matches. Nothing here writes: the caller decides what to hide.
"""
import pathlib
import re
import unicodedata

SHOWN_STATUSES = ("未審", "LOSS")  # 未審 is still to review; LOSS songs are being fixed and must reach the reviewer
MIN_PARSED_SHARE = 0.5  # fewer parsed rows than this share of the table rows: the file is not what we expect, show everything


def normalize(text):
    text = " ".join(unicodedata.normalize("NFKC", str(text or "")).casefold().split())
    return re.sub(r" ?\| ?", "|", text)  # a pipe in a title is written with or without blanks around it


def status_key(text):
    return normalize(text)


def key_of(folder, title):
    return (normalize(folder), normalize(title))


def audio_key(audio_path):
    """(folder name, stem) of a report's audio_path, or None when the report has no usable one."""
    if not isinstance(audio_path, str) or not audio_path.strip():
        return None
    path = pathlib.PureWindowsPath(audio_path)
    if not path.stem:
        return None
    return key_of(path.parent.name, path.stem)


def _cells(line):
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    return [cell.replace("\\|", "|").strip() for cell in re.split(r"(?<!\\)\|", body)]


def parse(text):
    """Parse the checklist text -> {"rows": [(key, title, status, row)], "table_rows": n, "parsed_rows": n}. Never raises on odd lines.

    A ``|`` inside a title is not escaped in the real file: a row with more than six cells is tried with every split
    that leaves the album and the note cells at the end, so each candidate key is registered (a lookup only ever
    finds the real one)."""
    rows = []
    table_rows = 0
    parsed_rows = 0
    for raw in text.lstrip("﻿").splitlines():
        line = raw.strip()
        if not line.startswith("|"):
            continue
        cells = _cells(line)
        first = cells[0] if cells else ""
        if re.fullmatch(r"[-:\s]*", "".join(cells)) or first == "#":
            continue  # separator and header
        table_rows += 1
        if not first.isdigit() or len(cells) < 5:
            continue
        status = cells[2].replace("☑", "").replace("☐", "").strip()
        if not status:
            continue
        if len(cells) <= 6:
            splits = [4]
        else:
            splits = range(4, len(cells) - 1)
        parsed_rows += 1
        for k in splits:
            title = "|".join(cells[3:k]).strip()
            album = cells[k]
            if title:
                rows.append((key_of(album, title), title, status, parsed_rows))
    return {"rows": rows, "table_rows": table_rows, "parsed_rows": parsed_rows}


def load(path, shown=SHOWN_STATUSES):
    """Read ``path`` -> dict(ok, reason, statuses {key: set(status keys)}, shown set(keys), shown_rows [(title, {keys})], conflicts {key: title}).
    ``ok`` is False (with a ``reason``) when the file is missing, unreadable, has no rows or fewer than half of its table rows parse."""
    info = {"ok": False, "reason": "", "statuses": {}, "shown": set(), "shown_rows": [], "rows": 0, "conflicts": {}}
    try:
        text = pathlib.Path(path).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        info["reason"] = "讀不到清單檔 (%s)" % (type(exc).__name__,)
        return info
    parsed = parse(text)
    rows = parsed["rows"]
    info["rows"] = parsed["parsed_rows"]
    if not rows:
        info["reason"] = "清單檔沒有可讀的資料列"
        return info
    if parsed["table_rows"] and info["rows"] < parsed["table_rows"] * MIN_PARSED_SHARE:
        info["reason"] = "清單檔只讀到 %d/%d 列" % (info["rows"], parsed["table_rows"])
        return info
    wanted = {status_key(item) for item in shown}
    by_row = {}
    flavours = {}  # key -> {True: title of a shown row, False: title of a hidden row}: the checklist has no path column, so one key can be two songs
    for key, title, status, row in rows:
        info["statuses"].setdefault(key, set()).add(status_key(status))
        flavours.setdefault(key, {}).setdefault(status_key(status) in wanted, title)
        if status_key(status) in wanted:
            info["shown"].add(key)
            by_row.setdefault(row, (title, set()))[1].add(key)  # the candidate splits of one row stay together
    info["conflicts"] = {key: kinds[True] for key, kinds in flavours.items() if len(kinds) == 2}  # shown and hidden rows under one key: listed (safe side), named by the caller
    info["shown_rows"] = list(by_row.values())  # [(title, {candidate keys})]: a row has a report when any candidate matches
    info["ok"] = True
    return info


CONFIG_NAME = "review_checklist.cfg"
FOCUS_NAME = "review_focus.txt"


def read_config(root):
    """The checklist path written in ``<root>/review_checklist.cfg`` (first line that is not blank or a ``#`` comment), or None.
    A start-up reads it when neither --checklist nor LRC_REVIEW_CHECKLIST is given; a missing or unreadable file means no filter."""
    try:
        text = (pathlib.Path(root) / CONFIG_NAME).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return None
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line
    return None


_ABSOLUTE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\[^\\/])")  # a drive letter or a UNC prefix


def _utf16_lines(region):
    """The lines of a UTF-16LE region (what a PowerShell 5.1 ``>>`` appended without a BOM), None for a piece that cannot be decoded. A line
    ends at b"\n\x00" on an even offset, so a 0x0A byte inside a code unit (U+4E0A) never splits a line."""
    pieces, pos, search = [], 0, 0
    while True:
        idx = region.find(b"\n\x00", search)
        if idx < 0:
            pieces.append(region[pos:])
            break
        if idx % 2:
            search = idx + 1
            continue
        pieces.append(region[pos:idx])
        pos = search = idx + 2
    out = []
    for piece in pieces:
        if len(piece) % 2:
            piece += b"\x00"
        try:
            out.append(piece.decode("utf-16-le").lstrip("\ufeff"))
        except UnicodeError:
            out.append(None)
    return out


def load_focus(path):
    """(keys, skipped): the keys of the songs listed in a focus file, one absolute audio path per line (``#`` comments and blank lines ignored),
    and the number of lines that could not be read. A UTF-16 file (BOM, what PowerShell 5.1 writes) is decoded as such; any other file is
    decoded line by line as UTF-8 except the region holding NULs, which is UTF-16LE split on newline code units (an append by another writer), so a line in another encoding costs only itself.
    A line that holds a NUL or does not start with a drive letter or UNC prefix is skipped and counted, never turned into a wrong key.
    A missing file is (empty, 0); an unreadable one counts as one skipped line."""
    keys, skipped = set(), 0
    try:
        raw = pathlib.Path(path).read_bytes()
    except FileNotFoundError:
        return keys, skipped
    except OSError:
        return keys, 1
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            lines = raw.decode("utf-16").splitlines()
        except UnicodeError:
            return keys, 1
    else:
        lines = []
        # Valid UTF-8 text holds no NUL: the region from the line of the first NUL to the end of the line of the last one is UTF-16LE,
        # located before any split so a 0x0A inside a code unit never cuts a line; the text around it is UTF-8.
        first, last = raw.find(b"\x00"), raw.rfind(b"\x00")
        if first < 0:
            head, region, tail = raw, b"", b""
        else:
            start = raw.rfind(b"\n", 0, first) + 1
            end = last + 1
            if not raw[:end].endswith(b"\n\x00"):
                newline = raw.find(b"\n", end)
                end = len(raw) if newline < 0 else newline + 1
            head, region, tail = raw[:start], raw[start:end], raw[end:]
        pieces = []
        for part in (head, tail):
            for chunk in part.split(b"\n"):
                try:
                    pieces.append(chunk.decode("utf-8-sig"))
                except UnicodeError:
                    pieces.append(None)
            if part is head and region:
                pieces.extend(_utf16_lines(region))
        for text in pieces:
            if text is None:
                skipped += 1
            else:
                lines.append(text)
    for line in lines:
        line = line.strip().lstrip("﻿")
        if not line or line.startswith("#"):
            continue
        key = audio_key(line) if "\x00" not in line and _ABSOLUTE.match(line) else None
        if key is None:
            skipped += 1
        else:
            keys.add(key)
    return keys, skipped
