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


def transient_read_error(exc, path):
    """True for a read error worth reading again on the next poll (a sharing violation, a locked or briefly denied file). A missing file, a folder
    (Windows reports opening one as PermissionError) and a not-a-directory path are stable: the same read fails the same way until the file changes."""
    if not isinstance(exc, OSError) or isinstance(exc, (FileNotFoundError, IsADirectoryError, NotADirectoryError)):
        return False
    try:
        if pathlib.Path(path).is_dir():
            return False
    except OSError:
        pass
    return True


def load(path, shown=SHOWN_STATUSES):
    """Read ``path`` -> dict(ok, reason, statuses {key: set(status keys)}, shown set(keys), shown_rows [(title, {keys})], conflicts {key: title}).
    ``ok`` is False (with a ``reason``) when the file is missing, unreadable, has no rows or fewer than half of its table rows parse."""
    info = {"ok": False, "reason": "", "statuses": {}, "shown": set(), "shown_rows": [], "rows": 0, "conflicts": {}}
    try:
        text = pathlib.Path(path).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        info["reason"] = "讀不到清單檔 (%s)" % (type(exc).__name__,)
        info["retry"] = transient_read_error(exc, path)  # a sharing violation passes: the caller reads again on its next poll (a missing file or a folder does not)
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
AUDIO_EXTENSIONS = (".flac", ".mp3", ".wav", ".m4a", ".ogg", ".opus", ".aac", ".wma", ".ape", ".alac", ".dsf", ".dff")
UNREADABLE_NOTE = "重點清單有 %d 行無法讀取（請用 review_focus_add.py 加入）"


def focus_encoding(raw):
    """The one encoding a whole focus file is read with: ``utf-8-sig`` (UTF-8, BOM or not), ``utf-16`` (a BOM, either order) or ``utf-16-le`` (no BOM,
    every odd byte of the first line is NUL). Nothing is guessed line by line."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    end = len(raw)
    pos = raw.find(b"\n\x00")
    while pos >= 0:
        if pos % 2 == 0:
            end = pos + 2
            break
        pos = raw.find(b"\n\x00", pos + 1)
    first = raw[:end]
    if len(first) >= 2 and len(first) % 2 == 0 and not any(first[1::2]):
        return "utf-16-le"
    return "utf-8-sig"


def _split_focus(text):
    lines, tail_nul = [], False
    for piece in text.split("\n"):
        if tail_nul and piece.startswith("\x00"):
            piece = piece[1:]
        tail_nul = "\x00" in piece
        lines.append(piece)
    return lines


def _focus_entries(lines):
    """The lines that must give a key: not blank, not a ``#`` comment."""
    stripped = (line.strip().lstrip("﻿") for line in lines)
    return [line for line in stripped if line and not line.startswith("#")]


def focus_lines(raw):
    """The physical lines of a focus file (text, not yet checked). A whole-file UTF-16 decode is accepted only when it works and every non-blank,
    non-comment line of it gives a key (a UTF-16 head with a UTF-8 tail decodes into noise without an error); anything else is read as one UTF-8 file
    with replacement characters. The NUL that ends a UTF-16 newline is dropped from the line after it."""
    encoding = focus_encoding(raw)
    try:
        lines = _split_focus(raw.decode(encoding))
        if encoding == "utf-8-sig" or all(focus_key(line) for line in _focus_entries(lines)):
            return lines
    except UnicodeError:
        pass
    return _split_focus(raw.decode("utf-8", errors="replace"))


def focus_key(line):
    """The key of one focus line: an absolute path of an audio file, whole and readable; None for anything else (a partial line never gives a key)."""
    if "\x00" in line or "�" in line or not _ABSOLUTE.match(line):
        return None
    if not line.casefold().endswith(AUDIO_EXTENSIONS):
        return None
    return audio_key(line)


def parse_focus(raw):
    """(keys, unreadable) of the bytes of a focus file. One absolute audio path per line, ``#`` comments and blank lines ignored; a line that cannot be
    read as one counts as 1 unreadable line and gives no key."""
    keys, unreadable = set(), 0
    for line in focus_lines(raw):
        line = line.strip().lstrip("﻿")
        if not line or line.startswith("#"):
            continue
        key = focus_key(line)
        if key is None:
            unreadable += 1
        else:
            keys.add(key)
    return keys, unreadable


def load_focus(path, errors=None):
    """(keys, unreadable) of the songs listed in a focus file; see ``parse_focus``. The writers are our own tools (scripts/review_focus_add.py, UTF-8);
    whole files in UTF-8 or UTF-16 (a BOM, what PowerShell 5.1 ``>`` writes) are read as they are, and a file that mixes encodings costs only the lines
    that are not UTF-8. A missing file is (empty, 0); one that cannot be opened counts as one unreadable line (and is appended to ``errors``)."""
    try:
        raw = pathlib.Path(path).read_bytes()
    except FileNotFoundError:
        return set(), 0
    except OSError as exc:
        if errors is not None and transient_read_error(exc, path):  # ``errors`` names the paths the caller should read again
            errors.append(str(path))
        return set(), 1
    return parse_focus(raw)


def unmatched_rows(rows, reports_per_key):
    """Titles of the rows left without a report in a maximum matching of rows to report slots (each report covers one row,
    a row may be covered through any of its candidate keys). ``rows``: ``[(title, keys)]``; ``reports_per_key``: key -> count."""
    owner = {}  # (key, slot) -> row index

    def place(index, seen):
        for key in sorted(rows[index][1]):
            for slot in range(reports_per_key.get(key, 0)):
                if (key, slot) in seen:
                    continue
                seen.add((key, slot))
                if (key, slot) not in owner or place(owner[(key, slot)], seen):
                    owner[(key, slot)] = index
                    return True
        return False

    for index in range(len(rows)):
        place(index, set())
    matched = set(owner.values())
    return [title for index, (title, _keys) in enumerate(rows) if index not in matched]
