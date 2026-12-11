from __future__ import annotations

import gc
import hashlib
import http.server
import math
import json
import struct
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from collections import OrderedDict
import os
import pathlib
import re
import secrets
import socket
import subprocess
import threading
import time
import uuid
import urllib.parse
import webbrowser
import sys
import wave
from datetime import datetime, timezone

import lrc_review_tsv
import lyrics_tag_export
import harmony_candidates
import paren_flag_marks
import review_checklist
import review_hot_update
import review_peaks
import review_presentation
import review_remote
import qr_encoder
import zh_traditional
import runtime_paths
from lrc_manual_edits import review_artifact_paths

_EXCLUDED_DIR_NAMES = ("lrc bk",)
_TAG_RE = re.compile(rb"^\[(\d{2,}):(\d{2})\.(\d{2})\]")
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_MAX_BODY = 256 * 1024
_PEAK_CACHE = OrderedDict()
_PEAK_CACHE_LOCK = threading.Lock()
_REREVIEW_MARKERS = threading.local()
_PEAK_CACHE_LIMIT = 256


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_compare(left, right):
    try:
        return secrets.compare_digest(left, right)
    except TypeError:
        return False


def _round_cs(value):
    try:
        return int((Decimal(str(value)) * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    except (InvalidOperation, TypeError, ValueError):
        return None


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if value == value and abs(value) != float("inf") else None


def _tag_cs(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _round_cs(value)
    match = re.fullmatch(r"\[?(\d+):(\d{2})\.(\d{2})\]?", str(value or ""))
    if not match:
        return None
    return int(match.group(1)) * 6000 + int(match.group(2)) * 100 + int(match.group(3))


def _format_tag(cs):
    minutes, remainder = divmod(int(cs), 6000)
    seconds, centiseconds = divmod(remainder, 100)
    return f"[{minutes:02d}:{seconds:02d}.{centiseconds:02d}]".encode("ascii")


def _read_stem_peaks(path, from_cs, to_cs, bins):
    path = pathlib.Path(path).expanduser().resolve()
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size, from_cs, to_cs, bins)
    with _PEAK_CACHE_LOCK:
        cached = _PEAK_CACHE.get(key)
        if cached is not None:
            _PEAK_CACHE.move_to_end(key)
            return cached
    try:
        with wave.open(str(path), "rb") as handle:
            if handle.getnchannels() != 1 or handle.getsampwidth() != 2 or handle.getframerate() != 16000 or handle.getcomptype() != "NONE":
                raise ValueError("stem must be 16 kHz mono signed-16 PCM")
            start_sample = math.floor(from_cs * 160)
            end_sample = math.floor(to_cs * 160)
            total_samples = end_sample - start_sample
            with review_peaks.DECODE_LOCK:  # one decoder at a time: waits at most one background chunk
                handle.setpos(min(start_sample, handle.getnframes()))
                data = handle.readframes(max(0, total_samples))
    except (wave.Error, EOFError, struct.error) as exc:
        raise ValueError("stem must be 16 kHz mono signed-16 PCM") from exc
    sample_count = len(data) // 2
    samples = struct.unpack("<" + "h" * sample_count, data) if sample_count else ()
    peaks = []
    for index in range(bins):
        left = (total_samples * index) // bins
        right = (total_samples * (index + 1)) // bins
        values = samples[left:right] if left < sample_count else ()
        if not values:
            peaks.append([0.0, 0.0])
            continue
        peaks.append([
            round(max(-1.0, min(1.0, min(values) / 32768.0)), 3),
            round(max(-1.0, min(1.0, max(values) / 32768.0)), 3),
        ])
    payload = {
        "from_cs": from_cs,
        "to_cs": to_cs,
        "bins": bins,
        "sample_rate": 16000,
        "peaks": peaks,
        "source": "stem-wav16k",
    }
    _peak_cache_put(key, payload)
    return payload


def _peak_cache_put(key, payload):
    with _PEAK_CACHE_LOCK:
        _PEAK_CACHE[key] = payload
        _PEAK_CACHE.move_to_end(key)
        while len(_PEAK_CACHE) > _PEAK_CACHE_LIMIT:
            _PEAK_CACHE.popitem(last=False)


def _read_decoded_peaks(path, from_cs, to_cs, bins, source):
    """Peaks of any file libsndfile reads (FLAC, other WAV, OGG...): seeks to the window and decodes only that, mono-mixed."""
    path = pathlib.Path(path).expanduser().resolve()
    stat = path.stat()
    key = ("decoded", str(path), stat.st_mtime_ns, stat.st_size, from_cs, to_cs, bins)
    with _PEAK_CACHE_LOCK:
        cached = _PEAK_CACHE.get(key)
        if cached is not None:
            _PEAK_CACHE.move_to_end(key)
            return cached
    try:
        import numpy
        import soundfile
    except ImportError as exc:
        raise ValueError("audio decoder (soundfile) is not available") from exc
    try:
        with soundfile.SoundFile(str(path), "r") as handle:
            rate = int(handle.samplerate)
            frames = int(handle.frames)
            start = from_cs * rate // 100
            end = to_cs * rate // 100
            total = end - start
            with review_peaks.DECODE_LOCK:  # one decoder at a time: waits at most one background chunk (cache hits above never wait)
                # an unseekable format (GSM610) is only answered near the start: deeper in, UnseekableTooFar sends the request to the next
                # candidate (the FLAC) or a 415, instead of decoding the whole prefix under the lock; the cache pass serves it later
                block = review_peaks.read_window(handle, min(start, frames), max(0, min(end, frames) - start),
                                                 skip_cap=review_peaks.UNSEEKABLE_SKIP_SECONDS * rate)
    except review_peaks.UnseekableTooFar:
        raise
    except (RuntimeError, OSError, ValueError, EOFError) as exc:
        raise ValueError("audio cannot be decoded for peaks") from exc
    samples = block.mean(axis=1) if block.shape[1] > 1 else block[:, 0]
    count = int(samples.shape[0])
    peaks = []
    for index in range(bins):
        left = (total * index) // bins
        right = (total * (index + 1)) // bins
        values = samples[left:right] if left < count else samples[:0]
        if not values.shape[0]:
            peaks.append([0.0, 0.0])
            continue
        peaks.append([
            round(max(-1.0, min(1.0, float(numpy.min(values)))), 3),
            round(max(-1.0, min(1.0, float(numpy.max(values)))), 3),
        ])
    payload = {
        "from_cs": from_cs,
        "to_cs": to_cs,
        "bins": bins,
        "sample_rate": rate,
        "peaks": peaks,
        "source": source,
    }
    _peak_cache_put(key, payload)
    return payload


def _read_song_peaks(stem_path, flac_path, from_cs, to_cs, bins):
    """16 kHz mono WAV stem fast path, then any other stem, then the FLAC; only the requested window is ever decoded.

    Raises FileNotFoundError when neither file exists and ValueError when none of the existing ones can be read.
    """
    error = None
    found = False
    for label, raw in (("stem", stem_path), ("flac", flac_path)):
        if not raw:
            continue
        path = pathlib.Path(raw).expanduser()
        if not path.is_file():
            continue
        found = True
        try:
            if label == "stem":
                try:
                    return _read_stem_peaks(path, from_cs, to_cs, bins)
                except ValueError:
                    pass
            return _read_decoded_peaks(path, from_cs, to_cs, bins, label)
        except ValueError as exc:
            error = exc
        except OSError as exc:
            error = ValueError("audio cannot be read for peaks")
    if not found:
        raise FileNotFoundError("audio not found")
    raise error


_PEAKS_PATH = re.compile(r"/api/song/\d+/peaks")  # a scrubbing user must not count as a request in flight (it would starve the background peaks pass)


def _parse_peaks_query(query):
    values = urllib.parse.parse_qs(query)
    try:
        from_cs = int(values["from"][0])
        to_cs = int(values["to"][0])
        bins = int(values["bins"][0])
    except (KeyError, IndexError, TypeError, ValueError):
        raise ValueError("from, to and bins are required integers")
    if from_cs < 0 or to_cs <= from_cs or to_cs - from_cs > 600 or bins <= 0 or bins > 600:
        raise ValueError("invalid peak range")
    return from_cs, to_cs, bins


def _split_lrc(data):
    bom = data.startswith(b"\xef\xbb\xbf")
    body = data[3:] if bom else data
    trailing = body.endswith(b"\n")
    lines = body.split(b"\n")
    if trailing:
        lines = lines[:-1]
    return bom, trailing, lines


from text_encoding import (  # noqa: E402,F401  (re-exported: the review page tests and callers use these names here)
    LrcDecodeError, read_lyric_text, _UNCERTAIN_MARGIN, _UNCERTAIN_MIN_PAIRS, _decode_lrc, _decode_lrc_checked, _fullwidth_kana, _halfwidth_kana,
    _legacy_score, _region_shares, lrc_encoding_uncertain,
)

_TAG_CHAIN_RE = re.compile(rb"^((?:\*+[ \t]*)?)((?:\[\d{1,3}:\d{2}(?:\.\d{1,3})?\])+)")
_ONE_TAG_RE = re.compile(rb"\[(\d{1,3}):(\d{2})(?:\.(\d{1,3}))?\]")
_OFFSET_LINE_RE = re.compile(rb"^[ \t]*\[offset:[ \t]*([+-]?\d{1,9})[ \t]*\][ \t]*\r?$", re.I)


def _leading_tags(line):
    """(marks, [(milliseconds, canonical bytes or None)], rest) for the consecutive tags that open a line, or None.

    ``[m:ss.xx]``, ``[mm:ss]``, ``[mm:ss.x]`` and ``[mm:ss.xxx]`` are read as times; ``[00:61]`` is not a time: it ends
    the chain, and a line that opens with one is left alone.
    """
    chain = _TAG_CHAIN_RE.match(line)
    if not chain:
        return None
    tags = []
    end = 0
    for match in _ONE_TAG_RE.finditer(chain.group(2)):
        minutes, seconds, fraction = match.group(1), match.group(2), match.group(3) or b""
        if len(fraction) != 3 and int(seconds) >= 60:
            break
        total = (int(minutes) * 60 + int(seconds)) * 1000 + int(fraction.ljust(3, b"0"))
        canonical = len(minutes) >= 2 and len(fraction) == 2
        tags.append((total, match.group(0) if canonical else None))
        end = match.end()
    if not tags:
        return None
    return chain.group(1), tags, line[chain.start(2) + end:]


def _normalize_lrc_lines(data):
    """The LRC with every leading time as ``[mm:ss.xx]``, a line with several times split into one line per time
    (stably sorted by time, the ID tags stay on top) and a non-zero ``[offset:]`` folded into the times
    (displayed time = tag - offset, rounded to 0.01 s, never below 0).

    The tool's own title card (the first line, at 00:00.00 in the file as written) stays at 0 whatever the offset: it is
    recognized on the times as read from the file, by the rule the page uses (``_card_text_rule``).

    Returns (bytes, {"multi_tag_lines": n, "offset_ms": n, "offset_values": [every different [offset:] value, in file order]}).
    """
    bom, trailing, lines = _split_lrc(data)
    offset_values = []
    for line in lines:
        match = _OFFSET_LINE_RE.match(line)
        if match and int(match.group(1)) not in offset_values:
            offset_values.append(int(match.group(1)))
    offset_ms = offset_values[0] if offset_values else 0
    stripped = bool(offset_ms or len(offset_values) > 1)  # a lone [offset:0] means no shift: left as written
    if stripped:
        lines = [line for line in lines if not _OFFSET_LINE_RE.match(line)]
    end = len(lines)
    while end and not lines[end - 1].strip():
        end -= 1
    body, tail = lines[:end], lines[end:]
    parsed = [_leading_tags(line) for line in body]
    if not any(parsed):
        return data, {"multi_tag_lines": 0, "offset_ms": 0, "offset_values": []}
    card = _raw_title_card_index(body, parsed) if offset_ms else None

    def tag_bytes(tag, pinned=False):
        milliseconds, canonical = tag
        if pinned:
            return _format_tag(0)
        if offset_ms:
            return _format_tag(max(0, milliseconds - offset_ms + 5) // 10)
        return canonical if canonical is not None else _format_tag((milliseconds + 5) // 10)

    multi = 0
    head = []
    units = []   # [time in cs, lines]: one per time of a timed line, the untimed lines after it follow its first time
    anchor = None
    for number, (line, found) in enumerate(zip(body, parsed)):
        if found is None:
            (anchor[1] if anchor is not None else head).append(line)
            continue
        marks, tags, rest = found
        times = []
        for tag in tags:
            text = tag_bytes(tag, number == card)
            if text not in times:
                times.append(text)
        multi += len(tags) > 1  # the same time twice on one line is still a line with several tags: it is rewritten with one
        first = len(units)
        units.extend([_line_tag(text), [marks + text + rest]] for text in times)
        anchor = units[first]
    if multi:
        units.sort(key=lambda unit: unit[0])
    out = head + [line for unit in units for line in unit[1]] + tail
    return _join_lrc(bom, trailing, out), {"multi_tag_lines": multi, "offset_ms": offset_ms, "offset_values": offset_values if stripped else []}


def _canonical_lrc_info(raw):
    """(canonical LRC, {"multi_tag_lines", "offset_ms"}): UTF-8 (a UTF-8 BOM is kept), ``[mm:ss.xx]`` tags, one time per line, offset folded in.

    Raises LrcDecodeError instead of guessing when the bytes are not text in a known encoding.
    """
    if not raw:
        return raw, {"multi_tag_lines": 0, "offset_ms": 0, "offset_values": []}
    text, encoding = _decode_lrc(raw)
    data = text.encode("utf-8")
    if encoding == "utf-8" and raw.startswith(b"\xef\xbb\xbf"):
        data = b"\xef\xbb\xbf" + data
    return _normalize_lrc_lines(data)


def _canonical_lrc(raw):
    """The LRC as the review reads and writes it."""
    return _canonical_lrc_info(raw)[0]


def _read_lrc(path):
    return _canonical_lrc(pathlib.Path(path).read_bytes())


def _read_lrc_or(path, fallback):
    """A sidecar LRC (the .auto.lrc baseline) in canonical form; ``fallback`` when it is missing or undecodable."""
    try:
        return _read_lrc(path) if path.is_file() else fallback
    except LrcDecodeError:
        return fallback


def _backup_original_lrc(output):
    """Keep the bytes the file had before this tool converted it; True when a backup exists (never overwrites one)."""
    original = output.read_bytes()
    if original == _canonical_lrc(original):
        return None
    sha = hashlib.sha256(original).hexdigest()[:8]
    backup = output.with_name(output.name + ".orig-" + sha + ".bak")
    if not backup.exists():
        stage = _stage_bytes(backup, original)
        os.replace(stage, backup)
    return backup


def _join_lrc(bom, trailing, lines):
    body = b"\n".join(lines) + (b"\n" if trailing else b"")
    return (b"\xef\xbb\xbf" if bom else b"") + body


def _line_tag(line):
    match = _TAG_RE.match(line)
    if not match:
        return None
    return int(match.group(1)) * 6000 + int(match.group(2)) * 100 + int(match.group(3))


def _tag_tail(line):
    match = _TAG_RE.match(line)
    return line[match.end():] if match else line


_LEAD_MARK_RE = re.compile(rb"^\*+[ \t]*(?=\[\d{2,}:\d{2}\.\d{2}\])")
_TRAIL_MARK_RE = re.compile(rb"(?<!\*)[ \t]*\*(?=\r?$)")   # exactly one closing *: two or more in a row are lyric text
_MARKED_TAG_RE = re.compile(rb"^((?:\*+[ \t]*)?)\[\d{2,}:\d{2}\.\d{2}\]")


def _line_marks(line):
    """(leading, trailing) user marks on a timed line: ``*[00:01.00]text``, optionally also ``text*``.

    A trailing ``*`` on its own is lyric text (footnote, censor symbol), never a mark, and so is a run of two or more.
    """
    lead = _LEAD_MARK_RE.match(line)
    if not lead:
        return False, False
    rest = line[lead.end():]
    match = _TAG_RE.match(rest)
    if not match:
        return False, False
    return True, bool(_TRAIL_MARK_RE.search(rest[match.end():]))


def _strip_line_marks(line):
    lead = _LEAD_MARK_RE.match(line)
    if not lead:
        return line
    rest = line[lead.end():]
    match = _TAG_RE.match(rest)
    if not match:
        return line
    return rest[:match.end()] + _TRAIL_MARK_RE.sub(b"", rest[match.end():])


def _strip_marks(data):
    """The LRC bytes without the reviewer's ``*`` marks, and the set of line indexes that carried one."""
    bom, trailing, lines = _split_lrc(data)
    marked = {index for index, line in enumerate(lines) if any(_line_marks(line))}
    if not marked:
        return data, marked
    cleaned = [_strip_line_marks(line) if index in marked else line for index, line in enumerate(lines)]
    return _join_lrc(bom, trailing, cleaned), marked


def _content_lines(lines):
    """The lines up to the last non-blank one; trailing blank lines are never mapped (and never rewritten)."""
    end = len(lines)
    while end and not lines[end - 1].strip():
        end -= 1
    return lines[:end]


def _song_mapping(report, assignments, reference_raw):
    """(mapping, reason) for the reference LRC.

    The published tag sequence must match the display region exactly once; then the tag structure alone fixes
    which lines belong to which entry, whatever the lyric text now says (stale or not). Anything else yields
    the specific reason and no mapping, so nothing is ever guessed and saved.
    """
    clean = _strip_marks(reference_raw)[0]
    mapping, _lines, reason = _timing_mapping(clean, report.get("display_lines"), assignments)
    if reason is not None:
        return None, reason
    timing_entries = report.get("timing_entries")
    if timing_entries is not None and (not isinstance(timing_entries, int) or timing_entries != len(assignments)):
        return None, "timing-entry-count-mismatch"
    return mapping, None


def _timing_mapping(data, display_lines, assignments):
    _bom, _trailing, all_lines = _split_lrc(data)
    lines = _content_lines(all_lines)
    try:
        display_lines = int(display_lines)
    except (TypeError, ValueError):
        return None, lines, "display-lines-mismatch"
    if display_lines < 0 or display_lines > len(lines):
        return None, lines, "display-lines-mismatch"
    start = len(lines) - display_lines
    region = lines[start:]
    wanted = []
    for expected_entry, assignment in enumerate(assignments, 1):
        if not isinstance(assignment, dict):
            return None, lines, "malformed-assignment"
        try:
            if int(assignment.get("entry", -1)) != expected_entry:
                return None, lines, "entry-index-mismatch"
        except (TypeError, ValueError):
            return None, lines, "entry-index-mismatch"
        wanted.append(_tag_cs(assignment.get("lrc_tag")))
    if any(tag is None for tag in wanted):
        return None, lines, "malformed-assignment"
    tags = [_line_tag(line) for line in region]
    if any(tag is None for tag in tags):
        return None, lines, "untimed-region"
    paths = {(0, 0): [()]}
    for position in range(len(region) + 1):
        for index in range(len(wanted)):
            options = paths.get((position, index), [])
            if not options:
                continue
            for end in range(position + 1, len(region) + 1):
                if any(tags[offset] != wanted[index] for offset in range(position, end)):
                    break
                key = (end, index + 1)
                additions = [path + (tuple(range(start + position, start + end)),) for path in options]
                paths[key] = (paths.get(key, []) + additions)[:2]
    matches = paths.get((len(region), len(wanted)), [])
    if len(matches) != 1:
        return None, lines, "ambiguous-timing-region" if matches else "timing-entry-count-mismatch"
    return list(matches[0]), lines, None


def _path_is_excluded(path):
    if not isinstance(path, (str, pathlib.Path)):
        return False
    parts = {part.casefold() for part in pathlib.Path(path).parts}
    return any(name in parts for name in _EXCLUDED_DIR_NAMES)


class _RebuildAbandoned(Exception):
    """A full rebuild ran out of memory (twice on one report): the previous song list stays, the next poll tries again after a back-off."""


_FAULT_STATE = threading.local()  # armed (by the poll rebuild only) while LRC_REVIEW_FAULT_FILE may inject a MemoryError: a test hook, inert without that env var


def _retry_once_on_memory_error(action):
    """``action()``; a MemoryError is retried once after ``gc.collect()``, a second one propagates."""
    try:
        return action()
    except MemoryError:
        gc.collect()
        return action()


def _read_report_json(path):
    """The parsed report (any JSON value); a MemoryError while reading or parsing is retried once after ``gc.collect()``."""
    def read():
        fault = os.environ.get("LRC_REVIEW_FAULT_FILE")
        if fault and getattr(_FAULT_STATE, "armed", False) and os.path.exists(fault):
            raise MemoryError("injected by LRC_REVIEW_FAULT_FILE")
        return json.loads(path.read_text(encoding="utf-8-sig"))
    try:
        return _retry_once_on_memory_error(read)
    except MemoryError:
        raise MemoryError("reading %s" % path.name) from None


def _load_report(path):
    try:
        data = _read_report_json(path)
    except (OSError, ValueError, UnicodeError):
        return None
    return data if isinstance(data, dict) else None


# The only fields the discovery rules (owner / foreign output / names / relocation / identity / checklist key) read from a report.
_SLIM_KEYS = ("audio_path", "output_path", "review_relocated_from", "review_output_rejected")


def _slim_of(data):
    """The few fields of a parsed report that discovery reads (same keys, same values); None for an unreadable / non-object report."""
    return {key: data[key] for key in _SLIM_KEYS if key in data} if isinstance(data, dict) else None


def _find_beside(names, folders):
    for folder in folders:
        if folder is None:
            continue
        for name in names:
            if not name:
                continue
            candidate = folder / name
            if _path_is_file(candidate):
                return candidate
    return None


def _folder_key(path):
    return os.path.normcase(os.path.normpath(str(path))).casefold()


def _foreign_output(audio, output, anchor=None, original_audio=None):
    """True when the report's LRC is not beside its audio (as opened or as aligned) nor in the folder the user opened: not the song's own lyrics."""
    # Intended: when the user explicitly opens the benchmark LRC or its folder (the anchor), it counts as the song's own LRC and is editable.
    folder = _folder_key(output.parent)
    beside = [audio.parent] + ([original_audio.parent] if original_audio is not None else []) + ([anchor] if anchor is not None else [])
    return all(folder != _folder_key(item) for item in beside)


def _raw_foreign_output(data):
    """True when the raw report's LRC is not in its audio's folder (a benchmark / test run's output), whatever anchor the user opened."""
    audio_value = data.get("audio_path") if isinstance(data, dict) else None
    output_value = data.get("output_path") if isinstance(data, dict) else None
    if not (isinstance(audio_value, str) and audio_value and isinstance(output_value, str) and output_value):
        return False
    return _folder_key(pathlib.Path(output_value).parent) != _folder_key(pathlib.Path(audio_value).parent)


def _raw_owner(data):
    """True when the raw report's LRC is beside its audio and named: the report that owns the song's lyrics. No / empty output is not an owner."""
    return isinstance(data, dict) and isinstance(data.get("output_path"), str) and bool(data["output_path"]) and not _raw_foreign_output(data) and         isinstance(data.get("audio_path"), str) and bool(data["audio_path"])


def _song_identity(data, anchor=None, claimed=frozenset(), opened=None):
    """``(file, how)``: the audio file a report is about, the same rule for an owner and a foreign-output report.

    ``raw``: its own audio exists, that file. ``anchor``: its audio is gone and the file the user opened (``opened``: the FLAC or its sidecar) or the
    folder they opened holds the same-named audio, and no foreign-output report names that file as its own audio (``claimed``): that file.
    ``blocked``: such a file exists but is claimed. ``gone``: nothing found; a bare name match with no anchor never resolves."""
    value = data.get("audio_path") if isinstance(data, dict) else None
    if not (isinstance(value, str) and value):
        return None, "gone"
    audio = pathlib.Path(value)
    if _path_is_file(audio):
        return audio, "raw"
    if anchor is not None:
        moved = _relocated(data, anchor).get("audio_path")
        if isinstance(moved, str) and moved and _folder_key(moved) != _folder_key(audio) and _folder_key(pathlib.Path(moved).parent) == _folder_key(anchor):
            if opened is not None and _folder_key(pathlib.Path(moved).with_suffix("")) != _folder_key(pathlib.Path(opened).with_suffix("")):
                return audio, "gone"  # not the opened file nor its sidecar
            return (audio, "blocked") if _folder_key(moved) in claimed else (pathlib.Path(moved), "anchor")
    return audio, "gone"


def _relocated(report, anchor=None):
    """Bind a report to the FLAC/LRC where the user is reviewing, not where it was aligned.

    ``anchor`` is the folder the user opened (dragged folder, or the dragged file's folder);
    files there win. Otherwise a missing FLAC/LRC is looked up beside its partner.
    """
    origin = report.get("review_relocated_from")
    if isinstance(origin, dict):  # an already relocated report (save/convert rebuilds): start again from the raw one so the rule is idempotent
        report = {key: value for key, value in report.items() if key not in ("review_relocated_from", "review_output_rejected")}
        report.update(origin)
    audio_value = report.get("audio_path")
    output_value = report.get("output_path")
    audio = pathlib.Path(audio_value) if isinstance(audio_value, str) and audio_value else None
    output = pathlib.Path(output_value) if isinstance(output_value, str) and output_value else None
    anchor = pathlib.Path(anchor) if anchor else None
    audio_names = [audio.name if audio else None]
    audio_names += [(output.stem + ext) if output else None for ext in runtime_paths.AUDIO_EXTENSIONS]
    output_names = [output.name if output else None, (audio.stem + ".lrc") if audio else None]
    new_audio = _find_beside(audio_names, [anchor]) or (audio if _path_is_file(audio) else None)
    new_output = _find_beside(output_names, [anchor]) or (output if _path_is_file(output) else None)
    if new_audio is None:
        new_audio = _find_beside(audio_names, [new_output.parent if new_output else None])
    if new_output is None:
        new_output = _find_beside(output_names, [new_audio.parent if new_audio else None])
    changed = {}
    if new_audio is not None and audio is not None and new_audio != audio:
        changed["audio_path"] = str(new_audio)
    if new_output is not None and output is not None and new_output != output:
        changed["output_path"] = str(new_output)
    final_audio = new_audio or audio
    final_output = new_output or output
    if final_audio is not None and final_output is not None and _foreign_output(final_audio, final_output, anchor, audio):
        # A report whose LRC lives away from its audio (an alignment benchmark / regression script's output, a test folder) is not the
        # song's lyrics: serve the sidecar beside the audio when there is one, else no LRC (the embedded lyrics / "no PC lyrics" path).
        sidecar = _find_beside([final_audio.stem + ".lrc"], [final_audio.parent])
        changed["output_path"] = str(sidecar) if sidecar is not None else ""
        changed["review_output_rejected"] = str(final_output)
    if not changed:
        return report
    moved = dict(report)
    moved.update(changed)
    moved["review_relocated_from"] = {key: report.get(key) for key in changed if key in report}
    return moved


def _names_of(data):
    names = set()
    for key in ("audio_path", "output_path"):
        value = data.get(key)
        if isinstance(value, str) and value:
            names.add(pathlib.PureWindowsPath(value).name.casefold())
            names.add(pathlib.Path(value).name.casefold())
    return names


def _newest(reports):
    if len(reports) <= 1:
        return reports
    return [max(reports, key=lambda item: item.stat().st_mtime_ns)]


class _PausingCache(dict):
    """The report-parse cache of an off-lock rescan: every lookup (one per report) first lets ``pause`` run, so the rescan can step aside."""

    def __init__(self, pause):
        super().__init__()
        self._pause = pause

    def __contains__(self, key):
        self._pause()
        return super().__contains__(key)


class _ReportIndex:
    """Every report under ``report_dir`` parsed once per load, however many targets ask about it.

    Each FLAC/LRC target used to re-glob the report directory and re-parse every report, so a
    180-song review took 180 x 180 JSON loads. The index lists the directory once, parses each
    report at most once (``cache`` is shared with ``ReviewStore.reload`` so the page build does
    not parse it again) and remembers the casefolded paths and names the matching needs.
    """

    def __init__(self, report_dir, cache=None, slim_kept=None, slim_out=None):
        self.report_dir = report_dir
        self.cache = cache if cache is not None else {}  # report -> its slim view (``_slim_of``), never the whole report
        self.slim_kept = slim_kept or {}  # report -> (stat, slim) of earlier builds: a report whose (size, mtime_ns) did not move is not parsed again
        self.slim_out = slim_out  # filled with this build's (stat, slim) pairs when given: the next build's ``slim_kept``
        self._listing = None
        self._keys = {}
        self._reset()

    def _reset(self):
        self._owners = None
        self._claimed = None
        self._identities = {}

    def load(self, report):
        if report not in self.cache:
            self.cache[report] = self._slim(report)
        return self.cache[report]

    def _slim(self, report):
        stat = _file_stat(report)  # taken before the read: a report rewritten meanwhile keeps the older stat and is parsed again next time
        kept = self.slim_kept.get(report)
        if stat is not None and kept is not None and kept[0] == stat:
            slim = kept[1]
        else:
            slim = _slim_of(_load_report(report))  # the whole report is garbage as soon as this returns
        if slim is not None and stat is not None and self.slim_out is not None:
            self.slim_out[report] = (stat, slim)
        return slim

    @staticmethod
    def _reports_under(folder):
        # Archived reports (archive_stale_reports.py) live under _archive/ and must stay hidden.
        return sorted(
            item for item in folder.rglob("*.align-report.json")
            if not any(part.casefold() == "_archive" for part in item.relative_to(folder).parts[:-1])
        )

    def listing(self):
        if self._listing is None:
            self._listing = self._reports_under(self.report_dir)
        return self._listing

    def include(self, reports):
        """Add the reports of a folder the user opened to the set the owner / claim rules read (the same set the listing is made from)."""
        known = set(self.listing())
        added = [item for item in reports if item not in known]
        if added:
            self._listing = self._listing + added
            self._reset()

    def _owner_reports(self):
        """``(report, parsed)`` of the reports whose LRC is named and beside their audio."""
        if self._owners is None:
            loaded = ((report, self.load(report)) for report in self.listing())
            self._owners = [(report, data) for report, data in loaded if _raw_owner(data)]
        return self._owners

    def claimed(self):
        """The audio files (casefolded) that a foreign-output report names as its own and that exist: no other report moves onto them by name."""
        if self._claimed is None:
            self._claimed = set()
            for report in self.listing():
                data = self.load(report)
                if _raw_foreign_output(data) and _path_is_file(data["audio_path"]):
                    self._claimed.add(_folder_key(data["audio_path"]))
        return self._claimed

    def identity(self, report, data, anchor=None, opened=None):
        """``_song_identity`` of a listed report under one open target, parsed and checked once."""
        key = (report, None if anchor is None else _folder_key(anchor), None if opened is None else _folder_key(opened))
        if key not in self._identities:
            self._identities[key] = _song_identity(data, anchor, self.claimed(), opened)
        return self._identities[key]

    def has_owner(self, report, data, anchor=None, opened=None):
        """True when another report that owns its LRC is the same audio (judged by ``identity``, for both sides)."""
        target, _how = self.identity(report, data, anchor, opened)
        if target is None:
            return False
        key = _folder_key(target)
        return any(
            owner_report != report and _folder_key(self.identity(owner_report, owner, anchor, opened)[0] or "") == key
            for owner_report, owner in self._owner_reports()
        )

    def entries(self, anchor=None, opened=None):
        """``(report, data, audio_casefold, output_casefold, names)`` for every parseable report."""
        for report in self.listing():
            data = self.load(report)
            if data is None:
                yield report, None, None, None, None
                continue
            if _raw_foreign_output(data) and self.has_owner(report, data, anchor, opened):
                continue  # a benchmark/test report of a song whose own report exists is never matched, by any key
            keys = self._keys.get(report)
            if keys is None:
                output_key = (str(data.get("output_path", "")).casefold(),)
                names = _names_of(data)
                served = _relocated(data)
                if "review_output_rejected" in served:
                    # The page serves the sidecar, not the foreign output: a dragged sidecar finds the song too (the foreign file still matches as a folder the user opened).
                    output_key += (str(served.get("output_path", "")).casefold(),)
                    names |= _names_of(served)
                keys = (
                    str(data.get("audio_path", "")).casefold(),
                    output_key,
                    names,
                )
                self._keys[report] = keys
            yield (report, data) + keys


def _report_files(targets, report_dir, *, scan_report_dir=True, anchors=None, cache=None, slim_kept=None, slim_out=None):
    found = []
    excluded = []
    rejected = {}
    owned = {}
    served = {}
    index = _ReportIndex(report_dir, cache, slim_kept, slim_out)
    targets = list(targets or [])
    if not targets and scan_report_dir:
        targets = [report_dir]
    resolved = [pathlib.Path(raw).expanduser().resolve() for raw in targets]
    for path in resolved:
        if path.is_dir():
            index.include(index._reports_under(path))  # the owner / claim rules read every report the listing is made from
    for path in resolved:
        anchor = None
        opened = None
        if path.is_file() and path.name.endswith(".align-report.json"):
            candidates = [path]
        elif path.is_file():
            candidates = []
            by_name = []
            target = str(path).casefold()
            target_name = path.name.casefold()
            anchor = path.parent
            opened = path
            for report, data, audio_key, output_key, names in index.entries(anchor, opened):
                if data is None:
                    if report not in excluded:
                        excluded.append(report)
                    continue
                if target in (audio_key, *output_key):
                    candidates.append(report)
                elif target_name in names and index.identity(report, data, anchor, opened)[1] != "blocked":
                    by_name.append(report)
            # A song moved after alignment is still the same song: match it by file name (never onto a file another report names as its own audio).
            candidates = candidates or _newest(by_name)
        elif path.is_dir():
            local_reports = index._reports_under(path)
            anchor = None
            if local_reports:
                # the report-dir scan: a benchmark/test report of a song whose own report exists is not listed (judged by the same identity, no anchor)
                candidates = [item for item in local_reports
                              if not (_raw_foreign_output(index.load(item)) and index.has_owner(item, index.load(item)))]
            else:
                anchor = path
                prefix = str(path).casefold().rstrip("\\/") + "\\"
                here = {item.name.casefold() for item in path.iterdir() if item.is_file()}
                candidates = []
                by_name = {}
                for report, data, audio_key, _output_key, _names in index.entries(anchor):
                    if data is None:
                        if report not in excluded:
                            excluded.append(report)
                        continue
                    if audio_key.startswith(prefix):
                        candidates.append(report)
                    else:
                        # Songs moved into this folder after alignment: match by file name.
                        audio_value = data.get("audio_path")
                        audio_name = pathlib.PureWindowsPath(audio_value).name.casefold() if isinstance(audio_value, str) else ""
                        if audio_name and audio_name in here and index.identity(report, data, anchor)[1] != "blocked":
                            by_name.setdefault(audio_name, []).append(report)
                for group in by_name.values():
                    candidates.extend(_newest(group))
        else:
            candidates = []
            anchor = None
        if not (path.is_file() and not path.name.endswith(".align-report.json")) and not path.is_dir():
            anchor = None
        for report in candidates:
            data = index.load(report)
            if data is None:
                if report not in excluded:
                    excluded.append(report)
                continue
            if not isinstance(data.get("audio_path"), str):
                if report not in excluded:
                    excluded.append(report)
                continue
            foreign = _raw_foreign_output(data)
            owner = _raw_owner(data)
            identity, how = index.identity(report, data, anchor, opened)
            audio_key = _folder_key(identity) if identity is not None else ""
            data = _relocated(data, None if how == "blocked" else anchor)
            paths = (report, data.get("audio_path", ""), data.get("output_path", ""), data.get("review_output_rejected", ""))
            if not report.is_file():
                continue
            if any(_path_is_excluded(item) for item in paths):
                if report not in excluded:
                    excluded.append(report)
            elif report not in found:
                found.append(report)
                if foreign or owner:
                    (rejected if foreign else owned).setdefault(audio_key, []).append(report)
                    if isinstance(data.get("output_path"), str) and data["output_path"]:
                        served[report] = (foreign, _folder_key(data["output_path"]))
                if anchors is not None and anchor is not None and how != "blocked":
                    anchors[report] = anchor
    # A report whose raw output lies away from its audio (benchmark/test run) is not a second song when another report of the same audio owns its LRC
    # (named output beside the audio), with or without an anchor: listed, it would be bound to that report's sidecar and edits through it would rewrite the
    # real LRC. Several such reports and no owner: the newest one only. A report with no output owns nothing and hides nothing.
    def drop(report):
        found.remove(report)
        if anchors is not None:
            anchors.pop(report, None)

    for audio_key, duplicates in rejected.items():
        keep = [] if audio_key in owned else _newest(duplicates)
        for report in duplicates:
            if report not in keep:
                drop(report)
    # Whatever the audio keys said (a moved library keys one song twice): a foreign-output report is never listed on a sidecar another listed report serves.
    taken = {key for report, (foreign, key) in served.items() if not foreign and report in found}
    sharing = {}
    for report, (foreign, key) in served.items():
        if foreign and report in found:
            if key in taken:
                drop(report)
            else:
                sharing.setdefault(key, []).append(report)
    for duplicates in sharing.values():
        keep = _newest(duplicates)
        for report in duplicates:
            if report not in keep:
                drop(report)
    return sorted(found, key=lambda item: item.name.casefold()), sorted(excluded, key=lambda item: item.name.casefold())


def _report_rows(report_path, report):
    tsv_path = report_path.with_name(report_path.name.replace(".align-report.json", ".review.tsv"))
    if tsv_path.is_file():
        try:
            lines = tsv_path.read_text(encoding="utf-8-sig").splitlines()
            if len(lines) >= 2 and "severity_rank" in lines[1].split("\t"):
                header = lines[1].split("\t")
                rows = []
                for line in lines[2:]:
                    values = line.split("\t")
                    if len(values) != len(header):
                        continue
                    row = dict(zip(header, values))
                    try:
                        row["entry"] = int(row["entry"])
                    except (KeyError, ValueError):
                        continue
                    rows.append(row)
                return rows
        except (OSError, UnicodeError):
            pass
    assignments = report.get("assignments") if isinstance(report, dict) else []
    assignments = assignments if isinstance(assignments, list) else []
    features = lrc_review_tsv.severity_features(report)
    selected = []
    for assignment in assignments:
        if not isinstance(assignment, dict):
            continue
        entry = assignment.get("entry")
        feature = features.get(int(entry), {}) if isinstance(entry, int) or str(entry).isdigit() else {}
        if assignment.get("review_required") or assignment.get("verification_status") != "trusted":
            selected.append(assignment)
    return lrc_review_tsv.rank_rows(report, selected)


def _candidate_time(value):
    if not isinstance(value, dict):
        return None
    for key in ("time", "timestamp", "chosen_time", "candidate_time", "raw_candidate_time", "start", "onset"):
        number = _number(value.get(key))
        if number is not None:
            return number
    return None


def _seconds_cs(value):
    number = _number(value)
    return None if number is None else _round_cs(number)


def _stage_suggestion(report: dict, entry: int) -> float | None:
    """The time the order stage proposed for a supported line it left in place."""
    stage = report.get("order_enforcement")
    for item in (stage.get("suggestions") or []) if isinstance(stage, dict) else []:
        if isinstance(item, dict) and item.get("entry") == entry and isinstance(item.get("suggested_seconds"), (int, float)):
            return float(item["suggested_seconds"])
    return None


def _candidate_rows(assignment, current_cs, auto_cs):
    raw = []
    diagnostic_sources = {"raw_asr", "precentral-recommendation"}
    # Candidates are stored raw; the written tag already carries this line's start lead, so shift
    # them by the same amount or "keep" and the candidates would differ by the lead.
    lead_ms = _number(assignment.get("start_lead_ms"))
    lead_cs = int(round(lead_ms / 10.0)) if lead_ms and lead_ms > 0 else 0

    def add(value, source, score, rejected=False, required=False, already_cs=False):
        number = _number(value)
        cs = int(number) if already_cs and number is not None else _seconds_cs(value)
        if cs is None:
            return False
        if not already_cs and lead_cs:
            cs = max(0, cs - lead_cs)
        raw.append({
            "cs": cs,
            "source": str(source),
            "score": float(score),
            "rejected": bool(rejected),
            "required": bool(required),
            "diagnostic": str(source) in diagnostic_sources,
        })
        return True

    if auto_cs is not None:
        add(auto_cs, "auto", 10000.0, required=True, already_cs=True)
    if current_cs is not None:
        add(current_cs, "current", 9999.0, required=True, already_cs=True)
    candidates = assignment.get("candidates") if isinstance(assignment.get("candidates"), list) else []
    for item in candidates:
        value = _candidate_time(item)
        if not isinstance(item, dict) or not add(
            value, str(item.get("source", "candidate")), _number(item.get("score")) or 0.0
        ):
            continue
    # Alignment hypotheses are the local-window replays Central weighed but did not select; on the
    # 36 checked songs one of them sat within 0.2 s of the checked time on a line the page could
    # not otherwise offer, at no extra options on correct lines.
    hypotheses = assignment.get("alignment_hypotheses") if isinstance(assignment.get("alignment_hypotheses"), list) else []
    for item in hypotheses:
        if isinstance(item, dict):
            add(_candidate_time(item), str(item.get("source", "hypothesis")), _number(item.get("confidence")) or 0.0)
    precentral = assignment.get("precentral_candidate_recommendation")
    if isinstance(precentral, dict):
        value = _candidate_time(precentral)
        add(
            value,
            str(precentral.get("source", "precentral-recommendation")),
            _number(precentral.get("score")) or 0.0,
        )
    first = _number(assignment.get("ctc_first_token_start"))
    if first is not None:
        add(first, "ctc-first-token", _number(assignment.get("ctc_first_token_score")) or 0.0)
    rejected = assignment.get("rejected_candidates")
    for item in rejected if isinstance(rejected, list) else []:
        value = _candidate_time(item)
        if not isinstance(item, dict) or not add(
            value, str(item.get("source", "rejected")), _number(item.get("score")) or 0.0, True
        ):
            continue
    groups = []
    for member in sorted(raw, key=lambda item: (-item["score"], item["cs"], item["source"])):
        group = next((item for item in groups if abs(item["anchor_cs"] - member["cs"]) <= 5), None)
        if group is None:
            groups.append({"anchor_cs": member["cs"], "members": [member]})
        else:
            group["members"].append(member)

    merged = []
    for group in groups:
        members = group["members"]
        real_members = [member for member in members if not member["diagnostic"]]
        selected = max(real_members or members, key=lambda item: (item["score"], -item["cs"], item["source"]))
        timestamps = sorted({
            member["cs"]
            for member in raw
            if not member["required"]
            and not member["diagnostic"]
            and member["cs"] != selected["cs"]
            and abs(member["cs"] - selected["cs"]) <= 15
        })
        span_values = [selected["cs"], *timestamps]
        merged.append({
            "cs": selected["cs"] if real_members else group["anchor_cs"],
            "label": selected["source"],
            "sources": list(dict.fromkeys(member["source"] for member in members)),
            "score": max(member["score"] for member in members),
            "rejected": all(member["rejected"] for member in members),
            "diagnostic_only": all(member["diagnostic"] for member in members),
            "required": any(member["required"] for member in members),
            "members": [dict(member) for member in members],
            "agree_count": len(timestamps),
            "agree_span_cs": max(span_values) - min(span_values) if timestamps else 0,
        })
    required_rows = [item for item in merged if item["required"]]
    other_rows = sorted(
        (item for item in merged if not item["required"]),
        key=lambda item: (item["rejected"], -item["score"], item["cs"], item["label"]),
    )
    ordered = required_rows + other_rows
    visible = ordered[:9]
    extra = ordered[9:]
    visible.sort(key=lambda item: item["cs"])
    extra.sort(key=lambda item: item["cs"])
    return visible, extra


def _read_log(path):
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _trust_state(report, output_path, auto_path, edits_path, mapping, current_data, reference_data, current_raw=None):
    auto_exists = auto_path.is_file()
    edits_exists = edits_path.is_file()
    if auto_exists != edits_exists:
        return True, "incomplete-review-artifacts"
    if not auto_exists:
        published = report.get("published_lrc_sha256")
        if isinstance(published, str) and _sha256_bytes(current_data if current_raw is None else current_raw) != published:
            # Hand-edited LRC (e.g. `*` marks): the mapping already matched it line by line, so show it, badged.
            return False, "lrc-differs-from-published"
        if not isinstance(published, str):
            assignments = report.get("assignments") if isinstance(report.get("assignments"), list) else []
            _bom, _trailing, lines = _split_lrc(current_data)
            for line_indexes, assignment in zip(mapping, assignments):
                expected = _tag_cs(assignment.get("lrc_tag"))
                if any(_line_tag(lines[index]) != expected for index in line_indexes):
                    return True, "lrc-tag-mismatch"
        return False, None
    log = _read_log(edits_path)
    if not isinstance(log, dict) or log.get("auto_lrc_sha256") != _sha256_file(auto_path):
        return True, "review-log-mismatch"
    _cbom, _ctrailing, current_lines = _split_lrc(current_data)
    _abom, _atrailing, auto_lines = _split_lrc(reference_data)
    if len(current_lines) != len(auto_lines) or _cbom != _abom or _ctrailing != _atrailing:
        return True, "lrc-layout-mismatch"
    for current, reference in zip(current_lines, auto_lines):
        if _line_tag(current) is None:
            if current != reference:
                return True, "lrc-non-timing-content-changed"
        elif _tag_tail(current) != _tag_tail(reference):
            return True, "lrc-lyric-content-changed"
    return False, None


def _lrc_entry_groups(current_data):
    """Entries read from the LRC file itself: consecutive tag lines sharing one timestamp are one entry.

    That is how this tool writes original + translation pairs; a lone tag line is a one-line entry. Header
    lines ([ti:] ...), blank lines and a title card at 00:00.00 are not entries. Returns line-index groups.
    """
    _bom, _trailing, all_lines = _split_lrc(current_data)
    lines = _content_lines(all_lines)
    groups = []
    previous = None
    for index, line in enumerate(lines):
        cs = _line_tag(line)
        if cs is None:
            previous = None
            continue
        if groups and previous == cs and groups[-1][-1] == index - 1:
            groups[-1].append(index)
        else:
            groups.append([index])
        previous = cs
    if groups and _is_title_group(lines, groups[0]):
        groups = groups[1:]
    return groups


_HEADER_RE = re.compile(rb"^\[(?:ti|ar|al|au|by|offset|length|re|ve):", re.I)


def _card_text_rule(before, tail):
    """The text half of the title-card rule: a [ti:]/[ar:]/[al:]... header line before it, or ``Artist - Title`` text."""
    return any(_HEADER_RE.match(line) for line in before) or b" - " in tail


def _raw_title_card_index(body, parsed):
    """Index (in ``body``) of the tool's title card as the file wrote it, or None: the same rule as ``_is_title_group`` on the
    times before any offset is applied. The first timed line, only at 00:00.00, alone at that time, with the text rule above."""
    first = next((number for number, found in enumerate(parsed) if found), None)
    if first is None or any(total != 0 for total, _canonical in parsed[first][1]):
        return None
    after = parsed[first + 1] if first + 1 < len(parsed) else None
    if after and after[1][0][0] == 0:
        return None  # a second line at 00:00.00 right behind it: a real entry (_is_title_group wants a group of one line)
    return first if _card_text_rule(body[:first], parsed[first][2]) else None


def _is_title_group(lines, group):
    """The tool's title card: the single first tagged line at 00:00.00, in a file with a [ti:]/[ar:]/[al:] header or an
    ``Artist - Title`` text (evaluate_lrc.is_generated_title_card). Any other 00:00.00 line is a real entry."""
    if len(group) != 1 or _line_tag(lines[group[0]]) != 0:
        return False
    if any(_line_tag(line) is not None for line in lines[:group[0]]):
        return False
    return _card_text_rule(lines[:group[0]], _tag_tail(lines[group[0]]))


def _line_key(lines, indexes):
    """Stable identity of an entry: first line index plus a hash of its text (the timestamp is not part of it)."""
    texts = b"\n".join(_tag_tail(_strip_line_marks(lines[index])).rstrip(b"\r") for index in indexes)
    return f"{indexes[0]}:{hashlib.sha1(texts).hexdigest()}"


def _link_assignments(groups, current_lines, assignments):
    """Report assignment index (or None) per LRC-derived entry.

    Position when the counts agree and all but a few tags still match (a few retimed lines); otherwise the
    next unused assignment with the same tag, in order. Entries without a match simply carry no report data.
    """
    tags = [_line_tag(current_lines[group[0]]) for group in groups]
    wanted = [_tag_cs(assignment.get("lrc_tag")) if isinstance(assignment, dict) else None for assignment in assignments]
    if len(groups) == len(assignments) and sum(a != b for a, b in zip(tags, wanted)) <= max(1, len(groups) // 10):
        return list(range(len(groups)))
    links = []
    cursor = 0
    for tag in tags:
        found = next((number for number in range(cursor, len(wanted)) if wanted[number] == tag), None)
        if found is not None:
            cursor = found + 1
        links.append(found)
    return links


def _resolve_entries(report_path, report, output_path, current_raw):
    """(mapping, links, model, reason, manual_edited, manual_reason) for the LRC beside the audio.

    The report mapping is used when it matches the file uniquely and the review artifacts agree; otherwise the
    entries are built from the LRC file (the file is the source of truth). ``reason`` is only ever
    ``lrc-unparsable`` (no timestamped entry at all).
    """
    assignments = report.get("assignments") if isinstance(report.get("assignments"), list) else []
    auto_path, edits_path = review_artifact_paths(report_path)
    current_data, marked_lines = _strip_marks(current_raw)
    reference_raw = _read_lrc_or(auto_path, current_raw)
    reference_data = _strip_marks(reference_raw)[0]
    mapping, _reason = _song_mapping(report, assignments, reference_raw)
    if mapping is not None:
        trust_readonly, trust_reason = _trust_state(
            report, output_path, auto_path, edits_path, mapping, current_data, reference_data, current_raw
        )
        if not trust_readonly:
            manual_reason = trust_reason or ("user-marks" if marked_lines else None)
            return mapping, list(range(len(mapping))), "report", None, bool(manual_reason), manual_reason
    groups = _lrc_entry_groups(current_data)
    if not groups:
        return None, [], "lrc", "lrc-unparsable", False, None
    current_lines = _split_lrc(current_data)[2]
    links = _link_assignments(groups, current_lines, assignments)
    return groups, links, "lrc", None, bool(marked_lines), "user-marks" if marked_lines else None


def _path_is_file(value):
    if not isinstance(value, (str, pathlib.Path)) or not value:
        return False
    try:
        return pathlib.Path(value).is_file()
    except (OSError, ValueError):
        return False


def _lyrics_embedded(audio_value):
    """True when any of the song's own audio files carries embedded lyrics (its .lrc was archived after an export)."""
    if not isinstance(audio_value, str) or not audio_value:
        return False
    try:
        found = lyrics_tag_export.candidates(pathlib.Path(audio_value))
    except OSError:
        return False
    for candidate in found:
        try:
            if lyrics_tag_export.read_lyrics(candidate):
                return True
        except (lyrics_tag_export.ExportError, OSError):
            continue
    return False


_KANA_RE = re.compile("[ぁ-ゟァ-ヿㇰ-ㇿｦ-ﾟ]")
_CJK_RE = re.compile("[㐀-鿿]")
_ROMAJI_CACHE = OrderedDict()
_ROMAJI_CACHE_LIMIT = 64


def _romanize_line(text, furigana=None):
    # Shared reading module (unidic morphological reading; pykakasi + post-fixes fallback).
    import lrc_reading

    return lrc_reading.romanize_line(text, furigana=(furigana or {}).get(lrc_reading.line_key(text)))


def _report_stem(report_path):
    return pathlib.Path(report_path).name.replace(".align-report.json", "")


def _song_furigana(report_path):
    """Per-song source furigana {line: [(surface, reading)]} (empty when the song has none)."""
    import lrc_reading

    try:
        return lrc_reading.load_furigana(_report_stem(report_path))
    except Exception:
        return {}


def _song_asr_flags(report_path):
    """Lines whose chosen reading likely differs from what the ASR heard (audit sidecar), keyed by normalized line."""
    import lrc_reading

    data = lrc_reading._load_sidecar(lrc_reading.furigana_path(_report_stem(report_path), ".romaji-asr.json"))
    flags = data.get("flags") if isinstance(data, dict) else None
    return flags if isinstance(flags, dict) else {}


def _dictionary_stamp():
    import lrc_reading

    try:
        info = lrc_reading.overrides_path().stat()
        return (info.st_mtime_ns, info.st_size)
    except OSError:
        return None


def _song_romaji(report_path, sha, first_lines, stored=None):
    """Display romaji of each entry's first text line (cached).

    A line holding a word of the shared reading dictionary is read through it (it wins over the report's own
    `romaji_display`, which carries the analyzer's misreading); otherwise the report's value, otherwise the analyzer.
    """
    if not any(_KANA_RE.search(line) for line in first_lines):
        return [None] * len(first_lines)
    import lrc_reading

    furigana = _song_furigana(report_path)
    key = (str(report_path), sha, _dictionary_stamp(), lrc_reading.furigana_stamp(_report_stem(report_path)))
    cached = _ROMAJI_CACHE.get(key)
    if cached is not None:
        _ROMAJI_CACHE.move_to_end(key)
        return cached
    import lrc_reading

    result = []
    stored = stored or {}
    for line in first_lines:
        value = stored.get(line)
        if lrc_reading.line_key(line) in furigana:
            value = None
        if value is None or lrc_reading.dictionary_hits(line):
            if _KANA_RE.search(line) or _CJK_RE.search(line):
                try:
                    value = _romanize_line(line, furigana) or value
                except Exception:
                    pass
        result.append(value)
    _ROMAJI_CACHE[key] = result
    while len(_ROMAJI_CACHE) > _ROMAJI_CACHE_LIMIT:
        _ROMAJI_CACHE.popitem(last=False)
    return result


def _romaji_overrides_path(report_path):
    report_path = pathlib.Path(report_path)
    return report_path.with_name(report_path.name.replace(".align-report.json", "") + ".romaji-overrides.json")


def _load_romaji_overrides(report_path):
    """Per-song hand-typed romaji, keyed by the line's lyric text (so it survives reloads and a moved line)."""
    try:
        data = json.loads(_romaji_overrides_path(report_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    lines = data.get("lines") if isinstance(data, dict) else None
    return {k: v for k, v in lines.items() if isinstance(k, str) and isinstance(v, str) and v} if isinstance(lines, dict) else {}


def _romaji_source(line, manual, furigana=None):
    import lrc_reading

    return lrc_reading.reading_source(line, furigana, manual)


_SURFACE_MAX = 24


def _save_romaji(song, body):
    """Store a hand-typed romaji for one line (per-song sidecar), or add a surface->reading pair to the shared dictionary."""
    import lrc_reading

    if song["read_only"]:
        return 403, {"error": song["read_only_reason"] or "read-only"}
    if set(body) - {"entry", "romaji", "surface", "reading", "clear"}:
        return 400, {"error": "unknown fields"}
    if song["output"] is not None:
        refusal = _encoding_refusal(song["output"])   # the line text is read from a file of uncertain encoding: it would become a mojibake key, or a mojibake word in the shared dictionary
        if refusal:
            return refusal
    try:
        entry = int(body.get("entry"))
    except (TypeError, ValueError):
        return 400, {"error": "invalid entry"}
    row = next((item for item in song.get("rows", []) if item.get("entry") == entry), None)
    if row is None or not row.get("lyrics"):
        return 400, {"error": "unknown entry"}
    line = row["lyrics"][0]
    if "surface" in body or "reading" in body:
        surface = str(body.get("surface") or "").strip()
        reading = str(body.get("reading") or "").strip()
        if not surface or len(surface) > _SURFACE_MAX or not _CJK_RE.search(surface) or "\t" in surface or "\n" in surface:
            return 400, {"error": "surface must be a short kanji word"}
        if surface not in line:
            return 400, {"error": "surface is not in this line"}
        if not lrc_reading._KANA_ONLY_RE.match(reading) or len(reading) > 40:
            return 400, {"error": "reading must be kana"}
        path = lrc_reading.overrides_path()
        try:
            existing = path.read_text(encoding="utf-8") if path.is_file() else ""
            kept = [
                raw for raw in existing.splitlines()
                if raw.split("\t", 1)[0].strip() != surface or raw.lstrip().startswith("#")
            ]
            kept.append(surface + "\t" + reading)
            stage = _stage_bytes(path, ("\n".join(kept) + "\n").encode("utf-8"))
            os.replace(stage, path)
        except OSError as error:
            return 500, {"error": "could not write dictionary: " + str(error)}
        _ROMAJI_CACHE.clear()
        return 200, {"entry": entry, "surface": surface, "reading": reading, "source": "dict", "romaji": _romanize_line(line, _song_furigana(song["report"]))}
    path = _romaji_overrides_path(song["report"])
    manual = _load_romaji_overrides(song["report"])
    if body.get("clear"):
        manual.pop(line, None)
    else:
        text = lrc_reading.kana_text_to_romaji(str(body.get("romaji") or ""))
        if not text or len(text) > 400:
            return 400, {"error": "romaji must not be empty"}
        manual[line] = text
    try:
        stage = _stage_bytes(path, (json.dumps({"lines": manual}, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        os.replace(stage, path)
    except OSError as error:
        return 500, {"error": "could not write override: " + str(error)}
    if body.get("clear"):
        furigana = _song_furigana(song["report"])
        return 200, {"entry": entry, "romaji": _romanize_line(line, furigana) or None, "source": _romaji_source(line, manual, furigana)}
    return 200, {"entry": entry, "romaji": manual[line], "source": "manual"}


def _apply_paren_marks(song):
    """Information only: tag rows that sit in a parenthesized lyric block lyricsee flagged as possibly unsung."""
    rows = song.get("rows") or []
    if not rows or not song.get("audio_path"):
        return
    marks = paren_flag_marks.row_marks(song["audio_path"], [row.get("lyrics") or [] for row in rows])
    for index, klass in marks.items():
        rows[index]["paren_flag"] = klass


def _apply_harmony(song, hashes):
    """Information only: add the harmony-stem start of paren lyric lines (sidecar from scripts/harmony_candidates.py) and the stem's path."""
    rows = song.get("rows") or []
    if not rows or not song.get("audio_path"):
        return
    found = harmony_candidates.load(song["audio_path"], hashes, len(rows), [pathlib.Path(song["report"]).parent])
    if not found:
        return
    song["harmony_audio_path"] = found["harmony_audio"]
    song["has_harmony"] = True
    for entry, cs in found["lines"].items():
        rows[entry - 1]["harmony_cand_cs"] = cs


PAGE_OUTDATED_MESSAGE = "審聽頁是舊版（程式剛更新），這次沒有寫入任何東西；請按 F5 重新載入"
ENCODING_UNCERTAIN_MESSAGE = "這個檔的編碼無法確定，為了不把歌詞存成亂碼，這裡不能修改、轉換、標讀音或匯出。請用文字編輯器以正確的編碼開啟（看得到正確歌詞）後另存成 UTF-8，再重新整理。"


def _encoding_refusal(output):
    """(409, body) when the LRC on disk is of uncertain encoding, else None: every action that rewrites it or builds another file from its text asks first.

    Reads the bytes now, not the song's cached flag, so a file replaced since it was listed is judged as it is. Nothing is written or backed up by a refused action."""
    try:
        raw = output.read_bytes()
    except OSError:
        return None   # a missing or unreadable file is answered by the guards that follow
    if not lrc_encoding_uncertain(raw):
        return None
    # ``error`` is the whole sentence so a page from before this check, which shows ``error`` as it is, reads it; ``code`` is what a current page tests
    return 409, {"error": ENCODING_UNCERTAIN_MESSAGE, "code": "encoding_uncertain", "message": ENCODING_UNCERTAIN_MESSAGE}


def _same_report(claimed, report):
    """True when ``claimed`` (the report path a page sends as ``song_id``) is this song's report file."""
    if not isinstance(claimed, str) or not claimed:
        return False
    return os.path.normcase(os.path.normpath(claimed)) == os.path.normcase(os.path.normpath(str(report)))


def _rebind_harmony(song, old, new, old_total, new_total, entry_map=None):
    """After a text conversion or a delete the harmony sidecar keeps matching: the LRC hash it is bound to moves to the new one
    and, after a delete, its entries are renumbered. ``old`` / ``new`` are (current, reference) sha pairs: the reader accepts either, so a sidecar
    bound to the reference follows the reference, and one bound only to the current file follows the current file."""
    sha_map = {old[1]: new[1]}
    if old[0] != old[1]:
        sha_map[old[0]] = new[0]
    if not song.get("audio_path") or not (entry_map or any(key != value for key, value in sha_map.items())):
        return
    harmony_candidates.rebind(song["audio_path"], sha_map, old_total, new_total, entry_map, [pathlib.Path(song["report"]).parent])


def _apply_romaji(song):
    """Set each row's romaji and its source (手動 / 歌詞標音 / 字典 / 自動) from the per-song overrides, the source furigana and the shared dictionary.

    Called whenever a song is built and whenever it is served, so a dictionary entry added for one song reaches every other song at once.
    """
    rows = song.get("rows") or []
    for row in rows:
        row.pop("romaji", None)
        row.pop("romaji_source", None)
        row.pop("romaji_asr", None)
    if not rows:
        return
    report = song.get("report_data") if isinstance(song.get("report_data"), dict) else {}
    assignments = report.get("assignments") if isinstance(report.get("assignments"), list) else []
    try:
        romaji = _song_romaji(
            song["report"], song.get("base_sha256", ""), [(row["lyrics"][0] if row.get("lyrics") else "") for row in rows],
            {
                item["romaji_display_text"]: item["romaji_display"]
                for item in assignments
                if isinstance(item, dict)
                and isinstance(item.get("romaji_display"), str)
                and isinstance(item.get("romaji_display_text"), str)
            },
        )
    except Exception:
        romaji = [None] * len(rows)
    manual = _load_romaji_overrides(song["report"])
    import lrc_reading

    furigana = _song_furigana(song["report"])
    asr_flags = _song_asr_flags(song["report"])
    for row, value in zip(rows, romaji):
        line = row["lyrics"][0] if row.get("lyrics") else ""
        if line in manual:
            row["romaji"], row["romaji_source"] = manual[line], "manual"
        elif value:
            row["romaji"], row["romaji_source"] = value, _romaji_source(line, {}, furigana)
            flag = asr_flags.get(lrc_reading.line_key(line))
            if isinstance(flag, dict):
                row["romaji_asr"] = {"heard": str(flag.get("heard") or ""), "suggest": str(flag.get("suggest") or "")}


def _rereview_identity(audio_path, report_dir):
    key = review_checklist.audio_key(audio_path)
    if key is None:
        return None
    try:
        relative = os.path.relpath(pathlib.Path(audio_path).expanduser().resolve(), pathlib.Path(report_dir).resolve())
    except (OSError, ValueError):
        relative = str(audio_path)
    return (relative.replace("\\", "/").casefold(), tuple(key))


def _rereview_marker_index(report_dir):
    """Valid persisted markers keyed by relative audio identity; prune markers older than an exported audio file."""
    report_dir = pathlib.Path(report_dir)
    found = {}
    for marker in report_dir.glob("*.review-rereview.json"):
        try:
            data = json.loads(marker.read_text(encoding="utf-8"))
            relative = data.get("audio_path_relative")
            report_key = data.get("report_key")
            created = datetime.fromisoformat(data.get("created", "").replace("Z", "+00:00"))
            if data.get("reason") != "embedded-lyrics-rollback" or not isinstance(relative, str) or not isinstance(report_key, list) or len(report_key) != 2:
                continue
            audio = (report_dir / pathlib.Path(relative)).resolve()
            try:
                if audio.stat().st_mtime_ns > int(created.timestamp() * 1_000_000_000):
                    marker.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            found[(relative.replace("\\", "/").casefold(), tuple(report_key))] = marker
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return found


def _song_payload(report_path, report, anchor=None):
    report = _relocated(report, anchor)
    assignments = report.get("assignments") if isinstance(report.get("assignments"), list) else []
    output_value = report.get("output_path")
    output_path = pathlib.Path(output_value).expanduser() if isinstance(output_value, str) and output_value else None
    auto_path, edits_path = review_artifact_paths(report_path)
    encoding_uncertain = False
    normalized = {"multi_tag_lines": 0, "offset_ms": 0, "offset_values": []}
    try:
        if output_path and output_path.is_file():
            file_bytes = output_path.read_bytes()
            current_raw, normalized = _canonical_lrc_info(file_bytes)
            encoding_uncertain = lrc_encoding_uncertain(file_bytes)
        else:
            current_raw = b""
    except LrcDecodeError:
        current_raw = b""
        undecodable = True
    else:
        undecodable = False
    current_data, marked_lines = _strip_marks(current_raw)
    reference_raw = _read_lrc_or(auto_path, current_raw)
    reference_data = _strip_marks(reference_raw)[0]
    mapping = None
    links = []
    entry_model = None
    mapping_reason = None
    manual_edited = False
    manual_reason = None
    if undecodable:
        mapping_reason = "lrc-undecodable"
    elif output_path is None or not output_path.is_file():
        mapping_reason = "lrc-exported" if _lyrics_embedded(report.get("audio_path")) else "lrc-missing"
    else:
        mapping, links, entry_model, mapping_reason, manual_edited, manual_reason = _resolve_entries(
            report_path, report, output_path, current_raw
        )
    _cbom, _ctrailing, current_lines = _split_lrc(current_data)
    readonly = mapping_reason is not None
    reason = mapping_reason
    rows = []
    if mapping is not None:
        _abom, _atrailing, auto_lines = _split_lrc(reference_data)
        if len(auto_lines) != len(current_lines):
            auto_lines = []
        assigned = [assignments[link] if link is not None else {} for link in links]
        features = lrc_review_tsv.severity_features(report)
        whisperx_rows = report.get("whisperx_row_evidence")
        whisperx_entries = whisperx_rows.get("entries") if isinstance(whisperx_rows, dict) else None
        tsv_rows = _report_rows(report_path, report)
        listed = {
            int(row.get("entry")): row for row in tsv_rows
            if isinstance(row, dict) and str(row.get("entry", "")).isdigit()
        }

        def line_time(lines, index):
            return _line_tag(lines[index]) if 0 <= index < len(lines) else None

        def line_lyrics(lines, indexes):
            return [
                _tag_tail(lines[index]).rstrip(b"\r").decode("utf-8", "replace")
                for index in indexes if 0 <= index < len(lines)
            ]

        def adjacent(index):
            if not (0 <= index < len(mapping)):
                return None
            indexes = mapping[index]
            return {
                "cs": line_time(current_lines, indexes[0]),
                "lyrics": line_lyrics(current_lines, indexes),
                "lyric": "\n".join(line_lyrics(current_lines, indexes)),
            }

        # Neighbour fit uses the LRC as it is now, so a corrected neighbour counts.
        written = [line_time(current_lines, indexes[0]) for indexes in mapping]
        speech_rate = review_presentation.song_speech_rate(assigned, written)
        short_gap = review_presentation.short_gap_flags(written)

        for index, line_indexes in enumerate(mapping):
            assignment = assigned[index]
            link = links[index]
            feature = features.get(link + 1, {}) if link is not None else {}
            current_cs = line_time(current_lines, line_indexes[0])
            fit = review_presentation.line_fit(
                assignment, current_cs,
                assigned[index - 1] if index else None,
                written[index - 1] if index else None,
                written[index + 1] if index + 1 < len(written) else None,
                speech_rate,
            )
            auto_cs = line_time(auto_lines, line_indexes[0])
            lyrics = line_lyrics(current_lines, line_indexes)
            candidates, extra_candidates = _candidate_rows(assignment, current_cs, auto_cs)
            user_marked = any(line in marked_lines for line in line_indexes)
            listed_row = listed.get(link + 1, {}) if link is not None else {}
            status = listed_row.get("status", feature.get("status", "UNTRUSTED"))
            reason_codes = lrc_review_tsv.reason_codes_for(
                assignment,
                status,
            )
            options = review_presentation.present_options(candidates, extra_candidates, current_cs)
            alternatives = sum(option.get("kind") != "keep" for option in options)
            risk_tier, risk_basis = (
                review_presentation.classify_risk(
                    assignment, reason_codes, _tag_cs(assignment.get("lrc_tag")),
                    whisperx_entries if isinstance(whisperx_entries, list) else (), fit,
                ) if status == "REVIEW" else (None, None)
            )
            detail = review_presentation.reason_detail(
                reason_codes, options=options, evidence=review_presentation.evidence_summary(assignment, current_cs),
                suggested_seconds=_stage_suggestion(report, link + 1) if link is not None else None,
            )
            reason_text, reason_kind = detail["text"], detail["kind"]
            if status == "REVIEW" and reason_kind == review_presentation.KIND_AGREE and risk_tier != "high":
                risk_tier, risk_basis = "low", "candidates-agree"
            if link is None:
                reason_codes, reason_text, reason_kind = ["no-alignment-data"], "無對齊資料", review_presentation.KIND_UNCONFIRMED
            if user_marked:
                reason_kind = review_presentation.KIND_DETECTED
                status, risk_tier, risk_basis = "REVIEW", "high", "user-mark"
                reason_codes = [*reason_codes, "user-mark"]
                reason_text = "你在 LRC 裡用 * 標記過這句。" + ("" if alternatives else "報告裡沒有這句的候選時間。")
            row = {
                "entry": index + 1,
                "line_key": _line_key(current_lines, line_indexes),
                "options": options,
                "reason_text": reason_text,
                "reason_kind": reason_kind,
                "user_marked": user_marked,
                "lyrics": lyrics,
                "lyric": "\n".join(lyrics),
                "current_cs": current_cs,
                "auto_cs": auto_cs,
                "current": current_cs / 100.0 if current_cs is not None else None,
                "auto": auto_cs / 100.0 if auto_cs is not None else None,
                "previous": adjacent(index - 1),
                "next": adjacent(index + 1),
                "review": status,
                "risk": risk_tier,
                "risk_basis": risk_basis,
                "sanity": review_presentation.SANITY_SHORT_GAP if status != "REVIEW" and short_gap[index] else None,
                "short_gap_seconds": (
                    next((value for value in written[index + 1:] if value is not None), current_cs) - current_cs
                ) / 100.0 if status != "REVIEW" and short_gap[index] else None,
                "fit": fit,
                "severity_rank": listed_row.get("severity_rank"),
                "severity_score": feature.get("severity_score", 0),
                "candidate_spread": feature.get("candidate_spread_s"),
                "reason_codes": reason_codes,
                "reason": ",".join(reason_codes),
                "candidates": candidates,
                "extra_candidates": extra_candidates,
                "dropped_count": len(extra_candidates),
            }
            rows.append(row)
    rereview_path = _rereview_path(report_path)
    identity = _rereview_identity(report.get("audio_path"), report_path.parent)
    marker_index = getattr(_REREVIEW_MARKERS, "by_dir", {}).get(report_path.parent)
    if marker_index is None:
        marker_index = _rereview_marker_index(report_path.parent)
    marker = marker_index.get(identity) if identity is not None else None
    if marker is not None and marker != rereview_path:
        try:
            os.replace(marker, rereview_path)
        except OSError:
            rereview_path = marker
    elif rereview_path.is_file() and identity is not None:
        try:
            marker_data = json.loads(rereview_path.read_text(encoding="utf-8"))
            if "audio_path_relative" in marker_data and identity not in marker_index:
                rereview_path.unlink(missing_ok=True)
        except (OSError, ValueError, TypeError):
            pass  # legacy marker: keep its original report-path behavior
    payload = {
        "report": str(report_path),
        "review_all_pending": rereview_path.is_file(),
        "song": report_path.name.replace(".align-report.json", ""),
        "rows": rows,
        "review_rows": sum(row.get("review") == "REVIEW" for row in rows),
        "read_only": bool(readonly),
        "read_only_reason": reason,
        "encoding_uncertain": encoding_uncertain,
        "multi_tag_lines": normalized["multi_tag_lines"],
        "offset_ms": normalized["offset_ms"],
        "offset_values": normalized["offset_values"],
        "simplified": None if readonly or not rows else zh_traditional.song_candidates(rows, _header_lines(current_lines), encoding_uncertain),
        "entry_model": entry_model,
        "manual_edited": bool(manual_edited),
        "manual_edit_reason": manual_reason,
        "marked_rows": sum(bool(row.get("user_marked")) for row in rows),
        "audio_path": str(report.get("audio_path", "")),
        "ctc_audio_path": str(report.get("ctc_audio_path", "")),
        "has_flac": _path_is_file(report.get("audio_path")),
        "has_stem": _path_is_file(report.get("ctc_audio_path")),
        "has_harmony": False,
        "harmony_audio_path": "",
        "output_path": str(output_path) if output_path else "",
        "base_sha256": _sha256_bytes(current_raw),
        "duration_seconds": _number(report.get("duration_seconds")) or 0.0,
        "song_risk": review_presentation.song_risk(report),
        "r2": report.get("r2"),
        "report_data": report,
        "output": output_path,
        "auto": auto_path,
        "edits": edits_path,
        "anchor": str(anchor) if anchor else None,
    }
    _apply_paren_marks(payload)
    _apply_harmony(payload, {_sha256_bytes(current_raw), _sha256_bytes(reference_raw)} if current_raw else ())
    _apply_romaji(payload)
    _apply_flags(payload)
    return payload


def _rereview_path(report_path):
    """Server-side per-report marker that makes every line pending after an embedded-lyrics rollback."""
    report_path = pathlib.Path(report_path)
    return report_path.with_name(report_path.name[:-len(".align-report.json")] + ".review-rereview.json") if report_path.name.endswith(".align-report.json") else report_path.with_suffix(report_path.suffix + ".review-rereview.json")


def _clear_rereview_marker(path):
    last_error = None
    for attempt in range(3):
        try:
            path.unlink(missing_ok=True)
            return None
        except OSError as exc:
            last_error = exc
            if attempt < 2:
                threading.Event().wait(0.1)
    return last_error


def _apply_flags(song):
    """Phone flags (the .review-flags.jsonl sidecar) -> rows. A flagged line is a review line even when the aligner did not mark it, ranked
    first (``phone_flag``); a flag whose line is gone is listed in ``flags.unmatched`` for the song header instead of being dropped."""
    song["flags"] = {"active": 0, "unmatched": []}
    try:
        active = review_remote.active_flags(review_remote.read_records(review_remote.flags_path(song["edits"])))
    except (KeyError, ValueError, OSError):
        return
    if not active:
        return
    bound, unmatched = review_remote.bind_flags(song.get("rows", []), active, song.get("base_sha256"))
    for row in song.get("rows", []):
        flags = bound.get(row["entry"])
        if not flags:
            continue
        row["phone_flag"] = review_remote.public_flag(flags[-1])
        row["phone_flag_count"] = len(flags)
        row["phone_flag_ids"] = [flag["flag_id"] for flag in flags]
        row["review"], row["risk"], row["risk_basis"] = "REVIEW", "high", "phone-flag"
        row["reason_codes"] = [*row.get("reason_codes", []), "phone-flag"]
        row["reason"] = ",".join(str(code) for code in row["reason_codes"])
        row["reason_kind"] = review_presentation.KIND_DETECTED
        row["reason_text"] = "手機標記：" + (flags[-1].get("note") or "你在手機上標記了這句")
    song["review_rows"] = sum(row.get("review") == "REVIEW" for row in song.get("rows", []))
    song["flags"] = {"active": len(active), "unmatched": [{**review_remote.public_flag(flag), "line_key": flag.get("line_key"), "entry": flag.get("entry")} for flag in unmatched]}


def _record_flag(song, body, kind):
    """POST /api/song/N/flag: append one phone flag. The client's flag_id makes it idempotent; a stale lrc_sha256 is kept and marked."""
    claimed = body.get("song_id")
    if not isinstance(claimed, str) or not claimed:
        return 400, {"error": "song_id is required (the song_id of the lookup)"}
    if not _same_report(claimed, song["report"]):
        return 409, {"error": "the song list changed; look the song up again", "code": "song_changed"}
    fields, problem = review_remote.validate_flag({key: value for key, value in body.items() if key != "song_id"})
    if problem:
        return 400, {"error": problem}
    path = review_remote.flags_path(song["edits"])
    if any(record.get("flag_id") == fields["flag_id"] and record.get("type") == "flag" for record in review_remote.read_records(path)):
        return 200, {"flag_id": fields["flag_id"], "duplicate": True}
    unique = review_remote.text_unique_in(song.get("rows", []), fields["line_key"]) if fields["lrc_sha256"] == song.get("base_sha256") else None
    record = review_remote.flag_record(fields, song.get("base_sha256"), kind, unique)
    try:
        review_remote.append_record(path, record)
    except OSError as exc:
        return 500, {"error": f"cannot record flag: {exc}"}
    return 200, {"flag_id": fields["flag_id"], "duplicate": False, "stale": record["stale"], "_changed": True}


def _record_rebind(song, from_sha, to_sha, key_map):
    """After an LRC save that changed the file's hash: tell the flag sidecar where each line went (old key -> new key, null = deleted), so a phone
    flag follows the line EvanOG flagged. Nothing is written for a song without flags; a failed append leaves the flags unverified (unmatched), never wrong."""
    try:
        path = review_remote.flags_path(song["edits"])
        if path.is_file() and from_sha != to_sha:
            review_remote.append_record(path, review_remote.rebind_record(from_sha, to_sha, key_map))
    except (KeyError, OSError):
        pass


def _resolve_flag(song, body, kind):
    """POST /api/song/N/flag-resolve {flag_id}: append a resolve record (the flag line stays). Resolving twice is one record."""
    flag_id = body.get("flag_id") if set(body) - {"song_id"} == {"flag_id"} else None
    if not isinstance(flag_id, str):
        return 400, {"error": "body must be {flag_id}"}
    if "song_id" in body and not _same_report(body["song_id"], song["report"]):
        return 409, {"error": "the song list changed; nothing was written", "code": "song_changed"}
    path = review_remote.flags_path(song["edits"])
    records = review_remote.read_records(path)
    if not any(record.get("type") == "flag" and record.get("flag_id") == flag_id for record in records):
        return 404, {"error": "unknown flag"}
    if any(record.get("type") == "resolve" and record.get("flag_id") == flag_id for record in records):
        return 200, {"flag_id": flag_id, "duplicate": True, "_changed": True}
    try:
        review_remote.append_record(path, review_remote.resolve_record(flag_id))
    except OSError as exc:
        return 500, {"error": f"cannot record resolve: {exc}"}
    return 200, {"flag_id": flag_id, "duplicate": False, "_changed": True}


def _song_stub(report_path, error):
    auto_path, edits_path = review_artifact_paths(report_path)
    return {
        "report": str(report_path),
        "song": report_path.name.replace(".align-report.json", ""),
        "load_error": f"{type(error).__name__}: {error}",
        "rows": [],
        "review_rows": 0,
        "read_only": True,
        "read_only_reason": "load-error",
        "audio_path": "",
        "ctc_audio_path": "",
        "has_flac": False,
        "has_stem": False,
        "output_path": "",
        "base_sha256": "",
        "duration_seconds": 0.0,
        "r2": None,
        "report_data": {},
        "output": None,
        "auto": auto_path,
        "edits": edits_path,
    }


def _json_bytes(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "backslashreplace")


def _stage_bytes(path, data):
    stage = path.with_name(path.name + "." + uuid.uuid4().hex + ".stage")
    try:
        with stage.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        stage.unlink(missing_ok=True)
        raise
    return stage


def _restore_lrc(output, original):
    """Atomically put the pre-save LRC bytes back; True when the file is back to them."""
    stage = None
    try:
        stage = _stage_bytes(output, original)
        for attempt in range(3):
            try:
                os.replace(stage, output)
                stage = None
                return True
            except PermissionError:
                if attempt < 2:
                    threading.Event().wait(0.2)
    except Exception:
        pass
    if stage is not None:
        stage.unlink(missing_ok=True)
    return False


def _backup_bytes(source, data):
    """Create or reuse a byte-identical rollback backup without overwriting a collision."""
    digest = _sha256_bytes(data)
    prefix = source.name + ".pre-rollback-"

    def reserve(target):
        descriptor = None
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        try:
            descriptor = os.open(str(target), flags, 0o666)
        except FileExistsError:
            try:
                existing = target.read_bytes()
            except FileNotFoundError:
                return None
            return (target, False) if existing == data else None
        try:
            with os.fdopen(descriptor, "wb") as handle:
                descriptor = None
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        except Exception:
            if descriptor is not None:
                os.close(descriptor)
            target.unlink(missing_ok=True)
            raise
        return target, True

    for target in (source.with_name(prefix + digest[:8] + ".bak"),
                   source.with_name(prefix + digest + ".bak")):
        result = reserve(target)
        if result is not None:
            return result
    suffix = 2
    while True:
        target = source.with_name(prefix + digest + f"-{suffix}.bak")
        result = reserve(target)
        if result is not None:
            return result
        suffix += 1


def _write_deleted_fallback(edits_path, lrc_name, records):
    """Best effort: append the deleted lines to <stem>.review-deleted-fallback.jsonl beside the edit log."""
    path = edits_path.with_name(edits_path.name[:-len(".review-edits.json")] + ".review-deleted-fallback.jsonl")
    try:
        utc = datetime.now(timezone.utc).isoformat()
        with path.open("ab") as handle:
            for record in records:
                handle.write((json.dumps({"utc": utc, "lrc_name": lrc_name, **record}, ensure_ascii=False) + "\n").encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        return path
    except Exception:
        return None


def _write_json_stage(path, payload):
    stage = _stage_bytes(path, (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    try:
        os.replace(stage, path)
    except Exception:
        stage.unlink(missing_ok=True)
        raise


_DECISIONS = ("keep", "change")


def _decisions_path(song):
    edits_path = pathlib.Path(song["edits"])
    return edits_path.with_name(edits_path.name[:-len(".review-edits.json")] + ".review-decisions.jsonl")


def _record_decision(song, body):
    """Append one reviewer verdict (keep or change) so thresholds can later be tuned on real outcomes."""
    if song["read_only"]:
        return 403, {"error": song["read_only_reason"] or "read-only"}
    if set(body) - {"entry", "decision", "cs", "source"} or body.get("decision") not in _DECISIONS:
        return 400, {"error": "body must contain entry and decision (keep or change)"}
    try:
        entry = int(body.get("entry"))
        cs = None if body.get("cs") is None else int(body["cs"])
    except (TypeError, ValueError):
        return 400, {"error": "invalid decision"}
    row = next((item for item in song.get("rows", []) if item.get("entry") == entry), None)
    if row is None:
        return 400, {"error": "unknown entry"}
    source = body.get("source")
    record = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "entry": entry,
        "decision": body["decision"],
        "chosen_cs": cs if cs is not None else row.get("current_cs"),
        "current_cs": row.get("current_cs"),
        "auto_cs": row.get("auto_cs"),
        "review": row.get("review"),
        "risk": row.get("risk"),
        "risk_basis": row.get("risk_basis"),
        "sanity": row.get("sanity"),
        "reason_codes": list(row.get("reason_codes") or []),
        "severity_rank": row.get("severity_rank"),
        "candidate_spread_s": row.get("candidate_spread"),
        "source": source[:64] if isinstance(source, str) else None,
        "options": [{"kind": option.get("kind"), "label": option.get("label"), "cs": option.get("cs")} for option in row.get("options") or []],
    }
    path = _decisions_path(song)
    try:
        with open(path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        return 500, {"error": f"cannot record decision: {exc}"}
    return 200, {"recorded": path.name}


def _export_song(song, body, report_dir, store=None):
    """Embed the saved .lrc into the song's own audio file (check=true only describes the targets)."""
    if song["read_only"]:
        return 403, {"error": song["read_only_reason"] or "read-only"}
    if set(body) - {"audio", "check"} or not isinstance(body.get("audio", ""), str):
        return 400, {"error": "body must contain audio (and optionally check)"}
    output = song["output"]
    if output is None or not output.is_file():
        return 403, {"error": "lrc-missing"}
    refusal = _encoding_refusal(output)   # the check too: it would offer an export that cannot happen
    if refusal:
        return refusal
    audio_value = song.get("audio_path") or ""
    if not audio_value or not _path_is_file(audio_value):
        return 403, {"error": "找不到這首歌的音檔"}
    targets = lyrics_tag_export.candidates(pathlib.Path(audio_value))
    try:
        if body.get("check"):
            lrc_lines = lyrics_tag_export._line_count(lyrics_tag_export.lrc_text(_strip_marks(_read_lrc(output))[0]))
            return 200, {"targets": [lyrics_tag_export.info(item) for item in targets], "lrc_lines": lrc_lines}
        chosen = next((item for item in targets if item.name == body.get("audio")), None)
        if chosen is None:
            return 400, {"error": "audio is not one of this song's audio files"}
        work_dir = report_dir.parent if report_dir.name.casefold() == "reports" else report_dir
        started = time.monotonic()
        timings = {}
        def publish(**fields):
            if store is not None:
                store.update_export_status(**fields)
        publish(song=song.get("song"), step="snapshot_before", started=started, active=True)
        archive = {}
        try:
            # The reviewer's * marks are review state: the audio tag gets the clean lines (the LRC file itself is archived as it is).
            clean_lrc, marked = _strip_marks(_read_lrc(output))
            result = lyrics_tag_export.export(chosen, clean_lrc, work_dir, timings=timings,
                                              on_step=lambda name: publish(step=name or "archive"))
            if marked:
                result["marks_removed"] = len(marked)
            result["seconds"] = round(time.monotonic() - started, 1)
            step = time.perf_counter()
            publish(step="archive")
            archive = result["archive"] = lyrics_tag_export.archive_lrc(output, work_dir, chosen.name)
            marker = _rereview_path(pathlib.Path(song["report"]))
            cleanup_error = _clear_rereview_marker(marker)
            if cleanup_error is not None:
                _export_log(work_dir, song.get("song"), "marker-cleanup-retry-exhausted", {"marker": str(marker)}, str(cleanup_error), timings, started)
            timings["archive"] = round((time.perf_counter() - step) * 1000)
            result["timings"] = timings
            result["_log"] = (work_dir, song.get("song"), archive)
            return 200, result
        except lyrics_tag_export.ExportError as exc:
            _export_log(work_dir, song.get("song"), "failed", archive, str(exc), timings, started)
            publish(active=False)
            return 422, {"error": str(exc)}
        except Exception as exc:  # a failed backup copy, an unreadable LRC, a broken archive step: logged and answered, not dropped
            _export_log(work_dir, song.get("song"), "failed", archive, f"{type(exc).__name__}: {exc}", timings, started)
            publish(active=False)
            return 500, {"error": f"匯出失敗：{exc}"}
    except lyrics_tag_export.ExportError as exc:
        return 422, {"error": str(exc)}
    except Exception as exc:
        return 500, {"error": f"匯出失敗：{exc}"}


def _export_log(work_dir, song_name, result, archive, error, timings, started):
    """One line per export in <outputs>/export.log: timestamp, song, result, archive path, error, step timings."""
    archive = archive if isinstance(archive, dict) else {}
    where = archive.get("to") or archive.get("error") or archive.get("mode") or ""
    steps = " ".join(f"{key}={value}" for key, value in timings.items())
    fields = [datetime.now().astimezone().isoformat(timespec="seconds"), str(song_name or ""), result, str(where), error, steps]
    line = "\t".join(" ".join(str(field).split()) for field in fields)
    try:
        with open(pathlib.Path(work_dir) / "export.log", "a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
    except OSError:
        pass


_SYNCED_TAG_RE = re.compile(r"^[ \t]*\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]", re.M)


def _rollback_bytes(text):
    """The embedded lyrics as the sibling .lrc: UTF-8 without BOM, LF line endings, one final line break (the export wrote CRLF and no final break)."""
    text = text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
    return (text + "\n").encode("utf-8")


def _park_sidecar(path):
    """Park a review sidecar only after its exact bytes exist in a collision-safe backup."""
    if not path.is_file():
        return None
    data = path.read_bytes()
    target, created = _backup_bytes(path, data)
    try:
        if path.read_bytes() != data:
            raise OSError("sidecar changed while its rollback backup was being created")
        path.unlink()
    except Exception:
        if created:
            target.unlink(missing_ok=True)
        raise
    return target, created


def _rollback_song(song, body, report_dir, store=None):
    """Re-review from scratch: write the audio's embedded (synced) lyrics beside it as the song's .lrc (check=true only describes what would happen).
    An existing .lrc is backed up first (``.pre-rollback-<sha8>.bak``); the old auto baseline and edits log are parked next to the report, so the
    new file is the baseline of a fresh review. The audio file is only read."""
    if set(body) - {"audio", "check"} or not isinstance(body.get("audio", ""), str):
        return 400, {"error": "body must contain audio (and optionally check)"}
    output = song.get("output")
    if output is None:
        return 403, {"error": "這首歌的報告沒有指定 LRC 輸出位置，無法寫回", "code": "no_output_path"}
    audio_value = song.get("audio_path") or ""
    if not audio_value or not _path_is_file(audio_value):
        return 403, {"error": "找不到這首歌的音檔", "code": "audio_missing"}
    targets = lyrics_tag_export.candidates(pathlib.Path(audio_value))
    if body.get("audio"):
        targets = [item for item in targets if item.name == body["audio"]]
        if not targets:
            return 400, {"error": "audio is not one of this song's audio files"}
    chosen = text = None
    for item in targets:
        try:
            found = lyrics_tag_export.read_lyrics(item)
        except (lyrics_tag_export.ExportError, OSError):
            continue
        if found and found.strip():
            chosen, text = item, found
            break
    if chosen is None:
        return 422, {"error": "音檔裡沒有內嵌歌詞，沒有寫入任何東西（no embedded lyrics; nothing was written）", "code": "no_embedded_lyrics"}
    if not _SYNCED_TAG_RE.search(text):
        return 422, {"error": "音檔內嵌的是沒有時間標籤的歌詞，不能當 LRC 重審，沒有寫入任何東西（embedded lyrics have no timestamps; nothing was written）", "code": "embedded_not_synced"}
    data = _rollback_bytes(text)
    try:
        existing = output.read_bytes() if output.is_file() else None
    except OSError as exc:
        return 500, {"error": f"無法讀取現有的 LRC：{exc}"}
    lines = lyrics_tag_export._line_count(text)
    if body.get("check"):
        return 200, {"audio": chosen.name, "lines": lines, "lrc_exists": existing is not None, "lrc_name": output.name, "unchanged": existing == data}
    work_dir = report_dir.parent if report_dir.name.casefold() == "reports" else report_dir
    started = time.monotonic()
    timings = {}
    archive = {"mode": "rollback", "to": str(output)}
    marker = _rereview_path(pathlib.Path(song["report"]))
    identity = _rereview_identity(audio_value, pathlib.Path(song["report"]).parent)
    marker_data = {"reason": "embedded-lyrics-rollback", "created": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                   "audio_path_relative": identity[0] if identity else str(audio_value), "report_key": list(identity[1]) if identity else []}
    changes_started = False
    try:
        marker_original = marker.read_bytes() if marker.is_file() else None
        marker_stage = _stage_bytes(marker, (json.dumps(marker_data, ensure_ascii=False) + "\n").encode("utf-8"))
        output_stage = _stage_bytes(output, data) if existing != data else None
        backup = None
        backup_created = False
        parked = []
        try:
            changes_started = True
            if existing is not None and existing != data:
                backup, backup_created = _backup_bytes(output, existing)
                archive["backup"] = str(backup)
            os.replace(marker_stage, marker)
            marker_stage = None
            if output_stage is not None:
                os.replace(output_stage, output)
                output_stage = None
            for sidecar in review_artifact_paths(pathlib.Path(song["report"])):
                if not sidecar.is_file():
                    continue
                parked_result = _park_sidecar(sidecar)
                if parked_result is not None:
                    target, target_created = parked_result
                    parked.append((sidecar, target, target_created))
        except Exception:
            restored = True
            for sidecar, target, target_created in reversed(parked):
                try:
                    if target_created:
                        os.replace(target, sidecar)
                    else:
                        sidecar_stage = _stage_bytes(sidecar, target.read_bytes())
                        os.replace(sidecar_stage, sidecar)
                except OSError:
                    restored = False
            try:
                if existing is None:
                    output.unlink(missing_ok=True)
                elif output.read_bytes() != existing and not _restore_lrc(output, existing):
                    restored = False
                if marker_original is None:
                    marker.unlink(missing_ok=True)
                elif marker.read_bytes() != marker_original:
                    marker_restore = _stage_bytes(marker, marker_original)
                    os.replace(marker_restore, marker)
            except OSError:
                restored = False
            if backup_created:
                try:
                    backup.unlink(missing_ok=True)
                except OSError:
                    restored = False
            if output_stage is not None:
                output_stage.unlink(missing_ok=True)
            if marker_stage is not None:
                marker_stage.unlink(missing_ok=True)
            raise RuntimeError("rollback restored all files; nothing changed") if restored else RuntimeError("rollback recovery incomplete; inspect the affected files")
    except Exception as exc:
        for stage in (locals().get("marker_stage"), locals().get("output_stage")):
            if stage is not None:
                stage.unlink(missing_ok=True)
        message = f"rollback failed: {exc}" if changes_started else f"rollback failed; nothing changed: {exc}"
        _export_log(work_dir, song.get("song"), "rollback-failed", archive, f"{type(exc).__name__}: {exc}", timings, started)
        return 500, {"error": message}
    timings["write"] = round((time.monotonic() - started) * 1000)
    result = {"audio": chosen.name, "lines": lines, "unchanged": existing == data, "lrc_name": output.name, "backup": pathlib.Path(archive["backup"]).name if archive.get("backup") else None,
              "parked": [target.name for _sidecar, target, _created in parked], "timings": timings, "_log": (work_dir, song.get("song"), archive)}
    return 200, result


def _free_slot(cs, prev, nxt, neighbours, limit):
    """Nearest free time for a line whose time equals a neighbour's: between its neighbours when there is room (order kept),
    otherwise just beyond the farther neighbour, away from the nearer one."""
    toward_up = cs == prev
    low, high = (prev if prev is not None else 0), (nxt if nxt is not None else limit + 1)
    room = [value for value in range(max(low, 0) + 1, min(high, limit + 1)) if value not in neighbours]
    if room:
        return min(room, key=lambda value: (abs(value - cs), 0 if (value > cs) == toward_up else 1))
    far = next((value for value in (prev, nxt) if value is not None and value != cs), cs)
    down = far < cs or (far == cs and not toward_up)
    for direction in (down, not down):
        value = far - 1 if direction else far + 1
        while 1 <= value <= limit and value in neighbours:
            value += -1 if direction else 1
        if 1 <= value <= limit:
            return value
    return cs


def _cs_limit(report_data, lines):
    """Latest time a save may set: the audio length plus one second (100 minutes without one), never below the file's own last tag plus one second."""
    duration = _number(report_data.get("duration_seconds")) or 0
    limit = int(duration * 100 + 100) if duration > 0 else 600000
    tags = [_line_tag(_strip_line_marks(line)) for line in lines]
    return max([limit] + [tag + 100 for tag in tags if tag is not None])


def _save_song(song, body):
    if song["read_only"]:
        return 403, {"error": song["read_only_reason"] or "read-only"}
    if not {"base_sha256", "edits"} <= set(body) <= {"base_sha256", "edits", "deletes"} or not isinstance(body.get("edits"), list)             or not isinstance(body.get("base_sha256"), str) or not isinstance(body.get("deletes", []), list):
        return 400, {"error": "body must contain base_sha256 and edits (and optionally deletes)"}
    output = song["output"]
    if output is None or not output.is_file():
        return 403, {"error": "lrc-missing"}
    refusal = _encoding_refusal(output)
    if refusal:
        return refusal
    try:
        current = _read_lrc(output)
    except LrcDecodeError:
        return 403, {"error": "lrc-undecodable"}
    if _sha256_bytes(current) != body["base_sha256"]:
        return 409, {"error": "stale base_sha256"}
    mapping, _links, model, mapping_reason, _manual, _manual_reason = _resolve_entries(
        pathlib.Path(song["report"]), song["report_data"], output, current
    )
    _bom, _trailing, lines = _split_lrc(current)
    if mapping_reason:
        return 403, {"error": mapping_reason}
    limit = _cs_limit(song["report_data"], lines)
    requested = []
    seen = set()
    for edit in body["edits"]:
        if not isinstance(edit, dict) or not {"entry", "cs", "source", "nudge_cs"} <= set(edit) <= {"entry", "cs", "source", "nudge_cs", "line_key"}:
            return 400, {"error": "invalid edit"}
        try:
            entry, cs, nudge = int(edit["entry"]), int(edit["cs"]), int(edit["nudge_cs"])
        except (TypeError, ValueError):
            return 400, {"error": "invalid edit"}
        if entry in seen or entry < 1 or entry > len(mapping) or not isinstance(edit["source"], str) or len(edit["source"]) > 64:
            return 400, {"error": "invalid edit"}
        if "line_key" in edit and not isinstance(edit["line_key"], str):
            return 400, {"error": "invalid edit"}
        if cs < 0 or cs > limit:
            return 400, {"error": "timestamp out of range"}
        if "line_key" in edit and edit["line_key"] != _line_key(lines, mapping[entry - 1]):
            return 422, {"error": f"第 {entry} 句對應的句子已變動（檔案在別處被改過），未儲存", "entry": entry}
        seen.add(entry)
        requested.append({"entry": entry, "cs": cs, "source": edit["source"], "nudge_cs": nudge})
    deleted = {}
    for item in body.get("deletes", []):
        if not isinstance(item, dict) or set(item) != {"entry", "line_key"} or not isinstance(item["line_key"], str):
            return 400, {"error": "invalid delete"}
        try:
            entry = int(item["entry"])
        except (TypeError, ValueError):
            return 400, {"error": "invalid delete"}
        if entry in deleted or entry < 1 or entry > len(mapping):
            return 400, {"error": "invalid delete"}
        if entry in seen:
            return 400, {"error": f"第 {entry} 句同時要修改時間和刪除，未儲存"}
        if item["line_key"] != _line_key(lines, mapping[entry - 1]):
            return 422, {"error": f"第 {entry} 句對應的句子已變動（檔案在別處被改過），未刪除", "entry": entry}
        deleted[entry] = item["line_key"]
    removed_indexes = {index for entry in deleted for index in mapping[entry - 1]}
    if deleted and len(deleted) >= len(mapping):   # the title card is not a sentence: at least one entry must stay
        return 400, {"error": "不能刪光所有句子"}
    final = {}
    for position in range(len(mapping)):
        final[position + 1] = _line_tag(_strip_line_marks(lines[mapping[position][0]]))
    before = dict(final)
    adjusted = []
    # A save must never give a line the neighbour's time: in LRC mode the groups would merge, in report mode a later delete
    # drops the song back to LRC mode and merges them. Every requested value is applied first, so a neighbour in the same
    # save counts at its new time.
    for edit in requested:
        edit["asked"] = edit["cs"]
        edit["cs"] = max(edit["cs"], 1)
        final[edit["entry"]] = edit["cs"]
    for edit in sorted(requested, key=lambda item: item["entry"]):
        entry = edit["entry"]
        cs = edit["cs"]
        # A line being deleted in this save is not a neighbour.
        prev_entry, next_entry = entry - 1, entry + 1
        while prev_entry in deleted:
            prev_entry -= 1
        while next_entry in deleted:
            next_entry += 1
        prev, nxt = final.get(prev_entry), final.get(next_entry)
        neighbours = {value for value in (prev, nxt) if value is not None}
        if cs in neighbours and not (model != "lrc" and cs == before[entry]):   # report mode keeps the aligner's own shared times
            found = _free_slot(cs, prev, nxt, neighbours, limit)
            item = {"entry": entry, "requested_cs": edit["asked"], "cs": found}
            cs = found
            adjusted.append(item)
        elif cs != edit["asked"]:
            item = {"entry": entry, "requested_cs": edit["asked"], "cs": cs}
            adjusted.append(item)
        else:
            item = None
        if item is not None and ((prev is not None and cs < prev) or (nxt is not None and cs > nxt)):
            item["crossed"] = True
        final[entry] = cs
        edit["cs"] = cs
        edit.pop("asked", None)
    if deleted:
        # Two survivors that end up on neighbouring lines with one timestamp would be read back as a single entry.
        survivors = [position for position in range(1, len(mapping) + 1) if position not in deleted]
        for first, second in zip(survivors, survivors[1:]):
            if second == first + 1:
                continue
            if all(index in removed_indexes for index in range(mapping[first - 1][-1] + 1, mapping[second - 1][0])) and final[first] == final[second]:
                return 422, {"error": "刪除後前後兩句時間相同會被合併，請先調整其中一句時間", "entry": second}
    edits = [
        {**edit, "before_cs": before[edit["entry"]]}
        for edit in sorted(requested, key=lambda item: item["entry"]) if edit["cs"] != before[edit["entry"]]
    ]
    if not edits and not deleted:
        unchanged = _song_payload(pathlib.Path(song["report"]), song["report_data"], song.get("anchor"))
        if adjusted:
            unchanged["adjusted_cs"] = adjusted
        return 200, unchanged
    auto = song["auto"]
    edits_path = song["edits"]
    auto_bytes = _read_lrc_or(auto, current)
    bom, trailing, lines = _split_lrc(current)
    for edit in edits:
        tag = _format_tag(edit["cs"])
        for line_index in mapping[edit["entry"] - 1]:
            # A line fixed here is resolved, so its * mark goes (the leading one, and a closing one only next to a leading
            # one); every other byte of the lyric, including stars that are lyric text, stays as it is.
            line = _strip_line_marks(lines[line_index])
            found = _MARKED_TAG_RE.match(line)
            lines[line_index] = found.group(1) + tag + line[found.end():]
    original_lines = list(lines)
    if removed_indexes:
        lines = [line for index, line in enumerate(lines) if index not in removed_indexes]
    updated = _join_lrc(bom, trailing, lines)
    after_sha = _sha256_bytes(updated)
    payload = _read_log(edits_path) or {
        "schema": 1, "report": pathlib.Path(song["report"]).name,
        "lrc_name": output.name, "auto_lrc_sha256": _sha256_bytes(auto_bytes), "edits": []
    }
    payload.setdefault("schema", 1)
    payload.setdefault("auto_lrc_sha256", _sha256_bytes(auto_bytes))
    payload.setdefault("edits", [])
    payload["report"] = pathlib.Path(song["report"]).name
    payload["lrc_name"] = output.name
    auto_lines = _split_lrc(_strip_marks(auto_bytes)[0])[2]
    if len(auto_lines) != len(original_lines):
        auto_lines = []

    def auto_time(entry):
        index = mapping[entry - 1][0]
        return _line_tag(auto_lines[index]) if index < len(auto_lines) else None

    payload["edits"].extend({
        "utc": datetime.now(timezone.utc).isoformat(),
        "entry": item["entry"], "auto_cs": auto_time(item["entry"]),
        "before_cs": item["before_cs"], "after_cs": item["cs"], "source": item["source"],
        "nudge_cs": item["nudge_cs"], "lrc_sha256_after": after_sha
    } for item in edits)
    if deleted:
        utc = datetime.now(timezone.utc).isoformat()
        payload.setdefault("deleted_lines", [])
        payload["deleted_lines"].extend({
            "utc": utc, "entry": entry, "line_key": deleted[entry], "cs": before[entry],
            "lines": [original_lines[index].decode("utf-8", "replace") for index in mapping[entry - 1]],
            "source": "review-page-delete", "lrc_sha256_after": after_sha
        } for entry in sorted(deleted))
    payload["last_lrc_sha256"] = after_sha

    output_stage = None
    auto_stage = None
    log_stage = None
    auto_published = False
    try:
        output_stage = _stage_bytes(output, updated)
        if not auto.is_file():
            auto_stage = _stage_bytes(auto, current)
        log_stage = _stage_bytes(
            edits_path,
            (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )
    except Exception:
        for stage_path in (output_stage, auto_stage, log_stage):
            if stage_path is not None:
                stage_path.unlink(missing_ok=True)
        return 500, {"error": "cannot prepare review save"}

    if auto_stage is not None:
        try:
            os.replace(auto_stage, auto)
            auto_published = True
            auto_stage = None
        except Exception:
            auto_stage.unlink(missing_ok=True)
            log_stage.unlink(missing_ok=True)
            output_stage.unlink(missing_ok=True)
            return 500, {"error": "cannot create review baseline"}

    try:
        _backup_original_lrc(output)
    except OSError:
        output_stage.unlink(missing_ok=True)
        log_stage.unlink(missing_ok=True)
        if auto_published:
            auto.unlink(missing_ok=True)
        return 500, {"error": "cannot back up the original LRC"}
    replaced = False
    for attempt in range(3):
        try:
            os.replace(output_stage, output)
            replaced = True
            break
        except PermissionError:
            if attempt < 2:
                threading.Event().wait(0.2)
        except OSError:
            output_stage.unlink(missing_ok=True)
            log_stage.unlink(missing_ok=True)
            if auto_published:
                auto.unlink(missing_ok=True)
            return 500, {"error": "cannot publish LRC"}
    if not replaced:
        output_stage.unlink(missing_ok=True)
        log_stage.unlink(missing_ok=True)
        if auto_published:
            auto.unlink(missing_ok=True)
        return 423, {"error": "LRC 檔案被其他程式鎖住（請關閉播放器）再按儲存 (LRC file is locked; close the player, then Save again)"}
    try:
        os.replace(log_stage, edits_path)
    except OSError:
        log_stage.unlink(missing_ok=True)
        if not deleted:
            return 500, {"error": "LRC saved, edit log not written", "lrc_saved": True}
        # A delete must leave the LRC and its record in one state: put the pre-save bytes back.
        if _restore_lrc(output, current):
            if auto_published:
                auto.unlink(missing_ok=True)   # the first save made this baseline; without the log it would flip the song's entry model
            return 500, {"error": "未儲存：刪除紀錄寫入失敗，LRC 已還原（nothing was saved；改動仍在草稿中，請再按儲存）", "lrc_saved": False}
        records = [{"entry": entry, "line_key": deleted[entry], "cs": before[entry],
                    "lines": [original_lines[index].decode("utf-8", "replace") for index in mapping[entry - 1]]}
                   for entry in sorted(deleted)]
        fallback = _write_deleted_fallback(edits_path, output.name, records)
        where = fallback.name if fallback else "（備援檔也寫入失敗，請從此回應複製）"
        return 500, {
            "error": "LRC 已儲存但刪除紀錄與還原都失敗；被刪句子的文字見備援檔 " + where + (
                "，內容：" + " / ".join(" | ".join(item["lines"]) for item in records)),
            "lrc_saved": True, "deleted_lines": records,
            "fallback_file": str(fallback) if fallback else None,
        }
    if deleted:
        # The rows after a delete can group differently (equal-time neighbours merge in LRC mode): follow each survivor by its line index.
        firsts = [int(str(row["line_key"]).split(":", 1)[0]) for row in
                  _song_payload(pathlib.Path(song["report"]), song["report_data"], song.get("anchor")).get("rows") or []]
        removed_sorted = sorted(removed_indexes)
        entry_map = {}
        taken = set()
        for position, group in enumerate(mapping, start=1):
            target = group[0] - sum(1 for index in removed_sorted if index < group[0])
            new_entry = sum(1 for first in firsts if first <= target)
            if position in deleted or not new_entry or new_entry in taken:
                entry_map[position] = None
            else:
                entry_map[position] = new_entry
                taken.add(new_entry)
        _rebind_harmony(song, (_sha256_bytes(current), _sha256_bytes(auto_bytes)), (after_sha, _sha256_bytes(auto_bytes)),
                        len(mapping), len(firsts), entry_map)
    key_map = None
    if deleted:
        # Every line below a deleted one moves up and the line_key carries the line index: old key -> new key (null = deleted),
        # so the page can carry its 已確認 marks and drafts across the save.
        removed_sorted = sorted(removed_indexes)
        key_map = {}
        for position, group in enumerate(mapping, start=1):
            old_key = _line_key(original_lines, group)
            shift = sum(1 for index in removed_sorted if index < group[0])
            key_map[old_key] = None if position in deleted else f"{group[0] - shift}:{old_key.split(':', 1)[1]}"
    _record_rebind(song, _sha256_bytes(current), after_sha, key_map)   # before the payload, so the returned rows bind the phone flags to the new file
    result = _song_payload(pathlib.Path(song["report"]), song["report_data"], song.get("anchor"))
    if adjusted:
        result["adjusted_cs"] = adjusted
    if key_map is not None:
        result["line_key_map"] = key_map
    return 200, result


_MARKED_LINE_RE = re.compile(r"^(\*+[ \t]*)?(\[\d{2,}:\d{2}\.\d{2}\])(.*)$", re.S)


def _header_lines(lines):
    """``(line index, text)`` of every ID tag line ([ti:] [ar:] [al:] ...) that is UTF-8 text."""
    found = []
    for index, line in enumerate(lines):
        if _HEADER_RE.match(line):
            try:
                found.append((index, line.decode("utf-8").rstrip("\r")))
            except UnicodeDecodeError:
                continue
    return found


def _convert_header_lines(lines, indexes):
    """s2tw the text between the colon and the closing ``]`` of each listed ID tag line; the tag name, the bracket and the line ending keep their bytes."""
    changed = 0
    for index in indexes:
        if not _HEADER_RE.match(lines[index]):
            continue
        try:
            text = lines[index].decode("utf-8")
        except UnicodeDecodeError:
            continue
        ending = "\r" if text.endswith("\r") else ""
        match = zh_traditional.HEADER_TEXT_RE.match(text[:len(text) - len(ending)])
        after = zh_traditional.convert_line(match.group(2)) if match else None
        if after is not None:
            lines[index] = (match.group(1) + after + match.group(3) + ending).encode("utf-8")
            changed += 1
    return changed


def _convert_lines(lines, indexes):
    """Replace only the lyric text of ``lines[i]`` for each index with its s2tw form; tags, marks and every other line keep their bytes."""
    changed = 0
    for index in indexes:
        try:
            text = lines[index].decode("utf-8")
        except UnicodeDecodeError:
            continue
        match = _MARKED_LINE_RE.match(text)
        after = zh_traditional.convert_line(match.group(3)) if match else None
        if after is not None:
            lines[index] = ((match.group(1) or "") + match.group(2) + after).encode("utf-8")
            changed += 1
    return changed


def _convert_song(song, body):
    """POST /api/song/N/convert: s2tw the lyric text of the listed entries (all their lines) and of the listed single lines ``[entry, sub]``, nothing else.

    Shares the save path's guards (read-only, base_sha256, entry mapping) and its publish pattern. Under a review
    log the 自動 baseline gets the same text so the song is not seen as hand-edited, and the log hash follows.
    """
    if song["read_only"]:
        return 403, {"error": song["read_only_reason"] or "read-only"}
    if not {"base_sha256", "entries"} <= set(body) <= {"base_sha256", "entries", "headers", "lines"} or not isinstance(body["base_sha256"], str) \
            or not isinstance(body["entries"], list) or not isinstance(body.get("headers", []), list) or not isinstance(body.get("lines", []), list):
        return 400, {"error": "body must contain base_sha256 and entries (and optionally headers, lines)"}
    if zh_traditional.converter() is None:
        return 503, {"error": "OpenCC 不可用，無法轉換"}
    output = song["output"]
    if output is None or not output.is_file():
        return 403, {"error": "lrc-missing"}
    refusal = _encoding_refusal(output)
    if refusal:
        return refusal
    try:
        current = _read_lrc(output)
    except LrcDecodeError:
        return 403, {"error": "lrc-undecodable"}
    if _sha256_bytes(current) != body["base_sha256"]:
        return 409, {"error": "stale base_sha256"}
    mapping, _links, _model, mapping_reason, _manual, _manual_reason = _resolve_entries(
        pathlib.Path(song["report"]), song["report_data"], output, current
    )
    if mapping_reason:
        return 403, {"error": mapping_reason}
    entries = []
    for item in body["entries"]:
        if isinstance(item, bool) or not isinstance(item, int) or item < 1 or item > len(mapping) or item in entries:
            return 400, {"error": "invalid entries"}
        entries.append(item)
    indexes = [index for entry in entries for index in mapping[entry - 1]]
    line_refs = []
    for item in body.get("lines", []):
        if not isinstance(item, list) or len(item) != 2 or any(isinstance(part, bool) or not isinstance(part, int) for part in item):
            return 400, {"error": "invalid lines"}
        entry, sub = item
        if entry < 1 or entry > len(mapping) or sub < 0 or sub >= len(mapping[entry - 1]) or item in line_refs:
            return 400, {"error": "invalid lines"}
        line_refs.append(item)
        if mapping[entry - 1][sub] not in indexes:
            indexes.append(mapping[entry - 1][sub])
    bom, trailing, lines = _split_lrc(current)
    header_indexes = []
    for item in body.get("headers", []):
        if isinstance(item, bool) or not isinstance(item, int) or item < 0 or item >= len(lines) or item in header_indexes or not _HEADER_RE.match(lines[item]):
            return 400, {"error": "invalid headers"}
        header_indexes.append(item)
    original_lines = list(lines)
    converted = _convert_lines(lines, indexes) + _convert_header_lines(lines, header_indexes)
    if not converted:
        result = _song_payload(pathlib.Path(song["report"]), song["report_data"], song.get("anchor"))
        result["converted"] = 0
        return 200, result
    updated = _join_lrc(bom, trailing, lines)
    auto, edits_path = song["auto"], song["edits"]
    auto_updated = log_updated = None
    if auto.is_file() and edits_path.is_file():
        auto_raw = _read_lrc_or(auto, current)
        a_bom, a_trailing, auto_lines = _split_lrc(auto_raw)
        if len(auto_lines) == len(lines):
            _convert_lines(auto_lines, indexes)
            _convert_header_lines(auto_lines, header_indexes)
            auto_updated = _join_lrc(a_bom, a_trailing, auto_lines)
            log = _read_log(edits_path)
            if log is not None:
                log["auto_lrc_sha256"] = _sha256_bytes(auto_updated)
                log["last_lrc_sha256"] = _sha256_bytes(updated)
                log.setdefault("text_conversions", []).append({
                    "utc": datetime.now(timezone.utc).isoformat(), "kind": "s2tw", "entries": entries, "lines": line_refs, "headers": header_indexes,
                    "lrc_sha256_after": _sha256_bytes(updated),
                })
                log_updated = (json.dumps(log, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    stages = []
    try:
        _backup_original_lrc(output)   # a legacy-encoded original keeps its own bytes
        backup = output.with_name(output.name + ".pre-s2tw-" + _sha256_bytes(current)[:8] + ".bak")
        if not backup.exists():
            stage = _stage_bytes(backup, current)
            stages.append(stage)
            os.replace(stage, backup)
        output_stage = _stage_bytes(output, updated)
        stages.append(output_stage)
        auto_stage = _stage_bytes(auto, auto_updated) if auto_updated is not None else None
        stages.append(auto_stage)
        log_stage = _stage_bytes(edits_path, log_updated) if log_updated is not None else None
        stages.append(log_stage)
    except OSError:
        for stage in stages:
            if stage is not None:
                stage.unlink(missing_ok=True)
        return 500, {"error": "cannot prepare the conversion"}
    replaced = False
    for attempt in range(3):
        try:
            os.replace(output_stage, output)
            replaced = True
            break
        except PermissionError:
            if attempt < 2:
                threading.Event().wait(0.2)
        except OSError:
            break
    if not replaced:
        for stage in (output_stage, auto_stage, log_stage):
            if stage is not None:
                stage.unlink(missing_ok=True)
        return 423, {"error": "LRC 檔案被其他程式鎖住或無法寫入，未轉換 (LRC file is locked; nothing was converted)"}
    try:
        if auto_stage is not None:
            os.replace(auto_stage, auto)
            auto_stage = None
        if log_stage is not None:
            os.replace(log_stage, edits_path)
            log_stage = None
    except OSError:
        for stage in (auto_stage, log_stage):
            if stage is not None:
                stage.unlink(missing_ok=True)
        _restore_lrc(output, current)
        if auto_updated is not None:
            _restore_lrc(auto, auto_raw)
        return 500, {"error": "未轉換：審查紀錄寫入失敗，LRC 已還原 (nothing was converted)"}
    old_reference = _sha256_bytes(auto_raw) if auto_updated is not None else _sha256_bytes(_read_lrc_or(auto, current))
    new_reference = _sha256_bytes(auto_updated) if auto_updated is not None else (
        old_reference if auto.is_file() else _sha256_bytes(updated))
    _rebind_harmony(song, (_sha256_bytes(current), old_reference), (_sha256_bytes(updated), new_reference), len(mapping), len(mapping))
    # A converted row's line_key hash follows its text: old key -> new key, so the page can carry its 已確認 marks across.
    key_map = {
        _line_key(original_lines, group): _line_key(lines, group)
        for group in mapping if _line_key(original_lines, group) != _line_key(lines, group)
    }
    _record_rebind(song, _sha256_bytes(current), _sha256_bytes(updated), key_map)
    result = _song_payload(pathlib.Path(song["report"]), song["report_data"], song.get("anchor"))
    result["converted"] = converted
    result["line_key_map"] = key_map
    return 200, result


# ---------------------------------------------------------------------------
# Import panel: find lyrics beside a FLAC, write pasted lyrics, run alignment
# jobs through align-lrc.ps1 and expose their state. Alignment itself is not
# touched; this is the same command a drag onto Align LRC.bat would run.

_LYRIC_SUFFIXES = (".lyrics.lrc", ".lyrics.txt", ".txt", ".lyrics")  # same order as auto_lrc.find_lyrics


def _find_lyrics(audio):
    audio = pathlib.Path(audio)
    for suffix in _LYRIC_SUFFIXES:
        candidate = audio.with_name(audio.stem + suffix)
        if candidate.is_file():
            return candidate
    return None


def _sibling_audio(lyric_base):
    """First existing audio file named ``lyric_base`` + a supported extension."""
    return next((lyric_base.with_name(lyric_base.name + ext) for ext in runtime_paths.AUDIO_EXTENSIONS
                 if lyric_base.with_name(lyric_base.name + ext).is_file()), None)


def _expand_audio(paths):
    """Expand folders to their top-level audio files; keep audio files; drop the rest."""
    audios, skipped = [], []
    seen = set()
    for raw in paths or []:
        if not isinstance(raw, str) or not raw.strip():
            continue
        path = pathlib.Path(raw.strip().strip('"')).expanduser()
        if path.is_dir():
            found = sorted((c for c in path.iterdir() if c.is_file() and runtime_paths.is_audio_file(c)),
                           key=lambda c: c.name.casefold())
            if not found:
                skipped.append({"path": str(path), "reason": "no-flac-in-folder"})
        elif path.is_file() and runtime_paths.is_audio_file(path):
            found = [path]
        elif path.is_file():
            # A dropped lyric file stands for the audio beside it.
            sibling = next((s for s in (_sibling_audio(path.with_name(path.name[: -len(sfx)])) for sfx in _LYRIC_SUFFIXES
                                        if path.name.casefold().endswith(sfx)) if s), None)
            if sibling is None and path.suffix.casefold() == ".lrc":
                sibling = _sibling_audio(path.with_name(path.stem))
            found = [sibling] if sibling else []
            if not found:
                skipped.append({"path": str(path), "reason": "not-a-flac"})
        else:
            found = []
            skipped.append({"path": str(path), "reason": "not-found"})
        for audio in found:
            key = str(audio.resolve()).casefold()
            if key not in seen:
                seen.add(key)
                audios.append(audio)
    return audios, skipped


def _inspect_imports(paths):
    audios, skipped = _expand_audio(paths)
    items = []
    for audio in audios:
        lyrics = _find_lyrics(audio)
        items.append({
            "audio": str(audio),
            "name": audio.stem,
            "lyrics": str(lyrics) if lyrics else None,
            "existing_lrc": audio.with_suffix(".lrc").is_file(),
        })
    return {"items": items, "skipped": skipped}


def _os_error_reason(exc, path=None):
    """A short Chinese reason for an OSError the review page shows (the system's own text can be English).

    Windows raises PermissionError (not IsADirectoryError) when a folder is opened as a file, so the path is checked first.
    The fallback shows the operating system's own text as it is, so its language is whatever Windows uses (it can be
    English); that is by design, and the error codes known to reach the page are all mapped to Chinese above it.
    """
    if path is not None and os.path.isdir(path):
        return "這是資料夾，不是檔案"
    if isinstance(exc, FileNotFoundError):
        return "檔案不存在"
    if isinstance(exc, PermissionError):
        return "沒有權限"
    if isinstance(exc, IsADirectoryError):  # only POSIX raises this
        return "這是資料夾，不是檔案"
    import errno
    known = {errno.EINVAL: "路徑格式不正確", errno.ENAMETOOLONG: "路徑太長", errno.ENOSPC: "磁碟空間不足"}
    if exc.errno in known:
        return known[exc.errno]
    detail = exc.strerror.strip().rstrip("。.．").rstrip() if isinstance(exc.strerror, str) else ""  # a Chinese Windows message already ends with 。
    return "系統回報：" + detail if detail else "系統回報錯誤"


def _write_lyrics(audio, text=None, source=None):
    """Save pasted lyrics (or copy a chosen lyric file) as <song>.lyrics.txt beside the FLAC."""
    import text_encoding
    audio = pathlib.Path(audio)
    if not audio.is_file() or not runtime_paths.is_audio_file(audio):
        return 400, {"error": "找不到這個音檔，沒有儲存歌詞。"}
    if _find_lyrics(audio) is not None:
        return 409, {"error": "這首歌已經有歌詞檔了，沒有覆蓋它。", "lyrics": str(_find_lyrics(audio))}
    if source and not isinstance(source, str):
        return 400, {"error": "歌詞檔的路徑不是文字，沒有儲存歌詞。"}
    if isinstance(source, str) and not source.strip():
        source = None
    if source:
        try:
            text = read_lyric_text(source)[0]
        except text_encoding.LyricEncodingError as exc:
            return 400, {"error": str(exc)}
        except OSError as exc:
            return 400, {"error": f"讀不到歌詞檔 {source}（{_os_error_reason(exc, source)}）。"}
        except ValueError:
            return 400, {"error": "讀不到歌詞檔（路徑裡有不能用的字元）。"}
    if not isinstance(text, str) or not text.strip():
        return 400, {"error": "歌詞是空的，沒有儲存。"}
    target = audio.with_name(audio.stem + ".lyrics.txt")
    try:
        with open(target, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text.replace("\r\n", "\n").rstrip("\n") + "\n")
    except OSError as exc:
        return 500, {"error": f"歌詞寫不進去（{_os_error_reason(exc, target)}）。"}
    return 200, {"lyrics": str(target)}


_PICK_SCRIPT = r"""
import json, sys
try:
    import tkinter
    from tkinter import filedialog
except Exception as exc:
    print(json.dumps({"error": "no-tkinter", "detail": str(exc)})); sys.exit(0)
kind = sys.argv[1]
root = tkinter.Tk(); root.withdraw(); root.attributes("-topmost", True)
if kind == "folder":
    picked = filedialog.askdirectory(title="選擇含 FLAC 的資料夾")
    paths = [picked] if picked else []
elif kind == "lyrics":
    paths = list(filedialog.askopenfilenames(title="選擇歌詞", filetypes=[("Lyrics", "*.txt *.lrc"), ("All", "*.*")]))
else:
    paths = list(filedialog.askopenfilenames(title="選擇音檔", filetypes=[("Audio", "*.flac *.m4a"), ("All", "*.*")]))
root.destroy()
print(json.dumps({"paths": paths}))
"""


def _pick_paths(kind):
    """Open the native file dialog on this PC and return the chosen paths."""
    try:
        result = subprocess.run([sys.executable, "-c", _PICK_SCRIPT, kind], capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=600)
        payload = json.loads(result.stdout.strip().splitlines()[-1]) if result.stdout.strip() else {}
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return 501, {"error": "dialog-unavailable", "detail": str(exc)}
    if payload.get("error"):
        return 501, {"error": "dialog-unavailable", "detail": payload.get("detail", payload["error"])}
    return 200, {"paths": payload.get("paths", [])}


def _align_command(audio, overwrite, report_dir):
    """The command a drag onto Align LRC.bat would run for one FLAC."""
    wrapper = runtime_paths.project_root() / "align-lrc.ps1"
    command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(wrapper),
               "-Paths", str(audio), "-ReportDirectory", str(report_dir)]
    if overwrite:
        command.append("-Overwrite")
    return command


_STAGE_RE = re.compile(r"^(LRC tools:.*|\[\d+/\d+\].*|.*reviewer.*)$", re.IGNORECASE)


def _stage_of(line):
    line = line.strip()
    if not line or not _STAGE_RE.match(line):
        return None
    return line[:120]


def _failure_reason(log_path, exit_code):
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    for line in reversed(lines):
        if line.strip().upper().startswith("ERROR"):
            return line.strip()[:300]
    return f"exit {exit_code}"


def _jobs_dir(report_dir):
    report_dir = pathlib.Path(report_dir)
    if report_dir.name.casefold() == "reports":
        return report_dir.parent / "jobs"
    return report_dir / "_jobs"


def _kill_process_tree(proc):
    """Stop the alignment powershell and everything under it (venv stub, real python)."""
    if os.name == "nt" and proc.poll() is None:
        taskkill = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "taskkill.exe")
        try:
            result = subprocess.run([taskkill, "/PID", str(proc.pid), "/T", "/F"], capture_output=True,
                                    timeout=15, creationflags=0x08000000)
            if result.returncode == 0:
                return
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        proc.terminate()
    except OSError:
        pass


class JobRunner:
    """Runs alignment jobs one song at a time and remembers their state on disk."""

    def __init__(self, store, report_dir):
        self.store = store
        self.report_dir = pathlib.Path(report_dir)
        self.jobs_dir = _jobs_dir(self.report_dir)
        self.lock = threading.RLock()
        self.jobs = []
        self.current = None  # (job id, item index, Popen)
        self.cancelled = set()
        self._worker = None
        self._load_saved()

    # -- persistence -------------------------------------------------------
    def _load_saved(self):
        try:
            files = sorted(self.jobs_dir.glob("*.json"))
        except OSError:
            files = []
        for path in files[-20:]:
            try:
                job = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if isinstance(job, dict) and isinstance(job.get("items"), list):
                for item in job["items"]:
                    if item.get("status") in ("queued", "running"):
                        item["status"] = "interrupted"  # the server was restarted; nothing auto-resumes
                        item["error"] = "server restarted"
                self.jobs.append(job)

    def _save(self, job):
        try:
            self.jobs_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.jobs_dir / (job["id"] + ".json.tmp")
            tmp.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self.jobs_dir / (job["id"] + ".json"))
        except OSError:
            pass

    # -- public ------------------------------------------------------------
    def snapshot(self):
        with self.lock:
            return json.loads(json.dumps(self.jobs))

    def queued_audio(self):
        with self.lock:
            return {item["audio"].casefold() for job in self.jobs for item in job["items"] if item["status"] in ("queued", "running")}

    def enqueue(self, items):
        prepared, rejected = [], []
        busy = self.queued_audio()
        for raw in items or []:
            if not isinstance(raw, dict):
                continue
            audio = pathlib.Path(str(raw.get("audio", ""))).expanduser()
            if not audio.is_file() or not runtime_paths.is_audio_file(audio):
                rejected.append({"audio": str(audio), "reason": "audio not found"})
                continue
            if str(audio).casefold() in busy:
                rejected.append({"audio": str(audio), "reason": "already queued"})
                continue
            if _find_lyrics(audio) is None:
                rejected.append({"audio": str(audio), "reason": "缺歌詞"})
                continue
            busy.add(str(audio).casefold())
            prepared.append({"audio": str(audio), "name": audio.stem, "overwrite": bool(raw.get("overwrite")),
                             "status": "queued", "stage": "等待中", "exit_code": None, "error": None,
                             "report": None, "log": None, "started": None, "finished": None})
        if not prepared:
            return 400, {"error": "nothing to run", "rejected": rejected}
        job = {"id": datetime.now().strftime("%Y%m%d_%H%M%S_") + secrets.token_hex(2),
               "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "items": prepared, "rejected": rejected}
        with self.lock:
            self.jobs.append(job)
            self._save(job)
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._run_loop, name="lrc-import-jobs", daemon=True)
                self._worker.start()
        return 200, {"job": job["id"], "items": len(prepared), "rejected": rejected}

    def cancel(self, job_id):
        with self.lock:
            job = next((j for j in self.jobs if j["id"] == job_id), None)
            if job is None:
                return 404, {"error": "no such job"}
            self.cancelled.add(job_id)
            for item in job["items"]:
                if item["status"] == "queued":
                    item["status"] = "cancelled"
                    item["stage"] = "已取消"
            proc = self.current[2] if self.current and self.current[0] == job_id else None
            self._save(job)
        if proc is not None:
            _kill_process_tree(proc)
        return 200, {"job": job_id}

    # -- worker ------------------------------------------------------------
    def _next_item(self):
        with self.lock:
            for job in self.jobs:
                for index, item in enumerate(job["items"]):
                    if item["status"] == "queued":
                        return job, index
        return None, None

    def _run_loop(self):
        while True:
            job, index = self._next_item()
            if job is None:
                with self.lock:
                    self._worker = None
                return
            self._run_item(job, index)

    def _run_item(self, job, index):
        item = job["items"][index]
        audio = pathlib.Path(item["audio"])
        log_dir = self.jobs_dir / job["id"]
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        log_path = log_dir / (audio.stem + ".log")
        started = time.time()
        with self.lock:
            if item["status"] != "queued" or job["id"] in self.cancelled:
                if item["status"] == "queued":   # a cancelled job's queued item is closed here, or _next_item would hand it out again forever
                    item.update({"status": "cancelled", "stage": "已取消"})
                    self._save(job)
                return   # cancelled between _next_item and here: never start it
            item.update({"status": "running", "stage": "對齊中", "log": str(log_path),
                         "started": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            self._save(job)
        env = dict(os.environ, LRC_NO_REVIEW="1", LRC_NO_PAUSE="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        command = _align_command(audio, item["overwrite"], self.report_dir)
        exit_code = None
        try:
            with open(log_path, "w", encoding="utf-8", errors="replace") as log:
                proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                        encoding="utf-8", errors="replace", env=env, cwd=str(runtime_paths.project_root()))
                with self.lock:
                    self.current = (job["id"], index, proc)
                    cancelled_early = job["id"] in self.cancelled   # cancel() ran before this process was registered
                if cancelled_early:
                    _kill_process_tree(proc)
                try:
                    for line in proc.stdout:
                        log.write(line)
                        log.flush()
                        stage = _stage_of(line)
                        if stage:
                            with self.lock:
                                item["stage"] = stage
                    exit_code = proc.wait()
                finally:
                    proc.stdout.close()
        except OSError as exc:
            exit_code = -1
            try:
                log_path.write_text(f"ERROR: cannot start alignment: {exc}\n", encoding="utf-8")
            except OSError:
                pass
        with self.lock:
            self.current = None
            item["exit_code"] = exit_code
            item["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            if job["id"] in self.cancelled and item["status"] == "running" and exit_code != 0:
                item.update({"status": "cancelled", "stage": "已取消"})
            else:
                report = self._report_for(audio, started) if exit_code == 0 else None
                if exit_code == 0 and report is not None:
                    item.update({"status": "done", "stage": "完成", "report": str(report)})
                else:
                    item.update({"status": "failed", "stage": "失敗",
                                 "error": _failure_reason(log_path, exit_code) if exit_code != 0 else "report not written"})
            self._save(job)
        if item["status"] == "done":
            self.store.add_target(audio)

    def _report_for(self, audio, started):
        target = str(audio).casefold()
        best = None
        try:
            candidates = list(self.report_dir.glob("*.align-report.json"))
        except OSError:
            candidates = []
        for report in candidates:
            try:
                if report.stat().st_mtime < started - 5:
                    continue
                data = _load_report(report)
            except (OSError, MemoryError):  # a report that cannot be read now is not this job's report
                continue
            if data is not None and str(data.get("audio_path", "")).casefold() == target:
                if best is None or report.stat().st_mtime > best.stat().st_mtime:
                    best = report
        return best


# Files in an audio folder that cannot change a song: only audio, LRC and lyrics files (plus the report folder's own two kinds) count.
_FOLDER_WATCH_SUFFIXES = (".flac", ".m4a", ".mp3", ".wav", ".ogg", ".opus", ".aac", ".wma", ".ape", ".mp4", ".lrc", ".txt", ".lyrics")
_FOLDER_IGNORE_SUFFIXES = (".bak", ".tmp", ".part", ".temp", ".crdownload", ".swp")


def _folder_file_matters(name):
    folded = name.casefold()
    if folded in {"desktop.ini", "thumbs.db"} or folded.startswith(("~", ".")) or folded.endswith(_FOLDER_IGNORE_SUFFIXES):
        return False
    return folded.endswith(_FOLDER_WATCH_SUFFIXES)


_OWN_LOGS = {"export.log", "export-log.jsonl"}  # written by the server itself; never a reason to refresh
# Sidecars the server writes beside a song (first save, every save, every decision): each belongs to its song (see _song_files),
# so a folder listing must not count them as unknown files - that made the first save after a poll rescan every report.
_SIDECAR_SUFFIXES = (".auto.lrc", ".review-edits.json", ".review-decisions.jsonl", ".review-rereview.json", review_remote.FLAGS_SUFFIX, ".paren_flags.json", ".harmony_cands.json")


def _song_sidecars(song):
    """The review sidecars the server writes for a song: auto-LRC snapshot, edits log, decisions log."""
    keys = [str(song[key]) for key in ("auto", "edits") if song.get(key)]
    edits = str(song.get("edits") or "")
    if edits.endswith(".review-edits.json"):
        keys.append(edits[:-len(".review-edits.json")] + ".review-decisions.jsonl")
        keys.append(edits[:-len(".review-edits.json")] + review_remote.FLAGS_SUFFIX)
        keys.append(edits[:-len(".review-edits.json")] + ".review-rereview.json")
    if song.get("audio_path"):  # lyricsee's optional flag file beside the audio
        audio = pathlib.Path(song["audio_path"])
        keys.append(str(audio.with_name(audio.stem + ".paren_flags.json")))
        keys.append(str(audio.with_name(audio.stem + ".harmony_cands.json")))
    return keys


def _song_files(song):
    """Every file a song owns: its report, LRC, audio, CTC audio and its sidecars."""
    return [str(song[key]) for key in ("report", "audio_path", "output_path", "ctc_audio_path") if song.get(key)] + _song_sidecars(song)


INSTALL_ROOT = pathlib.Path(__file__).resolve().parent.parent  # review_checklist.cfg lives here, next to Review LRC.bat
HIDDEN_INDEX_BASE = 1_000_000  # song numbers from here on are checklist-hidden songs (the phone lookup); a listed song is far below


class _Notice:
    """What the checklist banner and log say about one built list: ``parts`` (counts of the load, or None), the phone-flagged titles listed,
    and the rendered ``banner`` / log ``text`` (text None: nothing to log). Built with the list and swapped in with it."""

    def __init__(self, parts, flagged, banner, text):
        self.parts, self.flagged, self.banner, self.text = parts, list(flagged), banner, text

    def rendered(self):
        """The same notice with banner and text computed from the counts and the flagged titles: the counts say what is listed."""
        if self.parts is None:
            return self
        names, kept, hidden, tail, tail_banner = self.parts
        flagged = len(self.flagged)
        text = banner = "只顯示清單 %s 的歌：%d 首（隱藏 %d 首）" % (names, kept + flagged, hidden - flagged)
        text += tail
        banner += tail_banner
        if flagged:
            text += "；手機標記：%d 首（%s）" % (flagged, "、".join(self.flagged))
            banner += "；手機標記：%d 首（%s%s）" % (flagged, "、".join(self.flagged[:5]), "…" if flagged > 5 else "")
        return _Notice(self.parts, self.flagged, banner, text)


class _Excluded(list):
    """The report files a rescan left out; ``hidden_songs`` carries the loaded checklist-hidden ones (the phone lookup)."""
    hidden_songs = ()


def _file_stat(path):
    """(size, mtime_ns) of ``path``, None when it is missing or unreadable (the shape ReviewStore._stats keeps)."""
    try:
        info = os.stat(path)
        return (info.st_size, info.st_mtime_ns)
    except (OSError, ValueError):
        return None


def _dir_mtime(path):
    """mtime_ns of a folder (it moves when a file is added, removed or renamed in it), None when unreadable."""
    try:
        return os.stat(path).st_mtime_ns
    except (OSError, ValueError):
        return None


def _sidecar_stem(sidecar):
    """The harmony stem a ``.harmony_cands.json`` names (resolved as ``harmony_candidates.load`` does), whether or not that file exists; None when there is no usable name."""
    try:
        name = json.loads(pathlib.Path(sidecar).read_text(encoding="utf-8")).get("harmony_audio")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(name, str) or not name:
        return None
    stem = pathlib.Path(name)
    return stem if stem.is_absolute() else pathlib.Path(sidecar).parent / stem


def _payload_stamp(song, markers=None):
    """What a built song payload read, as (file stats, folder mtimes, rereview marker): equal stamps = the same inputs, so the same payload.

    Files: the report, its .review.tsv, every file the song owns (``_song_files``), the romaji overrides, the lyric text beside the audio and the
    lyricsee / harmony sidecars ``_apply_paren_marks`` / ``_apply_harmony`` look in, the harmony stem, and (an LRC-less song) the audio files whose tags
    ``_lyrics_embedded`` reads. Folders (a file appearing there changes where ``_relocated`` / the sidecar lookups land): those of the audio, LRC, stem and the opened folder."""
    report = pathlib.Path(song["report"])
    files = {str(report), str(report.with_name(report.name.replace(".align-report.json", ".review.tsv"))), str(_romaji_overrides_path(report))}
    files.update(_song_files(song))
    folders = {str(pathlib.Path(song[key]).parent) for key in ("audio_path", "output_path", "ctc_audio_path") if song.get(key)}
    if song.get("anchor"):
        folders.add(str(song["anchor"]))
    if song.get("harmony_audio_path"):
        files.add(str(song["harmony_audio_path"]))
    origin = song["report_data"].get("review_relocated_from") if isinstance(song.get("report_data"), dict) else None
    for value in (origin.values() if isinstance(origin, dict) else ()):  # the report's own paths: ``_relocated`` takes them back as soon as they exist again
        if isinstance(value, str) and value:
            files.add(value)
            folders.add(str(pathlib.Path(value).parent))
    if song.get("audio_path"):
        audio = pathlib.Path(song["audio_path"])
        files.update(str(audio.with_name(audio.stem + suffix)) for suffix in paren_flag_marks.LYRIC_SUFFIXES)
        roots = list(paren_flag_marks.output_roots())
        if audio.parent.name.casefold() == "txt":
            roots.append(audio.parent.parent)
        files.update(str(root / "report" / f"{audio.stem}.sources.json") for root in roots)
        sidecars = [audio.with_name(audio.stem + harmony_candidates.SUFFIX)]
        sidecars += [root / (audio.stem + harmony_candidates.SUFFIX) for root in harmony_candidates.sidecar_roots([report.parent])]
        for sidecar in sidecars:
            files.add(str(sidecar))
            stem = _sidecar_stem(sidecar)
            if stem is not None:
                files.add(str(stem))  # stamped even when absent: a stem that appears after its sidecar must make the song be read again
        if song.get("read_only_reason") in ("lrc-exported", "lrc-missing"):
            files.update(str(item) for item in lyrics_tag_export.candidates(audio))
    marker = None
    if markers is not None:
        found = markers.get(report.parent, {}).get(_rereview_identity(song.get("audio_path"), report.parent))
        marker = (str(found), _file_stat(found)) if found is not None else None
    return (
        tuple(sorted((item, _file_stat(item)) for item in files)),
        tuple(sorted((item, _dir_mtime(item)) for item in folders)),
        marker,
    )


_STAMP_SETTLE_NS = 2_000_000_000  # an input modified within 2 s before the build started may have changed while it was read: such a payload is never reused


def _stamp_settled(stamp, started_ns):
    """True when no input of the stamp was modified after (or within ``_STAMP_SETTLE_NS`` before) the build started."""
    limit = started_ns - _STAMP_SETTLE_NS
    files, folders, marker = stamp
    return (all(info is None or info[1] < limit for _, info in files)
            and all(mtime is None or mtime < limit for _, mtime in folders)
            and (marker is None or marker[1] is None or marker[1][1] < limit))


REBUILD_BACKOFF_S = 15.0  # after a full rebuild gave up on memory: wait this long (doubling each time, up to the max) before the next poll tries again
REBUILD_BACKOFF_MAX_S = 300.0

READ_RETRIES = 3  # consecutive builds that mark an unreadable checklist / focus file "retry" before its real stat is adopted


class ReviewStore:
    def __init__(self, report_dir, targets, read_only=False, scan_report_dir=True, checklist=None, checklist_statuses=None):
        self.report_dir = pathlib.Path(report_dir).expanduser().resolve()
        self.checklist_path = pathlib.Path(checklist).expanduser() if checklist else None
        self.checklist_statuses = tuple(checklist_statuses) if checklist_statuses else review_checklist.SHOWN_STATUSES
        self.checklist_notice = ""  # the page banner: what the checklist hid, or why it was ignored
        self._checklist_logged = None
        self._checklist_text = ""
        self._notice_parts = None  # what the last checklist load counted, so the banner and log can be rendered again after a promotion
        self._flagged_titles = []  # the checklist-hidden songs listed for their open phone flags
        self.targets = list(targets)
        self.scan_report_dir = bool(scan_report_dir)
        self.read_only = bool(read_only)
        self.lock = threading.RLock()
        self.songs = []
        self.excluded = []
        self.hidden_songs = []  # the checklist-hidden songs, loaded for the phone lookup only; indexed HIDDEN_INDEX_BASE + position
        self._read_failed = set()  # paths (checklist, focus list) the last build could not read (transient OSError): the baseline marks them "retry" so the next poll reads again
        self._read_failures = {}  # path -> (consecutive failed builds, its stat then); a path is marked "retry" at most READ_RETRIES times in a row
        self._pinned = set()  # checklist keys of songs added through the import panel: listed for the server's lifetime
        self.focus_path = self.report_dir.parent / review_checklist.FOCUS_NAME  # outputs/review_focus.txt: audio paths listed whatever the checklist says
        self.export_status = {}
        self._status_lock = threading.Lock()  # guards export_status only, never the store lock: /api/status must answer during an export
        self.reload_progress = {"active": False, "done": 0, "total": 0}
        self.file_stats = {}
        self.generation = 0
        self.changes = []  # (generation, kind, song indexes, changed-file count) of the last bumps, so a page can tell whether its open song was touched
        self.epoch = 0  # bumped by every swap of the song list or of the baseline; an off-lock rescan that straddles one is dropped
        self._refresh_gate = threading.Lock()  # one disk poll/rescan at a time; a second /api/version just answers with the current generation
        self._slim = {}  # report -> (stat, slim view) of the last adopted build: discovery parses only the reports that moved
        self._stamps = {}  # report path -> (stamp, anchor, payload) of the last adopted build: an unchanged song's payload is kept, not rebuilt
        self._rebuild_pending = False  # a full rebuild gave up on memory: the next poll after ``_retry_at`` rebuilds even if the disk looks unchanged
        self._rebuild_failures = 0
        self._retry_at = 0.0
        self.reload()
        self._remember()

    def _stats(self, songs=None, folders=True):
        """Every file the review depends on -> (size, mtime_ns); None marks a missing or unreadable one.
        ``folders=False`` skips the listing of every audio folder (about 200 directory reads on 220 songs): only the files songs own and the report folder.
        Takes no lock: ``songs`` (default: the current list, which is only ever replaced, never edited in place) says which files to stat."""
        seen = {}
        want_folders = folders
        songs = self.songs if songs is None else songs

        def stat(path):
            try:
                info = path.stat()
                seen[str(path)] = (info.st_size, info.st_mtime_ns)
            except (OSError, ValueError):
                seen[str(path)] = None

        def listing(folder, suffixes=None):
            try:
                for child in sorted(folder.iterdir(), key=lambda item: item.name):
                    if child.is_file() and (child.name.endswith(suffixes) if suffixes else _folder_file_matters(child.name)) and child.name not in _OWN_LOGS and not child.name.endswith(_SIDECAR_SUFFIXES):
                        stat(child)
            except OSError:
                seen[str(folder)] = "unreadable"

        listing(self.report_dir, (".align-report.json", ".review.tsv"))
        if self._checklist_active():
            stat(self.checklist_path)  # editing the checklist moves the baseline, so the next poll reloads
            stat(self.focus_path)  # so does editing the focus list (a missing file is a stable None)
        folders = set()
        for raw in self.targets:
            path = pathlib.Path(raw).expanduser()
            if path.is_dir():
                folders.add(path)
            else:
                stat(path)
        for song in songs:
            for key in ("audio_path", "output_path", "ctc_audio_path"):
                value = song.get(key)
                if value:
                    stat(pathlib.Path(value))
                    folders.add(pathlib.Path(value).parent)
            for value in _song_sidecars(song):
                stat(pathlib.Path(value))
        for folder in sorted(folders, key=str) if want_folders else ():
            listing(folder)
        return seen

    def _signature(self):
        """Cheap fingerprint of every file the review depends on (names, sizes, mtimes)."""
        return hashlib.sha256(repr(sorted(self._stats().items(), key=lambda item: item[0])).encode("utf-8", "replace")).hexdigest()

    def _settle_read_failures(self, failed):
        """``failed``: the paths this build could not read. A path keeps the "retry" mark for READ_RETRIES builds in a row, then its real stat is adopted
        (the banner stays until the file changes); a successful read resets the count."""
        counts = {}
        for path in failed:
            count, seen = self._read_failures.get(path, (0, None))
            now = _file_stat(path)
            counts[path] = (1 if count and seen != now else count + 1, now)  # a changed file starts a fresh READ_RETRIES budget
        self._read_failures = counts
        self._read_failed = {path for path, (count, _) in counts.items() if count <= READ_RETRIES}

    def _mark_retry(self, stats):
        """A file whose last read failed with an OSError is adopted into a baseline as "retry", never as its stat: the next poll differs and rebuilds."""
        for key in self._read_failed:
            if key in stats:
                stats[key] = "retry"
        return stats

    def _remember(self):
        self.file_stats = self._mark_retry(self._stats())
        self.version = self._digest(self.file_stats)

    @staticmethod
    def _digest(stats):
        return hashlib.sha256(repr(sorted(stats.items(), key=lambda item: item[0])).encode("utf-8", "replace")).hexdigest()

    def is_current(self):
        with self.lock:
            return self._signature() == self.version

    def add_target(self, path):
        """A song aligned from the import panel joins the review list without a restart."""
        with self.lock:
            value = str(path)
            if not self.scan_report_dir and value.casefold() not in {str(t).casefold() for t in self.targets}:
                self.targets.append(value)
            key = review_checklist.audio_key(value)
            if key is not None:
                self._pinned.add(key)  # the checklist must not hide the song that was just aligned or re-aligned
            self.epoch += 1  # targets/pins moved: an off-lock poll build that started before this adopted the old list and could clear the owed rebuild, even when the reload below is abandoned
            if not self.reload():
                return  # the rebuild was abandoned (memory): the old list stays, the song is listed by the retry after the back-off, nothing moved
            self._remember()
            self._bump("full", changed=[value], source="import")

    def _owners(self, songs=None):
        """File path -> set of indexes of the songs that own it (its report, LRC, audio or CTC audio); songs may share a file."""
        owners = {}
        for index, song in enumerate(self.songs if songs is None else songs):
            for key in _song_files(song):
                owners.setdefault(key, set()).add(index)
        return owners

    def _adopt_stats(self, keys, stats):
        """Take the scanned stat of ``keys`` (gone: forgotten) into the baseline and nothing else; caller holds the store lock.
        What a key outside ``keys`` held before it still holds, so a change nobody refreshed yet is seen again by the next poll."""
        for key in keys:
            if key in stats:
                self.file_stats[key] = stats[key]
            else:
                self.file_stats.pop(key, None)
        self._mark_retry(self.file_stats)
        self.version = self._digest(self.file_stats)

    def _bump(self, kind, songs=(), count=0, changed=(), source="poll"):
        """Move the generation (caller holds the store lock) and remember what it was, for /api/version and review-server.log."""
        self.generation += 1
        self.changes.append((self.generation, kind, tuple(sorted(songs)), int(count)))
        del self.changes[:-64]
        if source == "poll":
            self._log_refresh(kind, changed, source)
        return self.generation

    def _log_refresh(self, kind, changed, source):
        try:
            line = "%s refresh kind=%s changed=%s source=%s" % (datetime.now(timezone.utc).isoformat(timespec="seconds"), kind, "|".join(sorted(map(str, changed)))[:2000], source)
            with open(self.report_dir.parent / "review-server.log", "a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")
        except OSError:
            pass

    def changes_since(self, since):
        """What moved after generation ``since``: ('full'|'song', song indexes, file count); full when unknown or too old."""
        changes = list(self.changes)  # appended under the store lock, replaced slice-wise: a copy is consistent enough
        if since is None or not changes or since < changes[0][0] - 1:
            return "full", [], 0
        fresh = [item for item in changes if item[0] > since]
        if any(item[1] == "full" for item in fresh):
            return "full", [], sum(item[3] for item in fresh)
        return "song", sorted({index for item in fresh for index in item[2]}), sum(item[3] for item in fresh)

    def absorb_own_file(self, path):
        """A file the server itself just wrote (a decision log line): adopt its stat into the baseline and move nothing else -
        no re-read of the song, no generation bump. Caller holds the store lock."""
        key = str(path)
        try:
            info = pathlib.Path(key).stat()
            self.file_stats[key] = (info.st_size, info.st_mtime_ns)
        except (OSError, ValueError):
            self.file_stats[key] = None
        self.version = self._digest(self.file_stats)
        self.epoch += 1  # a scan that started before this write holds the older stat of it: drop it, the next poll redoes it

    def refresh_if_changed(self):
        """Refresh what changed on disk: one song when only its own files moved, everything when reports came or went.
        The disk scan and a full rescan run without the store lock, so an export, a save or a page request never waits for them;
        only the quick compare and the swap of the result take it. A scan that straddles an export (epoch moved) is dropped and redone by the next poll."""
        if not self._refresh_gate.acquire(blocking=False):
            return self.generation
        try:
            with self.lock:
                epoch, songs, baseline = self.epoch, self.songs, dict(self.file_stats)
            stats = self._stats(songs)
            retry = self._rebuild_pending is True  # the last full rebuild gave up on memory: rebuild again once the back-off is over, whatever the disk says
            if stats == baseline and not retry:
                return self.generation
            changed = {key for key in stats.keys() | baseline.keys() if stats.get(key, "-") != baseline.get(key, "-")}
            owners = self._owners(songs)
            # A file that appears or vanishes in a song's audio folder (not the report folder) concerns the songs of that folder only: never a full rescan.
            spelled = {}   # folders are compared by what they are (8.3 / junction / subst / case spellings of one folder are one folder), looked up once per spelling

            def folder_key(path):
                parent = str(pathlib.Path(path).parent)
                if parent not in spelled:
                    try:
                        spelled[parent] = os.path.normcase(os.path.realpath(parent)).casefold()
                    except (OSError, ValueError):
                        spelled[parent] = parent.casefold()
                return spelled[parent]
            by_folder = {}
            for index, song in enumerate(songs):
                for field in ("audio_path", "output_path", "ctc_audio_path"):
                    if song.get(field):
                        by_folder.setdefault(folder_key(song[field]), set()).add(index)
            report_folder = os.path.normcase(os.path.realpath(str(self.report_dir))).casefold()
            neighbours = {}
            checklist_key = str(self.checklist_path) if self._checklist_active() else None
            for key in changed:
                if key not in owners and key != checklist_key:
                    folder = folder_key(key)
                    if folder != report_folder and folder in by_folder:
                        neighbours[key] = by_folder[folder]
            owned = {key for key in changed if key in owners or key in neighbours}  # what moved belongs to single songs
            needs_full = len(owned) < len(changed)
            backing_off = retry and time.monotonic() < self._retry_at  # no full rebuild (a ~1 GB re-read) on every poll while memory is short
            if backing_off:
                # Only the full rebuild waits (``_rebuild_pending`` keeps it owed); the single songs that moved are re-read now and only their files
                # join the baseline, so whatever needs the full rebuild stays "changed" and is not lost.
                if not owned:
                    return self.generation
                retry = needs_full = False
            if retry or needs_full:
                _FAULT_STATE.armed = True
                try:
                    built, excluded = self._build()
                except _RebuildAbandoned as exc:
                    self._note_abandoned(exc)
                    return self.generation  # the previous list and baseline stay; the next poll after the back-off tries again
                finally:
                    _FAULT_STATE.armed = False
                fresh = self._stats(built)
                # A file that moved while we were reading keeps its older stat, so the next poll still sees it.
                fresh.update({key: value for key, value in stats.items() if key in fresh})
                self._mark_retry(fresh)
                with self.lock:
                    if self.epoch != epoch:
                        return self.generation
                    self.songs, self.excluded, self.hidden_songs = built, excluded, getattr(excluded, "hidden_songs", [])
                    self._adopt_notice(excluded)
                    self._adopt_caches(excluded)
                    self.file_stats = fresh
                    self.version = self._digest(fresh)
                    self.epoch += 1
                    return self._bump("full", count=len(changed), changed=changed)
            with self.lock:
                if self.epoch != epoch:
                    return self.generation
                touched = sorted(set().union(*(owners.get(key) or neighbours[key] for key in owned)))
                failed = {index for index in touched if not self.reread_song(index)[1]}  # out of memory: that song keeps its old payload AND its old baseline, the next poll reads it again
                touched = [index for index in touched if index not in failed]
                if not touched:
                    return self.generation
                held = {key for key in owned if (owners.get(key) or neighbours[key]) & failed}
                keys = {key for key in owned if key not in held}
                for index in touched:
                    keys.update(key for key in _song_files(self.songs[index]) if key in stats and key not in held)
                self._adopt_stats(keys, stats)
                self.epoch += 1
                return self._bump("song", touched, len(owned - held), owned - held)
        finally:
            self._refresh_gate.release()

    def refresh_song(self, index, own_extra=()):
        """Re-read one song after our own change (an export) and adopt the new file stats of that song's own files
        (plus ``own_extra``, e.g. the archived LRC) as the baseline, so the /api/version poll does not reload for them.
        Every other file keeps its old baseline: a change made meanwhile is picked up by the next refresh_if_changed."""
        with self.lock:
            own = set(map(str, own_extra))
            own.update(self._own_files(index))
            held = set()  # files of a song that ran out of memory on its re-read: not adopted, the next poll reads that song again
            if not self.reread_song(index)[1]:
                held.update(self._own_files(index))
            own.update(self._own_files(index))
            # Songs sharing any of these files (e.g. one FLAC) see the export too: refresh every owner.
            owners = self._owners()
            co_owners = set().union(*(owners.get(key, set()) for key in own)) - {index}
            for other in sorted(co_owners):
                if not self.reread_song(other)[1]:
                    held.update(self._own_files(other))
            for other in co_owners:
                own.update(self._own_files(other))
            own -= held
            # The quick stat (no folder listings: that is what made the export wait ~1 s under the lock). A stray file appearing in
            # an audio folder is not seen here; the next /api/version poll finds it against the same baseline.
            stats = self._stats(folders=False)
            # Anything else that moved on disk since the baseline is not ours: the export answer says so, so the page refreshes.
            self.other_changes = any(self.file_stats.get(key, "-") != value for key, value in stats.items() if key not in own)
            for key in own:
                if key in stats:
                    self.file_stats[key] = stats[key]
                else:
                    self.file_stats.pop(key, None)
            self.version = self._digest(self.file_stats)
            self.epoch += 1
            return self._bump("song", {index, *co_owners}, source="export")

    def absorb_change(self, index):
        """Our own save: re-read this song and adopt the new stats of its own files (LRC, auto snapshot, edits log...) as the baseline,
        stat-ing only those files; the generation moves so other tabs refresh, and the saving page (which gets the number back) does not."""
        with self.lock:
            current, fresh = self.reread_song(index)
            if index >= HIDDEN_INDEX_BASE:
                if current is not None and (current.get("flags") or {}).get("active"):
                    return self._promote_flagged(index)
                return self.generation  # a hidden song is in no page list and its files are not in the poll baseline
            own = set(self._own_files(index))
            owners = self._owners()
            if not fresh:
                own.clear()  # out of memory on the re-read: the old payload stays, so its files keep their old baseline and the next poll reads the song again
            held = set()  # files of a co-owner that ran out of memory on its re-read: not adopted, the next poll reads that song again
            for other in sorted(set().union(*(owners.get(key, set()) for key in own)) - {index}):
                if not self.reread_song(other)[1]:
                    held.update(self._own_files(other))
                own.update(self._own_files(other))
            own -= held
            for key in own:
                try:
                    info = pathlib.Path(key).stat()
                    self.file_stats[key] = (info.st_size, info.st_mtime_ns)
                except (OSError, ValueError):
                    self.file_stats[key] = None
            self.version = self._digest(self.file_stats)
            self.epoch += 1
            return self._bump("song", {index, *(i for key in own for i in owners.get(key, ()))}, source="save")

    def _own_files(self, index):
        song = self.songs[index] if 0 <= index < len(self.songs) else {}
        return set(_song_files(song))

    def update_export_status(self, **fields):
        with self._status_lock:
            self.export_status = {**self.export_status, **fields}  # replaced, never mutated in place

    def status(self):
        """Progress for a page that is waiting on the store lock; takes only the small status lock."""
        with self._status_lock:
            export = dict(self.export_status)
        if export.get("active") and export.get("started") is not None:
            export["elapsed_ms"] = round((time.monotonic() - export["started"]) * 1000)
        export.pop("started", None)
        return {"export": export, "reload": dict(self.reload_progress), "generation": self.generation, "songs": len(self.songs)}

    def reload(self):
        """Rebuild and adopt the song list; False when the rebuild was abandoned (the previous list stays), else True."""
        try:
            songs, excluded = self._build()
        except _RebuildAbandoned as exc:
            self._note_abandoned(exc)  # the previous list (empty on the very first build) stays; the next poll after the back-off tries again
            return False
        self.songs, self.excluded, self.hidden_songs = songs, excluded, getattr(excluded, "hidden_songs", [])
        self._adopt_notice(excluded)
        self._adopt_caches(excluded)
        self.epoch += 1
        return True

    def _adopt_caches(self, excluded):
        """The slim views and payload stamps of a finished build, taken over together with its list; a good build ends a memory back-off."""
        self._slim = getattr(excluded, "slim", self._slim)
        self._stamps = getattr(excluded, "stamps", self._stamps)
        self._rebuild_pending = False
        self._rebuild_failures = 0

    def _note_abandoned(self, exc):
        """A rebuild ran out of memory: keep the previous list, say so once (log + stderr), and back off before the next try."""
        self._rebuild_failures += 1
        delay = min(REBUILD_BACKOFF_S * 2 ** (self._rebuild_failures - 1), REBUILD_BACKOFF_MAX_S)
        self._rebuild_pending = True
        self._retry_at = time.monotonic() + delay
        line = "%s rebuild abandoned: %s; keeping the previous list (%d songs), next try in %d s" % (
            datetime.now(timezone.utc).isoformat(timespec="seconds"), exc, len(self.songs), delay)
        try:
            print(line, file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass
        try:
            with open(self.report_dir.parent / "review-server.log", "a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")
        except OSError:
            pass

    def _checklist_active(self):
        """The checklist filters only the plain report-folder review: a dragged file or folder shows exactly what was asked for."""
        return self.checklist_path is not None and self.scan_report_dir and not self.targets

    def _log_checklist(self, text):
        if text == self._checklist_logged:
            return
        self._checklist_logged = text
        try:
            line = "%s checklist %s" % (datetime.now(timezone.utc).isoformat(timespec="seconds"), text)
            with open(self.report_dir.parent / "review-server.log", "a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")
        except OSError:
            pass

    def _apply_checklist(self, reports, parsed):
        """Keep the reports whose song the checklist lists as 未審/LOSS; ``(kept, hidden)``. Reads the checklist anew each load
        (a poll that saw it change), and shows everything when it cannot be trusted. Nothing on disk changes.
        ``(kept, hidden, notice)``: the banner state is returned with the list it describes, never stored here (a scan that is dropped must not touch the banner)."""
        if not self._checklist_active():
            return reports, [], _Notice(None, [], "", None)
        rereview_keys = set()
        rereview_markers = getattr(_REREVIEW_MARKERS, "by_dir", None)
        if rereview_markers is None:
            rereview_markers = {report_dir: _rereview_marker_index(report_dir) for report_dir in {path.parent for path in reports}}
        for markers in rereview_markers.values():
            rereview_keys.update(identity[1] for identity in markers)
        names = "/".join(self.checklist_statuses)
        failed = set()
        info = review_checklist.load(self.checklist_path, self.checklist_statuses)
        if info.get("retry"):
            failed.add(str(self.checklist_path))
        if not info["ok"]:
            self._settle_read_failures(failed)
            text = "清單檔 %s 無法使用：%s，已顯示全部歌曲" % (self.checklist_path.name, info["reason"])
            return reports, [], _Notice(None, [], text, "WARN " + text)
        focus_errors = []
        focus, focus_skipped = review_checklist.load_focus(self.focus_path, focus_errors)
        failed.update(focus_errors)
        self._settle_read_failures(failed)
        kept, hidden, seen, rowless, focused = [], [], set(), [], []
        reports_per_key = {}  # key -> how many listed reports carry it: two shown rows under one key need two reports
        for path in reports:
            data = parsed.get(path)
            key = review_checklist.audio_key(data.get("audio_path")) if isinstance(data, dict) else None
            if key is None:  # unreadable report or no audio_path: listed as the error stub, never hidden by a checklist it cannot be matched against
                kept.append(path)
                continue
            seen.add(key)
            reports_per_key[key] = reports_per_key.get(key, 0) + 1
            if key in focus:  # tonight's fixes: listed whatever the checklist says, and named
                focused.append(pathlib.PureWindowsPath(data["audio_path"]).stem)
            if key in info["shown"] or key in self._pinned or key in rereview_keys or key in focus:
                kept.append(path)
                continue
            hidden.append(path)
            if key not in info["statuses"]:  # no row at all (aligned after the checklist was made): hidden, but named
                rowless.append(pathlib.PureWindowsPath(data["audio_path"]).stem)
        missing = review_checklist.unmatched_rows(info["shown_rows"], reports_per_key)  # a row is missing only when no maximum matching of rows to reports covers it
        tail, tail_banner = "", ""
        if missing:
            tail += "；%s 但沒有報告: %d (%s)" % (names, len(missing), "、".join(missing))
            tail_banner += "；%s 但沒有報告: %d (%s%s)" % (names, len(missing), "、".join(missing[:5]), "…" if len(missing) > 5 else "")
        if rowless:
            tail += "；沒有清單列: %d (%s)" % (len(rowless), "、".join(rowless))
            tail_banner += "；沒有清單列: %d (%s%s)" % (len(rowless), "、".join(rowless[:5]), "…" if len(rowless) > 5 else "")
        clashes = [title for key, title in info["conflicts"].items() if key in seen]  # one folder/title key on a shown and a hidden row: every report under it stays listed
        if clashes:
            tail += "；清單重複鍵：%d (%s)" % (len(clashes), "、".join(clashes))
            tail_banner += "；清單重複鍵：%d (%s%s)" % (len(clashes), "、".join(clashes[:5]), "…" if len(clashes) > 5 else "")
        if focused:
            tail += "；今晚修正：%d 首 (%s)" % (len(focused), "、".join(focused))
            tail_banner += "；今晚修正：%d 首 (%s%s)" % (len(focused), "、".join(focused[:5]), "…" if len(focused) > 5 else "")
        if focus_skipped:  # a focus line that cannot be read must not drop its song silently
            tail += "；" + review_checklist.UNREADABLE_NOTE % focus_skipped
            tail_banner += "；" + review_checklist.UNREADABLE_NOTE % focus_skipped
        return kept, hidden, _Notice((names, len(kept), len(hidden), tail, tail_banner), [], None, None).rendered()

    def _adopt_notice(self, excluded):
        """Banner, log and flagged titles of a finished build, taken over together with the list it describes (caller holds the lock or is the only user)."""
        self._take_notice(getattr(excluded, "notice", None) or _Notice(None, [], "", None))

    def _take_notice(self, notice):
        self._notice_parts, self._flagged_titles, self.checklist_notice = notice.parts, list(notice.flagged), notice.banner
        if notice.text is not None:
            self._checklist_text = notice.text
            self._log_checklist(notice.text)

    def _render_notice(self):
        """Banner and log text after a phone flag moved a hidden song into the list: the counts say what is listed."""
        if self._notice_parts is not None:
            self._take_notice(_Notice(self._notice_parts, self._flagged_titles, None, None).rendered())

    def _step_aside(self):
        """Between two reports of a rescan: an export in flight goes first (the rescan resumes when it is done), and a short nap
        leaves the GIL to request threads, whose many small disk calls would otherwise each wait for a whole slice."""
        waited = 0.0
        while self.export_status.get("active") and waited < 300:  # bounded: a status that never clears must not stall the rescan forever
            time.sleep(0.05)
            waited += 0.05
        time.sleep(0.002)

    def _build(self):
        """Read every report into a new song list; touches no shared state except the progress counter, so it may run off-lock."""
        self.reload_progress = {"active": True, "done": 0, "total": 0}
        # A CPU-bound rescan beside request threads would make every disk call of an export wait a whole GIL slice (5 ms): slice finer.
        interval = sys.getswitchinterval()
        sys.setswitchinterval(0.0005)
        try:
            return self._reload()
        except MemoryError as exc:  # a report could not be read twice (or a payload built): abandon the whole rebuild, never adopt half a list
            gc.collect()
            raise _RebuildAbandoned("MemoryError (%s)" % (exc or "out of memory")) from None
        finally:
            sys.setswitchinterval(interval)
            self.reload_progress = {"active": False, "done": self.reload_progress["total"], "total": self.reload_progress["total"]}

    def _reload(self):
        songs = []
        anchors = {}
        parsed = _PausingCache(self._step_aside)  # report -> slim view: discovery never keeps a whole report
        slim_out, stamps, prior = {}, {}, self._stamps
        reports, excluded = _report_files(
            self.targets, self.report_dir, scan_report_dir=self.scan_report_dir, anchors=anchors, cache=parsed,
            slim_kept=self._slim, slim_out=slim_out,
        )
        marker_indexes = {report_dir: _rereview_marker_index(report_dir) for report_dir in {path.parent for path in reports}}
        previous_markers = getattr(_REREVIEW_MARKERS, "by_dir", None)
        _REREVIEW_MARKERS.by_dir = marker_indexes
        try:
            reports, hidden, notice = self._apply_checklist(reports, parsed)
            self.reload_progress["total"] = len(reports) + len(hidden)

            def load(paths, into):
                for path in paths:
                    self._step_aside()
                    try:
                        key, anchor = str(path), anchors.get(path)
                        payload = self._unchanged_payload(prior.get(key), str(anchor) if anchor else None, marker_indexes)
                        if payload is not None:
                            stamps[key] = prior[key]  # none of its inputs moved: no parse, no second copy of the report
                        else:
                            # Discovery kept only a slim view: this is the one place a whole report is parsed, one at a time, and the payload keeps it as report_data.
                            started = time.time_ns()
                            report = _read_report_json(path)
                            if not isinstance(report, dict):
                                raise ValueError("report must be a JSON object")
                            payload = _retry_once_on_memory_error(lambda: _song_payload(path, report, anchor))
                            report = None
                            try:
                                stamp = _payload_stamp(payload, marker_indexes)
                                if _stamp_settled(stamp, started):
                                    stamps[key] = (stamp, str(anchor) if anchor else None, payload)
                            except Exception:
                                pass  # a payload that cannot be stamped is simply rebuilt next time
                        into.append(payload)
                    except MemoryError as exc:
                        raise MemoryError(str(exc) or "building %s" % path.name) from None
                    except Exception as exc:
                        into.append(_song_stub(path, exc))
                    self.reload_progress["done"] = len(songs) + len(hidden_songs)

            hidden_songs = []
            load(reports, songs)
            load(hidden, hidden_songs)  # kept out of the listed songs; the phone lookup still finds them
        finally:
            if previous_markers is None:
                del _REREVIEW_MARKERS.by_dir
            else:
                _REREVIEW_MARKERS.by_dir = previous_markers
        flagged = [song for song in hidden_songs if (song.get("flags") or {}).get("active")]
        if flagged:  # a phone flag is a line waiting for the reviewer: that song is listed until the flags are resolved
            hidden_songs = [song for song in hidden_songs if song not in flagged]
            songs = sorted(songs + flagged, key=lambda song: pathlib.Path(song["report"]).name.casefold())
            notice = _Notice(notice.parts, [self._title(song) for song in flagged], notice.banner, notice.text).rendered()
        excluded = _Excluded(excluded)
        excluded.hidden_songs = hidden_songs  # swapped in with the list, so the two never disagree
        excluded.notice = notice  # the banner and log text of this very list: adopted with it, dropped with it
        excluded.slim, excluded.stamps = slim_out, stamps  # likewise the caches the next build starts from
        return songs, excluded

    @staticmethod
    def _unchanged_payload(record, anchor, markers):
        """The payload of an earlier build when every input it read is as it was (same stamp, same opened folder), else None. The payload is
        shared with the live song list, so it is returned untouched: ``_public_song`` applies the romaji again at every serve."""
        if record is None or record[1] != anchor or record[2].get("load_error"):
            return None
        try:
            if _payload_stamp(record[2], markers) != record[0]:
                return None
        except Exception:
            return None
        return record[2]

    @staticmethod
    def _title(song):
        return pathlib.PureWindowsPath(song.get("audio_path") or song["report"]).stem

    def list_hidden(self, index):
        """A checklist-hidden song the reviewer brought back (a rollback): listed now and for the server's lifetime (pinned like an imported song).
        Returns its listed number. Caller holds the lock."""
        song = self.cached_song(index)
        key = review_checklist.audio_key(song.get("audio_path")) if song else None
        if key is not None:
            self._pinned.add(key)
        self._promote_flagged(index, flagged=False)
        return next(i for i, item in enumerate(self.songs) if item["report"] == song["report"])

    def _promote_flagged(self, index, flagged=True):
        """A phone just flagged a song the checklist hides: move it into the list now (caller holds the lock) and bump, so open pages reload.
        Its slot in ``hidden_songs`` becomes a tombstone (None), so the numbers other hidden songs were looked up under stay valid until the next rebuild.
        ``flagged=False``: the song is listed for another reason (a rollback), so the banner does not name it as phone-flagged."""
        slot = index - HIDDEN_INDEX_BASE
        song = self.hidden_songs[slot]
        hidden = list(self.hidden_songs)  # replaced, never edited in place
        hidden[slot] = None
        self.hidden_songs = hidden
        self.songs = sorted(self.songs + [song], key=lambda item: pathlib.Path(item["report"]).name.casefold())
        if flagged:
            self._flagged_titles = self._flagged_titles + [self._title(song)]
            self._render_notice()
        elif self._notice_parts is not None:  # the counts of the banner move with the song: one more listed, one less hidden
            names, kept, hidden_count, tail, tail_banner = self._notice_parts
            self._notice_parts = (names, kept + 1, hidden_count - 1, tail, tail_banner)
            self._render_notice()
        for key in _song_files(song):  # only this song's own files join the baseline: a checklist edit or a new report that arrived before the flag is still seen by the next poll
            try:
                info = pathlib.Path(key).stat()
                self.file_stats[key] = (info.st_size, info.st_mtime_ns)
            except (OSError, ValueError):
                self.file_stats[key] = None
        self.version = self._digest(self.file_stats)
        self.epoch += 1
        return self._bump("full", changed=[song["report"]], source="flag")

    def _pool(self, index):
        """(list, position) of a song number: a listed song is its own position; a checklist-hidden song is HIDDEN_INDEX_BASE + position,
        a number no page list can reach, so a phone that looked a hidden song up can still flag or nudge it. (None, 0) when out of range."""
        if index >= HIDDEN_INDEX_BASE:
            index, pool = index - HIDDEN_INDEX_BASE, self.hidden_songs
        else:
            pool = self.songs
        return (pool, index) if 0 <= index < len(pool) and pool[index] is not None else (None, 0)  # None: out of range, or a tombstone (listed for its flag since)

    def song(self, index):
        return self.reread_song(index)[0]

    def reread_song(self, index):
        """Read one song again from disk: (payload, ok). ok is False only when memory ran out and the old payload was kept;
        the caller must then leave that song's files out of the baseline so the next poll reads it again."""
        with self.lock:
            pool, position = self._pool(index)
            if pool is None:
                return None, True
            current = pool[position]
            report_path = pathlib.Path(current["report"])
            try:
                report = _read_report_json(report_path)
                if isinstance(report, dict):
                    current = _song_payload(report_path, report, current.get("anchor"))
                    pool[position] = current
                    self._stamps.pop(str(report_path), None)  # a fresher payload than the one stamped: the next full rebuild reads it again
            except MemoryError:
                return current, False  # out of memory is not a broken report: keep the payload we have
            except Exception as exc:
                current = _song_stub(report_path, exc)
                pool[position] = current
            return current, True

    def cached_song(self, index):
        with self.lock:
            pool, position = self._pool(index)
            return pool[position] if pool is not None else None

    def lookup_pool(self):
        """(songs, numbers) the phone lookup searches: the listed songs, then the checklist-hidden ones; caller holds the lock.
        ``numbers[i]`` is the song number (what song()/cached_song() and /api/song/N take) of ``songs[i]``."""
        live = [(HIDDEN_INDEX_BASE + i, song) for i, song in enumerate(self.hidden_songs) if song is not None]  # a promoted song is listed under its own number
        return list(self.songs) + [song for _, song in live], list(range(len(self.songs))) + [number for number, _ in live]

    def hidden_count(self):
        return sum(song is not None for song in self.hidden_songs)


def _public_song(song, server_read_only=False):
    _apply_romaji(song)
    payload = {key: value for key, value in song.items() if key not in {"report_data", "output", "auto", "edits"}}
    payload["server_read_only"] = bool(server_read_only)
    return payload


class ReviewHandler(http.server.BaseHTTPRequestHandler):
    server_version = "LRCReview/1"
    timeout = 60  # a client that opens a socket and never finishes its request (a half-sent GET, a POST body that stops) frees its thread after a minute
    AUDIO_WRITE_TIMEOUT = 300  # a paused audio stream may hold its socket this long; the player simply asks again

    def log_message(self, *_args):
        return

    _kind = None  # "local" | "remote" | None, decided from the Host header by _check_host

    def _remote_hosts(self):
        return getattr(self.server, "remote_hosts", None) or {}

    def _classify(self):
        """A request that carries a reverse proxy's marks (X-Forwarded-*, Forwarded, Tailscale-*) is never local, remote mode on or off, so a tailnet
        client cannot pass as the local page by sending Host: 127.0.0.1 (a real local browser or CLI sends none). Otherwise: an allowlisted Host
        (remote mode on only) is remote; today's rule (Host is exactly 127.0.0.1:<port>) is local."""
        host = self.headers.get("Host", "")
        hosts = self._remote_hosts()
        if hosts and host.lower() in hosts:
            return "remote"
        if review_remote.is_proxied(self.headers):
            return None
        return "local" if host == f"127.0.0.1:{self.server.server_port}" else None

    def _host_ok(self):
        self._kind = self._classify()
        return self._kind is not None

    def _own_token(self):
        """The token this request must carry: the remote one on an allowlisted Host, the per-launch one on the local Host."""
        token = getattr(self.server, "remote_token", "") if self._kind == "remote" else self.server.token
        return token or None

    def _token_header_ok(self):
        token = self._own_token()
        return token is not None and _safe_compare(self.headers.get("X-Review-Token", ""), token)

    def _token_query_ok(self, query):
        values = urllib.parse.parse_qs(query).get("t", [])
        token = self._own_token()
        return bool(values) and token is not None and _safe_compare(values[0], token)

    def _origin_ok(self, allow_absent=False):
        """A page's own origin: http://127.0.0.1:<port> locally, https://<allowed host> remotely. Absent only where the caller says (the app's flags)."""
        origin = self.headers.get("Origin")
        if origin is None:
            return allow_absent
        if self._kind == "local":
            return origin == f"http://127.0.0.1:{self.server.server_port}"
        return origin == self._remote_hosts().get(self.headers.get("Host", "").lower())

    def _forbidden(self):
        self._send(403, b"forbidden\n", "text/plain; charset=utf-8")

    def _discard_body(self):
        """A POST refused before its body was read: take up to the declared length (bounded) off the socket first, so closing or reusing the
        connection does not reset a client that is still sending (Windows turns unread input into a reset that swallows the response)."""
        if getattr(self, "_body_read", True) or self.command != "POST":
            return
        self._body_read = True
        self.close_connection = True  # whatever was not taken (a body over the bound, a short sender) must not be parsed as the next request
        try:
            left = min(max(int(self.headers.get("Content-Length", "0")), 0), _MAX_BODY)
        except ValueError:
            return
        previous = self.connection.gettimeout()
        try:
            self.connection.settimeout(2)
            while left > 0:
                chunk = self.rfile.read(min(left, 65536))
                if not chunk:
                    break
                left -= len(chunk)
        except (OSError, ValueError):
            pass
        finally:
            try:
                self.connection.settimeout(previous)
            except OSError:
                pass

    def _send(self, status, data=b"", content_type="application/octet-stream", extra=None, head=False):
        self._discard_body()
        self.send_response(status)
        if self.close_connection and self.command == "POST":
            self.send_header("Connection", "close")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if not head and data:
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    def _json(self, status, payload):
        self._send(status, _json_bytes(payload), "application/json; charset=utf-8")

    def _hot_fields(self):
        hot = getattr(self.server, "hot", None)
        if hot is None:
            return {}
        return {"asset_version": review_hot_update.asset_signature(), "code_version": hot.started_code, "updating": hot.updating, "update_failed": hot.failed}

    def _admin_ok(self):
        """Admin endpoints (hot update) are for the local CLI: loopback peer, our own Host, and no Origin (a browser page always sends one)."""
        if getattr(self.server, "hot", None) is None or self._kind != "local" or self.client_address[0] != "127.0.0.1" or self.headers.get("Origin") is not None:
            self._send(403, b"forbidden\n", "text/plain; charset=utf-8")
            return False
        return True

    def _shutdown(self):
        """POST /api/admin/shutdown: loopback peer, our own Host, the token, and an Origin that is either absent (the CLI) or this page's own."""
        origin = self.headers.get("Origin")
        if self._kind != "local" or self.client_address[0] != "127.0.0.1" or not self._token_header_ok() or (origin is not None and origin != f"http://127.0.0.1:{self.server.server_port}"):
            self._send(403, b"forbidden\n", "text/plain; charset=utf-8")
            return
        reason = review_hot_update.shutdown_reason(self.server)
        if reason:
            self._json(409, {"error": "目前不能關閉：" + SHUTDOWN_BUSY.get(reason, reason), "reason": reason})
            return
        self._json(200, {"state": "stopping"})
        review_hot_update.stop_server(self.server)

    def parse_request(self):
        ok = super().parse_request()
        hot = getattr(self.server, "hot", None)
        path = urllib.parse.urlsplit(self.path).path if ok else ""
        if ok and hot is not None and path not in review_hot_update.LIGHT_PATHS and not path.startswith("/audio/") and not _PEAKS_PATH.fullmatch(path):
            self._counted = True
            hot.enter()  # a save, export or page load in flight keeps a hot update waiting
        return ok

    def handle_one_request(self):
        self._counted = False
        self._body_read = False
        try:
            super().handle_one_request()
        finally:
            if self._counted:
                self._counted = False
                self.server.hot.leave()

    def _check_host(self):
        if not self._host_ok():
            self._send(403, b"forbidden\n", "text/plain; charset=utf-8")
            return False
        return True

    def do_GET(self):
        if not self._check_host():
            return
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/":
            try:
                data = (pathlib.Path(__file__).parent / "review_page" / "index.html").read_bytes()
            except OSError:
                self._send(404, b"not found\n", "text/plain; charset=utf-8")
                return
            data = data.replace(b"__ASSET_VERSION__", review_hot_update.asset_signature().encode("ascii"))  # what this page was served with: the poll compares against it
            self._send(200, data, "text/html; charset=utf-8")
            return
        if parsed.path == "/api/admin/version":
            if self._admin_ok():
                self._json(200, self.server.hot.info())
            return
        if parsed.path == "/api/songs":
            if not self._token_header_ok():
                self._send(403, b"forbidden\n", "text/plain; charset=utf-8")
                return
            with self.server.store.lock:
                payload = [{"index": index, "song": song["song"], "report": song["report"], "rows": len(song["rows"]), "review_rows": song["review_rows"], "read_only": song["read_only"], "read_only_reason": song["read_only_reason"], "entry_model": song.get("entry_model"), "manual_edited": song.get("manual_edited", False), "load_error": song.get("load_error"), "song_risk": song.get("song_risk"), "server_read_only": self.server.store.read_only} for index, song in enumerate(self.server.store.songs)]
            self._json(200, payload)
            return
        if parsed.path == "/api/version":
            if not self._token_header_ok():
                self._send(403, b"forbidden\n", "text/plain; charset=utf-8")
                return
            store = self.server.store
            generation = store.refresh_if_changed()
            payload = {"generation": generation, "port_notice": getattr(self.server, "port_notice", ""), "checklist_notice": store.checklist_notice}
            payload.update(self._hot_fields())
            since = urllib.parse.parse_qs(parsed.query).get("since", [""])[0]
            if since.isdigit() and int(since) != generation:
                kind, songs, count = store.changes_since(int(since))
                payload["change"] = {"kind": kind, "songs": songs, "count": count}
            self._json(200, payload)
            return
        if parsed.path == "/api/status":
            if not self._token_header_ok():
                self._send(403, b"forbidden\n", "text/plain; charset=utf-8")
                return
            self._json(200, {**self.server.store.status(), **self._hot_fields()})  # lock-free: answers while a reload or export holds the store lock
            return
        if parsed.path == "/api/jobs":
            if not self._token_header_ok():
                self._send(403, b"forbidden\n", "text/plain; charset=utf-8")
                return
            runner = getattr(self.server, "jobs", None)
            if self._kind == "remote":
                runner = None  # aligning and importing touch the PC's files and start processes: never offered to a remote page
            self._json(200, {"import_enabled": runner is not None and not self.server.store.read_only,
                             "jobs": runner.snapshot() if runner is not None else []})
            return
        if parsed.path == "/api/remote/lookup":
            self._lookup(parsed.query)
            return
        if parsed.path == "/api/remote/pairing":
            if self._kind != "local" or not self._token_header_ok():
                self._forbidden()
                return
            self._json(200, self._pairing())
            return
        if parsed.path == "/api/excluded":
            if not self._token_header_ok():
                self._send(403, b"forbidden\n", "text/plain; charset=utf-8")
                return
            with self.server.store.lock:
                payload = {"excluded_files": [path.name for path in self.server.store.excluded]}
                if self.server.store.hidden_count():  # only with a checklist that hid something: the answer is otherwise what it always was
                    payload["checklist_hidden"] = self.server.store.hidden_count()
            self._json(200, payload)
            return
        if parsed.path == "/api/find":  # the song finder: every song by name, the checklist-hidden ones included (an empty query lists only those)
            if not self._token_header_ok():
                self._send(403, b"forbidden\n", "text/plain; charset=utf-8")
                return
            wanted = urllib.parse.parse_qs(parsed.query).get("q", [""])[0].strip().casefold()
            store = self.server.store
            found = []
            with store.lock:
                songs, numbers = store.lookup_pool()
                for song, number in zip(songs, numbers):
                    if not wanted and number < HIDDEN_INDEX_BASE:
                        continue
                    if wanted and wanted not in (str(song.get("song", "")) + " " + store._title(song)).casefold():
                        continue
                    found.append({"index": number, "song": song["song"], "report": song["report"], "hidden": number >= HIDDEN_INDEX_BASE, "read_only_reason": song.get("read_only_reason")})
                    if len(found) >= 30:
                        break
                hidden_total = store.hidden_count()
            self._json(200, {"songs": found, "hidden_total": hidden_total})
            return
        match = re.fullmatch(r"/api/song/(\d+)", parsed.path)
        if match:
            if not self._token_header_ok():
                self._send(403, b"forbidden\n", "text/plain; charset=utf-8")
                return
            # The list is already in memory and kept current by the version poll: re-reading the report from disk here, under the store lock,
            # made a page load of 220 songs a ~20 s serial queue that starved /api/version, saves and exports (and every F5 started it again).
            song = self.server.store.cached_song(int(match.group(1)))
            if song is None:
                self._json(404, {"error": "not found"})
            else:
                self._json(200, _public_song(song, self.server.store.read_only))
            return
        match = re.fullmatch(r"/api/song/(\d+)/peaks", parsed.path)
        if match:
            self._serve_peaks(int(match.group(1)), parsed.query)
            return
        match = re.fullmatch(r"/audio/(\d+)/(flac|stem|harm)", parsed.path)
        if match:
            self._serve_audio(int(match.group(1)), match.group(2), parsed.query, False)
            return
        self._send(404, b"not found\n", "text/plain; charset=utf-8")

    def do_HEAD(self):
        if not self._check_host():
            return
        parsed = urllib.parse.urlsplit(self.path)
        match = re.fullmatch(r"/audio/(\d+)/(flac|stem|harm)", parsed.path)
        if match:
            self._serve_audio(int(match.group(1)), match.group(2), parsed.query, True)
            return
        self._send(405, b"method not allowed\n", "text/plain; charset=utf-8")

    _IMPORT_POSTS = ("/api/pick", "/api/import/inspect", "/api/import/lyrics", "/api/jobs")
    _LOCAL_ONLY_POSTS = ("/api/remote/reset-token",)  # the pairing panel: never from a remote page

    def _pairing(self):
        server = self.server
        hosts = self._remote_hosts()
        info = review_remote.pairing_info(hosts, getattr(server, "remote_token", ""), server.server_port)
        if info["enabled"]:
            info["qr_url_svg"] = qr_encoder.svg(info["url"])
            info["qr_app_svg"] = qr_encoder.svg(info["app_link"])
        return info

    def _lookup(self, query):
        """GET /api/remote/lookup: the phone app asks for the LRC of the song it is playing. Token only (a read has no Origin)."""
        if not self._token_header_ok():
            self._forbidden()
            return
        values = urllib.parse.parse_qs(query)
        def field(name):
            return values.get(name, [""])[0]
        store = self.server.store
        def identity(i):
            pool, position = store._pool(i)
            return (str(pool[position].get("report")), str(pool[position].get("audio_path"))) if pool is not None else None
        with store.lock:
            songs, numbers = store.lookup_pool()  # every song, the ones the checklist hides included: a phone wants the finished lyrics too
            index, candidates = review_remote.stem_match(songs, field("file"))
            if candidates:  # one stem on several songs: narrowed to the one whose audio exists only when the phone's duration matches that song; a gone audio alone is no proof (another album's track)
                alive = [item for item in candidates if _path_is_file(songs[item["index"]]["audio_path"])]
                try:
                    wanted_s = float(field("duration_ms")) / 1000.0 if field("duration_ms") else None
                except ValueError:
                    wanted_s = None
                def near(item):  # a real (positive) duration within the tolerance of the phone's; a missing or zero one proves nothing
                    seconds = songs[item["index"]].get("duration_seconds") or 0.0
                    return seconds > 0 and abs(seconds - wanted_s) <= review_remote.DURATION_TOLERANCE_S
                if len(alive) == 1 and wanted_s is not None and wanted_s > 0 and near(alive[0]) and not any(near(item) for item in candidates if item is not alive[0]):  # same-length tracks give no proof
                    index, candidates = alive[0]["index"], None
            snapshot = review_remote.tag_snapshot(songs, field("duration_ms") or None) if index is None and not candidates else None
            if index is not None:
                index = numbers[index]
            if candidates:
                candidates = [{**item, "index": numbers[item["index"]]} for item in candidates]
            if snapshot is not None:
                snapshot = [(numbers[item[0]], item[1], item[2], {**item[3], "index": numbers[item[0]]}) for item in snapshot]
            chosen = identity(index) if index is not None else None
        if snapshot is not None:
            # The title + artist fallback opens audio files: read the tags with the store lock free, then check the list did not change.
            index, candidates = review_remote.tag_match(snapshot, field("title"), field("artist"))
            chosen = next(((item[1], item[2]) for item in snapshot if item[0] == index), None) if index is not None else None
        with store.lock:
            if index is not None and identity(index) != chosen:
                self._json(409, {"error": "the song list changed; look the song up again", "code": "song_changed"})
                return
            if index is None:
                if candidates:
                    self._json(409, {"error": "more than one song matches", "code": "ambiguous", "candidates": candidates})
                else:
                    self._json(404, {"error": "no song matches", "code": "no_match"})
                return
            song = store.cached_song(index)
            output = song.get("output")
            if output is None or not pathlib.Path(output).is_file():
                self._json(404, {"error": "lrc-missing", "code": "lrc_missing", "index": index, "song": song["song"]})
                return
            refusal = _encoding_refusal(pathlib.Path(output))
            if refusal:
                self._json(*refusal)
                return
            try:
                raw = _read_lrc(output)
            except LrcDecodeError:
                self._json(403, {"error": "lrc-undecodable", "code": "lrc_undecodable", "index": index})
                return
            sha = _sha256_bytes(raw)
            song_id = str(song["report"])
            # The validator covers what the 200 body says besides the text: a re-sort changes the index and the song identity, and a client
            # that kept the old validator must get the new body, not a 304 that leaves it with a stale index.
            song = store.song(index)
            has_flags = bool((song.get("flags") or {}).get("active"))  # part of the 200 body, so part of the validator
            tag = f"{sha}-{index}-{hashlib.sha256(song_id.encode('utf-8', 'surrogatepass')).hexdigest()[:12]}-f{int(has_flags)}"
            etag = {"ETag": f'"{tag}"'}
            wanted = self.headers.get("If-None-Match", "").strip()
            if wanted.startswith("W/"):
                wanted = wanted[2:]
            if wanted.strip('"') == tag:
                self._send(304, b"", "application/json; charset=utf-8", etag)
                return
            entries = [{"entry": row["entry"], "line_key": row.get("line_key"), "cs": row.get("current_cs"), "lines": list(row.get("lyrics") or [])} for row in song.get("rows", [])]
            text = _strip_marks(raw)[0].decode("utf-8", "replace").lstrip("\ufeff")
            payload = {"index": index, "song_id": song_id, "song": song["song"], "lrc_sha256": sha, "lrc_text": text, "entries": entries,
                       "has_flags": has_flags}
        self._send(200, _json_bytes(payload), "application/json; charset=utf-8", etag)

    def do_POST(self):
        if not self._check_host():
            return
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/api/admin/hot-update":
            if self._admin_ok():
                self._json(200, {"state": self.server.hot.request(), **self.server.hot.info()})
            return
        if parsed.path == "/api/admin/shutdown":
            self._shutdown()
            return
        match = re.fullmatch(r"/api/song/(\d+)/(save|decision|export|rollback|romaji|convert|flag|flag-resolve)", parsed.path)
        cancel = re.fullmatch(r"/api/jobs/([A-Za-z0-9_]+)/cancel", parsed.path)
        local_only = cancel or parsed.path in self._IMPORT_POSTS or parsed.path in self._LOCAL_ONLY_POSTS
        if not match and not local_only:
            self._send(404, b"not found\n", "text/plain; charset=utf-8")
            return
        if local_only and self._kind != "local":
            self._forbidden()  # a remote page may review and save; it may not import, align or pair
            return
        if not self._token_header_ok() or not self._origin_ok(allow_absent=bool(match and match.group(2) == "flag")):
            self._forbidden()
            return
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
            self._send(415, b"unsupported media type\n", "text/plain; charset=utf-8")
            return
        try:
            length = int(self.headers.get("Content-Length", "-1"))
        except ValueError:
            length = -1
        if length < 0 or length > _MAX_BODY:
            self._send(413, b"request too large\n", "text/plain; charset=utf-8")
            return
        self._body_read = True
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeError, ValueError, RecursionError):
            self._send(400, b"invalid json\n", "text/plain; charset=utf-8")
            return
        if not isinstance(body, dict):
            self._send(400, b"invalid json\n", "text/plain; charset=utf-8")
            return
        try:
            json.dumps(body, ensure_ascii=False).encode("utf-8")  # a lone surrogate (a truncated emoji) cannot be written as UTF-8
        except UnicodeEncodeError:
            self._json(400, {"error": "送出的內容裡有不完整的字元（例如被截斷的表情符號，或檔名裡的壞字），沒有處理。請刪掉那個字元，或先把檔案改名後再試。", "code": "bad_text"})
            return
        except RecursionError:
            self._send(400, b"invalid json\n", "text/plain; charset=utf-8")
            return
        if not match:
            self._handle_import(parsed.path, cancel, body)
            return
        waited = time.perf_counter()
        with self.server.store.lock:
            lock_wait = round((time.perf_counter() - waited) * 1000)
            # A decision only appends to its log: it needs the rows already in memory, not a re-read of the report.
            song = (self.server.store.cached_song if match.group(2) in ("decision", "romaji", "flag", "flag-resolve") else self.server.store.song)(int(match.group(1)))
            if song is None and int(match.group(1)) >= HIDDEN_INDEX_BASE and not self.server.store.read_only:  # a number the lookup handed out, since rebuilt or listed
                self._json(409, {"error": "the song list changed; look the song up again", "code": "song_changed"})
                return
            if song is None or self.server.store.read_only:
                self._json(403, {"error": "read-only"})
                return
            if match.group(2) in ("flag", "flag-resolve"):
                status, result = (_record_flag if match.group(2) == "flag" else _resolve_flag)(song, body, self._kind)
                if status == 200 and result.pop("_changed", False):
                    result["generation"] = self.server.store.absorb_change(int(match.group(1)))
                    if match.group(2) == "flag-resolve":
                        result["song"] = _public_song(self.server.store.cached_song(int(match.group(1))), self.server.store.read_only)
                self._json(status, result)
                return
            # A song number is only a position in a list that can be re-sorted: the writes with no content check of their own
            # (decision, romaji, export) must name the song the page meant, and any other write may.
            # A page loaded before a hot update sends no song_id at all and cannot show an error for a decision (it only logs to
            # its console), so a decision without one is still recorded (an append-only log); a romaji or export is refused with
            # a message that page shows as it is.
            if "song_id" not in body and match.group(2) in ("romaji", "export", "rollback"):
                self._json(409, {"error": PAGE_OUTDATED_MESSAGE, "page_outdated": True})
                return
            if "song_id" in body or match.group(2) in ("romaji", "export", "rollback"):
                if not _same_report(body.get("song_id"), song["report"]):
                    self._json(409, {"error": "歌曲清單已變動，這個操作沒有寫入任何東西，請重新載入頁面（the song list changed; nothing was written）", "song_changed": True})
                    return
            body.pop("song_id", None)
            if match.group(2) == "decision":
                status, result = _record_decision(song, body)
                if status == 200:
                    self.server.store.absorb_own_file(_decisions_path(song))  # our own log line: not a change, no re-read, no refresh
                self._json(status, result)
                return
            if match.group(2) == "romaji":
                status, result = _save_romaji(song, body)
                self._json(status, result)
                return
            if match.group(2) == "export":
                store = self.server.store
                try:
                    status, result = _export_song(song, body, store.report_dir, store)
                except BaseException:
                    store.update_export_status(active=False)
                    raise
                if status == 200 and not body.get("check"):
                    work_dir, song_name, archive = result.pop("_log")
                    result["timings"] = {"lock_wait": lock_wait, **result["timings"]}  # first: time spent waiting for the store lock, outside `total`
                    store.update_export_status(step="store_refresh")
                    step = time.perf_counter()
                    store.refresh_song(int(match.group(1)), [archive["to"]] if archive.get("to") else [])  # this song only, never a full reload
                    result["timings"]["store_refresh"] = round((time.perf_counter() - step) * 1000)
                    result["timings"]["total"] = round((time.monotonic() - (store.export_status.get("started") or time.monotonic())) * 1000)
                    result["generation"] = store.generation
                    if getattr(store, "other_changes", False):
                        result["other_changes"] = True
                    _export_log(work_dir, song_name, "ok", archive, "", result["timings"], 0)
                    store.update_export_status(active=False)
                self._json(status, result)
                return
            if match.group(2) == "rollback":
                store = self.server.store
                status, result = _rollback_song(song, body, store.report_dir, store)
                if status == 200 and not body.get("check"):
                    work_dir, song_name, archive = result.pop("_log")
                    index = int(match.group(1))
                    if index >= HIDDEN_INDEX_BASE:
                        index = store.list_hidden(index)  # a song the checklist hid joins the list now (and stays after a rebuild)
                    store.refresh_song(index)
                    result["index"] = index
                    result["generation"] = store.generation
                    result["song"] = _public_song(store.cached_song(index), store.read_only)
                    _export_log(work_dir, song_name, "rollback", archive, "unchanged" if result["unchanged"] else "", result["timings"], 0)
                self._json(status, result)
                return
            status, result = (_convert_song if match.group(2) == "convert" else _save_song)(song, body)
            if status != 200:
                self._json(status, result)
                return
            payload = _public_song(result, self.server.store.read_only)
            payload["generation"] = self.server.store.generation if result.get("converted") == 0 else self.server.store.absorb_change(int(match.group(1)))  # the saving page adopts it, so its poll does not reload everything
            self._json(200, payload)

    def _handle_import(self, path, cancel, body):
        if path == "/api/remote/reset-token":
            if not self._remote_hosts():
                self._json(409, {"error": "remote mode is off"})
                return
            self.server.remote_token = review_remote.load_remote_token(rotate=True)
            self._json(200, self._pairing())
            return
        runner = getattr(self.server, "jobs", None)
        if runner is None or self.server.store.read_only:
            self._json(403, {"error": "import disabled"})
            return
        if path == "/api/pick":
            status, result = _pick_paths(str(body.get("kind", "audio")))
        elif path == "/api/import/inspect":
            status, result = 200, _inspect_imports(body.get("paths"))
        elif path == "/api/import/lyrics":
            status, result = _write_lyrics(str(body.get("audio", "")), body.get("text"), body.get("source"))
        elif path == "/api/jobs":
            status, result = runner.enqueue(body.get("items"))
        else:
            status, result = runner.cancel(cancel.group(1))
        self._json(status, result)

    def _serve_audio(self, index, kind, query, head):
        if not self._token_query_ok(query):
            self._send(403, b"forbidden\n", "text/plain; charset=utf-8", head=head)
            return
        song = self.server.store.song(index)
        if song is None:
            self._send(404, b"not found\n", "text/plain; charset=utf-8", head=head)
            return
        raw = pathlib.Path({"flac": song["audio_path"], "stem": song["ctc_audio_path"], "harm": song.get("harmony_audio_path") or ""}[kind])
        if kind == "harm" and not song.get("has_harmony"):
            self._send(404, b"not found\n", "text/plain; charset=utf-8", head=head)
            return
        if not raw.is_file():
            self._send(404, b"not found\n", "text/plain; charset=utf-8", head=head)
            return
        try:
            size = raw.stat().st_size
            range_value = self.headers.get("Range", "")
            match = _RANGE_RE.fullmatch(range_value)
            start, end, status = 0, size - 1, 200
            extra = {"Accept-Ranges": "bytes"}
            if match:
                left, right = match.groups()
                if not left and not right:
                    match = None
                elif not left:
                    length = int(right)
                    if size == 0 or length == 0:
                        self._send(416, b"", "application/octet-stream", {"Content-Range": f"bytes */{size}"}, head=head)
                        return
                    start = max(0, size - length)
                else:
                    start = int(left)
                    if start >= size:
                        self._send(416, b"", "application/octet-stream", {"Content-Range": f"bytes */{size}"}, head=head)
                        return
                    if right:
                        candidate_end = int(right)
                        if candidate_end < start:
                            match = None
                        else:
                            end = min(candidate_end, size - 1)
                    else:
                        end = size - 1
                if match:
                    status = 206
                    extra["Content-Range"] = f"bytes {start}-{end}/{size}"
            if status == 200:
                start, end = 0, size - 1
            length = max(0, end - start + 1)
            suffix = raw.suffix.casefold()
            mime = "audio/flac" if suffix == ".flac" else "audio/mp4" if suffix == ".m4a" else "audio/mpeg" if suffix == ".mp3" else "audio/wav" if suffix == ".wav" else "application/octet-stream"
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            for key, value in extra.items():
                self.send_header(key, value)
            self.end_headers()
            if not head and length:
                self.connection.settimeout(self.AUDIO_WRITE_TIMEOUT)
                with raw.open("rb") as handle:
                    handle.seek(start)
                    remaining = length
                    while remaining:
                        block = handle.read(min(65536, remaining))
                        if not block:
                            break
                        try:
                            self.wfile.write(block)
                        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                            break
                        remaining -= len(block)
        except (OSError, ConnectionResetError, BrokenPipeError):
            return

    def _serve_peaks(self, index, query):
        if not self._token_query_ok(query):
            self._send(403, b"forbidden\n", "text/plain; charset=utf-8")
            return
        try:
            from_cs, to_cs, bins = _parse_peaks_query(query)
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
            return
        song = self.server.store.cached_song(index)
        if song is None:
            self._json(404, {"error": "not found"})
            return
        pre = getattr(self.server, "peaks", None)
        if pre is not None:
            payload = review_peaks.cached_window(pre.directory, song.get("ctc_audio_path", ""), song.get("audio_path", ""), from_cs, to_cs, bins)
            if payload is not None:
                self._json(200, payload)
                return
        try:
            payload = _read_song_peaks(song.get("ctc_audio_path", ""), song.get("audio_path", ""), from_cs, to_cs, bins)
        except ValueError as exc:
            self._json(415, {"error": str(exc)})
            return
        except OSError:
            self._json(404, {"error": "audio not found"})
            return
        except Exception:
            self._json(415, {"error": "audio cannot be decoded for peaks"})
            return
        self._json(200, payload)



def _read_targets_file(path):
    try:
        lines = pathlib.Path(path).expanduser().read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        print(f"WARN: review targets file unavailable: {path} ({exc})", file=sys.stderr)
        return []
    targets = []
    seen = set()
    for line in lines:
        value = line.strip()
        if not value:
            continue
        key = value.casefold()
        if key not in seen:
            seen.add(key)
            targets.append(value)
    return targets


def _warn_missing_targets(targets):
    seen = set()
    for raw in targets:
        value = str(raw).strip()
        if not value:
            continue
        key = value.casefold()
        if key in seen:
            continue
        seen.add(key)
        try:
            exists = pathlib.Path(value).expanduser().exists()
        except (OSError, ValueError):
            exists = False
        if not exists:
            print(f"WARN: review target not found: {value}", file=sys.stderr)


SHUTDOWN_BUSY = {"save or request in flight": "還有儲存或請求進行中，請稍候再試", "export active": "正在匯出，請等匯出完成", "reload active": "正在重新掃描，請稍候再試",
                 "alignment job active": "還有對齊工作在跑，請等它完成或先取消", "update in progress": "伺服器正在更新，請稍候再試"}
DEFAULT_REVIEW_PORT = 58400
PORT_FALLBACK_SPAN = 20


def default_port():
    """The review page keeps its drafts in localStorage, which is per origin: a stable port is what lets them survive a restart."""
    try:
        return int(os.environ.get("LRC_REVIEW_PORT", "") or DEFAULT_REVIEW_PORT)
    except ValueError:
        return DEFAULT_REVIEW_PORT


class ReviewHTTPServer(http.server.ThreadingHTTPServer):
    """A busy port must really fail: on Windows SO_REUSEADDR lets a second server bind a port the first still answers on."""
    allow_reuse_address = False
    request_queue_size = 128  # the default 5 refuses connections when a reverse proxy (tailscale serve over HTTP/2) opens ~40 backend connections at once: a 502 per refused one

    def server_bind(self):
        if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def port_busy_notice(wanted, used):
    return f"{wanted} 已被佔用（可能有另一個 Review LRC 還開著），改用 {used}；此埠的暫存草稿不會跨埠號"


def bind_server(port, handler=None):
    """Bind 127.0.0.1:port; when it is busy, try the next PORT_FALLBACK_SPAN ports, then an OS-chosen one. Port 0 (tests) keeps the OS-chosen port.
    The returned server carries port_notice when it is not on the port that was asked for."""
    handler = handler or ReviewHandler
    port = int(port)
    if port == 0:
        server = ReviewHTTPServer(("127.0.0.1", 0), handler)
        server.port_notice = ""
        return server
    for candidate in range(port, port + PORT_FALLBACK_SPAN + 1):
        try:
            server = ReviewHTTPServer(("127.0.0.1", candidate), handler)
        except OSError:
            continue
        server.port_notice = port_busy_notice(port, candidate) if candidate != port else ""
        return server
    server = ReviewHTTPServer(("127.0.0.1", 0), handler)
    server.port_notice = port_busy_notice(port, server.server_port)
    return server


def _announce_running_instance(found, no_browser):
    """Open the holder's page only with the tokenized URL its /api/admin/version gave: the token-free one in the lock loads the shell but cannot authenticate /api/songs."""
    if found["answering"]:
        print(f"Review LRC 已在執行（埠 {found['port']}），直接開啟它：{found['url']}", flush=True)
        if found["url"] and not no_browser:
            webbrowser.open(found["url"])
            time.sleep(3)  # long enough to read the line before a launcher window closes
    else:
        print(f"Review LRC 正在啟動或忙碌中（pid {found['pid']}），請稍後再開", flush=True)


def run_server(targets, report_dir=None, port=0, no_browser=False, read_only=False, dump_summary=False, targets_file=None, remote_hosts=None, checklist=None, checklist_statuses=None):
    remote_hosts = review_remote.parse_remote_hosts(remote_hosts or ())  # also reads LRC_REVIEW_REMOTE_HOSTS; a bad name stops the start before anything is bound
    report_dir = pathlib.Path(report_dir).expanduser().resolve() if report_dir else runtime_paths.reports_dir()
    explicit_targets = bool(targets) or targets_file is not None
    target_list = list(targets or [])
    if targets_file is not None:
        target_list.extend(_read_targets_file(targets_file))
    _warn_missing_targets(target_list)
    instance = None
    unguarded = False
    if port and not explicit_targets and not read_only and not dump_summary and not os.environ.get(review_hot_update.HANDOFF_ENV):
        # Single instance per install + report folder: a server that is busy (a full rebuild, low memory) cannot answer a probe, so the lock file
        # decides, not the HTTP answer. A launch that finds a live holder never binds another port; it waits for the holder's URL and exits.
        guard_busy = False
        for _attempt in range(0 if os.environ.get("LRC_ALLOW_SECOND_INSTANCE") == "1" else 5):  # the escape hatch skips the lock, not the port probe below
            instance, holder = review_hot_update.claim_instance(report_dir)
            if instance is not None:
                break
            if holder.get("guard_busy"):
                guard_busy = True  # another launch (or a stuck process) holds the guard: nothing is known about a holder, so no second server may start
                continue
            guard_busy = False
            found = review_hot_update.running_instance(report_dir, review_hot_update.instance_wait_seconds())
            if found is not None:
                _announce_running_instance(found, no_browser)
                return None
        if instance is None and guard_busy:
            text = "the single-instance guard could not be acquired; a live Review LRC may be starting, so no second server is started"
            review_hot_update.log_instance(report_dir, text)
            print("Review LRC：" + text, file=sys.stderr, flush=True)
            return None
        if instance is None:  # a holder that keeps appearing and vanishing, or the escape hatch: run unguarded rather than not at all
            instance = review_hot_update.InstanceLock(report_dir)
            unguarded = True
        elif instance.problem:  # the lock folder is unusable (cannot open or write): nothing to guard with, so start, and say so
            review_hot_update.log_instance(report_dir, "starting unguarded: " + instance.problem)
            print("Review LRC：starting without the single-instance lock (" + instance.problem + ")", file=sys.stderr, flush=True)
            unguarded = True
        existing = review_hot_update.existing_server(int(port))
        if existing:
            # a server of this install without a lock (started before the guard existed) already holds the port: use it (drafts are per port)
            if not unguarded:
                instance.release()
            _announce_running_instance({"port": existing["port"], "url": existing["url"], "answering": True}, no_browser)
            return None
        import atexit
        atexit.register(instance.release)
    store = ReviewStore(report_dir, target_list, read_only=read_only, scan_report_dir=not explicit_targets,
                        checklist=None if explicit_targets else checklist, checklist_statuses=checklist_statuses)
    # The 220 loaded songs are a few million long-lived objects: a full garbage collection that lands inside an export or a page
    # request freezes the whole server for most of a second. Moving them out of the collector's sight keeps those pauses away.
    gc.collect()
    gc.freeze()
    if dump_summary:
        for song in store.songs:
            share = sum(len({item.get("cs") for item in row.get("candidates", [])}) >= 2 for row in song["rows"])
            print(json.dumps({"song": song["song"], "rows": len(song["rows"]), "review_rows": song["review_rows"], "read_only": song["read_only"], "reason": song["read_only_reason"], "entry_model": song.get("entry_model"), "has_flac": _path_is_file(song["audio_path"]), "has_stem": _path_is_file(song["ctc_audio_path"]), "share_rows": share}, ensure_ascii=True))
        return None
    handoff = bool(os.environ.get(review_hot_update.HANDOFF_ENV))
    if os.environ.get(review_hot_update.BANNER_ENV):
        print(review_hot_update.BANNER_TEXT, flush=True)
    if handoff:
        # A hot-update replacement: the old server still owns the port. Say we are loaded, wait until it frees the port, bind exactly that port.
        if not review_hot_update.replacement_handshake(port):
            return None
        server = None
        end = time.monotonic() + 15
        while server is None:
            try:
                server = ReviewHTTPServer(("127.0.0.1", int(port)), ReviewHandler)
                server.port_notice = ""
            except OSError:
                if time.monotonic() > end:
                    return None
                time.sleep(0.1)
        no_browser = True
    else:
        server = bind_server(port)
        if instance is not None:
            instance.publish(server.server_port)
    server.store = store
    server.jobs = None if (read_only or os.environ.get("LRC_NO_REVIEW") == "1") else JobRunner(store, report_dir)
    server.token = (os.environ.get(review_hot_update.TOKEN_ENV) if handoff else "") or secrets.token_urlsafe(32)
    server.remote_hosts = remote_hosts
    server.remote_token = review_remote.load_remote_token() if remote_hosts else ""
    server.peaks = None
    if os.environ.get("LRC_NO_PEAKS_CACHE") != "1":
        server.peaks = review_peaks.PeakPrecomputer(store, extra_busy=lambda: bool(getattr(getattr(server, "hot", None), "inflight", 0)),
                                                    log=(lambda text: print(text, file=sys.stderr, flush=True)) if os.environ.get("LRC_PEAKS_LOG") == "1" else None)
    server.hot = review_hot_update.HotUpdater(server, log_dir=report_dir.parent, interval=float(os.environ.get("LRC_HOT_UPDATE_INTERVAL") or 5)) if os.environ.get("LRC_NO_HOT_UPDATE") != "1" else None
    if server.port_notice:
        print(server.port_notice, file=sys.stderr, flush=True)
    url = f"http://127.0.0.1:{server.server_port}/#t={urllib.parse.quote(server.token)}"
    print(json.dumps({"url": url, "token": server.token, "songs": len(store.songs), "excluded": len(store.excluded),
                      "excluded_files": [path.name for path in store.excluded]}, ensure_ascii=False), flush=True)
    if remote_hosts and not handoff:
        print("remote mode ON (the remote token is not printed; open the pairing panel on the local page): " + ", ".join(review_remote.base_urls(remote_hosts)), flush=True)
    if handoff:
        if os.environ.get(review_hot_update.OWNS_LOCK_ENV) == "1":  # only when the replaced server held the lock: an explicit-target or read-only one never did
            instance, why = review_hot_update.restore_lock(report_dir, server.server_port)  # the old process holds the lock until it exits right after this
            if why:
                # Serving without the lock would leave the dead old pid in it for the next launch to claim. Give the port back without a bound marker:
                # the old server confirms this process dead, writes the lock back and rebinds.
                review_hot_update.log_instance(report_dir, "hand-over: the lock was not taken over (%s); the replacement exits" % why)
                server.server_close()
                return None
            import atexit
            atexit.register(instance.release)
        review_hot_update.replacement_bound()
    if not no_browser:
        webbrowser.open(url)
    if server.peaks is not None:
        server.peaks.start()
    try:
        while True:
            server.serve_forever()
            hot = getattr(server, "hot", None)
            if hot is None or not hot.handing_over:
                break
            # A hot update closed this server's socket: either this process exits when the replacement is up, or it gets its port back here.
            hot.resume.wait()
            hot.resume.clear()
            if hot.resumed_server is None:
                break
            server = hot.resumed_server
            hot.resumed_server = None
    finally:
        if getattr(server, "peaks", None) is not None:
            server.peaks.stop()
        server.server_close()
        if instance is not None:
            instance.release()
    return server


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("targets", nargs="*")
    parser.add_argument("--report-dir", type=pathlib.Path)
    parser.add_argument("--port", type=int, default=default_port())
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--read-only", action="store_true")
    parser.add_argument("--dump-summary", action="store_true")
    parser.add_argument("--targets-file", type=pathlib.Path)
    parser.add_argument("--remote-host", action="append", default=[], metavar="NAME[:PORT]",
                        help="allow remote requests that name this Host (a tailnet name behind `tailscale serve`); repeatable; also LRC_REVIEW_REMOTE_HOSTS")
    parser.add_argument("--checklist", type=pathlib.Path, metavar="PATH",
                        help="a DF_checklist.md: list only the songs it marks 未審 or LOSS (a dragged file or folder bypasses it); also LRC_REVIEW_CHECKLIST")
    parser.add_argument("--checklist-status", action="append", default=[], metavar="STATUS[,STATUS]",
                        help="which checklist statuses stay listed (default: %s)" % ",".join(review_checklist.SHOWN_STATUSES))
    args = parser.parse_args()
    # no option, no environment: the install's review_checklist.cfg (the same file Review LRC.bat reads). A hot update re-runs this with the
    # old command line, so a server started without --checklist picks the filter up from the cfg without a restart.
    checklist = args.checklist or (os.environ.get("LRC_REVIEW_CHECKLIST") or None) or review_checklist.read_config(INSTALL_ROOT)
    statuses = [part.strip() for item in args.checklist_status for part in item.split(",") if part.strip()]
    return run_server(args.targets, args.report_dir, args.port, args.no_browser, args.read_only, args.dump_summary, args.targets_file, args.remote_host,
                      checklist=checklist, checklist_statuses=statuses or None)


if __name__ == "__main__":
    main()
