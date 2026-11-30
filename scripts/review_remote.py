"""Remote mode of the review server: allowed hosts, the persistent remote token, phone lookup matching and the flag sidecar.

The server still binds 127.0.0.1 only. A reverse proxy on the same machine (``tailscale serve``) forwards tailnet requests to it and keeps the
Host header the client used, so "remote" is decided by that header and never by the peer address (which is loopback for both).
Nothing here runs unless a remote host is configured.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import secrets
import unicodedata
import urllib.parse
from datetime import datetime, timezone

import runtime_paths

ENV_HOSTS = "LRC_REVIEW_REMOTE_HOSTS"
ENV_TOKEN_FILE = "LRC_REVIEW_REMOTE_TOKEN_FILE"
FLAGS_SUFFIX = ".review-flags.jsonl"
_HOST_RE = re.compile(r"^(?=.{1,253}$)([a-z0-9]([a-z0-9-]*[a-z0-9])?)(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*(:\d{1,5})?$")
_PROXY_HEADERS = ("X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto", "Forwarded", "Tailscale-User-Login", "Tailscale-Headers-Info")
_FLAG_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
DURATION_TOLERANCE_S = 2.0


def parse_remote_hosts(cli_values=(), env_value=None):
    """``NAME[:PORT]`` entries (repeatable option plus a comma list) -> {Host header value (lower case): origin}. Raises ValueError for an unusable entry.

    A bare name or ``name:443`` answers to ``name`` and ``name:443`` and its Origin is ``https://name``; any other port keeps the port in both."""
    raw = [str(item) for item in cli_values or ()]
    raw += str(os.environ.get(ENV_HOSTS, "") if env_value is None else env_value).split(",")
    hosts = {}
    for item in raw:
        item = item.strip().lower()
        if not item:
            continue
        if not _HOST_RE.match(item) or re.fullmatch(r"[\d.]+(:\d+)?", item) or item.split(":")[0] in ("localhost",) or item.endswith(".localhost"):
            raise ValueError(f"unusable remote host {item!r}: give a DNS name such as pc.example.ts.net[:8446]")
        name, _, port = item.partition(":")
        if port and not 1 <= int(port) <= 65535:
            raise ValueError(f"unusable remote host {item!r}: bad port")
        if port in ("", "443"):
            hosts[name] = hosts[f"{name}:443"] = f"https://{name}"
        else:
            hosts[item] = f"https://{item}"
    return hosts


def base_urls(hosts):
    """The distinct https base URLs of a host map, in a stable order."""
    seen = []
    for origin in hosts.values():
        if origin not in seen:
            seen.append(origin)
    return seen


def is_proxied(headers):
    """True when the request carries a reverse proxy's marks: such a request is never a local one, whatever Host it names."""
    return any(headers.get(name) is not None for name in _PROXY_HEADERS)


def token_path():
    override = os.environ.get(ENV_TOKEN_FILE, "").strip()
    return pathlib.Path(os.path.expandvars(override)).expanduser() if override else runtime_paths.project_root() / "outputs" / "review_remote_token.txt"


def _valid_token(text):
    return bool(re.fullmatch(r"[A-Za-z0-9_-]{32,}", text or ""))


def load_remote_token(path=None, rotate=False):
    """The persistent remote token (created on first use, rotated on request). Written beside the install, outside git."""
    path = pathlib.Path(path) if path else token_path()
    if not rotate:
        try:
            current = path.read_text(encoding="ascii").strip()
        except (OSError, UnicodeError):
            current = ""
        if _valid_token(current):
            return current
    token = secrets.token_urlsafe(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_name(path.name + f".{os.getpid()}.tmp")
    stage.write_text(token + "\n", encoding="ascii")
    os.replace(stage, path)
    return token


def pairing_info(hosts, token, port):
    """What the local pairing panel shows. ``hosts`` empty -> disabled."""
    bases = base_urls(hosts)
    if not bases:
        return {"enabled": False, "start_hint": f"set {ENV_HOSTS}=<name>[:port] (or --remote-host) and restart the server"}
    base = bases[0]
    quoted = urllib.parse.quote(token, safe="")
    return {"enabled": True, "base_url": base, "url": f"{base}/#t={quoted}", "other_urls": bases[1:],
            "app_link": f"chtholly://pair?url={urllib.parse.quote(base, safe='')}&t={quoted}", "local_port": port}


# --- lookup ---------------------------------------------------------------------------------------------------------------------------------

def _fold(text):
    return unicodedata.normalize("NFC", str(text or "")).casefold().strip()


def stem_of(name):
    """The audio file stem of a name or path as the phone sends it (either slash, extension optional)."""
    leaf = re.split(r"[\\/]", str(name or "").strip())[-1]
    stem = leaf.rsplit(".", 1)[0] if re.search(r"\.[A-Za-z0-9]{2,5}$", leaf) else leaf
    return _fold(stem)


def _tags_of(path):
    try:
        import mutagen
        info = mutagen.File(str(path), easy=True)
    except Exception:
        return "", ""
    if info is None or not getattr(info, "tags", None):
        return "", ""
    def first(key):
        value = info.tags.get(key)
        return str(value[0]) if value else ""
    return first("title"), first("artist")


_TAG_CACHE = {}
_TAG_CACHE_MAX = 4096


def cached_tags(path):
    """``_tags_of`` keyed by path + mtime + size, so a lookup does not reopen every audio file again."""
    try:
        stat = os.stat(path)
    except OSError:
        return "", ""
    key = str(path)
    stamp = (stat.st_mtime_ns, stat.st_size)
    hit = _TAG_CACHE.get(key)
    if hit and hit[0] == stamp:
        return hit[1]
    value = _tags_of(path)
    if len(_TAG_CACHE) >= _TAG_CACHE_MAX:
        _TAG_CACHE.clear()
    _TAG_CACHE[key] = (stamp, value)
    return value


def _entry(songs, index):
    song = songs[index]
    return {"index": index, "song": song.get("song"), "audio": pathlib.Path(song.get("audio_path") or "").name}


def stem_match(songs, file=""):
    """(index, None) | (None, candidates) | (None, None) = no stem hit, a title + artist lookup may follow. Pure list work: safe under the store lock."""
    stem = stem_of(file)
    if stem:
        hits = [i for i, s in enumerate(songs) if s.get("audio_path") and stem_of(s["audio_path"]) == stem]
        if len(hits) == 1:
            return hits[0], None
        if hits:
            return None, [_entry(songs, i) for i in hits]
    return None, None


def tag_snapshot(songs, duration_ms=None):
    """What the title + artist fallback needs from each song (copied, so the tag reads can run without the store lock):
    [(index, identity, audio_path, entry)] for the songs the duration filter keeps."""
    try:
        wanted_s = float(duration_ms) / 1000.0 if duration_ms not in (None, "") else None
    except (TypeError, ValueError):
        wanted_s = None
    snapshot = []
    for index, song in enumerate(songs):
        if not song.get("audio_path"):
            continue
        if wanted_s is not None and abs((song.get("duration_seconds") or 0.0) - wanted_s) > DURATION_TOLERANCE_S:
            continue
        snapshot.append((index, str(song.get("report")), str(song["audio_path"]), _entry(songs, index)))
    return snapshot


def tag_match(snapshot, title="", artist="", tags=None):
    """(index, None) | (None, candidates) | (None, []) over a ``tag_snapshot``; reads tags, so call it without the store lock."""
    tags = tags or cached_tags
    wanted_title, wanted_artist = _fold(title), _fold(artist)
    if not (wanted_title and wanted_artist):
        return None, []
    hits = []
    for item in snapshot:
        tag_title, tag_artist = tags(item[2])
        if _fold(tag_title) == wanted_title and _fold(tag_artist) == wanted_artist:
            hits.append(item)
    if len(hits) == 1:
        return hits[0][0], None
    return None, [item[3] for item in hits]


def match_song(songs, file="", title="", artist="", duration_ms=None, tags=None):
    """(index, None) | (None, candidates) | (None, []): file-name stem first, then title + artist within +-2 s of the duration.

    ``songs`` is the store's list. A stem shared by several songs is ambiguous and returns the candidates instead of guessing."""
    index, candidates = stem_match(songs, file)
    if index is not None or candidates:
        return index, candidates
    return tag_match(tag_snapshot(songs, duration_ms), title, artist, tags or _tags_of)


# --- flags ----------------------------------------------------------------------------------------------------------------------------------

def flags_path(edits_path):
    """The flag sidecar beside a song's edits log (same naming family as the decisions log)."""
    edits_path = pathlib.Path(edits_path)
    return edits_path.with_name(edits_path.name[:-len(".review-edits.json")] + FLAGS_SUFFIX)


def read_records(path):
    """Every well-formed JSON object line of the sidecar, in file order; a torn or foreign line is skipped, never repaired."""
    records = []
    try:
        data = pathlib.Path(path).read_bytes()
    except OSError:
        return records
    for line in data.split(b"\n"):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line.decode("utf-8"))
        except (UnicodeError, ValueError):
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def append_record(path, record):
    """Append one JSON line and fsync it. Old lines are never rewritten; a file whose last line was torn gets a newline first."""
    path = pathlib.Path(path)
    line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    needs_break = False
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            if handle.tell():
                handle.seek(-1, os.SEEK_END)
                needs_break = handle.read(1) != b"\n"
    except OSError:
        pass
    with path.open("ab") as handle:
        handle.write((b"\n" if needs_break else b"") + line)
        handle.flush()
        os.fsync(handle.fileno())


def active_flags(records):
    """Unresolved flags, oldest first. A resolve record names a flag_id; flag ids seen twice count once (the first line wins).

    Each returned flag is a copy that also carries where it sits now: ``bound_key`` / ``bound_sha`` (the line_key and LRC hash after every
    rebind record that starts from the flag's hash, in file order) and ``deleted`` (a save removed its line). The original records are not changed."""
    flags, resolved, rebinds = {}, set(), []
    for record in records:
        if record.get("type") == "rebind":
            if isinstance(record.get("from_sha256"), str) and isinstance(record.get("to_sha256"), str) and isinstance(record.get("map"), dict):
                rebinds.append(record)
            continue
        flag_id = record.get("flag_id")
        if not isinstance(flag_id, str):
            continue
        if record.get("type") == "resolve":
            resolved.add(flag_id)
        elif record.get("type") == "flag" and flag_id not in flags:
            flags[flag_id] = record
    result = []
    for flag_id, flag in flags.items():
        if flag_id in resolved:
            continue
        key, sha, deleted = flag.get("line_key"), flag.get("lrc_sha256"), False
        for rebind in rebinds:
            if deleted or rebind["from_sha256"] != sha:
                continue
            if key in rebind["map"]:
                target = rebind["map"][key]
                if target is None:
                    deleted = True
                else:
                    key = target
            sha = rebind["to_sha256"]
        result.append({**flag, "bound_key": key, "bound_sha": sha, "deleted": deleted})
    return result


def validate_flag(body):
    """(clean record fields, None) | (None, message). The body carries exactly the documented keys."""
    allowed = {"flag_id", "line_key", "entry", "position_s", "lrc_sha256", "device", "note"}
    if not isinstance(body, dict) or set(body) - allowed or not {"flag_id", "line_key", "entry", "position_s", "lrc_sha256", "device"} <= set(body):
        return None, "body must be flag_id, line_key, entry, position_s, lrc_sha256, device and optionally note"
    flag_id, line_key, device, sha, note = body["flag_id"], body["line_key"], body["device"], body["lrc_sha256"], body.get("note", "")
    entry, position = body["entry"], body["position_s"]
    if not isinstance(flag_id, str) or not _FLAG_ID_RE.match(flag_id):
        return None, "flag_id must be a client-generated id of 8-64 letters, digits, - or _"
    if not isinstance(line_key, str) or not 1 <= len(line_key) <= 200:
        return None, "invalid line_key"
    if isinstance(entry, bool) or not isinstance(entry, int) or entry < 1:
        return None, "invalid entry"
    if isinstance(position, bool) or not isinstance(position, (int, float)) or not 0 <= position <= 86400:
        return None, "invalid position_s"
    if not isinstance(sha, str) or not _SHA_RE.match(sha):
        return None, "invalid lrc_sha256"
    if not isinstance(device, str) or not 1 <= len(device) <= 64:
        return None, "invalid device"
    if not isinstance(note, str) or len(note) > 200:
        return None, "invalid note"
    return {"flag_id": flag_id, "line_key": line_key, "entry": entry, "position_s": round(float(position), 3), "lrc_sha256": sha, "device": device, "note": note}, None


def flag_record(fields, current_sha, kind, text_unique=None):
    """``text_unique``: True/False when the flagged text occurred once/more than once in the LRC the phone saw (known only when that LRC is the current one), else None."""
    return {"type": "flag", **fields, "recorded_at": datetime.now(timezone.utc).isoformat(), "stale": fields["lrc_sha256"] != current_sha, "via": kind,
            "text_unique": text_unique}


def line_text_key(line_key):
    """The text-hash part of a line_key (``index:hash``)."""
    return str(line_key).split(":", 1)[-1]


def text_unique_in(rows, line_key):
    """True when exactly one row carries the flagged line's text, False when several do, None when none does."""
    count = sum(1 for row in rows if row.get("line_key") and line_text_key(row["line_key"]) == line_text_key(line_key))
    return None if not count else count == 1


def rebind_record(from_sha, to_sha, key_map):
    """An LRC save moved or removed lines: old line_key -> new line_key, null = the line is gone. The flag records themselves stay untouched."""
    return {"type": "rebind", "from_sha256": from_sha, "to_sha256": to_sha, "map": dict(key_map or {}),
            "recorded_at": datetime.now(timezone.utc).isoformat()}


def resolve_record(flag_id):
    return {"type": "resolve", "flag_id": flag_id, "resolved_at": datetime.now(timezone.utc).isoformat()}


def bind_flags(rows, flags, current_sha=None):
    """({entry: [flags]}, [unmatched flags]). A flag sits on its row only when it is verified: its (rebound) line_key exists and the LRC hash it
    was made against, carried through every save's rebind record, is the current one. A deleted line is unmatched. Otherwise (the file changed
    outside the server, or no record covers the change) the flag follows its text only when that text is unique now and was unique when the flag
    was made; anything less sure is unmatched and the page shows it on the song header, never on a look-alike line."""
    by_key = {row.get("line_key"): row for row in rows if row.get("line_key")}
    by_text = {}
    for row in rows:
        if row.get("line_key"):
            by_text.setdefault(line_text_key(row["line_key"]), []).append(row)
    bound, unmatched = {}, []
    for flag in flags:
        row = None
        if not flag.get("deleted"):
            key = flag.get("bound_key", flag.get("line_key"))
            sha = flag.get("bound_sha", flag.get("lrc_sha256"))
            if current_sha is not None and sha == current_sha:
                row = by_key.get(key)
            if row is None:
                options = by_text.get(line_text_key(key), [])
                if flag.get("text_unique") is True and len(options) == 1:
                    row = options[0]
        if row is None:
            unmatched.append(flag)
        else:
            bound.setdefault(row["entry"], []).append(flag)
    return bound, unmatched


def public_flag(flag):
    return {"flag_id": flag["flag_id"], "position_s": flag.get("position_s"), "note": flag.get("note", ""), "device": flag.get("device", ""),
            "recorded_at": flag.get("recorded_at"), "stale": bool(flag.get("stale"))}
