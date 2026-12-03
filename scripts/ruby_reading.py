"""Bracketed ruby (furigana written inline) for aligner / reading text.

A lyric page sometimes carries the reading right after the base word: 足早(あしばや), 溢(こぼ)れ, 理想(エデン).
The reading is the sung form, so reading text keeps the bracket's kana and drops the base kanji and the
brackets.  Everything else in brackets (backing vocals, echoes, a bracket after kana, a bracket with kanji,
spaces or latin, 〈〉) is lyric text and stays as written.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from functools import lru_cache

_KANJI = "㐀-䶿一-鿿々〆"
# (digits +) base kanji run + ( or [ kana-only reading ); NFKC has already turned （）［］ and ２ into ()[] and 2
_KANA = "ぁ-ゖァ-ヺーｦ-ﾟ"
# the pattern reads the text as written (fullwidth brackets and digits included); only the matched span is NFKC'd
_RUBY_RE = re.compile(
    r"([0-9０-９]*)([" + _KANJI + r"]+)(?:[(（]([" + _KANA + r"]+)[)）]|[\[［]([" + _KANA + r"]+)[\]］])"
)
_ASCII_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")
_KANA_CHAR = re.compile("[" + _KANA + "]")
# a reading is at least one kana per kanji and not absurdly long for the base (an echo is usually a phrase)
_MAX_KANA_PER_KANJI = 6
_SMALL_KANA = "ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ"
_VOWELS = "あいうえお"
# A bracket that is a backing shout / call rather than the reading of the word before it.  Katakana shouts are listed as
# written (katakana brackets are otherwise gikun: 理想(エデン)).  Hiragana is NOT listed by word: ほお, ふう, ねえ, はい,
# ああ, うお, おお are all common kun / gikun readings (頬, 風, 姉, 灰, 嗚呼, 魚, 大(おお)きな), so a plain hiragana bracket is
# a reading.  Hiragana is a shout only when it is spelled like one: a small vowel or a long mark (ねぇ, はぁ, ふぅ, おー).
# ほら stays a reading on purpose (洞(ほら) is a word; 今(ほら) is as likely gikun as a call, and the two cannot be told apart)
INTERJECTIONS = frozenset({
    "ハイ", "ヘイ", "ホラ", "ネェ", "ネエ", "ネー", "ハァ", "ハア", "ヘェ", "ヘエ", "ホォ", "ホオ", "ホー", "フゥ", "フウ", "フー",
    "オー", "オオ", "ウォー", "ウオー", "ウォ", "ウオ", "ウー", "イェー", "イエー", "イェイ", "イエイ", "イェ", "イエ",
    "ワオ", "ワォ", "ヨー", "ヨォ", "ヨオ", "サァ", "サア", "サー", "ヤー", "ヤァ", "ヤア", "ヘー", "ハー", "アァ", "アア", "ラー", "ラァ",
})
_SMALL_VOWELS = "ぁぃぅぇぉ"


@lru_cache(maxsize=1)
def _tagger():
    try:
        from fugashi import Tagger

        return Tagger()
    except Exception as exc:
        # cached, so this is one warning per process: without the analyzer no ruby is swapped (the old double reading returns)
        message = f"ruby_reading: fugashi/unidic not available ({exc.__class__.__name__}: {exc}); ruby swapping is disabled"
        logging.getLogger(__name__).warning(message)  # no handler configured: logging's last resort writes it to stderr
        return None


@lru_cache(maxsize=1)
def _kakasi():
    try:
        import pykakasi

        return pykakasi.kakasi()
    except Exception:
        return None


def _run_words(text: str, start: int, end: int) -> list[tuple[str, str, str]]:
    """The analyzer words (surface, pos1, pos2) that make up the kanji run text[start:end]; empty when it does not
    start and end on word boundaries (思い出 for the run 出) or when the analyzer is not available."""
    tagger = _tagger()
    if tagger is None:
        return []
    try:
        pos = 0
        words: list[tuple[int, int, str, str]] = []
        for word in tagger(text[:end]):
            at = text.index(word.surface, pos) if word.surface else pos
            pos = at + len(word.surface)
            words.append((at, pos, str(word.feature.pos1), str(word.feature.pos2)))
        if not words or words[-1][1] != end:
            return []
        inside = [item for item in words if item[0] >= start]
        return [(text[a:b], p1, p2) for a, b, p1, p2 in inside] if inside and inside[0][0] == start else []
    except Exception:
        return []


def _reading_text(base: str) -> str:
    kakasi = _kakasi()
    if kakasi is None:
        return ""
    try:
        return "".join(item.get("hira", "") for item in kakasi.convert(base))
    except Exception:
        return ""


def _moras(kana: str) -> int:
    return len([ch for ch in kana if ch not in _SMALL_KANA])


def _to_hira(kana: str) -> str:
    return "".join(chr(ord(ch) - 0x60) if "ァ" <= ch <= "ヶ" else ch for ch in kana)


def _echo_form(kana: str) -> str:
    """Hiragana with small vowels made big and long marks dropped: ねぇ -> ねえ, ウォーオー -> うおお."""
    hira = _to_hira(kana)
    for small, big in zip(_SMALL_VOWELS, _VOWELS):
        hira = hira.replace(small, big)
    return hira.replace("ー", "")


def _outside_tokens(text: str) -> frozenset[str]:
    """The kana forms of the separate tokens the line sings outside its brackets (split on whitespace / punctuation)."""
    outside = re.sub(r"\([^)]*\)|\[[^\]]*\]", "", text)
    return frozenset(_echo_form(token) for token in re.split(r"[\W_]+", outside) if token)


def _is_shout(reading: str) -> bool:
    """True when the bracket is spelled like a backing shout: a listed shout, a hiragana with a small vowel / long mark
    (ねぇ, おー), three or more repeats of one mora (ラララ), or vowels with long marks (アー, ウォーオー).  These hold even
    when kana follows the bracket; a long mark after a consonant mora (キー, シー, ユー, ルール) is a reading."""
    form = _echo_form(reading)
    if reading in INTERJECTIONS:
        return True
    if reading == _to_hira(reading) and any(ch in _SMALL_VOWELS or ch == "ー" for ch in reading):
        return True
    if len(set(form)) == 1 and len(form) >= 3:
        return True  # ラララ; ここ / ママ / ココ (two repeats) are words
    return "ー" in reading and bool(form) and all(ch in _VOWELS for ch in form)


def _is_echo(reading: str, tokens: frozenset[str]) -> bool:
    """A shout, or the whole bracket sung again as a separate token outside the brackets (rule c)."""
    form = _echo_form(reading)
    return _is_shout(reading) or (len(form) >= 2 and form in tokens)


_PLAIN = {}
for _voiced, _plain in zip("がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ", "かきくけこさしすせそたちつてとはひふへほはひふへほ"):
    _PLAIN[_voiced] = _plain


def _undo_sound_change(hira: str) -> str:
    """The reading with rendaku / handakuten undone on its first mora (ぼん -> ほん, ぱい -> はい)."""
    return _PLAIN.get(hira[:1], hira[:1]) + hira[1:]


def _counter_covers_digits(digits: str, base: str, reading: str) -> bool:
    """True when the bracket is the reading of digits + counter (2人(ふたり), 3日(みっか)); False when it reads the counter
    alone (100年(ねん), 24時(じ), 第2章(しょう)), so the digits stay in the text."""
    tagger = _tagger()
    own = ""
    if tagger is not None:
        try:
            words = list(tagger(digits + base))
            tail = []
            for word in reversed(words):
                tail.insert(0, word)
                if "".join(item.surface for item in tail) == base:
                    break
            if "".join(item.surface for item in tail) == base:
                own = "".join(str(getattr(item.feature, "kana", "") or "") for item in tail)
                own = "" if "*" in own else _to_hira(own)
        except Exception:
            own = ""
    # the counter's reading in context (年 ネン) or on its own (日 ニチ; the analyzer reads 365日 as カ)
    counter = {own, _reading_text(base)}
    hira = _to_hira(reading)
    return hira not in counter and _undo_sound_change(hira) not in counter


def _swap_parts(match: re.Match, text: str, tokens: frozenset[str]) -> tuple[str, str] | None:
    """(kept digits, reading) when the bracket replaces its base; None when the match stays as written."""
    digits, base = match.group(1), match.group(2)
    reading = unicodedata.normalize("NFKC", match.group(3) or match.group(4))
    if len(reading) < len(base) or len(reading) > _MAX_KANA_PER_KANJI * len(base):
        return None
    # a shout spelled like one stays, okurigana or not; kana right after the bracket (大(おお)きな, 多(おお)く) only
    # lifts rule (c), the same text sung again outside the brackets (瞬間(とき)ときめく; 夜(よる)よる swaps the same way,
    # the two shapes cannot be told apart)
    if _is_shout(reading):
        return None
    okurigana = match.end() < len(text) and _KANA_CHAR.match(text[match.end()]) is not None
    if not okurigana and _is_echo(reading, tokens):
        return None
    prefix = ""
    if digits:
        if not _counter_covers_digits(unicodedata.normalize("NFKC", digits), base, reading):
            prefix = digits
    start = match.start(2)
    words = _run_words(text.translate(_ASCII_DIGITS), start, match.end(2))  # full-width digits read like 2人 (same length)
    if len(words) == 1:
        return prefix, reading  # one analyzer word: gikun (瞬間(とき)) and the stem of an okurigana word (惹(ひ)き合う), 2人(ふたり)
    if len(words) > 1:  # a compound the analyzer splits; trust the bracket only when it clearly covers the whole run
        katakana = all("ァ" <= ch <= "ヺ" or ch == "ー" for ch in reading)
        if katakana:
            return prefix, reading
        if len(reading) >= 0.5 * len(base) and abs(_moras(_to_hira(reading)) - _moras(_reading_text(base))) <= 1:
            return prefix, reading
        # 市販薬(くすり): a one-kanji head word after a longer modifier, and the bracket is not just the modifier's own
        # reading.  A bracket that is the head kanji's own reading (東京港(みなと), 光, 翼, 扉) is ruby on the head only,
        # unless the analyzer reads the head as a bound suffix (薬 -> ヤク) after a common-noun modifier
        head, modifier = words[-1], words[-2]
        if len(head[0]) == 1 and len(modifier[0]) >= 2 and _to_hira(reading) != _reading_text("".join(w[0] for w in words[:-1])):
            if _to_hira(reading) != _reading_text(head[0]) or (head[1] == "接尾辞" and modifier[2] != "固有名詞"):
                return prefix, reading
    return None


def _swap(match: re.Match, text: str, tokens: frozenset[str]) -> str:
    parts = _swap_parts(match, text, tokens)
    return match.group(0) if parts is None else parts[0] + parts[1]


def ruby_for_alignment(text: str) -> str:
    """The line with every kanji(kana) ruby replaced by its kana reading; everything outside a swapped span is returned
    exactly as written, and text without ruby is returned unchanged."""
    if not text or not any(ch in text for ch in "(（[［"):
        return text
    tokens = _outside_tokens(unicodedata.normalize("NFKC", text))
    return _RUBY_RE.sub(lambda match: _swap(match, text, tokens), text)


def ruby_segments(text: str) -> list[tuple[str, str]]:
    """The line as [(surface, reading)] with every swapped ruby as (base kanji, reading) and everything else as (text, "");
    joined, the surfaces are the line without its swapped brackets.  Empty when nothing is swapped."""
    if not text or not any(ch in text for ch in "(（[［"):
        return []
    tokens = _outside_tokens(unicodedata.normalize("NFKC", text))
    out: list[tuple[str, str]] = []
    at = 0
    swapped = False
    for match in _RUBY_RE.finditer(text):
        parts = _swap_parts(match, text, tokens)
        if parts is None:
            continue
        swapped = True
        out.append((text[at:match.start(1)] + parts[0], ""))
        out.append((match.group(2), parts[1]))
        at = match.end()
    if not swapped:
        return []
    out.append((text[at:], ""))
    return [(surface, reading) for surface, reading in out if surface or reading]
