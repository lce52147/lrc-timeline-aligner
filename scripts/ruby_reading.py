"""Bracketed ruby (furigana written inline) for aligner / reading text.

A lyric page sometimes carries the reading right after the base word: 足早(あしばや), 溢(こぼ)れ, 理想(エデン).
The reading is the sung form, so reading text keeps the bracket's kana and drops the base kanji and the
brackets.  Everything else in brackets (backing vocals, echoes, a bracket after kana, a bracket with kanji,
spaces or latin, 〈〉) is lyric text and stays as written.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

_KANJI = "㐀-䶿一-鿿々〆"
# (digits +) base kanji run + ( or [ kana-only reading ); NFKC has already turned （）［］ and ２ into ()[] and 2
_KANA = "ぁ-ゖァ-ヺー"
_RUBY_RE = re.compile(r"([0-9]*)([" + _KANJI + r"]+)(?:\(([" + _KANA + r"]+)\)|\[([" + _KANA + r"]+)\])")
# a reading is at least one kana per kanji and not absurdly long for the base (an echo is usually a phrase)
_MAX_KANA_PER_KANJI = 6
_SMALL_KANA = "ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ"
_VOWELS = "あいうえお"
# a bracket that is a backing shout / call, not the reading of the word before it (compared as hiragana, small vowels
# made big, long marks dropped)
INTERJECTIONS = frozenset({
    "はい", "へい", "ほら", "ねえ", "ああ", "おお", "うお", "わお", "いえい", "はあ", "へえ", "ふう", "ほお", "よお",
    "さあ",
})


@lru_cache(maxsize=1)
def _tagger():
    try:
        from fugashi import Tagger

        return Tagger()
    except Exception:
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
    for small, big in zip("ぁぃぅぇぉ", _VOWELS):
        hira = hira.replace(small, big)
    return hira.replace("ー", "")


def _is_echo(reading: str, outside: str) -> bool:
    """True when the bracket is a backing shout / echo rather than a reading: an interjection, one repeated mora or
    vowels with a long mark (ラララ, アー, ウォーオー), or text the line also sings outside the brackets."""
    form = _echo_form(reading)
    if form in INTERJECTIONS:
        return True
    if len(set(form)) == 1 and (len(form) >= 3 or "ー" in reading or (len(form) == 2 and _to_hira(reading) != reading)):
        return True  # ここ (hiragana, two moras) is a word; ラララ / ララ / アー are not
    if "ー" in reading and all(ch in _VOWELS for ch in form):
        return True
    return len(form) >= 2 and form in _echo_form(outside)


def _swap(match: re.Match, text: str) -> str:
    digits, base, reading = match.group(1), match.group(2), match.group(3) or match.group(4)
    if len(reading) < len(base) or len(reading) > _MAX_KANA_PER_KANJI * len(base):
        return match.group(0)
    outside = re.sub(r"\([^)]*\)|\[[^\]]*\]", "", text)
    if _is_echo(reading, outside):
        return match.group(0)
    start = match.start(2)
    words = _run_words(text, start, match.end(2))
    if len(words) == 1:
        return reading  # one analyzer word: gikun (瞬間(とき)) and the stem of an okurigana word (惹(ひ)き合う), 2人(ふたり)
    if len(words) > 1:  # a compound the analyzer splits; trust the bracket only when it clearly covers the whole run
        katakana = all("ァ" <= ch <= "ヺ" or ch == "ー" for ch in reading)
        if katakana:
            return reading
        if len(reading) >= 0.5 * len(base) and abs(_moras(_to_hira(reading)) - _moras(_reading_text(base))) <= 1:
            return reading
        # 市販薬(くすり): a one-kanji head word after a longer modifier, and the bracket is not just the modifier's own
        # reading.  A bracket that is the head kanji's own reading (東京港(みなと), 光, 翼, 扉) is ruby on the head only,
        # unless the analyzer reads the head as a bound suffix (薬 -> ヤク) after a common-noun modifier
        head, modifier = words[-1], words[-2]
        if len(head[0]) == 1 and len(modifier[0]) >= 2 and _to_hira(reading) != _reading_text("".join(w[0] for w in words[:-1])):
            if _to_hira(reading) != _reading_text(head[0]) or (head[1] == "接尾辞" and modifier[2] != "固有名詞"):
                return reading
    return match.group(0)


def ruby_for_alignment(text: str) -> str:
    """The line with every kanji(kana) ruby replaced by its kana reading; text without ruby is returned unchanged."""
    if not text or not any(ch in text for ch in "(（[［"):
        return text
    normalized = unicodedata.normalize("NFKC", text)
    swapped = _RUBY_RE.sub(lambda match: _swap(match, normalized), normalized)
    return text if swapped == normalized else swapped
