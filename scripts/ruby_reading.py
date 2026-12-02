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
# base kanji run + ( or [ kana-only reading ); NFKC has already turned （）［］ into ()[]
_KANA = "ぁ-ゖァ-ヺー"
_RUBY_RE = re.compile(r"([" + _KANJI + r"]+)(?:\(([" + _KANA + r"]+)\)|\[([" + _KANA + r"]+)\])")
# a reading is at least one kana per kanji and not absurdly long for the base (an echo is usually a phrase)
_MAX_KANA_PER_KANJI = 6
_SMALL_KANA = "ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ"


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


def _run_words(text: str, start: int, end: int) -> list[str]:
    """The analyzer words that make up the kanji run text[start:end]; empty when it does not start and end on word
    boundaries (思い出 for the run 出) or when the analyzer is not available."""
    tagger = _tagger()
    if tagger is None:
        return []
    try:
        pos = 0
        words: list[tuple[int, int]] = []
        for word in tagger(text[:end]):
            at = text.index(word.surface, pos) if word.surface else pos
            pos = at + len(word.surface)
            words.append((at, pos))
        if not words or words[-1][1] != end:
            return []
        inside = [item for item in words if item[0] >= start]
        return [text[a:b] for a, b in inside] if inside and inside[0][0] == start else []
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


def _swap(match: re.Match, text: str) -> str:
    base, reading = match.group(1), match.group(2) or match.group(3)
    if len(reading) < len(base) or len(reading) > _MAX_KANA_PER_KANJI * len(base):
        return match.group(0)
    words = _run_words(text, match.start(1), match.end(1))
    if len(words) == 1:
        return reading  # one analyzer word: gikun (瞬間(とき)) and the stem of an okurigana word (惹(ひ)き合う)
    if len(words) > 1:  # a compound the analyzer splits; trust the bracket only when it clearly covers the whole run
        katakana = all("ァ" <= ch <= "ヺ" or ch == "ー" for ch in reading)
        if katakana:
            return reading
        if len(reading) >= 0.5 * len(base) and abs(_moras(_to_hira(reading)) - _moras(_reading_text(base))) <= 1:
            return reading
        # 市販薬(くすり): a one-kanji head word after a longer modifier, and the bracket is not just the modifier's own reading
        if len(words[-1]) == 1 and len(words[-2]) >= 2 and _to_hira(reading) != _reading_text("".join(words[:-1])):
            return reading
    return match.group(0)


def ruby_for_alignment(text: str) -> str:
    """The line with every kanji(kana) ruby replaced by its kana reading; text without ruby is returned unchanged."""
    if not text or not any(ch in text for ch in "(（[［"):
        return text
    normalized = unicodedata.normalize("NFKC", text)
    swapped = _RUBY_RE.sub(lambda match: _swap(match, normalized), normalized)
    return text if swapped == normalized else swapped
