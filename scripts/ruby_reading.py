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
# base kanji run + ( kana-only reading ); NFKC has already turned （） into ()
_RUBY_RE = re.compile(r"([" + _KANJI + r"]+)\(([ぁ-ゖァ-ヺー]+)\)")
# a reading is at least one kana per kanji and not absurdly long for the base (an echo is usually a phrase)
_MAX_KANA_PER_KANJI = 6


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


def _is_whole_word(text: str, start: int, end: int) -> bool:
    """True when text[start:end] (the kanji run) is exactly one analyzer word: 思い出 / 全部本当 / 全世界 are not."""
    tagger = _tagger()
    if tagger is None:
        return False  # unsure: keep the old behaviour
    try:
        pos = 0
        last_start = last_end = -1
        for word in tagger(text[:end]):
            at = text.index(word.surface, pos) if word.surface else pos
            pos = at + len(word.surface)
            last_start, last_end = at, pos
        return last_start == start and last_end == end
    except Exception:
        return False


def _reading_len(base: str) -> int:
    kakasi = _kakasi()
    if kakasi is None:
        return 0
    try:
        return len("".join(item.get("hira", "") for item in kakasi.convert(base)))
    except Exception:
        return 0


def _swap(match: re.Match, text: str) -> str:
    base, reading = match.group(1), match.group(2)
    if len(reading) < len(base) or len(reading) > _MAX_KANA_PER_KANJI * len(base):
        return match.group(0)
    if len(reading) < 0.5 * _reading_len(base):  # the reading cannot cover the whole base
        return match.group(0)
    if not _is_whole_word(text, match.start(1), match.end(1)):
        return match.group(0)
    return reading


def ruby_for_alignment(text: str) -> str:
    """The line with every kanji(kana) ruby replaced by its kana reading; text without ruby is returned unchanged."""
    if not text or ("(" not in text and "（" not in text):
        return text
    normalized = unicodedata.normalize("NFKC", text)
    swapped = _RUBY_RE.sub(lambda match: _swap(match, normalized), normalized)
    return text if swapped == normalized else swapped
