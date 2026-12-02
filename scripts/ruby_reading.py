"""Bracketed ruby (furigana written inline) for aligner / reading text.

A lyric page sometimes carries the reading right after the base word: 足早(あしばや), 溢(こぼ)れ, 理想(エデン).
The reading is the sung form, so reading text keeps the bracket's kana and drops the base kanji and the
brackets.  Everything else in brackets (backing vocals, echoes, a bracket after kana, a bracket with kanji,
spaces or latin, 〈〉) is lyric text and stays as written.
"""
from __future__ import annotations

import re
import unicodedata

_KANJI = "㐀-䶿一-鿿々〆"
# base kanji run + ( kana-only reading ); NFKC has already turned （） into ()
_RUBY_RE = re.compile(r"([" + _KANJI + r"]+)\(([ぁ-ゖァ-ヺー]+)\)")
# a reading is at least one kana per kanji and not absurdly long for the base (an echo is usually a phrase)
_MAX_KANA_PER_KANJI = 6


def _swap(match: re.Match) -> str:
    base, reading = match.group(1), match.group(2)
    if len(reading) < len(base) or len(reading) > _MAX_KANA_PER_KANJI * len(base):
        return match.group(0)
    return reading


def ruby_for_alignment(text: str) -> str:
    """The line with every kanji(kana) ruby replaced by its kana reading; text without ruby is returned unchanged."""
    if not text or ("(" not in text and "（" not in text):
        return text
    normalized = unicodedata.normalize("NFKC", text)
    swapped = _RUBY_RE.sub(_swap, normalized)
    return text if swapped == normalized else swapped
