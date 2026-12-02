import unittest

import ctc_align
import lrc_reading
from ruby_reading import ruby_for_alignment


class RubyForAlignmentTests(unittest.TestCase):
    def test_survey_examples_use_the_bracket_reading(self):
        cases = {
            "足早(あしばや)に": "あしばやに",
            "未来(みらい)連鎖(れんさ)": "みらいれんさ",
            "夜(よる)": "よる",
            "地球(ほし)": "ほし",
            "信号(ことば)": "ことば",
            "理想(エデン)": "エデン",
            "都会(まち)": "まち",
            "祝歌(アンセム)": "アンセム",
            "溢(こぼ)れ": "こぼれ",
            "躊躇(ためら)い": "ためらい",
        }
        for source, expected in cases.items():
            self.assertEqual(ruby_for_alignment(source), expected, source)

    def test_fullwidth_brackets_and_long_mark(self):
        self.assertEqual(ruby_for_alignment("君（きみ）の街（まち）"), "きみのまち")
        self.assertEqual(ruby_for_alignment("終点（ターミナー）"), "ターミナー")

    def test_echo_and_backing_brackets_are_kept(self):
        for line in [
            "(どうやって)見つけるんだろう",  # bracket at line start
            "愛してる(愛してる)",  # follows kana
            "ララ(ラ)",  # katakana-only line
            "言葉(ことば と ひかり)",  # spaces
            "夢(Yume)",  # latin
            "夢(ゆめ見る)",  # kanji inside
            "風〈かぜ〉",  # 〈〉 is not ruby
            "君の名を呼ぶ(こえ)",  # follows kana
        ]:
            self.assertEqual(ruby_for_alignment(line), line, line)

    def test_single_kanji_single_kana_is_ruby(self):
        self.assertEqual(ruby_for_alignment("一(ひと)つ"), "ひとつ")

    def test_implausibly_long_bracket_is_an_echo(self):
        line = "夢(ゆめをみているのはだれなのかしら)"
        self.assertEqual(ruby_for_alignment(line), line)

    def test_line_without_brackets_is_unchanged(self):
        self.assertEqual(ruby_for_alignment("夜に駆ける"), "夜に駆ける")
        self.assertEqual(ruby_for_alignment(""), "")


class RubyAlignerTextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.converter = ctc_align.build_romanizer()
        cls.tagger = ctc_align.build_unidic_tagger()

    def roma(self, text):
        return ctc_align.transcript_romanize(self.converter, self.tagger, text)[0]

    def test_ruby_is_read_once(self):
        self.assertEqual(self.roma("足早(あしばや)に"), self.roma("あしばやに"))
        self.assertEqual(self.roma("地球(ほし)"), self.roma("ほし"))
        self.assertEqual(self.roma("理想(エデン)"), self.roma("エデン"))
        self.assertEqual(self.roma("溢(こぼ)れ"), self.roma("こぼれ"))
        self.assertNotIn("ashibayaashibaya", self.roma("足早(あしばや)"))

    def test_echo_bracket_keeps_current_reading(self):
        self.assertIn("dooyatte", self.roma("(どうやって)見つけるんだろう"))
        self.assertEqual(self.roma("ララ(ラ)"), self.roma("ラララ"))
        self.assertEqual(self.roma("夢(Yume)"), self.roma("夢Yume"))

    def test_review_reading_reads_ruby_once(self):
        self.assertEqual(lrc_reading.romanize_line("足早(あしばや)"), lrc_reading.romanize_line("あしばや"))


if __name__ == "__main__":
    unittest.main()
