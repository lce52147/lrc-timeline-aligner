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

    def test_base_that_is_not_a_whole_word_keeps_the_old_reading(self):
        for line in [
            "思い出(おもいで)",  # kana of the same word before the kanji
            "思い出(メモリー)",
            "口付け(キス)",  # bracket follows kana
            "全部本当(ほんとう)",  # two words in the kanji run
            "全世界(せかい)",
            "宇宙船地球(ほし)",
            "今夜星空(そら)",
        ]:
            self.assertEqual(ruby_for_alignment(line), line, line)

    def test_gikun_of_one_word_swaps_whatever_the_reading_length(self):
        for source, expected in {
            "瞬間(とき)": "とき", "瞬間(いま)": "いま", "一瞬(いま)": "いま", "表情(かお)": "かお", "永久(とわ)": "とわ",
            "性格違うのに惹(ひ)き合う": "性格違うのにひき合う", "市販薬(くすり)": "くすり",
        }.items():
            self.assertEqual(ruby_for_alignment(source), expected, source)

    def test_compound_split_by_the_analyzer_swaps_when_the_bracket_covers_it(self):
        for source, expected in {
            "既視感(デジャヴ)": "デジャヴ", "輪舞曲(ロンド)": "ロンド",
            "流星群(りゅうせいぐん)": "りゅうせいぐん", "世界中(せかいじゅう)": "せかいじゅう",
        }.items():
            self.assertEqual(ruby_for_alignment(source), expected, source)

    def test_square_brackets_are_ruby_when_kana_only(self):
        for source, expected in {
            "世界[ほし]": "ほし", "刻[とき]": "とき", "芸術[アート]": "アート", "世界［ほし］": "ほし",
            "私の世界[ほし]が": "私のほしが",
        }.items():
            self.assertEqual(ruby_for_alignment(source), expected, source)
        for line in ["[Chorus]", "歌[x2]", "[ほし]", "夢[Yume]", "夢[ゆめ見る]"]:
            self.assertEqual(ruby_for_alignment(line), line, line)

    def test_particle_before_the_kanji_is_not_the_same_word(self):
        self.assertEqual(ruby_for_alignment("君の街(まち)"), "君のまち")

    def test_line_without_brackets_is_unchanged(self):
        self.assertEqual(ruby_for_alignment("夜に駆ける"), "夜に駆ける")
        self.assertEqual(ruby_for_alignment(""), "")


class ReviewerReadingTests(unittest.TestCase):
    def test_reviewers_read_the_ruby_swap(self):
        import pathlib
        for name in ("build_hubp_plan.py", "run_xlsr.py"):
            text = (pathlib.Path(__file__).parent / "reviewers" / name).read_text(encoding="utf-8")
            self.assertIn("ruby_for_alignment(", text, name)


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


KILLKISS_SIDECAR = {
    "ねぇ 私の世界[ほし]が知りたがっているわ さあ": [
        ["ねぇ ", ""], ["私", "わたし"], ["の", ""], ["世界", "せかい"], ["(ほし)が", ""], ["知", "し"], ["りたがっているわ さあ", ""],
    ],
    "you bleed, yes, bleed その血で 天[そら]の五線譜を書き換えれば": [
        ["you bleed, yes, bleed その", ""], ["血", "ち"], ["で ", ""], ["天", "てん"], ["(そら)の", ""], ["五線譜", "ごせんふ"],
        ["を", ""], ["書", "か"], ["き", ""], ["換", "か"], ["えれば", ""],
    ],
}


class SidecarPathTests(unittest.TestCase):
    """With a furigana sidecar the span offsets are fixed: the ruby rule must not rewrite that text."""

    # expected values are what main (92d2aa78) produces for the same sidecar lines
    EXPECTED = [
        ("nee watashi no sekai hoshi ga shiritagatteiru wa saa", "ネェワタシノセカイホシガシリタガッテイルワサア"),
        ("you bleed yes bleed sono chi de ten sora no go sen fu wo kakikaereba", "ソノチデテンソラノゴセンフオカキカエレバ"),
    ]

    def test_real_killkiss_sidecar_lines_read_as_on_main(self):
        for (line, segments), (roma, kana) in zip(KILLKISS_SIDECAR.items(), self.EXPECTED):
            self.assertEqual(lrc_reading.romanize_line(line, furigana=segments), roma)
            self.assertEqual(lrc_reading.reading_kana(line, furigana=segments), kana)

    def test_inline_ruby_in_a_sidecar_line_is_not_collapsed(self):
        segments = [["君(きみ)と", None], ["未来", "あした"], ["へ", None]]
        self.assertEqual(lrc_reading.reading_kana("君(きみ)と未来へ", furigana=segments), "キミキミトアシタエ")
        self.assertEqual(lrc_reading.romanize_line("君(きみ)と未来へ", furigana=segments), "kimi kimi to ashita e")


if __name__ == "__main__":
    unittest.main()
