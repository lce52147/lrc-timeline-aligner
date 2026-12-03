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

    def test_backing_shout_or_echo_bracket_after_one_word_is_kept(self):
        for line in [
            "愛(ラララ)", "声(アー)", "君(ねぇ)", "手を伸ばして 空(ハイ)", "叫べ 世界(ヘイ)", "夢(ウォーオー)", "海(イェー)", "星(ワオ)",
            "空(おー)", "愛(はぁ)", "歌(ラー)", "風(フー)",
            "地球(ほし) ほし",  # the line also sings the same text as a separate token outside the brackets
            "夜(よる) よる", "地球(ほし)、ほし",
        ]:
            self.assertEqual(ruby_for_alignment(line), line, line)
        for source, expected in {
            "地球(ほし)": "ほし", "音楽[ここ]": "ここ", "瞬間(とき)": "とき", "永久(とわ)": "とわ", "表情(かお)": "かお", "理想(エデン)": "エデン",
            "愛(あい)": "あい", "空(そら)": "そら",
        }.items():
            self.assertEqual(ruby_for_alignment(source), expected, source)

    def test_common_hiragana_readings_that_look_like_shouts_swap(self):
        for source, expected in {
            "頬(ほお)を伝う": "ほおを伝う", "風(ふう)": "ふう", "姉(ねえ)さん": "ねえさん", "灰(はい)になる": "はいになる",
            "嗚呼(ああ)": "ああ", "魚(うお)": "うお", "洞(ほら)": "ほら", "今(ほら)": "ほら", "愛(ああ)": "ああ",
        }.items():
            self.assertEqual(ruby_for_alignment(source), expected, source)

    def test_okurigana_after_the_bracket_skips_the_echo_check(self):
        for source, expected in {
            "大(おお)きな夢": "おおきな夢", "多(おお)く": "おおく", "覆(おお)う": "おおう", "新(あたら)しい あたらしい": "あたらしい あたらしい",
            "夜(よる)はよるだ": "よるはよるだ", "夜(よる)よる": "よるよる", "瞬間(とき)ときめく": "ときときめく",
        }.items():
            self.assertEqual(ruby_for_alignment(source), expected, source)

    def test_echo_needs_a_separate_token_not_a_substring(self):
        for source, expected in {
            "夢(ゆめ)の中で ゆめ見た": "ゆめの中で ゆめ見た", "日(ひ)が 日(ひ)": "ひが ひ",
        }.items():
            self.assertEqual(ruby_for_alignment(source), expected, source)
        self.assertEqual(ruby_for_alignment("歌(うた) うた"), "歌(うた) うた")

    def test_repeated_mora_rule_needs_three_repeats_or_long_marks(self):
        for source, expected in {
            "母(ママ)": "ママ", "父(パパ)": "パパ", "此処(ココ)": "ココ", "規則(ルール)": "ルール", "歌(ララ)": "ララ",
        }.items():
            self.assertEqual(ruby_for_alignment(source), expected, source)

    def test_digits_stay_unless_the_bracket_reads_digits_and_counter(self):
        for source, expected in {
            "2人(ふたり)": "ふたり", "3日(みっか)": "みっか", "1人(ひとり)": "ひとり",
            "100年(ねん)": "100ねん", "365日(にち)": "365にち", "24時(じ)": "24じ", "第2章(しょう)": "第2しょう",
            "１００年（ねん）": "１００ねん",
        }.items():
            self.assertEqual(ruby_for_alignment(source), expected, source)

    def test_long_mark_echo_needs_vowels_only(self):
        for source, expected in {
            "鍵(キー)": "キー", "海(シー)": "シー", "貴方(ユー)": "ユー", "君(ユー)": "ユー", "鍵(キー)を": "キーを",
            "海(シー)が": "シーが", "貴方(ユー)へ": "ユーへ",
        }.items():
            self.assertEqual(ruby_for_alignment(source), expected, source)
        for line in ["声(アー)", "声(アー)が", "夢(ウォーオー)", "海(イェー)"]:
            self.assertEqual(ruby_for_alignment(line), line, line)

    def test_shouts_stay_when_kana_follows_the_bracket(self):
        for line in ["空(ハイ)へ", "空(ハイ)いくよ", "君(ねぇ)どこ", "君(ねぇ)どこにいるの", "愛(ラララ)が", "愛(ラララ)らら", "世界(ヘイ)みんな",
                     "声(アー)が", "愛(おー)が"]:
            self.assertEqual(ruby_for_alignment(line), line, line)
        for source, expected in {"大(おお)きな": "おおきな", "多(おお)く": "おおく", "覆(おお)う": "おおう", "瞬間(とき)ときめく": "ときときめく",
                                 "夜(よる)よる": "よるよる"}.items():
            self.assertEqual(ruby_for_alignment(source), expected, source)

    def test_counter_with_a_sound_change_keeps_the_digits(self):
        for source, expected in {
            "3本(ぼん)": "3ぼん", "10本(ぼん)": "10ぼん", "1本(ぽん)": "1ぽん", "1杯(ぱい)": "1ぱい", "6分(ぷん)": "6ぷん",
            "8匹(ぴき)": "8ぴき", "3階(がい)": "3がい", "3本(ほん)": "3ほん", "1回(かい)": "1かい",
            "2人(ふたり)": "ふたり", "3日(みっか)": "みっか", "1人(ひとり)": "ひとり",
        }.items():
            self.assertEqual(ruby_for_alignment(source), expected, source)

    def test_fullwidth_digit_counters(self):
        for source, expected in {
            "２人（ふたり）で": "ふたりで", "２人(ふたり)で": "ふたりで", "１人（ひとり）": "ひとり", "３日（みっか）": "みっか",
            "１００年（ねん）": "１００ねん", "３本（ぼん）": "３ぼん",
        }.items():
            self.assertEqual(ruby_for_alignment(source), expected, source)

    def test_only_the_swapped_span_is_normalised(self):
        self.assertEqual(ruby_for_alignment("Ｙｕｍｅ 夢(ゆめ)"), "Ｙｕｍｅ ゆめ")
        self.assertEqual(ruby_for_alignment("ＡＢＣ　君（きみ）ｘ２"), "ＡＢＣ　きみｘ２")
        self.assertEqual(ruby_for_alignment("Ｙｕｍｅ 夢"), "Ｙｕｍｅ 夢")
        self.assertEqual(ruby_for_alignment("Ｙｕｍｅ (ゆめ)"), "Ｙｕｍｅ (ゆめ)")

    def test_head_word_rule_needs_more_than_the_head_kanjis_own_reading(self):
        for line in ["東京港(みなと)", "未来翼(つばさ)", "東京光(ひかり)", "天国扉(とびら)"]:
            self.assertEqual(ruby_for_alignment(line), line, line)
        self.assertEqual(ruby_for_alignment("市販薬(くすり)"), "くすり")

    def test_particle_before_the_kanji_is_not_the_same_word(self):
        self.assertEqual(ruby_for_alignment("君の街(まち)"), "君のまち")

    def test_line_without_brackets_is_unchanged(self):
        self.assertEqual(ruby_for_alignment("夜に駆ける"), "夜に駆ける")
        self.assertEqual(ruby_for_alignment(""), "")


class ReviewerReadingTests(unittest.TestCase):
    """The R2 reviewers' own line builders (no model loaded: the g2p / tokenizer is a recording stub)."""

    @staticmethod
    def hubp_input(text):
        import sys, pathlib
        sys.path.insert(0, str(pathlib.Path(__file__).parent / "reviewers"))
        import build_hubp_plan
        seen = []

        def g2p(value, kana=False):
            seen.append(value)
            return "a pau b"
        tokens = build_hubp_plan.phoneme_tokens(text, g2p)
        return seen[0], tokens

    def test_hubp_g2p_input_reads_the_ruby_swap(self):
        self.assertEqual(self.hubp_input("私の世界[ほし]が")[0], "私のほしが")
        self.assertEqual(self.hubp_input("足早(あしばや)に")[0], "あしばやに")

    def test_hubp_g2p_input_is_unchanged_without_ruby(self):
        for line in ["夜に駆ける", "[Chorus]", "ララ(ラ)", "愛してる(愛してる)", "君(ねぇ)"]:
            self.assertEqual(self.hubp_input(line)[0], line)
        self.assertEqual(self.hubp_input("夜に駆ける")[1], ["a", "b"])

    def test_xlsr_tokenizer_input_reads_the_ruby_swap(self):
        import sys, pathlib, types
        sys.path.insert(0, str(pathlib.Path(__file__).parent / "reviewers"))
        try:
            import run_xlsr
        except ImportError as exc:  # torch / transformers missing
            self.skipTest(str(exc))
        seen = []

        def tokenizer(value):
            seen.append(value)
            return types.SimpleNamespace(input_ids=[len(value)])
        ids = run_xlsr.line_token_ids(tokenizer, ["地球(ほし)", "夜に駆ける", "君(ねぇ)"])
        self.assertEqual(seen, ["ほし", "夜に駆ける", "君(ねぇ)"])
        self.assertEqual(ids, [[2], [5], [5]])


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

    def test_digit_counter_aligner_text(self):
        self.assertEqual(self.roma("2人(ふたり)で"), "futaride")
        self.assertEqual(self.roma("1人(ひとり)"), "hitori")

    def test_review_reading_reads_ruby_once(self):
        self.assertEqual(lrc_reading.romanize_line("足早(あしばや)"), "ashibaya")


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
    """With a furigana sidecar the ruby rule folds inline kana ruby into the segments' own readings and never rewrites the joined text."""

    EXPECTED = [
        ("nee watashi no hoshi ga shiritagatteiru wa saa", "ネェワタシノホシガシリタガッテイルワサア"),
        ("you bleed yes bleed sono chi de sora no go sen fu wo kakikaereba", "ソノチデソラノゴセンフオカキカエレバ"),
    ]

    def test_real_killkiss_sidecar_lines_read_the_bracket_once(self):
        for (line, segments), (roma, kana) in zip(KILLKISS_SIDECAR.items(), self.EXPECTED):
            self.assertEqual(lrc_reading.romanize_line(line, furigana=segments), roma)
            self.assertEqual(lrc_reading.reading_kana(line, furigana=segments), kana)

    def test_inline_ruby_in_a_sidecar_segment_is_read_once(self):
        segments = [["君(きみ)と", None], ["未来", "あした"], ["へ", None]]
        self.assertEqual(lrc_reading.reading_kana("君(きみ)と未来へ", furigana=segments), "キミトアシタエ")
        self.assertEqual(lrc_reading.romanize_line("君(きみ)と未来へ", furigana=segments), "kimi to ashita e")

    def test_sidecar_without_brackets_is_untouched(self):
        segments = [["君", "きみ"], ["と", None], ["未来", "あした"], ["へ", None]]
        self.assertIs(lrc_reading.sidecar_ruby(segments), segments)

    def test_echo_bracket_stays_in_a_sidecar_segment(self):
        segments = [["愛(ラララ)が", None]]
        self.assertEqual(lrc_reading.sidecar_ruby(segments), [("愛(ラララ)が", None)])

    def test_input_segments_are_not_modified(self):
        segments = [["世界", "せかい"], ["(ほし)が", ""]]
        lrc_reading.sidecar_ruby(segments)
        self.assertEqual(segments, [["世界", "せかい"], ["(ほし)が", ""]])

    # (line, sidecar segments, review romaji, review kana): the eight real square-bracket sidecar lines of the r7 review
    BRACKET_LINES = [
        ("ひとりごちた煩[わずら]いも", [["ひとりごちた", ""], ["煩", "はん"], ["[わずら]いも", ""]], "hitorigochita wazurai mo", "ヒトリゴチタワズライモ"),
        ("歪んだ刻[とき]の中で", [["歪", "ゆが"], ["んだ", ""], ["刻", "こく"], ["[とき]の", ""], ["中", "なか"], ["で", ""]], "yuganda toki no naka de", "ユガンダトキノナカデ"),
        ("この瞬間[とき]のため", [["この", ""], ["瞬間", "しゅんかん"], ["[とき]の", ""], ["ため", ""]], "kono toki no tame", "コノトキノタメ"),
        ("新たなる物語[ストーリー]", [["新", "あら"], ["たなる", ""], ["物語", "ものがたり"], ["[ストーリー]", ""]], "arata naru sutoorii", "アラタナルストーリー"),
        ("境界線[さかいめ]を ああ", [["境界線", "きょうかいせん"], ["[さかいめ]を ああ", ""]], "sakaime wo aa", "サカイメオアア"),
        ("全部僕の幻影[ゆめ]だったね", [["全部", "ぜんぶ"], ["僕", "ぼく"], ["の", ""], ["幻影", "げんえい"], ["[ゆめ]だったね", ""]], "zenbu boku no yume datta ne", "ゼンブボクノユメダッタネ"),
        ("膨らみすぎた泡[あぶく]は", [["膨", "ふく"], ["らみすぎた", ""], ["泡", "あわ"], ["[あぶく]は", ""]], "fukurami sugita abuku wa", "フクラミスギタアブクワ"),
        ("輝ける時代[とき]の波よ", [["輝", "かがや"], ["ける", ""], ["時代", "じだい"], ["[とき]の", ""], ["波", "なみ"], ["よ", ""]], "kagayakeru toki no nami yo", "カガヤケルトキノナミヨ"),
    ]

    def test_square_bracket_segment_is_read_once_like_a_round_one(self):
        for line, segments, roma, kana in self.BRACKET_LINES:
            self.assertEqual(lrc_reading.romanize_line(line, furigana=segments), roma, line)
            self.assertEqual(lrc_reading.reading_kana(line, furigana=segments), kana, line)
            round_line = line.replace("[", "(").replace("]", ")")
            round_segments = [[surface.replace("[", "(").replace("]", ")"), reading] for surface, reading in segments]
            self.assertEqual(lrc_reading.romanize_line(round_line, furigana=round_segments), roma, round_line)

    def test_fullwidth_square_bracket_segment(self):
        segments = [["世界", "せかい"], ["［ほし］が", ""]]
        self.assertEqual(lrc_reading.romanize_line("世界［ほし］が", furigana=segments), "hoshi ga")
        self.assertEqual(lrc_reading.romanize_line("世界[ほし]が", furigana=[["世界", "せかい"], ["[ほし]が", ""]]), "hoshi ga")

    def test_text_path_keeps_the_word_of_a_hiragana_reading(self):
        self.assertEqual(lrc_reading.romanize_line("足早(あしばや)に歩く"), "ashibaya ni aruku")
        self.assertEqual(lrc_reading.reading_kana("足早(あしばや)に歩く"), "アシバヤニアルク")
        self.assertEqual(lrc_reading.romanize_line("君(きみ)と未来へ"), "kimi to mirai e")
        self.assertEqual(lrc_reading.romanize_line("夜に駆ける (hey)"), lrc_reading.romanize_line("夜に駆ける (hey)", furigana=None))

    SPAN_EDGE_LINES = [
        ("親友(なかま)達と賑わって", "nakamatachi to nigiwatte", None),
        ("溢(こぼ)れ落ちる", "koboreochiru", "コボレオチル"),
        ("書留(かきとめ)る", "kakitomeru", None),
        ("足早(あしばや)に歩く", "ashibaya ni aruku", None),
    ]

    def test_token_crossing_an_inline_span_edge_reads_the_swapped_text(self):
        for line, roma, kana in self.SPAN_EDGE_LINES:
            self.assertEqual(lrc_reading.romanize_line(line), roma, line)
            if roma != "ashibaya ni aruku":  # a span the analyzer keeps whole stays a span (word kept)
                self.assertEqual(lrc_reading.romanize_line(line), lrc_reading.romanize_line(ruby_for_alignment(line)), line)
            if kana:
                self.assertEqual(lrc_reading.reading_kana(line), kana, line)

    def test_crossing_span_alone_reads_the_swapped_text(self):
        self.assertEqual(lrc_reading.romanize_line("溢(こぼ)れ落ちる 足早(あしばや)に"), "koboreochiru ashibaya ni")

    def test_sidecar_head_with_kana_before_the_base_falls_back_to_the_analyzer(self):
        for segments, line, roma in (
            ([["あの世界", None], ["(ほし)が", None]], "あの世界(ほし)が", "ano hoshi ga"),
            ([["この地球", None], ["[ほし]を", None]], "この地球[ほし]を", "kono hoshi wo"),
            ([["ねぇ世界", None], ["[ほし]が", None]], "ねぇ世界[ほし]が", "nee hoshi ga"),
        ):
            self.assertEqual(" ".join(lrc_reading.romanize_words(line, furigana=segments)), roma, line)
            self.assertEqual(lrc_reading.romanize_line(line), roma, line)

    def test_sidecar_head_with_words_before_the_base_keeps_them(self):
        for segments, roma in (
            ([["ねぇ 私の世界", None], ["[ほし]が知りたがっているわ", None]], "nee watashi no hoshi ga shiritagatteiru wa"),
            ([["私の世界", None], ["(ほし)が", None]], "watashi no hoshi ga"),
        ):
            line = "".join(surface for surface, _ in segments)
            self.assertEqual(lrc_reading.romanize_line(line, furigana=segments), roma, line)
            self.assertTrue(lrc_reading.reading_kana(line, furigana=segments).startswith(("ネェ", "ワタシ")), line)



class NoAnalyzerWarningTests(unittest.TestCase):
    def test_missing_fugashi_logs_one_warning_and_leaves_ruby(self):
        import sys
        from unittest import mock

        import ruby_reading

        ruby_reading._tagger.cache_clear()
        try:
            with mock.patch.dict(sys.modules, {"fugashi": None}), self.assertLogs("ruby_reading", level="WARNING") as logs:
                first = ruby_reading.ruby_for_alignment("足早(あしばや)に歩く")
                second = ruby_reading.ruby_for_alignment("君(きみ)と")
            self.assertEqual((first, second), ("足早(あしばや)に歩く", "君(きみ)と"))
            self.assertEqual(len(logs.records), 1)
            self.assertIn("ruby swapping is disabled", logs.output[0])
        finally:
            ruby_reading._tagger.cache_clear()


if __name__ == "__main__":
    unittest.main()
