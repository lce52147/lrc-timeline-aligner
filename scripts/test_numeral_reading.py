import unittest

from numeral_reading import number_to_kanji, numerals_for_alignment


class NumeralReadingTests(unittest.TestCase):
    def test_single_digit_in_japanese_line(self):
        self.assertEqual(numerals_for_alignment("1秒前の僕はもういない"), "一秒前の僕はもういない")

    def test_fullwidth_digits_and_compound_numbers(self):
        self.assertEqual(numerals_for_alignment("２人で10回"), "二人で十回")
        self.assertEqual(number_to_kanji("105"), "百五")
        self.assertEqual(number_to_kanji("2026"), "二千二十六")
        self.assertEqual(number_to_kanji("0"), "ゼロ")
        self.assertEqual(numerals_for_alignment("0じゃない1つを主張するため"), "ゼロじゃない一つを主張するため")
        self.assertEqual(numerals_for_alignment("１０の０"), "十のゼロ")
        self.assertEqual(numerals_for_alignment("0.5倍"), "0.5倍")
        for text, expected in (("0時", "〇時"), ("0歳の", "〇歳の"), ("0度", "〇度"), ("0点", "〇点"), ("0分0秒", "〇分〇秒"), ("0人", "〇人"), ("0じゃない", "ゼロじゃない"), ("0ヶ月", "〇ヶ月"), ("0か月", "〇か月"), ("0カ月", "〇カ月"), ("0 時", "〇 時"), ("0箇所", "〇箇所"), ("0ヵ月", "〇ヵ月"), ("0ヵ所", "〇ヵ所"), ("0かな", "ゼロかな"), ("0か何か", "ゼロか何か"), ("0か全部", "ゼロか全部"), ("0ヶ所", "〇ヶ所"), ("0カ国", "〇カ国"), ("0ヶ条", "〇ヶ条"), ("0か年", "〇か年"), ("0ヶ回", "〇ヶ回"), ("0ヶ度", "〇ヶ度"), ("0ヶ箇所", "〇ヶ箇所")):
            self.assertEqual(numerals_for_alignment(text), expected, text)

    def test_long_or_padded_runs_are_read_digit_by_digit(self):
        self.assertEqual(number_to_kanji("007"), "〇〇七")
        self.assertEqual(number_to_kanji("19990"), "一九九九〇")

    def test_english_and_digitless_lines_are_untouched(self):
        self.assertEqual(numerals_for_alignment("Take me to 1 place"), "Take me to 1 place")
        self.assertEqual(numerals_for_alignment("止まらないよね砂時計"), "止まらないよね砂時計")

    def test_decimals_are_left_alone(self):
        self.assertEqual(numerals_for_alignment("3.5倍"), "3.5倍")


if __name__ == "__main__":
    unittest.main()
