import pathlib
import shutil
import tempfile
import unittest
from unittest import mock

import review_checklist
import review_focus_add

A = r"D:\Music\Album A\Rain.flac"
B = r"D:\Music\上海\Snow.flac"


class FocusAddTests(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp(prefix="focus_add_"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.file = self.dir / "outputs" / "review_focus.txt"

    def test_a_missing_file_is_created_as_utf8_lf_without_a_bom(self) -> None:
        added, listed, rejected = review_focus_add.add([A, B], self.file)
        self.assertEqual((added, listed, rejected), ([A, B], [], []))
        raw = self.file.read_bytes()
        self.assertEqual(raw, (A + "\n" + B + "\n").encode("utf-8"))
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        self.assertNotIn(b"\r", raw)
        self.assertEqual(review_checklist.load_focus(self.file), ({review_checklist.audio_key(A), review_checklist.audio_key(B)}, 0))

    def test_a_listed_path_is_skipped_by_its_normalised_key_and_the_file_is_untouched(self) -> None:
        review_focus_add.add([A], self.file)
        before = self.file.read_bytes()
        added, listed, rejected = review_focus_add.add([A, A.upper(), r"d:\music\album a\RAIN.flac"], self.file)
        self.assertEqual((added, rejected), ([], []))
        self.assertEqual(len(listed), 3)
        self.assertEqual(self.file.read_bytes(), before)

    def test_duplicates_inside_one_call_are_added_once(self) -> None:
        added, listed, _ = review_focus_add.add([A, A], self.file)
        self.assertEqual((added, listed), ([A], [A]))
        self.assertEqual(self.file.read_bytes(), (A + "\n").encode("utf-8"))

    def test_an_existing_file_keeps_its_lines_and_gets_a_newline_first(self) -> None:
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(b"# tonight\r\n" + A.encode("utf-8"))  # no final newline
        review_focus_add.add([B], self.file)
        self.assertEqual(self.file.read_bytes(), b"# tonight\r\n" + A.encode("utf-8") + b"\n" + B.encode("utf-8") + b"\n")

    def test_a_whole_utf16_file_is_converted_so_the_file_never_mixes_encodings(self) -> None:
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes((A + "\r\n").encode("utf-16"))
        review_focus_add.add([B], self.file)
        self.assertEqual(self.file.read_bytes(), (A + "\n" + B + "\n").encode("utf-8"))

    def test_a_path_that_is_not_an_absolute_audio_file_is_rejected_and_nothing_is_written(self) -> None:
        added, listed, rejected = review_focus_add.add(["relative\\x.flac", r"D:\Music\Album A", r"D:\Music\Album A\x.txt"], self.file)
        self.assertEqual((added, listed, len(rejected)), ([], [], 3))
        self.assertTrue(self.file.exists())  # created, empty: a missing file is created
        self.assertEqual(self.file.read_bytes(), b"")

    def test_the_write_is_atomic_and_leaves_no_temp_file(self) -> None:
        review_focus_add.add([A], self.file)
        calls = []
        real = review_focus_add.os.replace
        with mock.patch.object(review_focus_add.os, "replace", side_effect=lambda s, d: (calls.append((s, d)), real(s, d))[1]):
            review_focus_add.add([B], self.file)
        self.assertEqual(len(calls), 1)
        self.assertEqual(pathlib.Path(calls[0][1]), self.file)
        self.assertEqual(pathlib.Path(calls[0][0]).parent, self.file.parent)
        self.assertEqual([p.name for p in self.file.parent.iterdir()], ["review_focus.txt"])

    def test_a_failed_replace_keeps_the_old_file_and_removes_the_temp_file(self) -> None:
        review_focus_add.add([A], self.file)
        with mock.patch.object(review_focus_add.os, "replace", side_effect=OSError("boom")), mock.patch.object(review_focus_add.time, "sleep"):
            with self.assertRaises(OSError):
                review_focus_add.add([B], self.file)
        self.assertEqual(self.file.read_bytes(), (A + "\n").encode("utf-8"))
        self.assertEqual([p.name for p in self.file.parent.iterdir()], ["review_focus.txt"])

    def test_main_prints_a_summary_and_returns_2_for_a_rejected_path(self) -> None:
        self.assertEqual(review_focus_add.main([A, "--file", str(self.file)]), 0)
        self.assertEqual(review_focus_add.main(["nope.flac", "--file", str(self.file)]), 2)


if __name__ == "__main__":
    unittest.main()
