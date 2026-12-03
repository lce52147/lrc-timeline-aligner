import io
import os
import pathlib
import shutil
import sys
import tempfile
import threading
import time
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

    def test_a_file_with_an_unreadable_line_is_not_touched_and_main_returns_2(self) -> None:
        self.file.parent.mkdir(parents=True)
        c = r"D:\M\C\cc.flac"
        mixed = b"\xff\xfe" + (A + "\r\n").encode("utf-16-le") + c.encode("utf-8") + b"\r\n"
        for name, data in (("utf-16 head, utf-8 tail", mixed), ("a note line", (A + "\nnot a path\n").encode("utf-8")),
                           ("cut path", (A + "\nD:\\Music\\Album A\\Ra").encode("utf-8"))):
            with self.subTest(case=name):
                self.file.write_bytes(data)
                with self.assertRaises(review_focus_add.NotCleanError):
                    review_focus_add.add([B], self.file)
                self.assertEqual(self.file.read_bytes(), data)
                with mock.patch.object(review_focus_add.sys, "stderr") as err:
                    self.assertEqual(review_focus_add.main([B, "--file", str(self.file)]), 2)
                self.assertTrue(err.write.called)
                self.assertEqual(self.file.read_bytes(), data)
                self.assertEqual([p.name for p in self.file.parent.iterdir()], ["review_focus.txt"])  # no temp file, no stale lock

    def test_two_concurrent_writers_both_keep_their_lines(self) -> None:
        self.file.parent.mkdir(parents=True)
        paths = [r"D:\Music\Album\Song %02d.flac" % number for number in range(12)]
        real = review_focus_add.merged_bytes

        def slow(existing, new):  # widen the read-merge-replace window so an unlocked writer would lose a line
            result = real(existing, new)
            time.sleep(0.05)
            return result
        errors = []

        def run(path):
            try:
                review_focus_add.add([path], self.file)
            except Exception as exc:  # reported below
                errors.append(exc)
        with mock.patch.object(review_focus_add, "merged_bytes", side_effect=slow):
            threads = [threading.Thread(target=run, args=(path,)) for path in paths]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(errors, [])
        keys, unreadable = review_checklist.load_focus(self.file)
        self.assertEqual((keys, unreadable), ({review_checklist.audio_key(path) for path in paths}, 0))
        self.assertEqual([p.name for p in self.file.parent.iterdir()], ["review_focus.txt"])

    def test_a_held_lock_times_out_and_a_free_one_is_taken_and_released(self) -> None:
        self.file.parent.mkdir(parents=True)
        lock = pathlib.Path(str(self.file) + ".lock")
        self.assertEqual(review_focus_add.add([A], self.file)[0], [A])
        self.assertFalse(lock.exists())
        lock.write_bytes(b"")  # fresh: another writer holds it
        with mock.patch.object(review_focus_add, "LOCK_WAIT_S", 0.2):
            with self.assertRaises(TimeoutError):
                review_focus_add.add([B], self.file)
        self.assertTrue(lock.exists())  # not ours, not removed
        self.assertEqual(self.file.read_bytes(), (A + "\n").encode("utf-8"))

    def test_a_stale_lock_is_not_taken_over_and_main_returns_2_with_the_list_untouched(self) -> None:
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes((A + "\n").encode("utf-8"))
        lock = pathlib.Path(str(self.file) + ".lock")
        lock.write_bytes(b"")
        old = time.time() - 120
        os.utime(lock, (old, old))
        before = self.file.read_bytes()
        with self.assertRaises(review_focus_add.StaleLockError):
            review_focus_add.add([B], self.file)
        err = io.StringIO()
        err.reconfigure = lambda **kw: None
        with mock.patch.object(sys, "stderr", err):
            self.assertEqual(review_focus_add.main([B, "--file", str(self.file)]), 2)
        self.assertIn("older than", err.getvalue())
        self.assertEqual(self.file.read_bytes(), before)
        self.assertTrue(lock.exists())  # left for the owner to look at
        self.assertEqual(sorted(p.name for p in self.file.parent.iterdir()), ["review_focus.txt", "review_focus.txt.lock"])

    def test_lock_errors_are_bounded_by_the_deadline(self) -> None:
        # a failing open (not FileExistsError) and a failing stat of an existing lock both sleep and end at the deadline instead of spinning
        self.file.parent.mkdir(parents=True)
        lock = pathlib.Path(str(self.file) + ".lock")
        sleeps = []
        real_sleep = time.sleep
        with mock.patch.object(review_focus_add, "LOCK_WAIT_S", 0.3), mock.patch.object(review_focus_add.os, "open", side_effect=PermissionError(5, "denied")), \
                mock.patch.object(review_focus_add.time, "sleep", side_effect=lambda s: (sleeps.append(s), real_sleep(0.01))):
            with self.assertRaises(TimeoutError) as caught:
                review_focus_add.add([A], self.file)
        self.assertIn("could not create lock", str(caught.exception))  # not "held by another writer": no lock exists
        self.assertIn("PermissionError", str(caught.exception))
        self.assertNotIn("held by another writer", str(caught.exception))
        self.assertTrue(sleeps)
        lock.write_bytes(b"")
        sleeps.clear()
        real_stat = pathlib.Path.stat
        def bad_stat(path, *a, **k):
            if path == lock:
                raise PermissionError(5, "denied")
            return real_stat(path, *a, **k)
        with mock.patch.object(review_focus_add, "LOCK_WAIT_S", 0.3), mock.patch.object(pathlib.Path, "stat", bad_stat), \
                mock.patch.object(review_focus_add.time, "sleep", side_effect=lambda s: (sleeps.append(s), real_sleep(0.01))):
            with self.assertRaises(TimeoutError) as caught:
                review_focus_add.add([A], self.file)
        self.assertIn("held by another writer", str(caught.exception))  # the lock does exist here
        self.assertTrue(sleeps)
        self.assertFalse(self.file.exists())

    def test_the_timeout_message_describes_the_last_attempt(self) -> None:
        # one transient open error, then a live lock until the deadline: "held by another writer", not the early PermissionError
        self.file.parent.mkdir(parents=True)
        calls = []
        def flaky_open(*a, **k):
            calls.append(1)
            raise PermissionError(5, "denied") if len(calls) == 1 else FileExistsError(17, "exists")
        real_sleep = time.sleep
        with mock.patch.object(review_focus_add, "LOCK_WAIT_S", 0.3), mock.patch.object(review_focus_add.os, "open", side_effect=flaky_open),                 mock.patch.object(review_focus_add.time, "sleep", side_effect=lambda s: real_sleep(0.01)):
            with self.assertRaises(TimeoutError) as caught:
                review_focus_add.add([A], self.file)
        self.assertGreater(len(calls), 2)
        self.assertIn("held by another writer", str(caught.exception))
        self.assertNotIn("could not create lock", str(caught.exception))

    def test_main_prints_a_summary_and_returns_2_for_a_rejected_path(self) -> None:
        self.assertEqual(review_focus_add.main([A, "--file", str(self.file)]), 0)
        self.assertEqual(review_focus_add.main(["nope.flac", "--file", str(self.file)]), 2)


if __name__ == "__main__":
    unittest.main()
