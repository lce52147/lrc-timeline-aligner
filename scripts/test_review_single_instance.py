"""Single instance of the plain Review LRC server per install + report folder (REVIEWOOM-SI)."""
from __future__ import annotations

import contextlib
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

SCRIPTS = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import review_hot_update  # noqa: E402
import review_server  # noqa: E402

HIDDEN = 0x08000000 if os.name == "nt" else 0


class Sleeper:
    """A live foreign process: the holder named in a lock file."""

    def __init__(self):
        self.proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, creationflags=HIDDEN)
        self.pid = self.proc.pid

    def kill(self):
        self.proc.kill()
        self.proc.wait()


class SilentServer:
    """Accepts connections and never answers: a Review LRC server busy in a full rebuild."""

    def __init__(self):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        self.held = []
        self.stop = False
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        self.sock.settimeout(0.2)
        while not self.stop:
            try:
                self.held.append(self.sock.accept()[0])
            except OSError:
                pass

    def close(self):
        self.stop = True
        for conn in self.held:
            conn.close()
        self.sock.close()


def write_lock(report_dir, pid, port=0, started=None):
    path = review_hot_update.instance_file(report_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    started = review_hot_update._process_started(pid) if started is None else started
    path.write_text(json.dumps({"pid": pid, "started": started or 0, "port": port, "url": ("http://127.0.0.1:%d/" % port) if port else ""}), encoding="utf-8")
    return path


class Base(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name).resolve()
        self.reports = self.root / "outputs" / "reports"
        self.reports.mkdir(parents=True)
        patcher = mock.patch.dict(os.environ, {"LRC_INSTANCE_WAIT_S": "1", "LRC_EXPORT_ARCHIVE_DIR": "off"})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop(review_hot_update.HANDOFF_ENV, None)

    def sleeper(self):
        sleeper = Sleeper()
        self.addCleanup(sleeper.kill)
        return sleeper

    def silent(self):
        server = SilentServer()
        self.addCleanup(server.close)
        return server


class LockTests(Base):
    def test_first_claim_owns_and_the_lock_names_this_process(self):
        lock, holder = review_hot_update.claim_instance(self.reports)
        self.assertIsNotNone(lock)
        self.assertIsNone(holder)
        data = json.loads(lock.path.read_text(encoding="utf-8"))
        self.assertEqual(data["pid"], os.getpid())
        self.assertEqual(lock.path.parent, self.reports.parent)
        lock.publish(58481)
        self.assertEqual(json.loads(lock.path.read_text(encoding="utf-8"))["url"], "http://127.0.0.1:58481/")  # token-free
        lock.release()
        self.assertFalse(lock.path.exists())

    def test_a_live_holder_blocks_a_second_claim(self):
        holder = self.sleeper()
        write_lock(self.reports, holder.pid, 58482)
        lock, found = review_hot_update.claim_instance(self.reports)
        self.assertIsNone(lock)
        self.assertEqual(found["pid"], holder.pid)
        self.assertEqual(found["port"], 58482)

    def test_a_stale_lock_is_taken_over(self):
        dead = self.sleeper()
        write_lock(self.reports, dead.pid, 58483)
        dead.kill()
        lock, holder = review_hot_update.claim_instance(self.reports)
        self.assertIsNotNone(lock, holder)
        self.assertEqual(json.loads(lock.path.read_text(encoding="utf-8"))["pid"], os.getpid())

    def test_a_reused_pid_is_stale(self):
        other = self.sleeper()
        write_lock(self.reports, other.pid, 58484, started=12345)  # a live process, but not the one that wrote the lock
        lock, holder = review_hot_update.claim_instance(self.reports)
        self.assertIsNotNone(lock, holder)

    def test_a_garbled_lock_is_stale(self):
        review_hot_update.instance_file(self.reports).write_text("not json", encoding="utf-8")
        lock, _holder = review_hot_update.claim_instance(self.reports)
        self.assertIsNotNone(lock)

    def test_release_leaves_a_lock_another_process_took_over(self):
        lock, _ = review_hot_update.claim_instance(self.reports)
        other = self.sleeper()
        write_lock(self.reports, other.pid, 58485)
        lock.release()
        self.assertTrue(lock.path.exists())

    def test_a_copy_of_the_report_folder_has_its_own_lock(self):
        copy = self.root / "copy" / "outputs" / "reports"
        copy.mkdir(parents=True)
        self.assertNotEqual(review_hot_update.instance_file(copy), review_hot_update.instance_file(self.reports))
        holder = self.sleeper()
        write_lock(self.reports, holder.pid, 58486)
        lock, _ = review_hot_update.claim_instance(copy)
        self.assertIsNotNone(lock)

    def test_cli_instance_reports_a_running_holder(self):
        holder = self.sleeper()
        write_lock(self.reports, holder.pid, 58487)
        self.assertEqual(review_hot_update.main(["--instance", "--report-dir", str(self.reports)]), 0)
        self.assertEqual(review_hot_update.main(["--instance", "--report-dir", str(self.root / "elsewhere" / "reports")]), 1)


class GuardTests(Base):
    """The guard around the lock file is acquired explicitly: a launch that could not take it never proceeds as if it had."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.dict(os.environ, {getattr(review_hot_update, "GUARD_WAIT_ENV", "LRC_INSTANCE_GUARD_S"): "0.2"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.guard_path = pathlib.Path(str(review_hot_update.instance_file(self.reports)) + ".guard")

    @contextlib.contextmanager
    def guard_held(self):
        with review_hot_update._Guard(review_hot_update.instance_file(self.reports)) as guard:
            self.assertTrue(getattr(guard, "held", True))  # (the attribute is new; the old guard has the lock too)
            yield

    def test_a_guard_that_cannot_be_acquired_is_reported_not_taken(self):
        with self.guard_held():
            started = time.monotonic()
            lock, holder = review_hot_update.claim_instance(self.reports)
            self.assertLess(time.monotonic() - started, 5)
        self.assertIsNone(lock)
        self.assertTrue(holder["guard_busy"])
        self.assertFalse(review_hot_update.instance_file(self.reports).exists(), "nothing was claimed")

    def test_the_guard_says_whether_it_is_held(self):
        with review_hot_update._Guard(review_hot_update.instance_file(self.reports)) as first:
            self.assertTrue(first.held)
            with review_hot_update._Guard(review_hot_update.instance_file(self.reports), wait_s=0.1) as second:
                self.assertFalse(second.held)
                self.assertFalse(second.unusable)

    def test_an_unusable_lock_folder_is_the_only_unguarded_start_and_says_why(self):
        self.guard_path.mkdir()  # the guard file cannot be opened
        lock, holder = review_hot_update.claim_instance(self.reports)
        self.assertIsNotNone(lock)
        self.assertIsNone(holder)
        self.assertIn("cannot open", lock.problem)

    def test_a_lock_that_cannot_be_written_is_not_a_claim(self):
        with mock.patch.object(review_hot_update.InstanceLock, "write", side_effect=OSError("disk full")):
            lock, holder = review_hot_update.claim_instance(self.reports)
        self.assertIsNone(holder)
        self.assertIn("disk full", lock.problem)

    def test_a_claimed_lock_has_no_problem(self):
        lock, _holder = review_hot_update.claim_instance(self.reports)
        self.assertEqual(lock.problem, "")

    @unittest.skipUnless(os.name == "nt", "a POSIX unlink of a lock target would let two launches lock two files")
    def test_release_removes_the_guard_file_with_the_lock(self):
        lock, _holder = review_hot_update.claim_instance(self.reports)
        self.assertTrue(self.guard_path.exists())
        lock.release()
        self.assertFalse(lock.path.exists())
        self.assertFalse(self.guard_path.exists())

    @unittest.skipUnless(os.name == "nt", "Windows refuses to delete an open file")
    def test_release_leaves_a_guard_another_launch_has_open(self):
        lock, _holder = review_hot_update.claim_instance(self.reports)
        with open(self.guard_path, "a+b"):
            lock.release()
            self.assertTrue(self.guard_path.exists())
        lock.release()  # nothing left to remove, and no error

    def test_a_guard_that_cannot_be_acquired_stops_a_launch_from_starting_a_second_server(self):
        calls = {"store": 0, "bind": 0}

        def store(*_a, **_k):
            calls["store"] += 1
            raise AssertionError("must not load a store")

        def bind(*_a, **_k):
            calls["bind"] += 1
            raise AssertionError("must not bind a port")

        with self.guard_held(), mock.patch.object(review_server, "ReviewStore", store), mock.patch.object(review_server, "bind_server", bind), \
                mock.patch.object(review_hot_update, "existing_server", return_value=None), contextlib.redirect_stderr(__import__("io").StringIO()) as err:
            results = []
            threads = [threading.Thread(target=lambda: results.append(review_server.run_server([], self.reports, port=58480, no_browser=True))) for _ in range(3)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(60)
        self.assertEqual(results, [None, None, None])
        self.assertEqual(calls, {"store": 0, "bind": 0})
        self.assertIn("guard", err.getvalue())
        self.assertIn("guard could not be acquired", (self.reports.parent / review_hot_update.LOG_NAME).read_text(encoding="utf-8"))

    def test_an_unusable_lock_folder_still_starts_the_server_and_logs_it(self):
        self.guard_path.mkdir()

        class Stop(Exception):
            pass

        with mock.patch.object(review_server, "ReviewStore", side_effect=Stop), mock.patch.object(review_hot_update, "existing_server", return_value=None), \
                contextlib.redirect_stderr(__import__("io").StringIO()):
            with self.assertRaises(Stop):  # got past the guard to the store
                review_server.run_server([], self.reports, port=58480, no_browser=True)
        self.assertIn("starting unguarded", (self.reports.parent / review_hot_update.LOG_NAME).read_text(encoding="utf-8"))


class RunServerTests(Base):
    def run_second(self, port, **kwargs):
        calls = {"store": 0, "bind": 0}

        def store(*_a, **_k):
            calls["store"] += 1
            raise AssertionError("a second launch must not load a store")

        def bind(*_a, **_k):
            calls["bind"] += 1
            raise AssertionError("a second launch must not bind a port")

        with mock.patch.object(review_server, "ReviewStore", store), mock.patch.object(review_server, "bind_server", bind), \
                mock.patch.object(review_server.webbrowser, "open") as opened, mock.patch.object(review_server.time, "sleep"), \
                contextlib.redirect_stdout(__import__("io").StringIO()) as out:
            result = review_server.run_server([], self.reports, port=port, **kwargs)
        return result, calls, opened, out.getvalue()

    def test_a_second_launch_while_the_first_does_not_answer_binds_nothing_and_opens_nothing(self):
        holder = self.sleeper()
        busy = self.silent()
        write_lock(self.reports, holder.pid, busy.port)
        started = time.monotonic()
        result, calls, opened, out = self.run_second(busy.port + 1)
        self.assertIsNone(result)
        self.assertEqual(calls, {"store": 0, "bind": 0})
        opened.assert_not_called()  # the token-free URL in the lock cannot authenticate /api/songs
        self.assertIn("正在啟動或忙碌中（pid %d），請稍後再開" % holder.pid, out)
        self.assertNotIn("http://", out)
        self.assertLess(time.monotonic() - started, 20)

    def test_the_default_wait_is_short_and_overridable(self):
        self.assertLessEqual(review_hot_update.INSTANCE_WAIT_S, 20)
        with mock.patch.dict(os.environ, {"LRC_INSTANCE_WAIT_S": "7"}):
            self.assertEqual(review_hot_update.instance_wait_seconds(), 7.0)
        with mock.patch.dict(os.environ):
            os.environ.pop("LRC_INSTANCE_WAIT_S")
            self.assertEqual(review_hot_update.instance_wait_seconds(), review_hot_update.INSTANCE_WAIT_S)

    def test_a_starting_holder_that_answers_within_the_wait_gets_its_token_url_opened(self):
        holder = self.sleeper()
        write_lock(self.reports, holder.pid, 58487)
        found = {"port": 58487, "pid": holder.pid, "url": "http://127.0.0.1:58487/#t=late"}
        with mock.patch.object(review_hot_update, "existing_server", side_effect=[None, None, found]):
            _result, calls, opened, _out = self.run_second(58487)
        opened.assert_called_once_with(found["url"])
        self.assertEqual(calls, {"store": 0, "bind": 0})

    def test_no_browser_prints_the_url_without_opening_it(self):
        holder = self.sleeper()
        busy = self.silent()
        write_lock(self.reports, holder.pid, busy.port)
        _result, calls, opened, out = self.run_second(busy.port + 1, no_browser=True)
        opened.assert_not_called()
        self.assertEqual(calls["bind"], 0)
        self.assertIn(str(holder.pid), out)

    def test_a_holder_that_has_no_port_yet_is_still_a_holder(self):
        holder = self.sleeper()
        write_lock(self.reports, holder.pid, 0)
        result, calls, opened, _out = self.run_second(58488, no_browser=True)
        self.assertIsNone(result)
        self.assertEqual(calls, {"store": 0, "bind": 0})
        opened.assert_not_called()

    def test_a_holder_that_answers_gives_its_token_url(self):
        holder = self.sleeper()
        write_lock(self.reports, holder.pid, 58489)
        found = {"port": 58489, "pid": holder.pid, "url": "http://127.0.0.1:58489/#t=abc"}
        with mock.patch.object(review_hot_update, "existing_server", return_value=found):
            _result, calls, opened, _out = self.run_second(58489)
        opened.assert_called_once_with(found["url"])
        self.assertEqual(calls["bind"], 0)

    def test_a_stale_lock_does_not_stop_the_launch(self):
        dead = self.sleeper()
        write_lock(self.reports, dead.pid, 58480)
        dead.kill()

        class Stop(Exception):
            pass

        with mock.patch.object(review_server, "ReviewStore", side_effect=Stop), mock.patch.object(review_hot_update, "existing_server", return_value=None):
            with self.assertRaises(Stop):  # got past the guard to the store
                review_server.run_server([], self.reports, port=58480, no_browser=True)
        review_hot_update.claim_instance(self.reports)[0].release()

    def test_a_server_that_predates_the_lock_on_the_port_is_still_reused(self):
        found = {"port": 58481, "pid": 1, "url": "http://127.0.0.1:58481/#t=old"}
        with mock.patch.object(review_hot_update, "existing_server", return_value=found):
            _result, calls, opened, _out = self.run_second(58481)
        opened.assert_called_once_with(found["url"])
        self.assertFalse(review_hot_update.instance_file(self.reports).exists())  # the claim was given back

    def test_explicit_targets_read_only_and_dump_are_unaffected_by_a_live_holder(self):
        holder = self.sleeper()
        busy = self.silent()
        write_lock(self.reports, holder.pid, busy.port)
        before = review_hot_update.instance_file(self.reports).read_text(encoding="utf-8")

        class Stop(Exception):
            pass

        target = self.root / "song.lrc"
        target.write_text("", encoding="utf-8")
        for kwargs, args in (({}, [str(target)]), ({"read_only": True}, []), ({"dump_summary": True}, [])):
            with self.subTest(kwargs=kwargs, targets=args):
                with mock.patch.object(review_server, "ReviewStore", side_effect=Stop):
                    with self.assertRaises(Stop):
                        review_server.run_server(args, self.reports, port=busy.port + 1, no_browser=True, **kwargs)
        self.assertEqual(review_hot_update.instance_file(self.reports).read_text(encoding="utf-8"), before)


class HandoffTests(Base):
    def test_the_replacement_takes_the_lock_over(self):
        old = self.sleeper()
        write_lock(self.reports, old.pid, 58482)
        lock = review_hot_update.take_over_instance(self.reports, 58482)
        data = json.loads(lock.path.read_text(encoding="utf-8"))
        self.assertEqual(data["pid"], os.getpid())
        self.assertEqual(data["port"], 58482)
        lock.release()
        self.assertFalse(lock.path.exists())

    def test_a_handoff_start_does_not_claim_before_the_old_server_frees_the_port(self):
        holder = self.sleeper()
        write_lock(self.reports, holder.pid, 58483)

        class Stop(Exception):
            pass

        with mock.patch.dict(os.environ, {review_hot_update.HANDOFF_ENV: str(self.root)}), mock.patch.object(review_server, "ReviewStore", side_effect=Stop):
            with self.assertRaises(Stop):  # past the guard although the lock is held
                review_server.run_server([], self.reports, port=58483, no_browser=True)


class FakeChild:
    pid = 0

    def __init__(self, dies=True):
        self.dies = dies
        self.kills = 0

    def poll(self):
        return 0 if self.dies else None

    def kill(self):
        self.kills += 1

    def wait(self, timeout=None):
        if not self.dies:
            raise subprocess.TimeoutExpired("child", timeout)
        return 0


class RollbackTests(Base):
    """HotUpdater.apply with a replacement that fails after it took the lock over: what the old server may do with the lock and the port."""

    def updater(self, child):
        import types
        hot = review_hot_update.HotUpdater.__new__(review_hot_update.HotUpdater)
        server = types.SimpleNamespace(shutdown=lambda: None, server_close=lambda: None, server_port=58481, token="t",
                                       store=types.SimpleNamespace(lock=threading.Lock(), report_dir=self.reports))
        hot.server, hot.log_dir, hot.root = server, self.root, self.root
        hot._stop, hot.resume, hot.requested = threading.Event(), threading.Event(), threading.Event()
        hot.started_code, hot.failed_signature, hot.failed, hot.updating = "old", "", "", False
        hot.handing_over, hot.resumed_server, hot._inflight, hot.interval = False, None, 0, 5
        hot.ready_timeout = hot.bound_timeout = 1
        hot.rebinds = 0

        def rebind():
            hot.rebinds += 1
            return "rebound"

        hot._rebind = rebind
        hot.idle_reason = lambda: None
        hot.version_label = lambda *a: "v"
        hot.owns_instance_lock = lambda: True
        hot._spawn = lambda handoff, owned: child
        hot._wait_file = lambda path, _child, _timeout: path.name == "ready"  # the replacement is ready, then never writes its bound marker
        return hot

    def run_apply(self, hot):
        with mock.patch.object(review_hot_update, "code_signature", return_value="new"), mock.patch.object(review_hot_update, "git_head", return_value="h"):
            return hot.apply()

    def lock_pid(self):
        return json.loads(review_hot_update.instance_file(self.reports).read_text(encoding="utf-8"))["pid"]

    def test_a_third_launch_that_claimed_the_lock_keeps_it_and_the_old_server_stays_down(self):
        replacement, third = self.sleeper(), self.sleeper()
        write_lock(self.reports, os.getpid(), 58481)
        hot = self.updater(FakeChild())
        real = review_hot_update.take_over_instance

        def raced(report_dir, port, rollback=False):
            # the replacement took the lock and died; a third plain launch claims the stale lock before the old server's rollback runs
            write_lock(self.reports, replacement.pid, 58481)
            replacement.kill()
            write_lock(self.reports, third.pid, 58481)  # what that claim leaves behind: the third launch's pid
            return real(report_dir, port, rollback)

        with mock.patch.object(review_hot_update, "take_over_instance", raced):
            self.assertFalse(self.run_apply(hot))
        self.assertEqual(self.lock_pid(), third.pid, "the old server must not write its pid over the third launch's lock")
        self.assertEqual(hot.rebinds, 0, "no second owner of the port")
        self.assertIsNone(hot.resumed_server)
        self.assertTrue(hot.resume.is_set())  # the serve loop wakes up and ends: the process exits cleanly
        self.assertIn("stay-down", (self.root / review_hot_update.LOG_NAME).read_text(encoding="utf-8"))

    def test_a_lock_that_still_names_the_dead_replacement_is_restored_and_the_port_rebound(self):
        replacement = self.sleeper()
        write_lock(self.reports, replacement.pid, 58481)
        replacement.kill()
        hot = self.updater(FakeChild())
        self.assertFalse(self.run_apply(hot))
        self.assertEqual(self.lock_pid(), os.getpid())
        self.assertEqual(hot.rebinds, 1)

    def test_an_absent_lock_is_restored_too(self):
        hot = self.updater(FakeChild())
        self.assertFalse(self.run_apply(hot))
        self.assertEqual(self.lock_pid(), os.getpid())
        self.assertEqual(hot.rebinds, 1)

    def test_a_replacement_that_cannot_be_confirmed_dead_leaves_everything_alone(self):
        replacement = self.sleeper()
        write_lock(self.reports, replacement.pid, 58481)
        child = FakeChild(dies=False)
        child.pid = replacement.pid
        hot = self.updater(child)
        self.assertFalse(self.run_apply(hot))
        self.assertGreaterEqual(child.kills, 2, "killed again after the wait timed out")
        self.assertEqual(self.lock_pid(), replacement.pid, "no restore while the replacement may still run")
        self.assertEqual(hot.rebinds, 0)
        self.assertIsNone(hot.resumed_server)
        self.assertIn("could not be confirmed dead", (self.root / review_hot_update.LOG_NAME).read_text(encoding="utf-8"))

    def test_a_rollback_whose_lock_write_fails_stays_down(self):
        replacement = self.sleeper()
        write_lock(self.reports, replacement.pid, 58481)
        replacement.kill()  # confirmed dead, the lock still names it
        hot = self.updater(FakeChild())
        with mock.patch.object(review_hot_update.InstanceLock, "write", side_effect=OSError("sharing violation")), \
                mock.patch.dict(os.environ, {review_hot_update.HANDOVER_RETRY_ENV: "0.4"}):
            self.assertFalse(self.run_apply(hot))
        self.assertEqual(hot.rebinds, 0, "never rebinds without the lock")
        self.assertIsNone(hot.resumed_server)
        self.assertTrue(hot.resume.is_set())
        self.assertEqual(self.lock_pid(), replacement.pid)
        log = (self.root / review_hot_update.LOG_NAME).read_text(encoding="utf-8")
        self.assertIn("stay-down", log)
        self.assertIn("sharing violation", log)

    def test_a_rollback_retries_a_transient_write_failure_and_rebinds_after_verifying_the_lock(self):
        replacement = self.sleeper()
        write_lock(self.reports, replacement.pid, 58481)
        replacement.kill()
        hot = self.updater(FakeChild())
        real = review_hot_update.InstanceLock.write
        failures = []

        def flaky(lock, port=0):
            if len(failures) < 2:
                failures.append(1)
                raise OSError("sharing violation")
            return real(lock, port)

        with mock.patch.object(review_hot_update.InstanceLock, "write", flaky), mock.patch.dict(os.environ, {review_hot_update.HANDOVER_RETRY_ENV: "5"}):
            self.assertFalse(self.run_apply(hot))
        self.assertEqual(len(failures), 2)
        self.assertEqual(self.lock_pid(), os.getpid())
        self.assertEqual(hot.rebinds, 1)

    def test_a_rollback_whose_lock_is_not_this_process_afterwards_stays_down(self):
        replacement = self.sleeper()
        write_lock(self.reports, replacement.pid, 58481)
        replacement.kill()
        hot = self.updater(FakeChild())
        with mock.patch.object(review_hot_update.InstanceLock, "write", lambda self, port=0: None), mock.patch.dict(os.environ, {review_hot_update.HANDOVER_RETRY_ENV: "0.3"}):
            self.assertFalse(self.run_apply(hot))
        self.assertEqual(hot.rebinds, 0)
        self.assertIsNone(hot.resumed_server)

    def test_take_over_respects_a_guard_it_does_not_hold(self):
        old = self.sleeper()
        write_lock(self.reports, old.pid, 58482)
        before = review_hot_update.instance_file(self.reports).read_text(encoding="utf-8")
        with review_hot_update._Guard(review_hot_update.instance_file(self.reports)) as other:
            self.assertTrue(other.held)
            with mock.patch.dict(os.environ, {review_hot_update.GUARD_WAIT_ENV: "0.2"}):
                forward = review_hot_update.take_over_instance(self.reports, 58482)
                back = review_hot_update.take_over_instance(self.reports, 58482, rollback=True)
        self.assertTrue(forward.busy and back.busy)
        self.assertEqual(review_hot_update.instance_file(self.reports).read_text(encoding="utf-8"), before)

    def test_a_rollback_refuses_a_live_foreign_holder_but_the_forward_hand_over_passes_the_old_one(self):
        other = self.sleeper()
        write_lock(self.reports, other.pid, 58482)
        refused = review_hot_update.take_over_instance(self.reports, 58482, rollback=True)
        self.assertEqual(refused.refused, other.pid)
        self.assertEqual(self.lock_pid(), other.pid)
        forward = review_hot_update.take_over_instance(self.reports, 58482)  # the replacement takes it from the old server, which is alive
        self.assertEqual(forward.refused, 0)
        self.assertEqual(self.lock_pid(), os.getpid())


class FailedTransferTests(Base):
    """Fix round 6: a lock transfer that did not happen is never treated as one (forward hand-over, rollback, publish, release)."""

    def lock_pid(self):
        return json.loads(review_hot_update.instance_file(self.reports).read_text(encoding="utf-8"))["pid"]

    def test_a_hand_over_with_the_guard_held_past_the_timeout_is_not_a_transfer(self):
        old = self.sleeper()
        write_lock(self.reports, old.pid, 58482)
        with review_hot_update._Guard(review_hot_update.instance_file(self.reports)) as other:
            self.assertTrue(other.held)
            with mock.patch.dict(os.environ, {review_hot_update.GUARD_WAIT_ENV: "0.2"}):
                lock, why = review_hot_update.restore_lock(self.reports, 58482, retry_s=0.5)
        self.assertTrue(why)
        self.assertEqual(self.lock_pid(), old.pid)

    def test_a_hand_over_with_a_failing_lock_write_is_not_a_transfer(self):
        old = self.sleeper()
        write_lock(self.reports, old.pid, 58482)
        with mock.patch.object(review_hot_update.InstanceLock, "write", side_effect=OSError("sharing violation")):
            lock, why = review_hot_update.restore_lock(self.reports, 58482, retry_s=0.5)
        self.assertIn("sharing violation", why)
        self.assertEqual(self.lock_pid(), old.pid)

    def test_a_busy_guard_that_frees_up_within_the_retry_window_gives_a_verified_transfer(self):
        old = self.sleeper()
        write_lock(self.reports, old.pid, 58482)
        ready, release = threading.Event(), threading.Event()

        def hold():
            with review_hot_update._Guard(review_hot_update.instance_file(self.reports)):
                ready.set()
                release.wait(5)

        thread = threading.Thread(target=hold, daemon=True)
        thread.start()
        ready.wait(5)
        threading.Timer(0.6, release.set).start()
        with mock.patch.dict(os.environ, {review_hot_update.GUARD_WAIT_ENV: "0.1"}):
            lock, why = review_hot_update.restore_lock(self.reports, 58482, retry_s=8)
        thread.join(5)
        self.assertEqual(why, "")
        self.assertEqual(self.lock_pid(), os.getpid())

    def test_a_transfer_whose_lock_does_not_name_this_process_afterwards_is_not_verified(self):
        old = self.sleeper()
        write_lock(self.reports, old.pid, 58482)
        with mock.patch.object(review_hot_update.InstanceLock, "write", lambda self, port=0: None):  # "succeeds" without writing
            lock, why = review_hot_update.restore_lock(self.reports, 58482, retry_s=0.3)
        self.assertIn("does not name", why)

    def run_replacement(self, **env):
        """run_server as a hot-update replacement that owns the lock hand-over, with the store and the serve loop stubbed."""
        import types
        closed, bound = [], []
        store = types.SimpleNamespace(songs=[], excluded=[], report_dir=self.reports)
        real_server, reports = review_server.ReviewHTTPServer, self.reports

        class Server(real_server):
            def server_close(self):
                closed.append(True)
                super().server_close()

            def serve_forever(self, *args, **kwargs):
                bound.append("served")
                bound.append(json.loads(review_hot_update.instance_file(reports).read_text(encoding="utf-8"))["pid"])  # the lock while serving

        patches = [mock.patch.object(review_server, "ReviewStore", return_value=store), mock.patch.object(review_server, "ReviewHTTPServer", Server),
                   mock.patch.object(review_hot_update, "replacement_handshake", return_value=True),
                   mock.patch.object(review_hot_update, "replacement_bound", side_effect=lambda: bound.append(True)),
                   mock.patch.dict(os.environ, {review_hot_update.HANDOFF_ENV: str(self.root), review_hot_update.OWNS_LOCK_ENV: "1", "LRC_NO_REVIEW": "1",
                                                "LRC_NO_PEAKS_CACHE": "1", "LRC_NO_HOT_UPDATE": "1", review_hot_update.HANDOVER_RETRY_ENV: "0.4",
                                                review_hot_update.GUARD_WAIT_ENV: "0.2", **env})]
        with contextlib.ExitStack() as stack:
            for item in patches:
                stack.enter_context(item)
            result = review_server.run_server([], self.reports, port=0, no_browser=True)
        return result, closed, bound

    def test_a_replacement_whose_take_over_is_busy_does_not_signal_bound_and_exits(self):
        old = self.sleeper()
        write_lock(self.reports, old.pid, 58482)
        with review_hot_update._Guard(review_hot_update.instance_file(self.reports)) as other:
            self.assertTrue(other.held)
            result, closed, bound = self.run_replacement()
        self.assertIsNone(result)
        self.assertEqual(bound, [], "no bound marker and nothing served")
        self.assertTrue(closed, "its socket is closed so the old server's rollback can rebind")
        self.assertEqual(self.lock_pid(), old.pid)
        self.assertIn("replacement exits", (self.reports.parent / review_hot_update.LOG_NAME).read_text(encoding="utf-8"))

    def test_a_replacement_whose_lock_write_fails_does_not_signal_bound_and_exits(self):
        old = self.sleeper()
        write_lock(self.reports, old.pid, 58482)
        with mock.patch.object(review_hot_update.InstanceLock, "write", side_effect=OSError("sharing violation")):
            result, closed, bound = self.run_replacement()
        self.assertIsNone(result)
        self.assertEqual(bound, [])
        self.assertTrue(closed)
        self.assertEqual(self.lock_pid(), old.pid)

    def test_a_replacement_that_took_the_lock_signals_bound_and_serves(self):
        old = self.sleeper()
        write_lock(self.reports, old.pid, 58482)
        result, closed, bound = self.run_replacement()
        self.assertEqual(bound, [True, "served", os.getpid()])  # the lock named this process while it served

    def test_publish_and_release_need_the_guard(self):
        lock, _ = review_hot_update.claim_instance(self.reports)
        lock.publish(58481)
        before = review_hot_update.instance_file(self.reports).read_text(encoding="utf-8")
        with review_hot_update._Guard(review_hot_update.instance_file(self.reports)) as other:
            self.assertTrue(other.held)
            with mock.patch.dict(os.environ, {review_hot_update.GUARD_WAIT_ENV: "0.2"}):
                lock.publish(58499)
                self.assertEqual(review_hot_update.instance_file(self.reports).read_text(encoding="utf-8"), before, "publish without the guard writes nothing")
                lock.release()
                self.assertEqual(review_hot_update.instance_file(self.reports).read_text(encoding="utf-8"), before, "release without the guard removes nothing")
        text = (self.reports.parent / review_hot_update.LOG_NAME).read_text(encoding="utf-8")
        self.assertIn("publish skipped", text)
        self.assertIn("release skipped", text)
        lock.publish(58499)  # the guard is free again
        self.assertEqual(json.loads(review_hot_update.instance_file(self.reports).read_text(encoding="utf-8"))["port"], 58499)
        lock.release()
        self.assertFalse(review_hot_update.instance_file(self.reports).exists())


@unittest.skipUnless(os.name == "nt", "the real servers are started the Windows way")
class RealServerTests(unittest.TestCase):
    """Real processes on a copy of the install: the hot update hands the lock to the replacement and a second launch never starts a second server."""

    def setUp(self):
        import test_review_hot_update as hot
        self.fx = hot.Fixture()
        self.addCleanup(self.fx.close)
        for port in range(58480, 58490):  # the ports a test server may use; never the 58400-58479 of a real install
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", port)) != 0:
                    self.fx.port = port
                    break
        else:
            self.skipTest("no free port in 58480-58489")

    def lock(self):
        files = list((self.fx.root / "outputs").glob("review-server-*.lock"))
        return json.loads(files[0].read_text(encoding="utf-8")) if files else None

    def launch(self):
        env = dict(os.environ, PYTHONUTF8="1", LRC_NO_REVIEW="1", LRC_INSTANCE_WAIT_S="2")
        return subprocess.run([sys.executable, str(self.fx.scripts / "review_server.py"), "--report-dir", str(self.fx.root / "outputs" / "reports"),
                               "--no-browser", "--port", str(self.fx.port)], cwd=str(self.fx.root), env=env, capture_output=True, timeout=90, creationflags=HIDDEN)

    def listeners(self):
        with socket.socket() as probe:
            return [port for port in range(self.fx.port, self.fx.port + 4) if probe.connect_ex(("127.0.0.1", port)) == 0]

    def test_lock_follows_a_hot_update_and_a_second_launch_starts_nothing(self):
        info = self.fx.start()
        first = self.fx.admin()
        data = self.fx.wait_for(self.lock)
        self.assertEqual(data["pid"], first["pid"])
        self.assertEqual(data["port"], self.fx.port)
        self.assertNotIn(self.fx.token, json.dumps(data))
        again = self.launch()
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn(("#t=%s" % self.fx.token).encode(), again.stdout)
        self.assertEqual(self.listeners(), [self.fx.port])
        self.fx.edit("review_server.py", "\n# single instance hot update marker\n")
        updated = self.fx.wait_for(lambda: (self.fx.admin() or {}).get("pid") not in (None, first["pid"]) and self.fx.admin())
        self.assertTrue(updated, self.fx.log())
        data = self.fx.wait_for(lambda: (self.lock() or {}).get("pid") == updated["pid"] and self.lock())
        self.assertTrue(data, self.lock())
        self.assertEqual(data["port"], self.fx.port)
        again = self.launch()
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual(self.listeners(), [self.fx.port])

    def start_unguarded(self):
        """A read-only server of the same install and report folder on its own port: it never held the lock (the case of a server started with explicit targets, too)."""
        for port in range(58480, 58490):
            with socket.socket() as probe:
                if port != self.fx.port and probe.connect_ex(("127.0.0.1", port)) != 0:
                    break
        else:
            self.skipTest("no second free port in 58480-58489")
        env = dict(os.environ, PYTHONUTF8="1", LRC_HOT_UPDATE_INTERVAL="0.3", LRC_NO_REVIEW="1")
        proc = subprocess.Popen([sys.executable, str(self.fx.scripts / "review_server.py"), "--report-dir", str(self.fx.root / "outputs" / "reports"),
                                 "--read-only", "--port", str(port), "--no-browser"], cwd=str(self.fx.root), env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, creationflags=HIDDEN)
        info = json.loads(proc.stdout.readline().decode("utf-8"))
        self.other_port = port
        self.other_token = info["token"]

        def cleanup():
            pids = {proc.pid}
            status, found = review_hot_update._get(port, "/api/admin/version")
            if status == 200:
                pids.add(found["pid"])
            for pid in pids:
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, creationflags=HIDDEN)

        self.addCleanup(cleanup)
        return review_hot_update._get(port, "/api/admin/version")[1]

    def all_listeners(self):
        def listening(port):
            with socket.socket() as probe:  # a socket that failed to connect cannot be reused for the next port
                return probe.connect_ex(("127.0.0.1", port)) == 0
        return [port for port in range(58480, 58490) if listening(port)]

    def test_hot_updating_an_unguarded_server_leaves_the_plain_servers_lock(self):
        self.fx.start(extra_env={"LRC_HOT_UPDATE_INTERVAL": "3600"})  # only the unguarded server updates itself
        first = self.fx.admin()
        data = self.fx.wait_for(self.lock)
        self.assertEqual(data["pid"], first["pid"])
        other = self.start_unguarded()
        self.assertEqual(self.lock()["pid"], first["pid"], "a server that never held the lock does not take it")
        self.fx.edit("review_server.py", "\n# unguarded hot update marker\n")
        updated = self.fx.wait_for(lambda: (review_hot_update._get(self.other_port, "/api/admin/version")[1] or {}).get("pid") not in (None, other["pid"]) and
                                   review_hot_update._get(self.other_port, "/api/admin/version")[1], 60)
        self.assertTrue(updated, self.fx.log())
        time.sleep(1)
        data = self.lock()
        self.assertEqual((data["pid"], data["port"]), (first["pid"], self.fx.port), "the lock still names the plain server")
        again = self.launch()
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn(("#t=%s" % self.fx.token).encode(), again.stdout, "a third plain launch is refused with the plain server's own URL")
        self.assertEqual(self.all_listeners(), sorted([self.fx.port, self.other_port]))
        review_hot_update._post_shutdown(self.other_port, updated["token"])  # its exit must not delete the plain server's lock
        self.assertTrue(self.fx.wait_for(lambda: review_hot_update._get(self.other_port, "/api/version")[0] == 0, 30))
        time.sleep(1)
        self.assertEqual((self.lock() or {}).get("pid"), first["pid"])

    def test_a_failed_hand_over_gives_the_lock_back_to_the_old_server(self):
        self.fx.start()
        first = self.fx.admin()
        self.assertEqual(self.fx.wait_for(self.lock)["pid"], first["pid"])
        # the replacement takes the lock over, then its bound marker cannot be written: the old server times out, kills it and binds the port again
        self.fx.edit("review_hot_update.py", "\nimport os as _o\nif _o.environ.get('LRC_HOT_HANDOFF'):\n    def replacement_bound():\n        pass\n")  # as replacement_bound itself behaves when the marker write fails: the OSError is swallowed, the marker never appears
        failed = self.fx.wait_for(lambda: (self.fx.admin() or {}).get("update_failed"), 120)
        self.assertTrue(failed, self.fx.log())
        self.assertEqual(self.fx.admin()["pid"], first["pid"])
        data = self.lock()
        self.assertEqual((data["pid"], data["port"]), (first["pid"], self.fx.port), "the lock names the old server again, not the dead replacement")
        again = self.launch()
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn(("#t=%s" % self.fx.token).encode(), again.stdout)
        self.assertEqual(self.all_listeners(), [self.fx.port])

    def test_a_third_launch_between_the_replacement_dying_and_the_rollback_keeps_the_install(self):
        window = self.fx.root / "rollback-window.txt"
        # before the first server starts, so that this (old) process runs the hook too: the replacement never writes its bound marker, and the
        # old server's rollback then waits 25 s after the replacement is dead, so the test can launch a third server in that gap
        hook = ("\nimport os as _o\nif _o.environ.get('LRC_HOT_HANDOFF'):\n    def replacement_bound():\n        pass\n"
                "_real_take_over = take_over_instance\n"
                "def take_over_instance(report_dir, port, *args, **kwargs):\n"
                "    if not _o.environ.get('LRC_HOT_HANDOFF'):  # the old server: its only call is the rollback\n"
                "        open(r'%s', 'w').write('x')\n"
                "        import time as _t; _t.sleep(25)\n"
                "    return _real_take_over(report_dir, port, *args, **kwargs)\n") % window
        self.fx.edit("review_hot_update.py", hook)
        self.fx.start()
        first = self.fx.admin()
        self.assertEqual(self.fx.wait_for(self.lock)["pid"], first["pid"])
        self.fx.edit("review_server.py", "\n# rollback race marker\n")
        self.assertTrue(self.fx.wait_for(window.exists, 120), self.fx.log())
        env = dict(os.environ, PYTHONUTF8="1", LRC_NO_REVIEW="1", LRC_HOT_UPDATE_INTERVAL="3600")
        third = subprocess.Popen([sys.executable, str(self.fx.scripts / "review_server.py"), "--report-dir", str(self.fx.root / "outputs" / "reports"),
                                  "--no-browser", "--port", str(self.fx.port)], cwd=str(self.fx.root), env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=HIDDEN)
        self.addCleanup(lambda: subprocess.run(["taskkill", "/PID", str(third.pid), "/T", "/F"], capture_output=True, creationflags=HIDDEN))
        info = json.loads(third.stdout.readline().decode("utf-8"))
        self.assertTrue(info["token"])
        third_pid = review_hot_update._get(self.fx.port, "/api/admin/version")[1]["pid"]  # the interpreter behind a venv launcher is a child of third.pid
        self.assertNotEqual(third_pid, first["pid"])
        self.assertEqual((self.lock() or {}).get("pid"), third_pid)
        # the old server's rollback now finds a live third owner and exits instead of binding the port again
        self.assertTrue(self.fx.wait_for(lambda: review_hot_update._process_started(first["pid"]) is None, 90), "the old server exited")
        self.assertEqual(self.all_listeners(), [self.fx.port])
        self.assertEqual(review_hot_update._get(self.fx.port, "/api/admin/version")[1].get("pid"), third_pid)
        self.assertEqual(self.lock()["pid"], third_pid)

    HANDOVER_HOOK = ("\nimport os as _o\n_real_take_over = take_over_instance\n"
                     "def take_over_instance(report_dir, port, *args, **kwargs):\n"
                     "    if not _o.environ.get('LRC_HOT_HANDOFF'):  # the old server: its only call is the rollback\n"
                     "        return _real_take_over(report_dir, port, *args, **kwargs)\n"
                     "%s")

    def test_a_replacement_that_cannot_take_the_lock_leaves_the_old_server_serving(self):
        # a replacement whose take-over is busy (the guard held past the timeout) and one whose lock write fails
        for name, body in (("busy", "    lock = InstanceLock(report_dir); lock.busy = True; return lock\n"),
                           ("write failure", "    def bad(self, port=0): raise OSError('injected write failure')\n"
                                              "    InstanceLock.write = bad\n    return _real_take_over(report_dir, port, *args, **kwargs)\n")):
            with self.subTest(failure=name):
                self.fx.close()
                self.setUp()
                self.fx.edit("review_hot_update.py", self.HANDOVER_HOOK % body)
                self.fx.start(extra_env={review_hot_update.HANDOVER_RETRY_ENV: "1"})
                first = self.fx.admin()
                self.assertEqual(self.fx.wait_for(self.lock)["pid"], first["pid"])
                self.fx.edit("review_server.py", "\n# r6 refused transfer marker\n")
                failed = self.fx.wait_for(lambda: (self.fx.admin() or {}).get("update_failed"), 120)
                self.assertTrue(failed, self.fx.log())
                self.assertEqual(self.fx.admin()["pid"], first["pid"], "the old server keeps serving")
                data = self.lock()
                self.assertEqual((data["pid"], data["port"]), (first["pid"], self.fx.port))
                self.assertEqual(self.listeners(), [self.fx.port])
                again = self.launch()
                self.assertEqual(again.returncode, 0, again.stderr)
                self.assertIn(("#t=%s" % self.fx.token).encode(), again.stdout, "a normal launch is refused with the old server's URL")
                self.assertEqual(self.all_listeners(), [self.fx.port])

    def test_a_rollback_that_cannot_write_the_lock_stays_down_and_a_third_launch_is_the_only_server(self):
        hook = ("\nimport os as _o\nif _o.environ.get('LRC_HOT_HANDOFF'):\n    def replacement_bound():\n        pass\n"
                "_real_take_over = take_over_instance\n"
                "def take_over_instance(report_dir, port, *args, **kwargs):\n"
                "    if not _o.environ.get('LRC_HOT_HANDOFF'):  # the old server: its only call is the rollback\n"
                "        def bad(self, port=0): raise OSError('injected write failure')\n"
                "        InstanceLock.write = bad\n"
                "    return _real_take_over(report_dir, port, *args, **kwargs)\n")
        self.fx.edit("review_hot_update.py", hook)
        self.fx.start(extra_env={review_hot_update.HANDOVER_RETRY_ENV: "1"})
        first = self.fx.admin()
        self.assertEqual(self.fx.wait_for(self.lock)["pid"], first["pid"])
        self.fx.edit("review_server.py", "\n# r6 rollback write failure marker\n")
        self.assertTrue(self.fx.wait_for(lambda: review_hot_update._process_started(first["pid"]) is None, 150), "the old server exits instead of rebinding: " + self.fx.log())
        self.assertEqual(self.listeners(), [])
        env = dict(os.environ, PYTHONUTF8="1", LRC_NO_REVIEW="1", LRC_HOT_UPDATE_INTERVAL="3600")
        third = subprocess.Popen([sys.executable, str(self.fx.scripts / "review_server.py"), "--report-dir", str(self.fx.root / "outputs" / "reports"),
                                  "--no-browser", "--port", str(self.fx.port)], cwd=str(self.fx.root), env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=HIDDEN)
        self.addCleanup(lambda: subprocess.run(["taskkill", "/PID", str(third.pid), "/T", "/F"], capture_output=True, creationflags=HIDDEN))
        self.assertTrue(json.loads(third.stdout.readline().decode("utf-8"))["token"])
        third_pid = review_hot_update._get(self.fx.port, "/api/admin/version")[1]["pid"]
        self.assertNotEqual(third_pid, first["pid"])
        self.assertEqual(self.lock()["pid"], third_pid)
        self.assertEqual(self.all_listeners(), [self.fx.port])

    def test_a_busy_first_server_is_not_duplicated(self):
        self.fx.start()
        first = self.fx.admin()
        silent = SilentServer()
        self.addCleanup(silent.close)
        # the first server stops answering: point the lock at a port that accepts and never replies, keeping the first server's pid as holder
        files = list((self.fx.root / "outputs").glob("review-server-*.lock"))
        data = json.loads(files[0].read_text(encoding="utf-8"))
        data["port"] = silent.port
        data["url"] = "http://127.0.0.1:%d/" % silent.port
        files[0].write_text(json.dumps(data), encoding="utf-8")
        for _ in range(3):
            done = self.launch()
            self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.fx.admin()["pid"], first["pid"])
        with socket.socket() as probe:
            for port in range(self.fx.port + 1, self.fx.port + 4):
                self.assertNotEqual(probe.connect_ex(("127.0.0.1", port)), 0)


if __name__ == "__main__":
    unittest.main()
