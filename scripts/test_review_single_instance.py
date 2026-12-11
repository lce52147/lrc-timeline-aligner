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

    def test_a_second_launch_while_the_first_does_not_answer_binds_nothing_and_opens_its_url(self):
        holder = self.sleeper()
        busy = self.silent()
        write_lock(self.reports, holder.pid, busy.port)
        started = time.monotonic()
        result, calls, opened, out = self.run_second(busy.port + 1)
        self.assertIsNone(result)
        self.assertEqual(calls, {"store": 0, "bind": 0})
        opened.assert_called_once_with("http://127.0.0.1:%d/" % busy.port)
        self.assertIn(str(busy.port), out)
        self.assertLess(time.monotonic() - started, 20)

    def test_no_browser_prints_the_url_without_opening_it(self):
        holder = self.sleeper()
        busy = self.silent()
        write_lock(self.reports, holder.pid, busy.port)
        _result, calls, opened, out = self.run_second(busy.port + 1, no_browser=True)
        opened.assert_not_called()
        self.assertEqual(calls["bind"], 0)
        self.assertIn(str(busy.port), out)

    def test_a_holder_that_has_no_port_yet_is_still_a_holder(self):
        holder = self.sleeper()
        write_lock(self.reports, holder.pid, 0)
        result, calls, opened, _out = self.run_second(58488, no_browser=True)
        self.assertIsNone(result)
        self.assertEqual(calls, {"store": 0, "bind": 0})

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
