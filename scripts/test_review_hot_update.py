"""Hot update of the review server: real server processes on a copy of the scripts, code edited while they run."""
from __future__ import annotations

import contextlib
import http.client
import importlib.util
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import test_window_watch  # noqa: E402

HIDDEN = 0x08000000 if os.name == "nt" else 0
NEW_CONSOLE = 0x00000010
_WATCHER = None


def setUpModule():
    # No test in this file may put a window on the screen, not even a minimized one: every window that becomes visible
    # while the module runs and belongs to this process tree is recorded and fails tearDownModule.
    global _WATCHER
    if test_window_watch.IS_WINDOWS:
        _WATCHER = test_window_watch.WindowWatcher().start()


def tearDownModule():
    if _WATCHER is not None:
        _WATCHER.stop()
        shown = [(event["cls"], event["name"], event["title"]) for event in _WATCHER.ours()]
        if shown:
            raise AssertionError("tests of this file showed windows: %r (start servers hidden; a console server gets STARTF_USESHOWWINDOW with SW_HIDE)" % shown)


def hidden_startupinfo():
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 0  # SW_HIDE
    return startup


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class Fixture:
    def __init__(self):
        # An absolute LRC_HOT_TEST_ROOT is used as given; otherwise a fresh directory under the
        # system temp folder, removed again by close(). Never a relative path, never the repo.
        configured = os.environ.get("LRC_HOT_TEST_ROOT", "")
        self._own_base = None
        if configured and Path(configured).is_absolute():
            base = Path(configured)
            base.mkdir(parents=True, exist_ok=True)
        else:
            base = self._own_base = Path(tempfile.mkdtemp(prefix="lrc-hot-tests-"))
        self.root = Path(tempfile.mkdtemp(prefix="lrc-hot-test-", dir=str(base)))
        self.scripts = self.root / "scripts"
        shutil.copytree(SCRIPTS, self.scripts, ignore=shutil.ignore_patterns("test_*", "__pycache__", "*.pyc"))
        (self.root / "outputs" / "reports").mkdir(parents=True)
        self.port = free_port()
        self.proc = None
        self.token = ""

    def start(self, extra_env=None, visible=False):
        env = {**os.environ, "PYTHONUTF8": "1", "LRC_HOT_UPDATE_INTERVAL": "0.3", "LRC_NO_REVIEW": "1", **(extra_env or {})}
        extra = {}
        flags = HIDDEN
        if visible and os.name == "nt":  # a console of its own, as Review LRC.bat gives it (has_console() is true), but its window hidden: the test shows nothing
            flags = NEW_CONSOLE
            extra["startupinfo"] = hidden_startupinfo()
        self.proc = subprocess.Popen([sys.executable, str(self.scripts / "review_server.py"), "--report-dir", str(self.root / "outputs" / "reports"),
                                      "--port", str(self.port), "--no-browser"], cwd=str(self.root), env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, creationflags=flags, **extra)
        info = json.loads(self.proc.stdout.readline().decode("utf-8"))
        self.token = info["token"]
        return info

    def get(self, path, headers=None, timeout=10):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request("GET", path, headers={"Host": "127.0.0.1:%d" % self.port, **(headers or {})})
            response = conn.getresponse()
            body = response.read()
            return response.status, (json.loads(body) if body[:1] in (b"{", b"[") else body)
        finally:
            conn.close()

    def admin(self):
        try:
            status, body = self.get("/api/admin/version")
            return body if status == 200 else None
        except OSError:
            return None

    def post(self, path, headers=None, body=b"{}", timeout=10):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request("POST", path, body=body, headers={"Host": "127.0.0.1:%d" % self.port, "Content-Type": "application/json", **(headers or {})})
            response = conn.getresponse()
            data = response.read()
            return response.status, (json.loads(data) if data[:1] == b"{" else data)
        finally:
            conn.close()

    def gone(self, seconds=15):
        def check():
            try:
                self.get("/api/admin/version", timeout=2)
            except OSError:
                return True
            return False
        return self.wait_for(check, seconds)

    def version(self):
        return self.get("/api/version", {"X-Review-Token": self.token})

    def wait_for(self, predicate, seconds=40):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            value = predicate()
            if value:
                return value
            time.sleep(0.2)
        return None

    def log(self):
        path = self.root / "outputs" / "review-server.log"
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def edit(self, name, text):
        path = self.scripts / name
        path.write_text(path.read_text(encoding="utf-8") + text, encoding="utf-8")

    def cli(self, *args, timeout=240):
        # The CLI probes a range of ports for a server it cannot name by its command line: here only this fixture's own port, never the ports of a real install.
        env = dict(os.environ, LRC_HOT_UPDATE_PORT_RANGE="%d-%d" % (self.port, self.port))
        return subprocess.run([sys.executable, str(self.scripts / "review_hot_update.py"), *args], capture_output=True, text=True, encoding="utf-8",
                              timeout=timeout, creationflags=HIDDEN, env=env)

    def close(self):
        pids = {self.proc.pid} if self.proc else set()
        info = self.admin()
        if info:
            pids.add(info["pid"])
        for pid in pids:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, creationflags=HIDDEN)
        shutil.rmtree(self.root, ignore_errors=True)
        if self._own_base is not None:
            shutil.rmtree(self._own_base, ignore_errors=True)


class HotUpdateTests(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.close)
        self.fx.start()
        self.first = self.fx.admin()
        self.assertIsNotNone(self.first)

    def test_page_is_served_with_its_asset_version(self):
        status, page = self.fx.get("/")
        self.assertEqual(status, 200)
        self.assertNotIn(b"__ASSET_VERSION__", page)
        self.assertIn(self.first["asset_version"].encode(), page)

    def test_admin_endpoint_rejects_browser_origin_and_other_host(self):
        self.assertEqual(self.fx.get("/api/admin/version", {"Origin": "http://evil.example"})[0], 403)
        conn = http.client.HTTPConnection("127.0.0.1", self.fx.port, timeout=5)
        conn.request("GET", "/api/admin/version", headers={"Host": "evil.example"})
        self.assertEqual(conn.getresponse().status, 403)
        conn.close()

    def test_asset_change_is_reported_without_a_restart(self):
        self.fx.edit("review_page/index.html", "\n<!-- changed -->\n")
        info = self.fx.wait_for(lambda: (self.fx.admin() or {}).get("asset_version") != self.first["asset_version"] and self.fx.admin())
        self.assertTrue(info)
        self.assertEqual(info["pid"], self.first["pid"])
        self.assertNotEqual(self.fx.version()[1]["asset_version"], self.first["asset_version"])
        time.sleep(1)
        self.assertEqual(self.fx.admin()["pid"], self.first["pid"])

    def test_code_change_while_idle_reexecs_on_same_port_with_same_token(self):
        self.fx.edit("review_server.py", "\n# hot update test marker\n")
        info = self.fx.wait_for(lambda: (self.fx.admin() or {}).get("pid") not in (None, self.first["pid"]) and self.fx.admin())
        self.assertTrue(info, self.fx.log())
        self.assertNotEqual(info["code_version"], self.first["code_version"])
        status, payload = self.fx.version()  # old token still valid: the page reconnects on the same URL
        self.assertEqual(status, 200)
        self.assertEqual(payload["code_version"], info["code_version"])
        log = self.fx.log()
        self.assertIn("result=ok", log)
        self.assertIn("idle_wait_ms=", log)

    def test_change_during_an_inflight_request_waits_then_updates(self):
        # a POST whose body never arrives is a request in flight (a save under way looks the same to the server)
        sock = socket.create_connection(("127.0.0.1", self.fx.port), timeout=5)
        sock.sendall(("POST /api/song/0/save HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nX-Review-Token: %s\r\nOrigin: http://127.0.0.1:%d\r\n"
                      "Content-Type: application/json\r\nContent-Length: 20\r\n\r\n{" % (self.fx.port, self.fx.token, self.fx.port)).encode())
        time.sleep(0.5)
        self.fx.edit("review_server.py", "\n# marker while busy\n")
        time.sleep(4)
        self.assertEqual(self.fx.admin()["pid"], self.first["pid"], "must not restart while a request is in flight")
        self.assertFalse(self.fx.admin()["idle"])
        sock.sendall(b'"a":1}' + b" " * 13)  # finish the body: the request completes (invalid) and the server becomes idle
        sock.recv(4096)
        sock.close()
        info = self.fx.wait_for(lambda: (self.fx.admin() or {}).get("pid") not in (None, self.first["pid"]) and self.fx.admin())
        self.assertTrue(info, self.fx.log())

    def test_failed_reexec_keeps_the_old_server(self):
        self.fx.edit("review_server.py", "\ndef broken(:\n")
        notice = self.fx.wait_for(lambda: (self.fx.admin() or {}).get("update_failed"))
        self.assertTrue(notice, self.fx.log())
        info = self.fx.admin()
        self.assertEqual(info["pid"], self.first["pid"])
        self.assertEqual(self.fx.version()[0], 200)
        self.assertIn("result=failed", self.fx.log())
        self.assertEqual(self.fx.version()[1]["update_failed"], "自動更新失敗，請手動重開")
        time.sleep(2)
        self.assertEqual(self.fx.log().count("result=failed"), 1, "a failed signature is not retried")

    def test_failure_after_the_port_was_freed_rebinds_the_old_server(self):
        # the replacement loads, the old server frees the port, the replacement then dies before binding: the old one must come back
        self.fx.edit("review_hot_update.py", "\nimport os as _o\nif _o.environ.get('LRC_HOT_HANDOFF'):\n    _real = replacement_bound\n"
                                             "    def replacement_bound():\n        _o._exit(3)\n")
        info = self.fx.wait_for(lambda: (self.fx.admin() or {}).get("update_failed"), 60)
        self.assertTrue(info, self.fx.log())
        self.assertEqual(self.fx.admin()["pid"], self.first["pid"])
        self.assertEqual(self.fx.version()[0], 200)

    def test_cli_pushes_the_update_into_the_running_server(self):
        listed = self.fx.cli("--list")
        self.assertIn("pid %d port %d" % (self.first["pid"], self.fx.port), listed.stdout)
        self.assertIn("already on the current code", self.fx.cli().stdout)
        self.fx.edit("review_server.py", "\n# cli marker\n")
        result = self.fx.cli("--wait", "60")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        # the server's own watcher may have swapped itself before the CLI looked (test interval 0.3 s): both outcomes mean the new code runs
        self.assertTrue("hot-updated in place" in result.stdout or "already on the current code" in result.stdout, result.stdout)
        self.assertNotEqual(self.fx.admin()["pid"], self.first["pid"])
        self.assertEqual(self.fx.version()[0], 200)


SAVE_STUB = ("POST /api/song/0/save HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nX-Review-Token: %s\r\nOrigin: http://127.0.0.1:%d\r\n"
             "Content-Type: application/json\r\nContent-Length: 20\r\n\r\n{")


class VisibleServerTests(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture()
        self.addCleanup(self.fx.close)

    def launch_same_port(self, fixture, port):
        return subprocess.Popen([sys.executable, str(fixture.scripts / "review_server.py"), "--report-dir", str(fixture.root / "outputs" / "reports"),
                                 "--port", str(port), "--no-browser"], cwd=str(fixture.root), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env=dict(os.environ, PYTHONUTF8="1", LRC_NO_REVIEW="1"), creationflags=HIDDEN)

    def test_hidden_server_reports_hidden_and_a_console_server_reports_visible(self):
        self.fx.start()
        self.assertIs(self.fx.admin()["visible"], False)
        other = Fixture()
        self.addCleanup(other.close)
        other.start(visible=True)
        self.assertIs(other.admin()["visible"], True)

    def test_hot_update_keeps_a_console_server_visible_and_a_hidden_one_hidden(self):
        for visible in (True, False):
            fx = Fixture()
            self.addCleanup(fx.close)
            fx.start(visible=visible)
            old = fx.admin()
            fx.edit("review_server.py", "\n# marker\n")
            info = fx.wait_for(lambda: (fx.admin() or {}).get("pid") not in (None, old["pid"]) and fx.admin(), 60)
            self.assertTrue(info, fx.log())
            self.assertIs(info["visible"], visible, "the replacement must keep the console state of the server it replaces")

    def test_shutdown_needs_token_and_own_origin_and_stops_the_server(self):
        self.fx.start()
        port, token = self.fx.port, self.fx.token
        self.assertEqual(self.fx.post("/api/admin/shutdown")[0], 403)
        self.assertEqual(self.fx.post("/api/admin/shutdown", {"X-Review-Token": "wrong"})[0], 403)
        self.assertEqual(self.fx.post("/api/admin/shutdown", {"X-Review-Token": token, "Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.fx.post("/api/admin/shutdown", {"X-Review-Token": token, "Origin": "http://127.0.0.1:%d" % (port + 1)})[0], 403)
        self.assertIsNotNone(self.fx.admin(), "refused requests must not stop it")
        status, body = self.fx.post("/api/admin/shutdown", {"X-Review-Token": token, "Origin": "http://127.0.0.1:%d" % port})
        self.assertEqual((status, body["state"]), (200, "stopping"))
        self.assertTrue(self.fx.gone(), "server still answering after shutdown")
        self.assertIsNotNone(self.fx.wait_for(lambda: self.fx.proc.poll() is not None, 15), "process did not exit")

    def test_shutdown_is_refused_while_a_request_is_in_flight(self):
        self.fx.start()
        sock = socket.create_connection(("127.0.0.1", self.fx.port), timeout=5)
        sock.sendall((SAVE_STUB % (self.fx.port, self.fx.token, self.fx.port)).encode())
        time.sleep(0.5)
        status, body = self.fx.post("/api/admin/shutdown", {"X-Review-Token": self.fx.token})
        self.assertEqual(status, 409, body)
        self.assertIn("儲存", body["error"])
        self.assertIsNotNone(self.fx.admin())
        sock.close()

    def test_second_launch_on_a_busy_port_reuses_this_installs_server(self):
        self.fx.start()
        before = self.fx.admin()
        proc = self.launch_same_port(self.fx, self.fx.port)
        out, err = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 0, err)
        self.assertIn(("http://127.0.0.1:%d/#t=%s" % (self.fx.port, self.fx.token)).encode(), out)
        self.assertEqual(self.fx.admin()["pid"], before["pid"])
        for port in range(self.fx.port + 1, self.fx.port + 3):
            with socket.socket() as probe:
                self.assertNotEqual(probe.connect_ex(("127.0.0.1", port)), 0, "a second server must not start on the next port")

    def test_busy_port_held_by_another_install_still_falls_back(self):
        self.fx.start()
        other = Fixture()
        self.addCleanup(other.close)
        proc = self.launch_same_port(other, self.fx.port)
        self.addCleanup(lambda: subprocess.run(["taskkill", "/PID", str(proc.pid), "/F"], capture_output=True, creationflags=HIDDEN))
        info = json.loads(proc.stdout.readline().decode("utf-8"))
        self.assertNotIn(":%d/" % self.fx.port, info["url"])

    def test_cli_list_shows_visibility_and_stop_ends_only_a_hidden_server(self):
        self.fx.start()
        shown = Fixture()  # a second server of the same install (the CLI only sees the servers of its own scripts folder)
        shutil.rmtree(shown.root, ignore_errors=True)
        shown.root, shown.scripts = self.fx.root, self.fx.scripts
        self.addCleanup(shown.close)
        shown.start(visible=True, extra_env={"LRC_ALLOW_SECOND_INSTANCE": "1"})  # a second server of the same install and report folder is what this test checks; the single-instance guard would refuse it
        listing = self.fx.cli("--list").stdout
        self.assertRegex(listing, r"pid \d+ port %d hidden" % self.fx.port)
        self.assertRegex(listing, r"pid \d+ port %d visible" % shown.port)
        result = self.fx.cli("--stop")
        self.assertRegex(result.stdout, r"port %d pid \d+: stopped" % self.fx.port)
        self.assertRegex(result.stdout, r"port %d pid \d+: has a console window" % shown.port)
        self.assertTrue(self.fx.gone())
        self.assertIsNotNone(shown.admin(), "a server with a console window is left to its window")


class PortRangeTests(unittest.TestCase):
    """The CLI never probes the ports of a real install from a test: the range it probes comes from LRC_HOT_UPDATE_PORT_RANGE."""

    def setUp(self):
        sys.path.insert(0, str(SCRIPTS))
        self.addCleanup(lambda: sys.path.remove(str(SCRIPTS)))
        import review_hot_update
        self.hot = review_hot_update

    def _range(self, value):
        env = {k: v for k, v in os.environ.items() if k != self.hot.PORT_RANGE_ENV}
        if value is not None:
            env[self.hot.PORT_RANGE_ENV] = value
        with unittest.mock.patch.dict(os.environ, env, clear=True):
            return self.hot.configured_port_range()

    def test_default_range_is_the_one_of_the_install(self):
        self.assertEqual(self._range(None), range(58400, 58421))
        for bad in ("", "x", "58400", "5-", "-5", "9-5", "0-5", "1-70000", "a-b"):
            self.assertEqual(self._range(bad), range(58400, 58421), bad)

    def test_range_from_the_environment(self):
        self.assertEqual(self._range("58681-58681"), range(58681, 58682))
        self.assertEqual(self._range("58681-58689"), range(58681, 58690))

    def test_find_servers_probes_only_the_configured_ports(self):
        probed = []
        rows = json.dumps([{"ProcessId": 4242, "ParentProcessId": 1, "CommandLine": "x review_server.py"}])
        with unittest.mock.patch.object(self.hot, "_powershell", return_value=rows),                 unittest.mock.patch.object(self.hot, "_review_port", side_effect=lambda port: probed.append(port) or False),                 unittest.mock.patch.dict(os.environ, {self.hot.PORT_RANGE_ENV: "58690-58692"}):
            self.assertEqual(self.hot.find_servers(), [])
        self.assertEqual(sorted(probed), [58690, 58691, 58692])
        self.assertFalse(any(58400 <= port <= 58420 for port in probed))

    def test_the_fixture_cli_is_given_a_range_of_its_own_port_only(self):
        fx = Fixture()
        self.addCleanup(fx.close)
        seen = {}
        real_run = subprocess.run
        def spy(command, **kwargs):
            seen.update(kwargs.get("env") or {})
            return real_run([sys.executable, "-c", "print('x')"], capture_output=True, text=True)
        with unittest.mock.patch.object(subprocess, "run", spy):
            fx.cli("--list")
        self.assertEqual(seen["LRC_HOT_UPDATE_PORT_RANGE"], "%d-%d" % (fx.port, fx.port))


class ProcessListTests(unittest.TestCase):
    """The CLI's process list: UTF-8 end to end, and a list that cannot be read is said, never swallowed."""

    def setUp(self):
        sys.path.insert(0, str(SCRIPTS))
        self.addCleanup(lambda: sys.path.remove(str(SCRIPTS)))
        import review_hot_update
        self.hot = review_hot_update

    def _listing(self):
        return self.hot._powershell("Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'review_server\.py' } | "
                                    "Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress")

    def _server_like_process(self, name):
        """A process that is not a server but has review_server.py and ``name`` in its command line (as another session's server would)."""
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", "review_server.py", name], stdin=subprocess.DEVNULL,
                                creationflags=HIDDEN | 0x00000040)
        def stop():
            proc.kill()
            proc.wait(10)
        self.addCleanup(stop)
        self.assertTrue(Fixture.wait_for(None, lambda: any(name in row["CommandLine"] for row in self._rows()), 30))
        return proc

    def _rows(self):
        text = self._listing()
        rows = json.loads(text) if text.strip() else []
        return rows if isinstance(rows, list) else [rows]

    def test_a_chinese_and_japanese_command_line_arrives_intact_and_the_list_stays_valid_json(self):
        # 許 and 功 end in the byte 0x5C (a backslash) in Big5: read back in the wrong code page the list was not JSON any more
        name = "D:\許功蓋\song 日本語の歌.flac"
        self._server_like_process(name)
        self.assertTrue(any(name in row["CommandLine"] for row in self._rows()))

    def test_find_servers_does_not_raise_while_another_process_has_such_a_command_line(self):
        self._server_like_process("D:\許功蓋\a.flac")
        with unittest.mock.patch.dict(os.environ, {self.hot.PORT_RANGE_ENV: "58690-58690"}):
            self.assertEqual([server for server in self.hot.find_servers() if "tmp" in str(server["argv"]).lower()], [])

    def test_a_powershell_that_does_not_answer_raises_probe_error_after_a_second_try(self):
        calls = []
        def run(*args, **kwargs):
            calls.append(kwargs["timeout"])
            raise subprocess.TimeoutExpired("powershell", kwargs["timeout"])
        with unittest.mock.patch.object(self.hot.subprocess, "run", run), unittest.mock.patch.object(self.hot.time, "sleep"):
            with self.assertRaises(self.hot.ProbeError) as raised:
                self.hot._powershell("x")
        self.assertEqual(calls, [60, 60])
        self.assertIn("no answer within 60 s", str(raised.exception))

    def test_a_failed_powershell_is_an_error_not_an_empty_list_and_a_second_try_can_succeed(self):
        results = [subprocess.CompletedProcess([], 1, "", "WMI: quota violation"), subprocess.CompletedProcess([], 0, "[]", "")]
        with unittest.mock.patch.object(self.hot.subprocess, "run", side_effect=results), unittest.mock.patch.object(self.hot.time, "sleep"):
            self.assertEqual(self.hot._powershell("x"), "[]")
        with unittest.mock.patch.object(self.hot.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "", "WMI: quota violation")),                 unittest.mock.patch.object(self.hot.time, "sleep"):
            with self.assertRaises(self.hot.ProbeError) as raised:
                self.hot._powershell("x")
        self.assertIn("quota violation", str(raised.exception))

    def test_an_unreadable_process_list_is_a_probe_error(self):
        with unittest.mock.patch.object(self.hot, "_powershell", return_value="[{broken"):
            with self.assertRaises(self.hot.ProbeError):
                self.hot.find_servers()

    def test_the_cli_says_what_went_wrong_instead_of_printing_nothing(self):
        said = io.StringIO()
        with unittest.mock.patch.object(self.hot, "find_servers", side_effect=self.hot.ProbeError("powershell: no answer within 60 s")),                 contextlib.redirect_stdout(said):
            self.assertEqual(self.hot.main([]), 2)
        self.assertIn("could not list the running servers", said.getvalue())
        self.assertIn("no answer within 60 s", said.getvalue())
        self.assertIn("nothing was changed", said.getvalue())

    def test_a_probe_error_while_updating_one_server_is_reported_and_the_run_fails(self):
        said = io.StringIO()
        server = {"pid": 7, "ppid": 1, "port": 58691, "argv": ["python", "review_server.py"], "launcher_argv": None}
        with unittest.mock.patch.object(self.hot, "find_servers", return_value=[server]),                 unittest.mock.patch.object(self.hot, "_get", return_value=(0, {})),                 unittest.mock.patch.object(self.hot, "update_server", side_effect=self.hot.ProbeError("powershell: exit code 1: boom")),                 contextlib.redirect_stdout(said):
            self.assertEqual(self.hot.main([]), 1)
        self.assertIn("exit code 1: boom", said.getvalue())
        self.assertIn("left as it is", said.getvalue())


class UpdateServerSwapRaceTests(unittest.TestCase):
    """The POST can land while the server's own watcher is re-exec'ing: no connection (status 0) is not a failed request."""

    def _run(self, replies):
        spec = importlib.util.spec_from_file_location("review_hot_update_race", str(SCRIPTS / "review_hot_update.py"))
        hot = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = hot
        self.addCleanup(sys.modules.pop, spec.name, None)
        spec.loader.exec_module(hot)
        queue = list(replies)
        clock = [0.0]

        def fake_get(port, path, method="GET", data=None, timeout=10):
            return queue.pop(0) if len(queue) > 1 else queue[0]

        said = []
        with unittest.mock.patch.object(hot, "_get", fake_get),                 unittest.mock.patch.object(hot.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s)),                 unittest.mock.patch.object(hot.time, "monotonic", lambda: clock[0]):
            ok = hot.update_server({"port": 1, "pid": 11, "ppid": 1}, 5, Path("."), said.append)
        return ok, said

    def test_connection_refused_on_the_post_waits_for_the_new_pid(self):
        ok, said = self._run([(200, {"pid": 11, "code_version": "a"}), (0, {}), (0, {}), (200, {"pid": 22, "code_version": "b"})])
        self.assertTrue(ok, said)
        self.assertIn("hot-updated in place (pid 11 -> 22", said[-1])

    def test_connection_refused_on_the_first_probe_is_retried(self):
        ok, said = self._run([(0, {}), (0, {}), (200, {"pid": 22, "code_version": "b"}), (200, {"state": "current"})])
        self.assertTrue(ok, said)
        self.assertIn("already on the current code", said[-1])

    def test_dead_server_on_the_first_probe_still_reports_no_answer(self):
        ok, said = self._run([(0, {})])
        self.assertFalse(ok)
        self.assertIn("no answer (0)", said[-1])

    def test_connection_refused_and_no_new_pid_still_fails(self):
        ok, said = self._run([(200, {"pid": 11, "code_version": "a"}), (0, {})])
        self.assertFalse(ok)
        self.assertIn("hot-update request failed (0)", said[-1])


class LegacyServerTests(unittest.TestCase):
    def _load_cli(self, fx):
        spec = importlib.util.spec_from_file_location("review_hot_update_fx%d" % fx.port, str(fx.scripts / "review_hot_update.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        self.addCleanup(sys.modules.pop, spec.name, None)
        spec.loader.exec_module(module)
        return module

    def test_cli_restarts_a_server_that_has_no_hot_update_on_the_same_port(self):
        # The CLI of the product gives the restarted server a console of its own (CREATE_NEW_CONSOLE, no STARTUPINFO): on a desktop
        # that is a normal window that takes the focus. The test runs that same CLI code in this process and only adds a hidden
        # STARTUPINFO to that one call, after asserting what the product passed: the product's behavior is not changed.
        fx = Fixture()
        self.addCleanup(fx.close)
        fx.start({"LRC_NO_HOT_UPDATE": "1"})
        self.assertIsNone(fx.admin())
        old_pid = fx.proc.pid
        cli = self._load_cli(fx)
        launches = []
        real_popen = subprocess.Popen

        def popen(*args, **kwargs):
            flags = kwargs.get("creationflags", 0)
            if flags & NEW_CONSOLE:
                launches.append({"flags": flags, "startupinfo": kwargs.get("startupinfo")})
                kwargs["startupinfo"] = hidden_startupinfo()
            return real_popen(*args, **kwargs)

        said = io.StringIO()
        env = {cli.PORT_RANGE_ENV: "%d-%d" % (fx.port, fx.port)}
        with unittest.mock.patch.object(subprocess, "Popen", popen), unittest.mock.patch.dict(os.environ, env), contextlib.redirect_stdout(said):
            code = cli.main(["--wait", "120"])
        self.assertEqual(code, 0, said.getvalue())
        self.assertIn("restarted", said.getvalue())
        self.assertEqual(len(launches), 1, "the restart starts exactly one server")
        self.assertTrue(launches[0]["flags"] & NEW_CONSOLE, "the product must start the restarted server with a console of its own")
        self.assertFalse(launches[0]["flags"] & HIDDEN, "never CREATE_NO_WINDOW for the server EvanOG works with")
        self.assertIsNone(launches[0]["startupinfo"], "the product passes no STARTUPINFO: its console is the visible one")
        info = fx.wait_for(fx.admin)
        self.assertTrue(info)
        self.assertNotEqual(info["pid"], old_pid)
        self.assertEqual(info["port"], fx.port)
        self.assertIs(info["visible"], True, "a legacy restart must give the server a console, never run it without one")
    def test_cli_reports_not_running(self):
        fx = Fixture()
        self.addCleanup(fx.close)
        self.assertIn("not running", fx.cli().stdout)


if __name__ == "__main__":
    unittest.main()
