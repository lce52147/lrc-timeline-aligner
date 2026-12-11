"""Hot update of a running Review LRC server: the server side (watcher + in-place hand-over) and the CLI that pushes a formal ff into it.

Server side: HotUpdater records the code version at start, watches it every few seconds off the store lock and, when the code changed and
the server is idle, starts a replacement process on the same port with the same token and arguments. The replacement loads its own store
first, then the old server frees the port, the replacement binds it and the old process exits. When the replacement fails at any step the
old server binds its port again and keeps serving; a red notice goes to the page.

CLI (``python scripts\\review_hot_update.py``): finds the running servers of this install, asks each one (loopback only) to update
itself when idle and waits for the new process on the same port. A server that predates hot update is restarted from its command line.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

HANDOFF_ENV = "LRC_HOT_HANDOFF"
OWNS_LOCK_ENV = "LRC_HOT_OWNS_LOCK"  # "1": the server being replaced held the single-instance lock, so the replacement takes it over
TOKEN_ENV = "LRC_REVIEW_TOKEN"
HIDDEN_FLAGS = 0x08000000 | 0x00004000  # CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS
NEW_CONSOLE_FLAGS = 0x00000010 | 0x00004000  # CREATE_NEW_CONSOLE | BELOW_NORMAL_PRIORITY_CLASS
BANNER_ENV = "LRC_REVIEW_BANNER"
BANNER_TEXT = "Keep this window open. Closing it stops the review server."
SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
PAGE_FILE = SCRIPTS_DIR / "review_page" / "index.html"
LIGHT_PATHS = ("/api/version", "/api/status", "/api/jobs", "/api/admin/version", "/api/admin/hot-update", "/api/admin/shutdown")
LOG_NAME = "review-server.log"
DEFAULT_PORT_RANGE = range(58400, 58421)
# "LOW-HIGH": the ports the CLI probes for a server it cannot name by its command line. Only the tests set it, so that a test run never
# sends a request to the ports of a real install.
PORT_RANGE_ENV = "LRC_HOT_UPDATE_PORT_RANGE"


def _sha(paths):
    digest = hashlib.sha256()
    for path in sorted(paths, key=str):
        try:
            digest.update(str(path.name).encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
        except OSError:
            digest.update(b"missing\0")
    return digest.hexdigest()[:12]


def code_files():
    """The scripts of this install that the running process has imported (plus review_server.py itself)."""
    files = {SCRIPTS_DIR / "review_server.py", SCRIPTS_DIR / "review_hot_update.py"}
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name:
            try:
                path = pathlib.Path(name).resolve()
            except OSError:
                continue
            if path.parent == SCRIPTS_DIR and path.suffix == ".py":
                files.add(path)
    return files


def code_signature(extra=()):
    return _sha(set(code_files()) | set(extra))


def asset_signature():
    return _sha([PAGE_FILE])


def git_head(root):
    """Short git HEAD of the install, read from .git without running git; '' when unknown."""
    try:
        git = pathlib.Path(root) / ".git"
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref = head.split(None, 1)[1]
            try:
                head = (git / ref).read_text(encoding="utf-8").strip()
            except OSError:
                for line in (git / "packed-refs").read_text(encoding="utf-8").splitlines():
                    if line.endswith(" " + ref):
                        head = line.split()[0]
                        break
        return head[:8]
    except OSError:
        return ""


def has_console():
    """True when this process is attached to a console window (a server started by Review LRC.bat), False for a hidden or windowless one."""
    if os.name != "nt":
        return False
    try:
        return bool(ctypes.windll.kernel32.GetConsoleWindow())
    except (AttributeError, OSError):
        return False


def activity_reason(server):
    """None when no export, rescan or alignment job is running on this server, else what is."""
    store = server.store
    if store.export_status.get("active"):
        return "export active"
    if (store.reload_progress or {}).get("active"):
        return "reload active"
    jobs = getattr(server, "jobs", None)
    if jobs is not None:
        with jobs.lock:
            if jobs.current is not None or any(item.get("status") in ("queued", "running") for job in jobs.jobs for item in job.get("items", [])):
                return "alignment job active"
    return None


def shutdown_reason(server):
    """None when the server may be stopped now, else why not: a save or export in flight (the shutdown request itself is not counted)."""
    hot = getattr(server, "hot", None)
    if hot is not None and (hot.updating or hot.handing_over):
        return "update in progress"
    if hot is not None and hot.inflight > 0:
        return "save or request in flight"
    return activity_reason(server)


def stop_server(server, grace=5.0):
    """Stop serving and let the process exit: take the store lock (an in-flight save finishes first, no new one starts), end the serve loop,
    and force the exit if something keeps the interpreter alive. Nothing is written beyond what is already saved."""
    def work():
        timer = threading.Timer(grace + 30.0, lambda: os._exit(0))
        timer.daemon = True
        timer.start()
        hot = getattr(server, "hot", None)
        if hot is not None:
            hot.stop()
        server.store.lock.acquire(timeout=30)
        time.sleep(0.2)  # let the answer reach the page
        server.shutdown()
        threading.Timer(grace, lambda: os._exit(0)).start()
    threading.Thread(target=work, name="admin-shutdown", daemon=True).start()


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class HotUpdater:
    """Watches the code of this install and swaps the running server for a fresh process when it is safe."""

    def __init__(self, server, argv=None, interval=5.0, quiet_s=1.0, ready_timeout=180.0, bound_timeout=20.0, log_dir=None, start=True):
        self.server = server
        self.root = SCRIPTS_DIR.parent
        self.argv = list(argv if argv is not None else sys.argv[1:])
        self.interval, self.quiet_s = interval, quiet_s
        self.ready_timeout, self.bound_timeout = ready_timeout, bound_timeout
        self.log_dir = pathlib.Path(log_dir) if log_dir else None
        self.started_code = code_signature()
        self.started_head = git_head(self.root)
        self.started_asset = asset_signature()
        self.updating = False
        self.handing_over = False
        self.failed = ""
        self.failed_signature = ""
        self.requested = threading.Event()
        self.resume = threading.Event()
        self.resumed_server = None
        self._inflight = 0
        self._idle_since = time.monotonic()
        self._count_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="hot-update", daemon=True)
        if start:
            self._thread.start()

    # -- request accounting (called by the handler) --------------------------------------------------
    def enter(self):
        with self._count_lock:
            self._inflight += 1

    def leave(self):
        with self._count_lock:
            self._inflight -= 1
            if self._inflight <= 0:
                self._idle_since = time.monotonic()

    @property
    def inflight(self):
        return self._inflight

    # -- state -----------------------------------------------------------------------------------------
    def info(self):
        return {"pid": os.getpid(), "port": self.server.server_port, "visible": has_console(), "root": str(self.root), "token": self.server.token, "code_version": self.started_code, "head": self.started_head,
                "asset_version": asset_signature(), "updating": self.updating, "update_failed": self.failed,
                "code_current": code_signature() == self.started_code, "idle": self.idle_reason() is None}

    def version_label(self, code=None, head=None):
        return "%s@%s" % (head if head is not None else self.started_head or "nogit", code if code is not None else self.started_code)

    def idle_reason(self):
        """None when the server may be replaced now, else why not."""
        if self._inflight > 0:
            return "request in flight"
        if time.monotonic() - self._idle_since < self.quiet_s:
            return "recent request"
        return activity_reason(self.server)

    def log(self, line):
        target = self.log_dir or self.server.store.report_dir.parent
        try:
            with open(pathlib.Path(target) / LOG_NAME, "a", encoding="utf-8", newline="\n") as handle:
                handle.write("%s hot-update %s\n" % (_now(), line))
        except OSError:
            pass

    # -- watcher ----------------------------------------------------------------------------------------
    def request(self):
        """Ask for an immediate check (POST /api/admin/hot-update); returns the state the caller should expect."""
        if self.updating:
            return "updating"
        current = code_signature()
        if current == self.started_code:
            return "current"
        if current == self.failed_signature:
            return "failed"
        self.requested.set()
        return "scheduled"

    def _run(self):
        while not self._stop.is_set():
            self.requested.wait(self.interval)
            self.requested.clear()
            if self._stop.is_set() or self.updating:
                continue
            try:
                current = code_signature()
                if current != self.started_code and current != self.failed_signature:  # a signature that already failed is not retried until it changes
                    self.apply()
            except Exception as exc:  # the watcher must never take the server down
                self._fail("watcher error: %s" % exc)

    def stop(self):
        self._stop.set()
        self.requested.set()

    def _fail(self, reason):
        self.failed = "自動更新失敗，請手動重開"
        self.failed_signature = code_signature()
        self.updating = False
        self.log("old=%s result=failed reason=%s" % (self.version_label(), reason))

    # -- the update itself --------------------------------------------------------------------------------
    def apply(self, wait_limit=None):
        """Wait until idle, then replace this process. Returns normally only when the update did not happen."""
        old = self.version_label()
        waited = time.monotonic()
        store = self.server.store
        while True:
            if self._stop.is_set():
                return False
            if code_signature() == self.started_code:
                return False  # the change was reverted meanwhile
            if self.idle_reason() is None and store.lock.acquire(timeout=0):
                break
            if wait_limit is not None and time.monotonic() - waited > wait_limit:
                return False
            time.sleep(0.2)
        idle_ms = round((time.monotonic() - waited) * 1000)
        self.resume.clear()
        self.resumed_server = None
        new_code, new_head = code_signature(), git_head(self.root)
        self.updating = True
        self.failed = ""
        child = None
        owned = False
        try:
            if self._inflight > 0:
                raise RuntimeError("request arrived while taking the store lock")
            owned = self.owns_instance_lock()  # only the server the lock names passes it on: an explicit-target or read-only one never held it
            handoff = pathlib.Path(tempfile.mkdtemp(prefix="lrc-hot-"))
            child = self._spawn(handoff, owned)
            if not self._wait_file(handoff / "ready", child, self.ready_timeout):
                raise RuntimeError("replacement did not become ready (exit=%s)" % child.poll())
            self.handing_over = True
            self.server.shutdown()      # the serve loop in the main thread returns and waits for self.resume
            self.server.server_close()  # frees the port for the replacement
            (handoff / "go").write_text("go", encoding="utf-8")
            if not self._wait_file(handoff / "bound", child, self.bound_timeout):
                raise RuntimeError("replacement did not bind the port (exit=%s)" % child.poll())
            self.log("old=%s new=%s idle_wait_ms=%d result=ok pid=%d->%d" % (old, self.version_label(new_code, new_head), idle_ms, os.getpid(), child.pid))
            os._exit(0)
        except Exception as exc:
            if child is not None and child.poll() is None:
                try:
                    child.kill()
                except OSError:
                    pass
            # dead before the lock is written back, so nothing of it can rewrite or release the lock afterwards; a replacement that cannot be
            # confirmed dead leaves the hand-over unresolved and nothing is restored or rebound
            down = "" if child is None or self._confirm_dead(child) else "replacement pid %d could not be confirmed dead" % child.pid
            if not down and owned and self.handing_over:
                # the replacement may already have taken the lock over before it failed (it does so before the bound marker): the lock is this server's
                # again, but only while it still names that replacement (or nobody alive); a launch that claimed it meanwhile owns the install now
                lock, why = restore_lock(self.server.store.report_dir, self.server.server_port, rollback=True)
                if lock.refused:
                    down = "the lock was claimed by pid %d during the failed hand-over" % lock.refused
                elif why:
                    down = "the lock could not be restored: " + why  # rebinding without the lock would leave a dead pid in it for the next launch to claim
            if down and self.handing_over:
                self.log("old=%s result=stay-down reason=%s" % (old, down))
                exc = RuntimeError("%s; %s" % (exc, down))
                self.resumed_server = None  # the serve loop ends without rebinding: this process exits and the port belongs to whoever has it
            elif self.handing_over:
                try:
                    self.resumed_server = self.server = self._rebind()
                finally:
                    self.handing_over = False
            self._fail("%s (old=%s new=%s idle_wait_ms=%d)" % (exc, old, self.version_label(new_code, new_head), idle_ms))
            self.resume.set()
            return False
        finally:
            try:
                store.lock.release()
            except RuntimeError:
                pass

    @staticmethod
    def _confirm_dead(child):
        """True once the child has exited: killed again when the first wait times out; False when it still runs after that."""
        for _attempt in range(2):
            try:
                child.wait(timeout=5)
                return True
            except subprocess.TimeoutExpired:
                try:
                    child.kill()
                except OSError:
                    pass
            except OSError:
                break
        return child.poll() is not None

    def owns_instance_lock(self):
        """True when the lock file of this report folder names this process."""
        try:
            held = read_instance(self.server.store.report_dir)
        except (OSError, ValueError, AttributeError):
            return False
        return held is not None and held["pid"] == os.getpid()

    def _spawn(self, handoff, owns_lock=False):
        argv = list(self.argv)
        # the replacement must bind the port this server is on, not the one that was asked for on the command line
        stripped, skip = [], False
        for item in argv:
            if skip:
                skip = False
            elif item == "--port":
                skip = True
            elif not item.startswith("--port="):
                stripped.append(item)
        cmd = [sys.executable, str(SCRIPTS_DIR / "review_server.py"), *stripped, "--port", str(self.server.server_port), "--no-browser"]
        env = dict(os.environ)
        env[HANDOFF_ENV] = str(handoff)
        env[TOKEN_ENV] = self.server.token
        env["PYTHONUTF8"] = "1"
        env.pop(OWNS_LOCK_ENV, None)
        if owns_lock:
            env[OWNS_LOCK_ENV] = "1"
        if has_console():
            # EvanOG's server: the replacement joins the same console window (no new window, nothing hidden) so the window he can close stays the server's.
            return subprocess.Popen(cmd, cwd=str(self.root), env=env, stdin=subprocess.DEVNULL, creationflags=0x00004000, close_fds=True)
        return subprocess.Popen(cmd, cwd=str(self.root), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=HIDDEN_FLAGS if os.name == "nt" else 0, close_fds=True)

    @staticmethod
    def _wait_file(path, child, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if path.exists():
                return True
            if child.poll() is not None:
                return path.exists()
            time.sleep(0.05)
        return False

    def _rebind(self):
        """The replacement failed after this server freed its port: bind it again and keep serving with the same state."""
        import review_server
        port = self.server.server_port
        end = time.monotonic() + 10
        fresh = None
        while fresh is None:
            try:
                fresh = review_server.ReviewHTTPServer(("127.0.0.1", port), self.server.RequestHandlerClass)
            except OSError:
                if time.monotonic() > end:
                    fresh = review_server.bind_server(port)
                else:
                    time.sleep(0.2)
        for name in ("store", "jobs", "token", "port_notice", "hot", "remote_hosts", "remote_token", "peaks"):
            setattr(fresh, name, getattr(self.server, name, None))
        return fresh


# ---------------------------------------------------------------------------------------------------------
# Single instance: one plain report-folder server per install + report dir
# ---------------------------------------------------------------------------------------------------------

INSTANCE_WAIT_ENV = "LRC_INSTANCE_WAIT_S"
INSTANCE_WAIT_S = 20.0
GUARD_WAIT_ENV = "LRC_INSTANCE_GUARD_S"
GUARD_WAIT_S = 10.0
_STILL_ACTIVE = 259


def guard_wait_seconds():
    try:
        return float(os.environ.get(GUARD_WAIT_ENV, "") or GUARD_WAIT_S)
    except ValueError:
        return GUARD_WAIT_S


def log_instance(report_dir, text):
    """One line in review-server.log (next to the report folder); best effort, the folder may be the very thing that is broken."""
    try:
        with open(pathlib.Path(report_dir).resolve().parent / LOG_NAME, "a", encoding="utf-8", newline="\n") as handle:
            handle.write("%s single-instance %s\n" % (_now(), text))
    except OSError:
        pass


def instance_key(report_dir):
    """One key per install + report folder: a copy of the report folder (another drive) or another install gets its own lock."""
    text = "%s|%s" % (SCRIPTS_DIR.parent.resolve(), pathlib.Path(report_dir).resolve())
    return hashlib.sha1(text.casefold().encode("utf-8")).hexdigest()[:12]


def instance_file(report_dir):
    return pathlib.Path(report_dir).resolve().parent / ("review-server-%s.lock" % instance_key(report_dir))


def _process_started(pid):
    """The start time (FILETIME ticks) of a live process, None when the pid is dead or cannot be opened. Guards against a reused pid."""
    if not pid or pid <= 0:
        return None
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except OSError:
            return None
        return 0
    kernel32 = ctypes.windll.kernel32
    kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code)) or code.value != _STILL_ACTIVE:
            return None
        created, ignored = ctypes.c_ulonglong(), ctypes.c_ulonglong()
        if not kernel32.GetProcessTimes(ctypes.c_void_p(handle), ctypes.byref(created), ctypes.byref(ignored), ctypes.byref(ignored), ctypes.byref(ignored)):
            return 0
        return created.value
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))


class _Guard:
    """A short OS lock around reading/rewriting the lock file, so two launches cannot both take a stale lock over."""

    def __init__(self, path, wait_s=None):
        self.path = pathlib.Path(str(path) + ".guard")
        self.handle = None
        self.wait_s = guard_wait_seconds() if wait_s is None else wait_s
        self.held = False      # the OS lock is ours: reading and rewriting the lock file is serialized
        self.unusable = False  # the guard file cannot be opened at all (the lock folder is not writable): there is nothing to wait for

    def __enter__(self):
        try:
            self.handle = open(self.path, "a+b")
        except OSError:
            self.unusable = True
            return self
        end = time.monotonic() + self.wait_s
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    self.handle.seek(0)
                    msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.held = True
                return self
            except OSError:
                if time.monotonic() > end:
                    return self  # not acquired (held stays False): the caller decides, a launch must not proceed as if it had the guard
                time.sleep(0.05)

    def __exit__(self, *exc):
        if self.handle is not None:
            try:
                if os.name == "nt" and self.held:
                    import msvcrt
                    self.handle.seek(0)
                    msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            self.handle.close()
            self.handle = None
        self.held = False


def read_instance(report_dir):
    """The lock of this report folder when its holder is still alive, as {pid, port, url, started, ...}; None when absent or stale."""
    try:
        data = json.loads(instance_file(report_dir).read_text(encoding="utf-8"))
        pid = int(data["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    started = _process_started(pid)
    if started is None or (data.get("started") and started and int(data["started"]) != started):
        return None
    data["pid"] = pid
    return data


class InstanceLock:
    """The lock file of the server that owns a report folder: pid, start time, port and the token-free URL."""

    def __init__(self, report_dir):
        self.report_dir = pathlib.Path(report_dir).resolve()
        self.path = instance_file(self.report_dir)
        self.port = 0
        self.refused = 0   # take_over_instance(rollback=True): the pid of the live launch that holds the lock instead; nothing was written
        self.busy = False  # take_over_instance: the guard could not be acquired, nothing was written
        self.problem = ""  # why no lock could be written (an unusable lock folder): the server then runs unguarded and says so

    def write(self, port=0):
        self.port = int(port or self.port or 0)
        data = {"pid": os.getpid(), "started": _process_started(os.getpid()) or 0, "port": self.port,
                "url": ("http://127.0.0.1:%d/" % self.port) if self.port else "", "report_dir": str(self.report_dir), "root": str(SCRIPTS_DIR.parent)}
        tmp = self.path.with_name(self.path.name + ".%d.tmp" % os.getpid())
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, self.path)

    def publish(self, port):
        try:
            with _Guard(self.path) as guard:
                if not guard.held:  # every mutation is serialized by the guard: not acquired means not written
                    log_instance(self.report_dir, "publish skipped: the single-instance guard is not held")
                    return
                held = read_instance(self.report_dir)
                if held is None or held["pid"] == os.getpid():
                    self.write(port)
        except OSError:
            pass

    def release(self):
        removed = False
        with _Guard(self.path) as guard:
            if not guard.held:
                log_instance(self.report_dir, "release skipped: the single-instance guard is not held")
                return
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if int(data.get("pid", -1)) == os.getpid():
                    self.path.unlink()
                    removed = True
            except (OSError, ValueError, TypeError):
                pass
        if removed and os.name == "nt":
            # The guard file goes with the lock. Windows refuses to delete a file another launch has open (no share-delete), so this can never pull
            # the guard from under a launch that is using it; a launch that opens it afterwards just creates a new one. Not done elsewhere (a
            # POSIX unlink would let two launches lock two different files).
            try:
                os.unlink(str(self.path) + ".guard")
            except OSError:
                pass


def claim_instance(report_dir):
    """(lock, None) when this process now owns the report folder (a lock whose holder is dead is taken over), else (None, holder_info).
    holder_info has ``guard_busy`` set when the guard could not be acquired in time: a launch may be mid-claim, so nothing is known about the holder.
    A folder that cannot hold a lock file gives (lock, None) with ``lock.problem`` set: the only case that runs unguarded."""
    lock = InstanceLock(report_dir)
    try:
        lock.path.parent.mkdir(parents=True, exist_ok=True)
        with _Guard(lock.path) as guard:
            if guard.unusable:
                lock.problem = "cannot open %s" % guard.path
                return lock, None
            if not guard.held:
                return None, {"pid": 0, "port": 0, "url": "", "guard_busy": True}
            held = read_instance(report_dir)
            if held is not None and held["pid"] != os.getpid():
                return None, held
            lock.write()
    except OSError as exc:
        lock.problem = "cannot write %s: %s" % (lock.path, exc)
    return lock, None


def take_over_instance(report_dir, port, rollback=False):
    """The lock is now this process's: a hot-update replacement that has bound the port the old process holds the lock for, or (rollback) the old
    process writing it back after the replacement failed. Written only while holding the guard. A rollback also needs the lock to be free of any
    live holder (it names the dead replacement, or nobody): a launch that claimed it meanwhile keeps it and ``lock.refused`` is its pid."""
    lock = InstanceLock(report_dir)
    try:
        with _Guard(lock.path) as guard:
            if guard.unusable:
                lock.problem = "cannot open %s" % guard.path
            elif not guard.held:
                lock.busy = True
            else:
                held = read_instance(report_dir) if rollback else None
                if held is not None and held["pid"] != os.getpid():
                    lock.refused = held["pid"]
                else:
                    lock.write(port)
    except OSError as exc:
        lock.problem = "cannot write %s: %s" % (lock.path, exc)
    return lock


HANDOVER_RETRY_ENV = "LRC_HANDOVER_RETRY_S"
HANDOVER_RETRY_S = 5.0


def handover_retry_seconds():
    try:
        return float(os.environ.get(HANDOVER_RETRY_ENV, "") or HANDOVER_RETRY_S)
    except ValueError:
        return HANDOVER_RETRY_S


def restore_lock(report_dir, port, rollback=False, retry_s=None):
    """take_over_instance, retried briefly while the guard is busy or the write fails, then verified by re-reading the lock: (lock, why) with
    ``why`` empty only when the lock file now names this process. A rollback that finds a live foreign holder returns it in ``lock.refused``."""
    end = time.monotonic() + (handover_retry_seconds() if retry_s is None else retry_s)
    while True:
        lock = take_over_instance(report_dir, port, rollback=rollback)
        if lock.refused:
            return lock, "the lock is held by pid %d" % lock.refused
        if not (lock.busy or lock.problem):
            try:
                held = read_instance(report_dir)
            except OSError:
                held = None
            if held is not None and held["pid"] == os.getpid():
                return lock, ""
            why = "the lock does not name this process after the write"
        else:
            why = lock.problem or "the single-instance guard could not be acquired"
        if time.monotonic() >= end:
            return lock, why
        time.sleep(0.2)


def instance_wait_seconds():
    try:
        return float(os.environ.get(INSTANCE_WAIT_ENV, "") or INSTANCE_WAIT_S)
    except ValueError:
        return INSTANCE_WAIT_S


def running_instance(report_dir, wait_s=0.0):
    """The live server of this report folder as {pid, port, url, answering}: the url carries the token when the server answers, else it is empty
    (the token-free one in the lock cannot authenticate the page's API calls, so nothing may open it). Waits up to wait_s for a holder that has no port yet or does not answer; None when no live holder."""
    end = time.monotonic() + wait_s
    while True:
        held = read_instance(report_dir)
        if held is None:
            return None
        port = int(held.get("port") or 0)
        if port:
            found = existing_server(port)
            if found:
                return {"pid": held["pid"], "port": port, "url": found["url"], "answering": True}
        if time.monotonic() >= end:
            return {"pid": held["pid"], "port": port, "url": "", "answering": False}
        time.sleep(min(1.0, max(0.05, end - time.monotonic())))


def replacement_handshake(port):
    """Run by the replacement process once its store is loaded: tell the old server, wait for the port to be freed.
    Returns True when this process may serve, False when it must exit. A no-op (True) when not started by a hot update."""
    directory = os.environ.get(HANDOFF_ENV)
    if not directory:
        return True
    handoff = pathlib.Path(directory)
    try:
        (handoff / "ready").write_text("ready", encoding="utf-8")
    except OSError:
        return False
    end = time.monotonic() + 60
    while time.monotonic() < end:
        if (handoff / "go").exists():
            return True
        time.sleep(0.05)
    return False


def replacement_bound():
    directory = os.environ.get(HANDOFF_ENV)
    if directory:
        try:
            (pathlib.Path(directory) / "bound").write_text("bound", encoding="utf-8")
        except OSError:
            pass


# ---------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------

def _argv_of(command_line):
    """Split a Windows command line like CommandLineToArgvW does."""
    if os.name != "nt":
        import shlex
        return shlex.split(command_line)
    shell32 = ctypes.windll.shell32
    shell32.CommandLineToArgvW.restype = ctypes.POINTER(ctypes.c_wchar_p)
    count = ctypes.c_int(0)
    pointer = shell32.CommandLineToArgvW(command_line, ctypes.byref(count))
    try:
        return [pointer[index] for index in range(count.value)]
    finally:
        ctypes.windll.kernel32.LocalFree(pointer)


class ProbeError(RuntimeError):
    """The process list (or a process detail) could not be read: nothing is known about the running servers."""


# Windows PowerShell writes to a pipe in the console's code page (950 here), not UTF-8: a command line with a Chinese or Japanese character
# in it came back as mojibake whose stray backslashes made the process list invalid JSON ("Invalid \escape"), so the CLI died with a
# traceback and printed nothing whenever ANY process on the machine had such a character in a review_server.py command line.
_UTF8_OUTPUT = "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "


def _powershell(script, timeout=60, attempts=2):
    """The output of a PowerShell command (UTF-8). A machine under heavy load can leave powershell.exe or the WMI query unanswered for a
    while: the command is tried ``attempts`` times, and when it still does not answer (timeout, cannot start, exit code, error
    text) a ProbeError says so, instead of an empty answer that would read as "no server is running"."""
    reason = ""
    for attempt in range(attempts):
        try:
            result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _UTF8_OUTPUT + script], capture_output=True, text=True,
                                    encoding="utf-8", errors="replace", timeout=timeout, creationflags=0x08000000 if os.name == "nt" else 0,
                                    stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            reason = "no answer within %d s" % timeout
        except OSError as exc:
            reason = "cannot start powershell: %s" % exc
        else:
            if result.returncode == 0:
                return result.stdout
            reason = "exit code %d: %s" % (result.returncode, (result.stderr or result.stdout).strip()[:300])
        if attempt + 1 < attempts:
            time.sleep(1)
    raise ProbeError("powershell: " + reason)


def _review_port(port):
    """True when a Review LRC server answers on 127.0.0.1:port (it says so in its Server header, even to a request without a token)."""
    import http.client
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1.5)
    try:
        conn.request("GET", "/api/version", headers={"Host": "127.0.0.1:%d" % port})
        return (conn.getresponse().getheader("Server") or "").startswith("LRCReview")
    except OSError:
        return False
    finally:
        conn.close()


def _port_arg(argv):
    for index, item in enumerate(argv):
        if item == "--port" and index + 1 < len(argv) and argv[index + 1].isdigit():
            return int(argv[index + 1])
        if item.startswith("--port=") and item[7:].isdigit():
            return int(item[7:])
    return None


def configured_port_range():
    """DEFAULT_PORT_RANGE, or the ``LOW-HIGH`` range named by LRC_HOT_UPDATE_PORT_RANGE when that is valid."""
    low, _dash, high = os.environ.get(PORT_RANGE_ENV, "").partition("-")
    if low.strip().isdigit() and high.strip().isdigit() and 0 < int(low) <= int(high) < 65536:
        return range(int(low), int(high) + 1)
    return DEFAULT_PORT_RANGE


def find_servers(scripts_dir=SCRIPTS_DIR, port_range=None):
    """Running review_server.py processes of this install: [{pid, ppid, port, argv, launcher_argv}].
    The port is the --port argument, else the one a server answers on that no other known server owns (netstat cannot name the owner here)."""
    text = _powershell("Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'review_server\\.py' } | "
                       "Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress")
    if not text.strip():
        return []
    try:
        rows = json.loads(text)
    except ValueError as exc:
        raise ProbeError("the process list is not readable: %s" % exc) from None
    rows = rows if isinstance(rows, list) else [rows]
    port_range = configured_port_range() if port_range is None else port_range
    by_pid = {row["ProcessId"]: row for row in rows}
    target = str(pathlib.Path(scripts_dir).resolve() / "review_server.py").casefold()
    parents = {row["ParentProcessId"] for row in rows}
    servers = []
    for row in rows:
        pid = row["ProcessId"]
        if pid in parents:
            continue  # the venv launcher in front of the real interpreter
        argv = _argv_of(row["CommandLine"])
        script = next((item for item in argv if item.lower().endswith("review_server.py")), "")
        if not script or str(pathlib.Path(script).resolve()).casefold() != target:
            continue
        parent = by_pid.get(row["ParentProcessId"])
        servers.append({"pid": pid, "ppid": row["ParentProcessId"], "port": _port_arg(argv), "argv": argv,
                        "launcher_argv": _argv_of(parent["CommandLine"]) if parent else None})
    open_ports = [port for port in set(port_range) | {server["port"] for server in servers if server["port"]} if _review_port(port)]
    claimed = set()
    for server in servers:
        if server["port"]:
            claimed.add(server["port"])
            continue
        for port in sorted(open_ports):
            info = _get(port, "/api/admin/version")[1]
            if info.get("pid") == server["pid"]:
                server["port"] = port
                claimed.add(port)
                break
    loose = [server for server in servers if not server["port"]]
    free = [port for port in sorted(open_ports) if port not in claimed and _get(port, "/api/admin/version")[0] != 200]
    if len(loose) == 1 and len(free) == 1:
        loose[0]["port"] = free[0]
    return [server for server in servers if server["port"]]


def _get(port, path, method="GET", data=None, timeout=10):
    request = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), method=method, data=data,
                                     headers={"Host": "127.0.0.1:%d" % port, **({"Content-Type": "application/json"} if data is not None else {})})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        return exc.code, {}
    except (urllib.error.URLError, OSError, ValueError):
        return 0, {}


def existing_server(port):
    """The review server of THIS install that already answers on 127.0.0.1:port, as {port, pid, url}; None when the port is free or held by anything else
    (another install, an older server without the admin endpoint, another program). The token comes from the loopback admin endpoint."""
    status, info = _get(port, "/api/admin/version", timeout=3)
    if status != 200 or not info.get("token"):
        return None
    try:
        same = pathlib.Path(info.get("root", "")).resolve() == SCRIPTS_DIR.parent.resolve()
    except OSError:
        same = False
    if not same:
        return None
    return {"port": port, "pid": info.get("pid"), "url": "http://127.0.0.1:%d/#t=%s" % (port, urllib.parse.quote(info["token"]))}


def _newest_mtime(directory):
    newest = 0.0
    for dirpath, _dirs, names in os.walk(directory):
        for name in names:
            try:
                newest = max(newest, os.stat(os.path.join(dirpath, name)).st_mtime)
            except OSError:
                pass
    return newest


def _cpu_seconds(pid):
    out = _powershell("(Get-Process -Id %d -ErrorAction SilentlyContinue).TotalProcessorTime.TotalSeconds" % pid).strip()
    try:
        return float(out)
    except ValueError:
        return None


def legacy_idle(server, report_dir, quiet_s=20.0):
    """A server without the admin endpoint cannot be asked: no report file written for quiet_s, no child process, no CPU burn."""
    if time.time() - _newest_mtime(report_dir) < quiet_s:
        return False
    children = _powershell("(Get-CimInstance Win32_Process -Filter \"ParentProcessId=%d AND Name<>'conhost.exe'\" | Measure-Object).Count" % server["pid"]).strip()
    if children not in ("0", ""):
        return False
    first = _cpu_seconds(server["pid"])
    time.sleep(3)
    second = _cpu_seconds(server["pid"])
    return first is not None and second is not None and second - first < 0.3


def legacy_restart(server, wait_s, report_dir, say):
    port = server["port"]
    end = time.monotonic() + wait_s
    while not legacy_idle(server, report_dir):
        if time.monotonic() > end:
            say("port %d: never idle within %ds; left running" % (port, wait_s))
            return False
        time.sleep(5)
    argv = server["argv"]
    launcher = server.get("launcher_argv")
    exe = launcher[0] if launcher and launcher[0].lower().endswith("python.exe") and any(a.lower().endswith("review_server.py") for a in launcher) else argv[0]
    rest = argv[1:]
    if "--port" not in rest and not any(a.startswith("--port=") for a in rest):
        rest = rest + ["--port", str(port)]
    for pid in {server["pid"], server["ppid"] if launcher else None} - {None}:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, creationflags=0x08000000)
    for _ in range(100):
        if _get(port, "/api/version")[0] == 0:
            break
        time.sleep(0.1)
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env[BANNER_ENV] = "1"
    try:
        # a restarted server is the one EvanOG works with: it gets its own visible console (never CREATE_NO_WINDOW) with the launcher's text
        process = subprocess.Popen([exe, *rest], cwd=str(SCRIPTS_DIR.parent), env=env, creationflags=NEW_CONSOLE_FLAGS, close_fds=True)
    except OSError as exc:
        say("port %d: relaunch failed: %s" % (port, exc))
        return False
    end = time.monotonic() + 240
    while time.monotonic() < end:
        status, _ = _get(port, "/api/admin/version")
        if status == 200:
            say("port %d: restarted (old pid %d -> new pid %d)" % (port, server["pid"], process.pid))
            return True
        if process.poll() is not None:
            break
        time.sleep(1)
    say("port %d: relaunch did not answer (exit=%s)" % (port, process.poll()))
    return False


def update_server(server, wait_s, report_dir, say):
    port = server["port"]
    status, info = _get(port, "/api/admin/version")
    for _ in range(10):
        if status != 0:
            break
        # the server was just listed, so no answer means its watcher may be re-exec'ing right now: look again for a few seconds
        time.sleep(0.5)
        status, info = _get(port, "/api/admin/version")
    if status == 200:
        old_pid = info.get("pid")
        status, answer = _get(port, "/api/admin/hot-update", "POST", b"{}")
        # status 0 = no connection: the server's own watcher may be re-exec'ing right now, so wait for the new pid like a scheduled update
        state = answer.get("state") if status == 200 else "swapping" if status == 0 else "error"
        post_status = status
        if state == "current":
            say("port %d pid %s: already on the current code (%s)" % (port, old_pid, info.get("code_version")))
            return True
        if state not in ("scheduled", "updating", "swapping"):
            say("port %d pid %s: hot-update request failed (%s)" % (port, old_pid, status))
            return False
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            time.sleep(1)
            status, now = _get(port, "/api/admin/version")
            if status == 200 and now.get("pid") != old_pid:
                say("port %d: hot-updated in place (pid %s -> %s, %s -> %s)" % (port, old_pid, now.get("pid"), info.get("code_version"), now.get("code_version")))
                return True
            if status == 200 and now.get("update_failed"):
                say("port %d pid %s: hot update failed, old server kept running" % (port, old_pid))
                return False
        if state == "swapping":
            say("port %d pid %s: hot-update request failed (%s)" % (port, old_pid, post_status))
            return False
        say("port %d pid %s: not idle within %ds, update still pending (the server applies it when idle)" % (port, old_pid, wait_s))
        return False
    if status in (404, 403, 405):
        say("port %d pid %d: server predates hot update; restarting it from its command line" % (port, server["pid"]))
        return legacy_restart(server, wait_s, report_dir, say)
    say("port %d pid %d: no answer (%s)" % (port, server["pid"], status))
    return False


def visibility_label(status, info):
    if status != 200 or "visible" not in info:
        return "unknown"
    return "visible" if info["visible"] else "hidden"


def stop_hidden(server, info, status, force, say):
    """--stop: end a hidden server (loopback shutdown request: token, no Origin; the server refuses while a save or export is in flight)."""
    port, label = server["port"], visibility_label(status, info)
    if label == "visible":
        say("port %d pid %d: has a console window; close that window (or use the page's close-server button) instead; not stopped" % (port, server["pid"]))
        return True
    if label == "unknown" and not force:
        say("port %d pid %d: predates the shutdown request, visibility unknown; use --stop --force to end it" % (port, server["pid"]))
        return False
    if label == "hidden":
        code, answer = _post_shutdown(port, info.get("token", ""))
        if code == 200:
            for _ in range(100):
                if _get(port, "/api/version")[0] == 0:
                    say("port %d pid %d: stopped" % (port, server["pid"]))
                    return True
                time.sleep(0.1)
            say("port %d pid %d: asked to stop but still answering" % (port, server["pid"]))
            return False
        say("port %d pid %d: not stopped (%s %s)" % (port, server["pid"], code, answer.get("error", "")))
        return False
    for pid in {server["pid"], server["ppid"]}:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, creationflags=0x08000000)
    say("port %d pid %d: killed (--force)" % (port, server["pid"]))
    return True


def _post_shutdown(port, token):
    request = urllib.request.Request("http://127.0.0.1:%d/api/admin/shutdown" % port, method="POST", data=b"{}",
                                     headers={"Host": "127.0.0.1:%d" % port, "Content-Type": "application/json", "X-Review-Token": token})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read().decode("utf-8") or "{}")
        except ValueError:
            return exc.code, {}
    except (urllib.error.URLError, OSError, ValueError):
        return 0, {}


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Push the current code of this install into its running Review LRC server(s).")
    parser.add_argument("--wait", type=int, default=900, help="seconds to wait for a busy server to go idle (default 900)")
    parser.add_argument("--list", action="store_true", help="only list the running servers (pid, port, console visible/hidden, version)")
    parser.add_argument("--stop", action="store_true", help="stop the hidden server(s) (one with a console window is left to its window); --port N limits it to one")
    parser.add_argument("--force", action="store_true", help="with --stop: also end a server whose visibility is unknown (it predates this tool)")
    parser.add_argument("--port", type=int, default=None, help="with --stop: only the server on this port")
    parser.add_argument("--report-dir", type=pathlib.Path, default=None)
    parser.add_argument("--instance", action="store_true", help="only say whether a server already owns --report-dir (exit 0 and its URL when it does, exit 1 when not)")
    args = parser.parse_args(argv)
    say = lambda text: print(text, flush=True)
    if args.instance:
        found = running_instance(args.report_dir or SCRIPTS_DIR.parent / "outputs" / "reports")
        if found is None:
            return 1
        say(found["url"] or "starting (pid %d)" % found["pid"])
        return 0
    try:
        servers = find_servers()
    except (ProbeError, OSError, KeyError, TypeError) as exc:
        say("could not list the running servers (%s); nothing was changed, run it again in a moment" % exc)
        return 2
    if not servers:
        say("not running, next launch uses the new version")
        return 0
    ok = True
    for server in servers:
        status, info = _get(server["port"], "/api/admin/version")
        say("running: pid %d port %d %s %s" % (server["pid"], server["port"], visibility_label(status, info), ("version %s@%s" % (info.get("head") or "nogit", info.get("code_version"))) if status == 200 else "version unknown (predates hot update)"))
        if args.list:
            continue
        if args.stop:
            if args.port is None or args.port == server["port"]:
                ok = stop_hidden(server, info, status, args.force, say) and ok
            continue
        report_dir = args.report_dir
        if report_dir is None:
            tokens = server["argv"]
            report_dir = pathlib.Path(tokens[tokens.index("--report-dir") + 1]) if "--report-dir" in tokens else SCRIPTS_DIR.parent / "outputs" / "reports"
        try:
            ok = update_server(server, args.wait, report_dir, say) and ok
        except ProbeError as exc:
            say("port %d pid %d: %s; the server was left as it is, run it again in a moment" % (server["port"], server["pid"], exc))
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
