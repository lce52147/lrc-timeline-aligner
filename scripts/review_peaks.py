"""Whole-song waveform peaks, computed once in the background and served from a small disk cache.

The review page asks ``/api/song/<i>/peaks?from&to&bins`` for a few seconds of waveform at a time. Decoding a FLAC for every
such request is wasted work, and on a phone the page must never download audio for it. ``PeakPrecomputer`` runs one
low-priority thread in the server process: for each song it decodes the best audio file once (16 kHz WAV stem, then any
other stem, then the FLAC) and stores min/max peaks at ``BINS_PER_SECOND`` (100, so one bin is one centisecond, the unit of
the page's windows) as int8 pairs in ``<install>/review_peaks_cache``. The request path slices that file; only when it is
missing does the server fall back to decoding the requested window.

File name: ``<sha1 of the resolved audio path>_<mtime_ns>_<size>.pk``; the first line of a file is a JSON header, the rest is
``2 * bins`` int8 values (min, max, min, max ...; value / 127 is the peak). A changed audio file has a new name, so a stale
entry is never read, and it is deleted when the new one is written (tmp file + ``os.replace``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sys
import threading
import time
from collections import OrderedDict

BINS_PER_SECOND = 100
FORMAT_VERSION = 1
_CHUNK_SECONDS = 30
_SCAN_INTERVAL = 10.0
_BUSY_NAP = 0.25
_MAX_RESTARTS = 8  # reopen-and-skip cycles one sequential (unseekable) pass may spend before it is retried later
_MEMORY_LIMIT = 8

# one decoder at a time: the background pass holds it for one chunk read and releases it between chunks, a request that falls back
# to a window decode holds it for that decode, so a request waits at most one chunk (cache lookups never take it)
DECODE_LOCK = threading.Lock()

_EXT = ".pk"
_TMP_GLOB = "*" + _EXT + ".*.tmp"  # the tmp names _atomic_write makes: <entry>.pk.<pid>.<thread>.tmp
_STALE_TMP_SECONDS = 300
_WRITE_BACKOFF_SECONDS = 600
_RETRY_SECONDS = 600  # a transient open / read error (sharing violation, offline drive) retries this long after
# a window request on a format that cannot seek reads from frame 0, so it is only answered this far in; beyond it the caller
# falls through to the next candidate (the FLAC) or answers 415. The background pass (one sequential read, cached) serves the rest.
UNSEEKABLE_SKIP_SECONDS = 30


class CacheWriteError(OSError):
    """The cache folder cannot be created or written (read-only install, ACL, disk full): not a property of any audio file."""


def cache_dir():
    from runtime_paths import peaks_cache_dir
    return peaks_cache_dir()


def _entry_name(path, stat):
    digest = hashlib.sha1(str(path).casefold().encode("utf-8", "surrogatepass")).hexdigest()[:24]
    return digest, f"{digest}_{stat.st_mtime_ns}_{stat.st_size}{_EXT}"


def _set_low_priority():
    """Below-normal for the calling thread (Windows); returns the priority Windows reports, or None elsewhere."""
    if sys.platform != "win32":
        try:
            os.nice(5)
        except (OSError, AttributeError):
            pass
        return None
    try:
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentThread.restype = ctypes.c_void_p
        kernel.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
        kernel.GetThreadPriority.argtypes = [ctypes.c_void_p]
        handle = kernel.GetCurrentThread()
        kernel.SetThreadPriority(handle, -1)  # THREAD_PRIORITY_BELOW_NORMAL
        return int(kernel.GetThreadPriority(handle))
    except Exception:
        return None


# libsndfile formats whose seek lands on the exact sample; every other one (MPEG above all) is entered with a pre-roll
_EXACT_SEEK_FORMATS = frozenset({"WAV", "WAVEX", "W64", "RF64", "AIFF", "FLAC", "CAF", "AU"})
_SFE_SYSTEM = 2  # libsndfile error code "System error" (a failed ReadFile / open), the OS and not the audio's format


def is_system_error(exc):
    """True for a libsndfile SFE_SYSTEM error: transient, never a verdict on the file."""
    return getattr(exc, "code", None) == _SFE_SYSTEM


class UnseekableTooFar(ValueError):
    """A window of a format that cannot seek lies beyond ``skip_cap`` frames: reaching it would decode the whole prefix."""


def seek_preroll(handle, position):
    """Frames to decode before ``position`` and throw away: 0 for sample-exact formats, else half a second (an MP3 decoder
    returns 1.5 to 3 thousand priming zeros from the first read after a seek)."""
    if position <= 0 or str(getattr(handle, "format", "")).upper() in _EXACT_SEEK_FORMATS:
        return 0
    return min(int(position), max(1, int(handle.samplerate) // 2))


def read_window(handle, start, count, skip_cap=None):
    """float32 array (count, channels) of frames [start, start + count) of an open handle, sample-exact for every format.

    The pre-roll is decoded in the same ``read`` call as the window and sliced off: a separate read of it does not help, the
    priming zeros of a non-exact seek come out of whichever read follows the seek.

    A format that cannot seek is read from frame 0 and skipped to the window, which needs a handle nobody has read yet (a read
    handle cannot be rewound, so the frames would be wrong): a handle already read through here raises ValueError. ``skip_cap``
    (frames) refuses such a skip that is longer than the cap with UnseekableTooFar before anything is decoded.
    """
    pre = seek_preroll(handle, start)
    unseekable = False
    try:
        handle.seek(start - pre)
    except (RuntimeError, ValueError, OSError) as exc:
        if isinstance(exc, OSError) or is_system_error(exc):
            raise OSError("audio cannot be repositioned for peaks") from exc  # it opened and read fine in this pass
        unseekable = True  # a format that cannot seek at all (WAV GSM610): a property of the file
    if unseekable:
        if getattr(handle, "_peaks_read", False):
            raise ValueError("an unseekable handle that was already read cannot be windowed")
        if skip_cap is not None and start > skip_cap:
            raise UnseekableTooFar("audio cannot seek: the window is too far in to decode from the start")
        left = int(start)
        while left > 0:
            skipped = handle.read(min(left, int(handle.samplerate) * 5), dtype="float32", always_2d=True)
            handle._peaks_read = True
            if skipped.shape[0] == 0:
                break
            left -= int(skipped.shape[0])
        block = handle.read(count, dtype="float32", always_2d=True)
        handle._peaks_read = True
        return block
    block = handle.read(pre + count, dtype="float32", always_2d=True)
    handle._peaks_read = True
    return block[pre:] if pre else block


def _can_seek(handle):
    """False when libsndfile says this format cannot seek (non-system error); OSError for a transient system failure."""
    try:
        handle.seek(min(int(handle.frames), int(handle.samplerate)))
        handle.seek(0)
    except (RuntimeError, ValueError, OSError) as exc:
        if isinstance(exc, OSError) or is_system_error(exc):
            raise OSError("audio cannot be repositioned for peaks") from exc
        return False
    return True


def compute_peaks(path, busy=None, stop=None):
    """(rate, frames, int8 array of 2 * bins) for one audio file; at most ``_CHUNK_SECONDS`` of it in memory at a time.

    ``busy`` is polled before every chunk (the pass waits while it is true), ``stop`` is a threading.Event. No audio handle is
    held between chunks: each chunk opens the file, seeks, reads and closes, so a rename or delete never meets one (the exception is a format that cannot seek, WAV GSM610: one sequential pass on one handle, read in
    30 s blocks with ``DECODE_LOCK`` released between them, closed whenever ``busy`` fires and, once idle, reopened and skipped forward to where it was, at most ``_MAX_RESTARTS`` times). Raises
    ValueError when the file opened but cannot be decoded (a format error: permanent for this mtime and size), OSError when it
    cannot be opened or read (transient: the caller retries later) and InterruptedError when stopped.
    """
    try:
        import numpy
        import soundfile
    except ImportError as exc:
        raise ValueError("audio decoder (soundfile) is not available") from exc

    reopened = False  # set once this pass has opened the file successfully: any later open failure is transient, whatever the position

    def open_at(position):
        try:
            with open(path, "rb"):
                pass  # an OS-level refusal (sharing violation, offline drive) is not a decode error
        except OSError as exc:
            raise OSError(f"audio cannot be opened for peaks: {exc}") from exc
        try:
            handle = soundfile.SoundFile(str(path), "r")
        except (RuntimeError, ValueError) as exc:
            if reopened or is_system_error(exc):
                raise OSError("audio cannot be reopened for peaks" if reopened else "audio cannot be opened for peaks") from exc
            raise ValueError("audio cannot be decoded for peaks") from exc
        except OSError as exc:
            raise OSError(f"audio cannot be opened for peaks: {exc}") from exc
        return handle

    handle = open_at(0)
    try:
        rate = int(handle.samplerate)
        frames = int(handle.frames)
        sequential = rate >= BINS_PER_SECOND and frames > 0 and not _can_seek(handle)
    finally:
        handle.close()
    reopened = True
    if rate < BINS_PER_SECOND or frames <= 0:
        raise ValueError("audio cannot be decoded for peaks")
    total_bins = -(-frames * BINS_PER_SECOND // rate)
    out = numpy.zeros(total_bins * 2, dtype=numpy.int8)
    per_chunk = rate * _CHUNK_SECONDS
    done = 0
    bin_done = 0
    kept = None  # the one handle of a sequential pass; every other pass holds none between chunks
    skipped = 0  # frames the sequential handle has already consumed
    restarts = 0

    def drop():
        """Close the sequential handle for a pause; the next open skips forward to ``done`` (the peaks so far are kept). A pass
        that keeps being interrupted gives up after ``_MAX_RESTARTS`` reopens (transient: retried later) instead of decoding forever."""
        nonlocal kept, restarts
        kept.close()
        kept = None
        restarts += 1
        if restarts > _MAX_RESTARTS:
            raise OSError("audio pass interrupted too often for peaks")

    def read_block(call):
        try:
            return call()
        except OSError as exc:
            raise OSError("audio cannot be read for peaks") from exc
        except (RuntimeError, ValueError) as exc:
            if is_system_error(exc):  # libsndfile SFE_SYSTEM: the OS failed the read (ReadFile), not the format
                raise OSError("audio cannot be read for peaks") from exc
            raise ValueError("audio cannot be decoded for peaks") from exc

    try:
        while done < frames:
            if stop is not None and stop.is_set():
                raise InterruptedError("stopped")
            # never hold the audio file while an export / rescan / save runs, nor between chunks: on Windows an open handle blocks rename and delete
            while busy is not None and busy():
                if kept is not None:
                    drop()  # a format that cannot seek keeps one handle for the whole pass: close it for the pause
                if stop is not None:
                    if stop.wait(_BUSY_NAP):
                        raise InterruptedError("stopped")
                else:
                    time.sleep(_BUSY_NAP)
            if sequential:
                if kept is None:
                    kept = open_at(0)
                    skipped = 0
                while skipped < done:  # skip forward to where the pass was: decode only (nothing recomputed), the lock per block; busy is not polled inside the skip (a hit there would restart it and compound), so one restart costs at most one decode of the part already done
                    if stop is not None and stop.is_set():
                        raise InterruptedError("stopped")
                    with DECODE_LOCK:
                        got = int(read_block(lambda: kept.read(min(per_chunk, done - skipped), dtype="float32", always_2d=True)).shape[0])
                    if got == 0:
                        raise OSError("audio cannot be read for peaks")
                    skipped += got
                with DECODE_LOCK:  # one 30 s block at a time: a request waits for one block, never for the file
                    block = read_block(lambda: kept.read(min(per_chunk, frames - done), dtype="float32", always_2d=True))
                skipped += int(block.shape[0])
            else:
                handle = open_at(done)
                try:
                    with DECODE_LOCK:
                        block = read_block(lambda: read_window(handle, done, min(per_chunk, frames - done)))
                finally:
                    handle.close()
            count = int(block.shape[0])
            if count == 0:
                break
            samples = block.mean(axis=1) if block.shape[1] > 1 else block[:, 0]
            # chunks are whole seconds, so bin boundaries inside a chunk are the global ones minus the chunk start
            first_bin = bin_done
            last_bin = min(total_bins, -(-(done + count) * BINS_PER_SECOND // rate))
            starts = numpy.array([(index * rate) // BINS_PER_SECOND - done for index in range(first_bin, last_bin)], dtype=numpy.int64)
            starts = numpy.clip(starts, 0, count - 1)
            lows = numpy.minimum.reduceat(samples, starts)
            highs = numpy.maximum.reduceat(samples, starts)
            span = last_bin - first_bin
            out[first_bin * 2:last_bin * 2:2] = numpy.rint(numpy.clip(lows[:span], -1.0, 1.0) * 127).astype(numpy.int8)
            out[first_bin * 2 + 1:last_bin * 2:2] = numpy.rint(numpy.clip(highs[:span], -1.0, 1.0) * 127).astype(numpy.int8)
            bin_done = last_bin
            done += count
            time.sleep(0.002)
    finally:
        if kept is not None:
            kept.close()
    return rate, frames, out


def _atomic_write(target, header, body):
    tmp = target.with_name(target.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "wb") as handle:
            handle.write(json.dumps(header, separators=(",", ":")).encode("ascii") + b"\n")
            handle.write(body)
        os.replace(tmp, target)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def ensure_writable(directory):
    """Create the cache folder and prove a file can be written and renamed in it, before any audio is decoded."""
    directory = pathlib.Path(directory)
    probe = directory / f".probe{_EXT}.{os.getpid()}.{threading.get_ident()}.tmp"
    moved = probe.with_name(probe.name + "2")
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with open(probe, "wb") as handle:
            handle.write(b"x")
        os.replace(probe, moved)
    except OSError as exc:
        raise CacheWriteError(str(exc)) from exc
    finally:
        for leftover in (probe, moved):
            try:
                leftover.unlink()
            except OSError:
                pass


def clean_stale_tmp(directory, older_than=_STALE_TMP_SECONDS):
    """Delete this module's own ``*.pk.*.tmp`` leftovers (a killed server) older than ``older_than`` seconds; only inside ``directory``."""
    removed = 0
    try:
        found = list(pathlib.Path(directory).glob(_TMP_GLOB))
    except OSError:
        return 0
    now = time.time()
    for item in found:
        try:
            if item.is_file() and now - item.stat().st_mtime > older_than:
                item.unlink()
                removed += 1
        except OSError:
            pass
    return removed


def build_entry(directory, path, label, busy=None, stop=None):
    """Compute and store the peaks of one audio file; returns the cache path. Older entries of the same file are removed."""
    path = pathlib.Path(path).expanduser().resolve()
    stat = path.stat()
    digest, name = _entry_name(path, stat)
    directory = pathlib.Path(directory)
    ensure_writable(directory)
    rate, frames, peaks = compute_peaks(path, busy=busy, stop=stop)
    header = {"v": FORMAT_VERSION, "path": str(path), "mtime_ns": stat.st_mtime_ns, "size": stat.st_size, "source": label,
              "rate": rate, "frames": frames, "bins": int(peaks.shape[0] // 2), "bins_per_second": BINS_PER_SECOND}
    target = directory / name
    try:
        _atomic_write(target, header, peaks.tobytes())
    except OSError as exc:
        raise CacheWriteError(str(exc)) from exc
    for old in directory.glob(digest + "_*" + _EXT):
        if old.name != name:
            try:
                old.unlink()
            except OSError:
                pass
    return target


_MEMORY = OrderedDict()
_MEMORY_LOCK = threading.Lock()


def load_entry(directory, path):
    """(header, int8 ndarray of shape (bins, 2)) of a current cache entry for ``path``, or None (missing, stale, unreadable)."""
    try:
        import numpy
        path = pathlib.Path(path).expanduser().resolve()
        stat = path.stat()
        _, name = _entry_name(path, stat)
        target = pathlib.Path(directory) / name
        key = str(target)
        with _MEMORY_LOCK:
            hit = _MEMORY.get(key)
            if hit is not None:
                _MEMORY.move_to_end(key)
                return hit
        with open(target, "rb") as handle:
            header = json.loads(handle.readline().decode("ascii"))
            data = handle.read()
        if header.get("v") != FORMAT_VERSION or header.get("mtime_ns") != stat.st_mtime_ns or header.get("size") != stat.st_size:
            return None
        bins = int(header["bins"])
        if len(data) != bins * 2:
            return None
        entry = (header, numpy.frombuffer(data, dtype=numpy.int8).reshape(bins, 2))
    except (OSError, ValueError, KeyError, TypeError, ImportError):
        return None
    with _MEMORY_LOCK:
        _MEMORY[key] = entry
        _MEMORY.move_to_end(key)
        while len(_MEMORY) > _MEMORY_LIMIT:
            _MEMORY.popitem(last=False)
    return entry


def slice_peaks(entry, from_cs, to_cs, bins):
    """The page's payload for a window, rebinned from the cached 1-cs bins (the same min/max-per-bin rule as the direct decode)."""
    import numpy
    header, table = entry
    total = to_cs - from_cs
    available = int(table.shape[0])
    peaks = []
    for index in range(bins):
        left = from_cs + (total * index) // bins
        right = from_cs + (total * (index + 1)) // bins
        if right <= left:
            right = left + 1
        if left >= available:
            peaks.append([0.0, 0.0])
            continue
        part = table[left:min(right, available)]
        peaks.append([round(max(-1.0, float(part[:, 0].min()) / 127.0), 3), round(min(1.0, float(part[:, 1].max()) / 127.0), 3)])
    return {"from_cs": from_cs, "to_cs": to_cs, "bins": bins, "sample_rate": int(header["rate"]), "peaks": peaks,
            "source": "cache:" + str(header.get("source", ""))}


def candidates(stem_path, flac_path):
    """Audio files in preference order: the stem (16 kHz WAV or not), then the FLAC. Existing files only."""
    found = []
    for label, raw in (("stem", stem_path), ("flac", flac_path)):
        if not raw:
            continue
        try:
            path = pathlib.Path(raw).expanduser()
            if path.is_file():
                found.append((label, path))
        except (OSError, ValueError):
            continue
    return found


def cached_window(directory, stem_path, flac_path, from_cs, to_cs, bins):
    """Payload from the cache for the first candidate that has a current entry, else None."""
    for _, path in candidates(stem_path, flac_path):
        entry = load_entry(directory, path)
        if entry is not None:
            return slice_peaks(entry, from_cs, to_cs, bins)
    return None


class PeakPrecomputer:
    """One background thread; ``store`` supplies ``songs``, ``export_status`` and ``reload_progress``; ``extra_busy`` is an optional callable."""

    def __init__(self, store, directory=None, extra_busy=None, interval=_SCAN_INTERVAL, log=None):
        self.store = store
        self.directory = pathlib.Path(directory) if directory else cache_dir()
        self.extra_busy = extra_busy
        self.interval = interval
        self.log = log
        self.stop_event = threading.Event()
        self.wake = threading.Event()
        self.thread = None
        self.priority = None
        self.failed = set()  # (path, mtime_ns, size) that opened but cannot be decoded: not retried until the file changes
        self.retry_at = {}  # (path, mtime_ns, size) -> monotonic time of the next try after a transient open / read error
        self.stats = {"built": 0, "failed": 0, "transient": 0, "seconds": 0.0, "bytes": 0, "passes": 0, "per_song": []}
        self.idle = threading.Event()
        self.backoff_until = 0.0  # monotonic time before which the pass does nothing (the cache folder was not writable)

    def start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, name="review-peaks", daemon=True)
            self.thread.start()
        return self

    def stop(self, timeout=5.0):
        self.stop_event.set()
        self.wake.set()
        if self.thread is not None:
            self.thread.join(timeout)

    def busy(self):
        """An export, a rescan, a save or any request that holds the hot-update guard: the pass waits."""
        store = self.store
        try:
            if store.export_status.get("active") or store.reload_progress.get("active"):
                return True
        except Exception:
            pass
        if self.extra_busy is not None:
            try:
                return bool(self.extra_busy())
            except Exception:
                return False
        return False

    def pending(self):
        """[(label, path)] of the best file of every song that has no current entry; one per song."""
        todo = []
        seen = set()
        for song in list(getattr(self.store, "songs", [])):
            for label, path in candidates(song.get("ctc_audio_path", ""), song.get("audio_path", "")):
                try:
                    resolved = path.resolve()
                    stat = resolved.stat()
                except OSError:
                    continue
                key = (str(resolved), stat.st_mtime_ns, stat.st_size)
                if key in self.failed or self.retry_at.get(key, 0.0) > time.monotonic():
                    continue
                if (self.directory / _entry_name(resolved, stat)[1]).is_file():
                    break  # this song already has its best readable source cached
                if key[0] not in seen:
                    seen.add(key[0])
                    todo.append((label, resolved))
                break
        return todo

    def run_pass(self):
        """Try every missing entry once; returns how many were attempted (built or failed). Callable from tests without the thread."""
        built = 0
        attempted = 0
        if time.monotonic() < self.backoff_until:
            return 0
        for label, path in self.pending():
            if self.stop_event.is_set():
                break
            started = time.monotonic()
            attempted += 1
            try:
                target = build_entry(self.directory, path, label, busy=self.busy, stop=self.stop_event)
            except InterruptedError:
                break
            except CacheWriteError as exc:
                # not this audio's fault: nothing goes into `failed`, the next candidate is not tried, the pass stops and backs off
                self.backoff_until = time.monotonic() + _WRITE_BACKOFF_SECONDS
                if self.log:
                    self.log(f"peaks cache: cannot write {self.directory} ({exc}); retrying in {_WRITE_BACKOFF_SECONDS // 60} minutes")
                return 0
            except OSError as exc:
                # the file could not be opened / read right now (tagger, antivirus, offline drive): never `failed`, try again later
                try:
                    stat = path.stat()
                    self.retry_at[(str(path), stat.st_mtime_ns, stat.st_size)] = time.monotonic() + _RETRY_SECONDS
                except OSError:
                    pass
                self.stats["transient"] += 1
                if self.log:
                    self.log(f"peaks cache: {path.name} not readable now ({exc}); retrying in {_RETRY_SECONDS // 60} minutes")
                continue
            except ValueError:
                try:
                    stat = path.stat()
                    self.failed.add((str(path), stat.st_mtime_ns, stat.st_size))
                except OSError:
                    pass
                self.stats["failed"] += 1
                # the next candidate (the FLAC behind an unreadable stem) is tried on the next pass
                continue
            took = time.monotonic() - started
            size = target.stat().st_size
            built += 1
            self.stats["built"] += 1
            self.stats["seconds"] += took
            self.stats["bytes"] += size
            self.stats["per_song"].append((str(path), round(took, 3), size))
            if self.log:
                self.log(f"peaks cache: {path.name} {took:.2f}s {size} bytes")
        self.stats["passes"] += 1
        return attempted

    def _run(self):
        self.priority = _set_low_priority()
        clean_stale_tmp(self.directory)
        while not self.stop_event.is_set():
            try:
                while self.run_pass():
                    pass  # a failed stem falls through to its FLAC on the following pass
            except Exception as exc:  # the thread must outlive any one bad file
                if self.log:
                    self.log(f"peaks cache: pass failed: {exc!r}")
            self.idle.set()
            self.wake.wait(self.interval)
            self.wake.clear()
            self.idle.clear()
