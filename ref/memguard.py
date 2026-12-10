"""Host-RAM self-limit for every reference entry point (ARCHITECTURE_LOCK §8.1: Python RSS < 6 GiB).

install(limit_gib=6.0, label):
  * RLIMIT_AS = current VmSize + (limit - current VmRSS): new resident memory needs new address space, so the
    process cannot grow its resident set past the limit by more than the already-reserved-but-untouched part of
    its address space (thread stacks / allocator arenas); allocation beyond it fails inside the process instead
    of reaching the OOM killer;
  * a watchdog thread samples VmRSS every 20 ms and aborts the process (exit code 70) with a clear message as soon
    as it exceeds the limit;
  * check() can be called at loop boundaries for a synchronous test;
  * at exit the peak RSS (VmHWM) is printed: "[memguard] <label> peak RSS x.xx GiB (limit 6.00 GiB)".
"""
import atexit
import os
import resource
import sys
import threading
import time

_LIMIT = None
_LABEL = ""


def _status(key):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(key):
                return int(line.split()[1]) * 1024
    return 0


def rss():
    return _status("VmRSS:")


def peak():
    return _status("VmHWM:")


def _abort(cur):
    sys.stderr.write(f"\n[memguard] {_LABEL}: RSS {cur / 2**30:.2f} GiB exceeds the {_LIMIT / 2**30:.2f} GiB limit "
                     f"(ARCHITECTURE_LOCK §8.1) -- aborting\n")
    sys.stderr.flush()
    os._exit(70)


def check():
    if _LIMIT is not None:
        cur = rss()
        if cur > _LIMIT:
            _abort(cur)


def _watch():
    while True:
        cur = rss()
        if cur > _LIMIT:
            _abort(cur)
        time.sleep(0.02)


def _report():
    print(f"[memguard] {_LABEL} peak RSS {peak() / 2**30:.2f} GiB (limit {_LIMIT / 2**30:.2f} GiB)", flush=True)


def install(limit_gib=6.0, label=None):
    global _LIMIT, _LABEL
    if _LIMIT is not None:
        return
    _LIMIT = int(limit_gib * 2**30)
    _LABEL = label or os.path.basename(sys.argv[0])
    vsz, cur = _status("VmSize:"), rss()
    if cur >= _LIMIT:
        _abort(cur)
    as_lim = vsz + (_LIMIT - cur)
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY:
        as_lim = min(as_lim, hard)
    resource.setrlimit(resource.RLIMIT_AS, (as_lim, hard))
    threading.Thread(target=_watch, daemon=True).start()
    atexit.register(_report)
