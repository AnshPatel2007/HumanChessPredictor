"""Hold a Windows system-awake request for the lifetime of a live run."""

import atexit
from contextlib import contextmanager
import ctypes
import os
import signal


ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


@contextmanager
def keep_awake():
    if os.name != "nt":
        yield
        return

    set_state = ctypes.WinDLL("kernel32", use_last_error=True).SetThreadExecutionState
    set_state.argtypes = (ctypes.c_uint32,)
    set_state.restype = ctypes.c_uint32
    if not set_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
        raise ctypes.WinError(ctypes.get_last_error())

    active = True
    previous = {}

    def release():
        nonlocal active
        if active:
            set_state(ES_CONTINUOUS)
            active = False

    def handle_signal(signum, frame):
        release()
        old = previous[signum]
        if callable(old):
            old(signum, frame)
        elif old != signal.SIG_IGN:
            if signum == signal.SIGTERM:
                raise SystemExit(128 + signum)
            raise KeyboardInterrupt

    atexit.register(release)
    try:
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGBREAK):
            old = signal.getsignal(signum)
            if old != signal.SIG_IGN:
                previous[signum] = old
                signal.signal(signum, handle_signal)
        yield
    finally:
        release()
        atexit.unregister(release)
        for signum, old in previous.items():
            signal.signal(signum, old)
