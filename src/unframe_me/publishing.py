"""Atomic no-overwrite publication, including filesystems without hard links."""

import ctypes
import errno
import os
import sys


def publish_no_replace(source, target):
    try:
        os.link(source, target)
        return
    except FileExistsError:
        raise
    except OSError:
        if os.name == "nt":
            os.rename(source, target)
            return
        if not (sys.platform.startswith("linux") or sys.platform == "darwin"):
            raise
    library = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename = getattr(library, "renamex_np", None)
        if rename is None:
            raise OSError(errno.ENOTSUP, "Atomic no-overwrite rename is unavailable", str(target))
        rename.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
        rename.restype = ctypes.c_int
        if rename(os.fsencode(source), os.fsencode(target), 0x4) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), str(target))
        return
    rename = getattr(library, "renameat2", None)
    if rename is None:
        raise OSError(errno.ENOTSUP, "Atomic no-overwrite rename is unavailable", str(target))
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(target), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))
