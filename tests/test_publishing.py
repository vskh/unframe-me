import ctypes
import errno
import os
from types import SimpleNamespace

import pytest

from unframe_me import publishing


def test_macos_export_fallback_preserves_existing_file(tmp_path, monkeypatch):
    source = tmp_path / "temporary.png"
    target = tmp_path / "output.png"
    source.write_bytes(b"new")
    target.write_bytes(b"existing")

    def unsupported_link(*args):
        raise OSError(errno.EOPNOTSUPP, "Hard links are not supported")

    class RenameExclusive:
        def __call__(self, source, target, flags):
            assert flags == 0x4
            if os.path.exists(target):
                ctypes.set_errno(errno.EEXIST)
                return -1
            os.rename(source, target)
            return 0

    monkeypatch.setattr(publishing.os, "link", unsupported_link)
    monkeypatch.setattr(publishing, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(
        publishing.ctypes,
        "CDLL",
        lambda *args, **kwargs: SimpleNamespace(renamex_np=RenameExclusive()),
    )
    with pytest.raises(FileExistsError):
        publishing.publish_no_replace(source, target)
    assert target.read_bytes() == b"existing"
    assert source.read_bytes() == b"new"

    target.unlink()
    publishing.publish_no_replace(source, target)
    assert target.read_bytes() == b"new"
    assert not source.exists()
