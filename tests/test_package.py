import hashlib
import importlib.util
import sys
import zipfile
from pathlib import Path

import pytest


@pytest.mark.parametrize("architecture", ["arm64", "x86_64"])
def test_macos_archive_contains_app_and_checksum(tmp_path, monkeypatch, architecture):
    spec = importlib.util.spec_from_file_location(
        "package_script", Path(__file__).resolve().parents[1] / "scripts" / "package.py"
    )
    package = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    executable = tmp_path / "UnframeMe.app" / "Contents" / "MacOS" / "UnframeMe"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"app executable")

    def ditto(command, check):
        assert check
        assert command[0] == "ditto"
        app, archive = map(Path, command[-2:])
        with zipfile.ZipFile(archive, "w") as zipped:
            zipped.write(executable, executable.relative_to(app.parent))

    monkeypatch.setattr(package.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(package.platform, "machine", lambda: architecture)
    monkeypatch.setattr(package.subprocess, "run", ditto)
    monkeypatch.setattr(sys, "argv", ["package.py", "--dist", str(tmp_path)])
    package.main()

    archive = tmp_path / f"UnframeMe-darwin-{architecture}.zip"
    with zipfile.ZipFile(archive) as zipped:
        assert zipped.read("UnframeMe.app/Contents/MacOS/UnframeMe") == b"app executable"
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert archive.with_suffix(".zip.sha256").read_text() == f"{checksum}  {archive.name}\n"
