import sys
from pathlib import Path

from PyInstaller.building.api import COLLECT, EXE, PYZ
from PyInstaller.building.build_main import Analysis
from PyInstaller.building.osx import BUNDLE
from PyInstaller.utils.hooks import copy_metadata

root = Path(SPECPATH).parent  # noqa: F821
metadata = []
for distribution in (
    "unframe-me",
    "torch",
    "torchvision",
    "numpy",
    "pillow",
    "pi-heif",
    "opencv-python-headless",
    "PySide6",
    "PySide6_Essentials",
    "shiboken6",
    "platformdirs",
    "pyinstaller",
):
    metadata += copy_metadata(distribution, recursive=True)

analysis = Analysis(
    [str(root / "scripts" / "frozen_entry.py")],
    pathex=[str(root / "src")],
    datas=metadata
    + [
        (str(root / "LICENSE"), "."),
        (str(root / "THIRD_PARTY_NOTICES.md"), "."),
        (str(root / "packaging" / "licenses"), "licenses"),
        (str(root / "tests" / "fixtures" / "rotated.heic"), "."),
    ],
    hookspath=[str(root / "packaging" / "hooks")],
    hiddenimports=["torchvision.models.detection"],
    excludes=["tkinter", "matplotlib", "IPython", "pytest"],
    noarchive=False,
)
analysis.datas = [entry for entry in analysis.datas if Path(entry[0]).name != "direct_url.json"]
archive = PYZ(analysis.pure)
executable = EXE(
    archive,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="UnframeMe",
    debug=False,
    strip=False,
    upx=False,
    console=sys.platform != "darwin",
)
collection = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    name="UnframeMe",
)
if sys.platform == "darwin":
    app = BUNDLE(
        collection,
        name="UnframeMe.app",
        bundle_identifier="org.unframeme.app",
        info_plist={"NSHighResolutionCapable": True},
    )
