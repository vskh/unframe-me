# Third-party software and models

Unframe Me portable packages include Python, PySide6/Qt, PyTorch,
torchvision, NumPy, Pillow, pi-heif, OpenCV, platformdirs and their transitive
dependencies. These components retain their own licenses. Python distribution
metadata and the license files included by upstream packaging hooks are preserved
in the portable package; consult each upstream project for full terms.

PySide6/Qt includes LGPL/GPL/commercial components. A portable directory keeps
shared libraries separate from the executable; do not remove license files or
prevent users from replacing libraries. Packaging alone does not establish
compliance: review notices, source/relinking obligations, and the actual bundled
components before redistributing a release.

Model weights are **not bundled**. They are downloaded only when the user
explicitly requests model setup:

- torchvision Mask R-CNN COCO weights:
  https://docs.pytorch.org/vision/stable/models.html
- OpenCV YuNet (MIT):
  https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- yakhyo face-parsing BiSeNet (MIT code):
  https://github.com/yakhyo/face-parsing
  The model was trained on CelebAMask-HQ, whose dataset terms restrict use to
  non-commercial research and education:
  https://github.com/switchablenorms/CelebAMask-HQ

Source-code licenses do not automatically grant unrestricted use of model
weights or training datasets. Review these terms for the intended use.

## Dependency license review

Unframe Me's own source code is MIT-licensed (see `LICENSE`). Its runtime
dependencies, as installed from `uv.lock`, are compatible with that choice:

| Component | License |
| --- | --- |
| PySide6, shiboken6 (Qt) | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only; used under LGPL-3.0 |
| torch | BSD-3-Clause style, with bundled Apache-2.0 and BSD components |
| torchvision, NumPy, fsspec, networkx, MarkupSafe, Jinja2, sympy, mpmath, protobuf | BSD |
| opencv-python-headless, ai-edge-litert, flatbuffers, ml_dtypes | Apache-2.0 |
| Pillow | MIT-CMU |
| pi-heif | BSD-3-Clause; binary wheels include libheif and libde265 under LGPL-3.0 (see `LICENSES_bundled.txt` in the distribution metadata for source links) |
| platformdirs, filelock, backports.strenum, setuptools | MIT |
| tqdm | MPL-2.0 AND MIT |
| typing_extensions | PSF-2.0 |
| CPython (portable packages) | PSF License |
| PyInstaller bootloader (portable packages) | GPL-2.0-or-later with an exception allowing distribution under any license |

The app imports PySide6 as unmodified shared libraries, so the LGPL does not
extend to Unframe Me's code. When redistributing portable packages, keep the
Qt libraries as separate replaceable files, include the LGPL/GPL texts in
`licenses/`, and point users to the corresponding Qt and PySide6 source at
https://download.qt.io/official_releases/QtForPython/ and
https://code.qt.io/cgit/pyside/pyside-setup.git/. tqdm's MPL-2.0 applies only
to its own files, which are distributed unmodified.

The MIT license covers this project's code only. It does not relicense the
dependencies above or the separately downloaded model weights.
