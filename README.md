<div align="center">

# ✂️ Unframe Me

**Remove backgrounds from photos of people — offline, in batches, on your own computer.**

![License: MIT](https://img.shields.io/badge/license-MIT-blue)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20Windows%20%7C%20macOS-lightgrey)
![Offline](https://img.shields.io/badge/processing-100%25%20offline-success)
![AI generated](https://img.shields.io/badge/code-AI%20generated-blueviolet)

</div>

Unframe Me is a desktop app that finds the people in your photos and saves
them as transparent PNGs. Keep whole people, heads, or just faces. Fine-tune the
result with a brush, then export a whole folder at once. Your photos are never
uploaded anywhere, and your originals are never modified.

## Screenshot

![Whole person mode showing the original thumbnail and a transparent cutout with person and face outlines](screenshots/unframe-me.png)

The library thumbnail shows the original photo. The checkerboard in the
preview shows where the background was removed.

*Example photo: [Jacqueline Bublitz 2024](https://commons.wikimedia.org/wiki/File:Jacqueline_Bublitz_2024.jpg)
by The Virtue ([CC0](https://creativecommons.org/publicdomain/zero/1.0/)), cropped.*

> [!NOTE]
> **This project is AI generated.** Its code, tests, build pipeline and
> documentation were written by an AI coding assistant under human direction.
> Treat it like any other early-stage software: check the results before
> relying on them.

> [!IMPORTANT]
> **Non-commercial use only.** Head and Face modes use a face-parsing model trained
> on [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ), whose
> terms allow only non-commercial research and education. See
> [Models and licenses](#-models-and-licenses).

---

## ✨ Key features

| | |
| --- | --- |
| 🧍 **Person** | Cuts out each detected person, including hair, body and clothes. |
| **Head** | Keeps the face, scalp, hair and ears, without the neck or body. |
| 🙂 **Face** | Keeps facial skin, eyebrows, eyes, glasses, nose and lips. Removes hair, ears, neck, hats and earrings. |
| 👥 **Choose who stays** | Every detected person or face can be kept or excluded with one click. |
| 🖌️ **Brush corrections** | **Erase** stray background or **Restore** missed areas, with undo. |
| 📁 **Batch processing** | Select many photos and detect or export them in one go. |
| 📄 **PDF sheets** | Export originals or pack cropped cutouts onto printable pages, with optional automatic resizing. |
| 💾 **Picks up where you left off** | Selections and brush edits are saved automatically and survive restarts. |
| 🔒 **Private by design** | After a one-time model download, everything runs locally. No uploads, no telemetry. |
| 🛡️ **Safe exports** | Originals are never touched; replacing an existing PDF requires confirmation. PNG exports never overwrite existing files. |

Supported formats: JPEG, PNG, WebP, BMP, single-image TIFF and HEIC/HEIF stills (`.heic`, `.heif`).

---

## 📦 Installation

### Option A: portable app (no Python needed)

1. Download the archive for your system from the project's
   [GitHub Releases](https://github.com/vskh/unframe-me/releases) page:
   - **Linux:** `UnframeMe-linux-x86_64.tar.gz`
   - **Windows:** `UnframeMe-windows-x86_64.zip`
   - **macOS (Intel):** `UnframeMe-darwin-x86_64.zip`
   - **macOS (Apple Silicon):** `UnframeMe-darwin-arm64.zip`
2. Extract the **whole** archive. On Linux and Windows, keep the `_internal`
   folder next to the executable.
3. Run `UnframeMe/UnframeMe` (Linux) or `UnframeMe\UnframeMe.exe`
   (Windows). On macOS, open `UnframeMe.app` or drag it to Applications.

> [!TIP]
> The Linux build targets Ubuntu 24.04 and newer compatible systems. The
> Windows build is unsigned, so SmartScreen may ask you to confirm before it
> runs. macOS builds target macOS 15 (Sequoia) on Intel or Apple Silicon. They
> are not notarized, so macOS Gatekeeper may require you to approve them in
> **System Settings → Privacy & Security**.
>
> Intel Macs use the last official Intel PyTorch release, 2.2.2, which has a
> [model-deserialization vulnerability](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6).
> Unframe Me verifies the exact person-model bytes against its pinned SHA-256
> before loading them. Never use untrusted model weights.

### Option B: run from source

**Linux:**

```sh
./scripts/setup.sh
./scripts/launch.sh /path/to/pictures
```

`setup.sh` creates an isolated Python 3.12 environment from the committed
`uv.lock` and adds **Unframe Me** to your application menu. It needs either
`uv` or Python's `pip`. Your system Python is left untouched.

**macOS** (Intel or Apple Silicon, with [uv](https://docs.astral.sh/uv/) installed):

```sh
uv sync --locked --python 3.12
.venv/bin/unframe-me /path/to/pictures
```

**Windows** (PowerShell, with [uv](https://docs.astral.sh/uv/) installed):

```powershell
uv sync --locked --python 3.12
.\.venv\Scripts\unframe-me.exe C:\path\to\pictures
```

### Download the models (once)

Open **Settings → Set up models…**, or run:

```sh
.venv/bin/unframe-me --setup-models
```

This downloads about 225 MiB of model weights and verifies their SHA-256
checksums. Nothing is downloaded at any other time. To reuse weights you
already have, point `UNFRAME_ME_MODELS` at a folder containing
`maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth`, `face_detection_yunet_2023mar.onnx`
and `face_parsing_resnet18.onnx`.

---

## 🚀 How to use

1. **Open a folder** (Ctrl+O). Your photos appear in the gallery.
   A mint outline follows the current photo as you press ← or →. The filled
   highlight marks photos selected for batch operations and stays unchanged.
2. **Pick what to keep** with the **Person | Head | Face** toggle in the
   toolbar. The choice is remembered and used for export.
3. **Detect.** In the **Process** toolbar section, use **Run current** (Ctrl+D)
   for the photo you're viewing, or **Run selected** for photos selected with
   Ctrl/Shift-click. If none are selected, it processes the current photo.
   Run buttons are disabled during processing; **Cancel** stops queued work.
4. **Review the subjects.** All detected people are kept to start with. Click a
   person, their face box, or their checkbox in the list to exclude or include
   them.
5. **Touch up** with the editing mode menu:
   - **Erase** removes areas from the cutout.
   - **Restore** adds areas back. It also works when nobody was detected.
   - Adjust **Brush size**, and use **Undo brush** (Ctrl+Z) or
     **Reset brushes** as needed.
6. **Export PNGs** (Ctrl+E) and choose an output folder. Selected photos are
   exported, or the current photo if none are selected. Photos that haven't
   been detected yet are detected first. Optionally check **Crop to subjects**
   in the **Export** section to crop each PNG to the combined detection boxes
   of the kept subjects. Hover over any toolbar icon for an explanation.

### Reading the preview

- **Blue face boxes** belong to a detected person; clicking one toggles that
  person.
- **Amber face boxes** couldn't be matched to a single person. Use the person
  list for overlapping bodies.
- Tick **Original** to compare with the source photo, and untick **Outlines**
  to hide the boxes.

Each mode keeps separate selections and brush edits. For photos processed before
Head was available, run **Detect current** once to generate head masks.
Head smooths small bumps along skin edges while preserving hair and ear detail.
Run **Detect current** again to apply this to an older detection. Head
starts from a detected face, so long hair outside the area around the face may
need the Restore brush. Unframe Me detects faces; it does
not recognize who anyone is.

### Shortcuts

| Action | Shortcut |
| --- | --- |
| Open folder | Ctrl+O |
| Detect current photo | Ctrl+D |
| Export PNGs | Ctrl+E |
| Undo brush stroke | Ctrl+Z |
| Previous / next photo | ← / → |
| Fullscreen / leave fullscreen | F11 / Esc |
| Zoom | Mouse wheel |

Choose **Pan** in the editing mode menu to drag the view, and **Fit** to reset
the zoom. On macOS, use Command (⌘) in place of Ctrl for shortcuts and
selecting multiple photos.

The status bar counts completed photos during batch detection and PNG export.
For PDF export, the bar tracks photos during preparation and pages during writing.
It animates while arranging pages, processing a single photo or setting up models.

### Output files

Cutouts are named `<photo>_<ext>_cutout.png`, with `_head` or `_face` before
`_cutout` in Head or Face mode. If a name is taken, a number is added instead of
overwriting. Exports use the original full resolution and orientation.
Photos where nothing is selected are skipped and listed for review.

**Crop to subjects** is off by default and remembered between sessions.
It keeps one combined crop per photo, using the current mode's
selection and full-resolution coordinates. The preview remains uncropped.
Brush edits do not change the crop bounds, so restored areas outside the boxes
are clipped. If only brush-restored foreground remains and no detected subject
is kept, disable cropping to export it; otherwise the photo is skipped for review.

### Export to PDF

Use the **Export PDF** icon in the **Export** toolbar section. The dialog lets
you choose A3, A4, A5, Letter or Legal paper, portrait or landscape orientation,
and an output PDF filename. It exports the selected photos, or the current photo
if none are selected, using the current mode's selection.
PDF export never runs detection and is independent of the PNG crop checkbox.
The dialog remembers the last confirmed paper size, orientation, layout, image
limit, resizing options, padding and output path across sessions. Cancelling the
dialog leaves these settings unchanged. Replacing a PDF always needs confirmation.

| Mode | Output |
| --- | --- |
| **Uncropped** | One photo per page, fitted to the paper without cropping. Unprocessed photos remain original; processed photos include their existing cutout and brush edits. |
| **Cropped** | Only processed photos with kept subjects. Each photo is cropped to the combined kept detection boxes, then packed with other cutouts. |
| **Custom cropped** | Like Cropped, with a maximum number of images per page. All eligible photos are exported across as many pages as needed; fewer may fit per page. |

Cropped modes preserve **300-DPI print size** by default. Images too large for
the paper are shrunk to fit; smaller images are not enlarged. Enable
**Automatically resize to fill each page** to scale images together into a
tighter layout. In Cropped mode this attempts all eligible images on one page;
Custom cropped limits the number attempted on each page. Aspect ratios are
preserved, and an image is never split across pages.

Enable **Fit and enlarge to similar sizes** instead to size each crop independently
to a similar printed area, then fit the cutouts together to maximize page use.
Large crops shrink and small crops enlarge with smooth interpolation, without
distorting their proportions. **Maximum images per page** applies in either
cropped mode with this option enabled; remaining images continue on later pages,
and a partially filled final page is resized independently. Enlargement can look
softer and cannot restore detail missing from a small source crop.

Pages have 10 mm margins. In cropped modes, **Cutout padding** uses CSS shorthand:
one value for all sides, two for vertical/horizontal, three for
top/horizontal/bottom, or four for top/right/bottom/left (for example,
`2mm 4mm` or `1mm 2mm 3mm 4mm`). Supported units are `mm`, `cm`, `in`, `pt` and
`px` (96 DPI); use `0` for no padding. Each cutout occupies its bounding box plus
padding, including at page edges. Padding replaces the fixed gap and stays fixed
during automatic resizing. The default `1.5mm` per side gives 3 mm between cutouts.
Uncropped mode ignores padding. Transparent areas
are placed on white. Cropped modes skip unprocessed photos, empty cutouts, and
brush-only selections with no kept detection boxes, and report them after export.
Originals are never overwritten. Existing PDFs can be replaced after confirmation;
the previous file stays intact until export succeeds. **Cancel** stops PDF export
without leaving a partial PDF or changing an existing one.

---

## 🎯 Quality and hardware

- **CPU is the supported baseline.** In testing, a portrait photo used about
  800 MiB of memory on an Intel i7-8650U laptop.
- **NVIDIA GPU (optional):** **Settings → Processing device → CUDA** uses a
  CUDA-enabled PyTorch install if one is present, and falls back to CPU if not.
  The default install is CPU-only. Intel integrated graphics acceleration is not
  supported.
- Detection runs on a copy scaled to at most 1280 px per side; the mask is then
  scaled back onto the full-resolution original.
- The person model is not a hair-matting tool. Fine hair, small or overlapping
  people, and hands touching the face may need a few brush strokes.

> [!WARNING]
> Cutouts are **not a secure redaction tool**. Fully transparent pixels are
> cleared, but soft edges still contain original colors.

---

## 🗂️ Where data is stored

| | Linux | Windows | macOS |
| --- | --- | --- | --- |
| Saved edits and models | `~/.local/share/unframe-me` | `%LOCALAPPDATA%\unframe-me` | `~/Library/Application Support/unframe-me` |
| Preferences | `~/.config/unframe-me` | `%LOCALAPPDATA%\unframe-me` | `~/Library/Application Support/unframe-me` |

`XDG_DATA_HOME`, `XDG_CONFIG_HOME` and `UNFRAME_ME_MODELS` override these
locations on all platforms. If a source photo changes, its saved edits are
discarded rather than misapplied. Data from the project's former name
(`bg-remover`) is moved to the new folders automatically on first start.

---

## 🛠️ Development

```sh
uv sync --locked
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
QT_QPA_PLATFORM=offscreen .venv/bin/pytest
```

The test suite uses synthetic images and stubbed models, so it never downloads
anything. Two opt-in checks run the real models offline once they're set up:

```sh
UNFRAME_ME_TEST_IMAGE=/path/to/portrait.png .venv/bin/pytest tests/test_inference.py -q
UNFRAME_ME_TEST_SAMPLES=/path/to/samples .venv/bin/pytest tests/test_inference.py -q
```

The portrait check covers two people, face matching, exclusion, brush edits,
saved state and export. The samples check needs `closeup_002.jpg` and
`closeup_049.jpg` in that folder.

### Building packages

PyInstaller does not cross-compile: build each package on its target platform
and architecture.

```sh
uv sync --locked --group release --python 3.12.16
uv run --no-sync python -m build --no-isolation
uv run --no-sync pyinstaller --noconfirm packaging/unframe-me.spec
uv run --no-sync python scripts/package.py
```

On Linux, building needs `binutils` plus the GUI, X11/XCB and font libraries
listed in `.github/workflows/build.yml`.

### Continuous integration

`.github/workflows/build.yml` runs on pull requests, pushes to `main`/`master`,
`v*` tags and manual runs. Ubuntu 24.04, Windows Server 2022 and macOS 15
(Intel and Apple Silicon) jobs install the locked dependencies, lint, test,
build the source and portable packages, smoke-test the frozen app, and upload
the archives with SHA-256 checksums.
Actions are pinned to commits and build jobs have read-only permissions.
The Intel macOS job also downloads the verified model weights and runs the
person detector, face detector and face parser in the extracted app.

### Publishing a release

Push a version tag, for example:

```bash
git tag v0.1.0
git push origin v0.1.0
```

Once every platform build passes, a separate `release` job, the only job with
write access to repository contents, creates the GitHub Release for that tag
(or reuses an existing one) and attaches all archives, checksums, the wheel and
the source distribution. GitHub's automatic "Source code" zips remain alongside
them.

---

## 📜 Models and licenses

Unframe Me's own code is released under the [MIT License](LICENSE).
Model weights are **not bundled**; they are downloaded from upstream only when
you choose to set them up.

| Model | Used for | Terms |
| --- | --- | --- |
| [torchvision Mask R-CNN](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn.html) | Finding people | BSD-3-Clause code; COCO-trained [weights may carry their own terms](https://docs.pytorch.org/vision/stable/models.html) |
| [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | Finding faces | [MIT](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE) |
| [yakhyo/face-parsing](https://github.com/yakhyo/face-parsing) BiSeNet ResNet18 | Head and Face | MIT code; trained on [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ), **non-commercial research and education only** |

Dependency licenses, including Qt's LGPL-3.0 terms for redistributing portable
packages, are summarized in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

## 🧭 Not included (yet)

Subfolders, RAW, animated images and multi-image TIFF or HEIF files are not processed.
There are no signed installers or AppImage, no specialized hair
matting, and no Intel/OpenVINO acceleration.
