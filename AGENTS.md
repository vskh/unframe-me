# Agent guide

## Project

Unframe Me is an offline, cross-platform desktop app for person and face cutouts,
brush corrections, batch PNG exports, and printable PDF sheets. It uses Python
3.12, PySide6, Pillow, NumPy, OpenCV, and PyTorch/torchvision. There is no server.
Read `README.md` for user-facing behavior and `THIRD_PARTY_NOTICES.md` for
redistribution requirements.

## Where to work

Desktop application modules live under `src/unframe_me/`.

| Module | Responsibility |
| --- | --- |
| `app.py` | CLI entry point (`main`), main window, preferences, navigation, batch orchestration, save lifecycle |
| `imaging.py` | `Document`, image loading/orientation, masks, selections, brushes/undo, crop bounds, PNG export |
| `inference.py` | Explicit model provisioning/checksums, person detection, face detection/association, face parsing |
| `canvas.py` | Qt preview, overlays, zoom/pan, hit testing, brush interaction |
| `gallery.py` | Lazy visible thumbnails and bounded LRU thumbnail cache |
| `jobs.py` | Serial background queues, cooperative cancellation, queued delivery to the GUI thread |
| `storage.py` | SQLite edit metadata, compressed NumPy artifacts, ordered asynchronous saves |
| `pdf_export.py` | PDF options, padding parsing, page packing/resizing, rendering, publication |
| `pdf_dialog.py` | PDF settings UI and replacement confirmation |
| `publishing.py` | Cross-platform file publication without replacing existing files |
| `paths.py` | Platform data/config directories, environment overrides, legacy data migration |
| `theme.py`, `icons.py` | Workspace styling, palette, toolbar icons |

Start with the relevant module and its matching test file rather than rereading
the entire repository. `app.py` coordinates behavior; image operations belong in
`imaging.py`, model operations in `inference.py`, and PDF layout in `pdf_export.py`.

## Behavioral invariants

### Privacy and models

- Never upload images or add implicit downloads/telemetry. Downloads occur only
  through explicit model setup (`--setup-models` or the Settings action).
- Preserve pinned SHA-256 verification. Person weights must be verified as the
  exact bytes passed to `torch.load`, not merely verified by pathname beforehand.
- CPU is the baseline; optional CUDA falls back to CPU. Preserve platform-specific
  dependency markers, especially the older Intel macOS PyTorch compatibility path.
- Models are not bundled. Face parsing uses CelebAMask-HQ-trained weights with
  non-commercial research/education restrictions; do not describe the whole app
  as unrestricted merely because its own code is MIT.

### Documents and exports

- `Document` holds a working image capped at 1280 pixels per side. Export rereads
  the EXIF-oriented original and scales masks to its full resolution.
- Whole-person, head and face-only modes have separate masks, selections, and brush
  layers. Use the mode-aware `Document` helpers instead of assuming person mode.
- Preserve source alpha. Clear RGB values under fully transparent exported pixels;
  soft edges still retain source colors, so cutouts are not secure redaction.
- Crop bounds are the combined kept detection boxes, scaled outward and clamped
  to the original. Brushes do not expand those bounds. Brush-only foreground
  cannot be exported with detection-box cropping.
- Never modify source photos. Preserve source signature/fingerprint checks when
  loading, processing queued work, restoring edits, and exporting.
- PNG exports never overwrite existing files. Use `publish_no_replace` and retain
  collision handling; an existence check followed by a normal write is not enough.
- PDF export never triggers detection. Uncropped mode can include originals;
  cropped modes require processed foreground and kept detection boxes.
- Preserve PDF aspect ratios, fixed physical padding, and per-page limits.
  Native cropped sizing uses 300 DPI; shared auto-resizing and independent
  equal-area fit/stretch are distinct behaviors.
- Write outputs to temporary files before publication and clean them on failure
  or cancellation. PDF replacement requires confirmation and must preserve the
  old output until the new PDF is complete.

### Threads and saved edits

- `Window.jobs` serializes processing; `Window.loader` independently handles
  previews/thumbnails. Do not put slow inference on the GUI thread.
- Workers report results through queued Qt signals. Keep Qt GUI objects on the
  GUI thread; workers should return plain data.
- Cancellation is cooperative. Preserve cancellation checkpoints and the
  generation/navigation tokens that reject stale results.
- Update `Document.revision` for persistent edits. Save snapshots go through the
  store's single ordered writer; do not hand mutable brush arrays to it unsnapshotted.
- Save failures must not silently discard edits. Navigation and closing wait for
  current edits to save successfully.
- Store restore validates fingerprints and array shapes before mutating a
  document. Preserve transaction protection while reading artifacts that a
  concurrent save could replace/delete.
- Use `paths.py` for data/config locations. Respect `XDG_DATA_HOME`,
  `XDG_CONFIG_HOME`, `UNFRAME_ME_MODELS`, and migration from `bg-remover`.

## Development and validation

Use the committed `uv.lock` and Python 3.12:

```sh
uv sync --locked
.venv/bin/unframe-me /path/to/pictures
.venv/bin/ruff check src tests scripts packaging
.venv/bin/ruff format --check src tests scripts packaging
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q
```

Use the equivalent `.venv\Scripts\` executables on Windows. Ruff targets Python
3.12 with a 100-character line limit; its configuration is in `pyproject.toml`.
Prefer existing helpers and focused changes over new abstractions or dependencies.

Run the smallest relevant test set while iterating:

- `tests/test_imaging.py`: masks, brushes, crop/export, persistence, source changes.
- `tests/test_gui.py`: UI, queues, navigation, batch lifecycle, save failures.
- `tests/test_pdf_export.py`: packing, physical sizing/padding, rendering,
  cancellation, safe replacement, PDF dialog.
- `tests/test_inference.py`: inference helpers and weight verification.
- `tests/test_publishing.py`, `tests/test_package.py`: publication and packaging.

GUI/PDF tests need `QT_QPA_PLATFORM=offscreen` in headless environments. Normal
tests use synthetic images/stubbed models and require no model downloads.
Real-model tests are opt-in via `UNFRAME_ME_TEST_IMAGE` or
`UNFRAME_ME_TEST_SAMPLES`; see the README for fixture requirements. Isolate
data/config directories with temporary environment overrides in tests.

## Packaging

`.github/workflows/build.yml` is the authoritative CI/build recipe. It checks,
tests, builds source distributions and PyInstaller apps, smoke-tests them, and
archives Linux, Windows, Intel macOS, and Apple Silicon macOS packages.
PyInstaller builds must run on the target platform/architecture.

`packaging/unframe-me.spec` and its hooks define frozen contents.
`scripts/frozen_entry.py` and `scripts/smoke_test.py` exercise frozen dependencies;
`scripts/package.py` creates platform archives/checksums. Tag-triggered releases
publish only after all platform builds pass. Preserve bundled third-party notices
and license files when changing packaging.
