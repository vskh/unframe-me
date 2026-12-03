import threading

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QMessageBox, QToolButton

from unframe_me.app import Window
from unframe_me.imaging import Document
from unframe_me.jobs import Queue
from unframe_me.theme import configure_theme_palette


@pytest.fixture(autouse=True)
def isolate_preferences(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


def test_two_queues_churning_short_jobs_deliver_on_gui_thread(qtbot):
    queues = [Queue(), Queue(niceness=10)]
    outcomes = []
    for queue in queues:
        queue.completed.connect(
            lambda token, result, error: outcomes.append(
                (token, result, threading.current_thread() is threading.main_thread())
            )
        )
        queue.progress.connect(lambda message: None)
        for index in range(150):
            queue.submit((id(queue), index), lambda progress, cancelled: progress("tick") or 1)
    qtbot.waitUntil(lambda: len(outcomes) == 300, timeout=30000)
    assert all(result == 1 and on_gui for _, result, on_gui in outcomes)
    assert not any(queue.busy for queue in queues)


def test_queue_cancellation_and_gui_delivery(qtbot):
    queue = Queue()
    started = threading.Event()
    release = threading.Event()
    outcomes = []
    queue.completed.connect(lambda *args: outcomes.append(args))

    def operation(progress, cancelled):
        started.set()
        release.wait(5)
        return cancelled()

    queue.submit("first", operation)
    queue.submit("never", lambda progress, cancelled: False)
    qtbot.waitUntil(started.is_set)
    queue.cancel()
    release.set()
    qtbot.waitUntil(lambda: len(outcomes) == 1)
    assert outcomes == [("first", True, "")]
    assert not queue.busy


def test_gallery_navigation_preserves_batch_selection(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    for name in ("a.png", "b.png", "c.png"):
        Image.new("RGB", (60, 40), "red").save(tmp_path / name)
    window = Window(tmp_path)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(lambda: window.document is not None)
    window.gallery.item(0).setSelected(True)
    window.gallery.item(2).setSelected(True)
    selected = set(window.selected_paths())
    window.navigate(1)
    qtbot.waitUntil(lambda: window.document is not None and window.document.path.name == "b.png")
    assert set(window.selected_paths()) == selected
    window.fullscreen()
    assert window.isFullScreen()
    window.leave_fullscreen()
    window.timer.stop()
    qtbot.waitUntil(lambda: not window.jobs.busy and not window.loader.busy)
    window.close()


def test_failed_save_blocks_navigation_and_close_until_recovered(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    for name in ("a.png", "b.png"):
        Image.new("RGB", (60, 40), "red").save(tmp_path / name)
    window = Window(tmp_path)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(lambda: window.document is not None)
    window.timer.stop()
    qtbot.waitUntil(lambda: not window.loader.busy)
    document = window.document
    errors = []

    def record_error(message):
        assert threading.current_thread() is threading.main_thread()
        errors.append(message)

    monkeypatch.setattr(window, "error", record_error)
    real_write = window.store._write

    def failing_write(*args):
        raise OSError("disk full")

    monkeypatch.setattr(window.store, "_write", failing_write)
    document.begin_stroke()
    document.brush((20, 20), (20, 20), 3, True)
    document.end_stroke()
    window.persist()
    qtbot.waitUntil(lambda: bool(errors))
    assert window.saved_revision < document.revision
    window.navigate(1)
    assert window.document is document
    assert window.gallery.currentRow() == 0
    assert not window.close()
    assert window.document is document
    monkeypatch.setattr(window.store, "_write", real_write)
    assert window.close()
    assert window.saved_revision == document.revision
    restored = Document.open(document.path)
    assert window.store.restore(restored)
    np.testing.assert_array_equal(restored.alpha(), document.alpha())


def test_reported_batch_save_failure_does_not_block_close(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    source = tmp_path / "photo.png"
    Image.new("RGB", (80, 60), "red").save(source)
    window = Window(tmp_path)
    qtbot.addWidget(window)
    qtbot.waitUntil(lambda: window.document is not None)
    window.timer.stop()
    qtbot.waitUntil(lambda: not window.loader.busy)
    real_write = window.store._write

    def failing_write(*args):
        raise OSError("disk full")

    monkeypatch.setattr(window.store, "_write", failing_write)
    monkeypatch.setattr(
        window.engine,
        "detect",
        lambda rgb, requested: (
            np.zeros((0, 60, 80), np.uint8),
            np.empty((0, 4)),
            np.empty((0, 15)),
            [],
            "cpu",
        ),
    )
    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
    window.start_batch([source], None)
    qtbot.waitUntil(lambda: not window.batch)
    assert any("disk full" in error for error in window.batch_errors)
    monkeypatch.setattr(window.store, "_write", real_write)
    assert window.close()


@pytest.mark.parametrize("crop", [False, True])
def test_batch_detection_selection_and_export(qtbot, tmp_path, monkeypatch, crop):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    source = tmp_path / "photo.png"
    Image.new("RGB", (80, 60), "red").save(source)
    window = Window(tmp_path)
    qtbot.addWidget(window)
    qtbot.waitUntil(lambda: window.document is not None)
    window.timer.stop()
    calls = []

    def detect(rgb, requested):
        calls.append(requested)
        masks = np.zeros((2, 60, 80), np.uint8)
        masks[0, :, :30] = 255
        masks[1, :, 50:] = 255
        return masks, np.array([[0, 0, 30, 60], [50, 0, 80, 60]]), np.empty((0, 15)), [], "cpu"

    monkeypatch.setattr(window.engine, "detect", detect)
    window.start_batch([source], None)
    qtbot.waitUntil(lambda: not window.batch)
    assert len(window.document.selected) == 2
    window.toggle_person(1)
    assert window.document.selected == [True, False]
    window.detect_current()
    qtbot.waitUntil(lambda: not window.batch)
    assert calls == ["cpu", "cpu"]
    assert window.document.selected == [True, False]
    output = tmp_path / "output"
    window.crop_exports.setChecked(crop)
    window.start_batch([source], output)
    qtbot.waitUntil(lambda: not window.batch)
    result = np.array(Image.open(next(output.glob("*.png"))))
    assert result[20, 10, 3] == 255
    if crop:
        assert result.shape == (60, 30, 4)
    else:
        assert result.shape == (60, 80, 4)
        assert result[20, 60, 3] == 0
    assert calls == ["cpu", "cpu"]
    window.close()
    reopened = Window()
    qtbot.addWidget(reopened)
    assert reopened.crop_exports.isChecked() == crop
    reopened.close()


@pytest.mark.parametrize("crop", [False, True])
def test_face_only_toggle_switches_subjects_and_export(qtbot, tmp_path, monkeypatch, crop):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    source = tmp_path / "photo.png"
    Image.new("RGB", (80, 60), "red").save(source)
    window = Window(tmp_path)
    qtbot.addWidget(window)
    qtbot.waitUntil(lambda: window.document is not None)
    window.timer.stop()
    faces = np.zeros((2, 15), np.float32)
    faces[:, :4] = ((5, 5, 15, 15), (55, 5, 15, 15))

    def detect(rgb, requested):
        masks = np.zeros((1, 60, 80), np.uint8)
        masks[0, :, :40] = 255
        return masks, np.array([[0, 0, 40, 60]]), faces, [0, None], "cpu"

    def face_masks(rgb, found):
        masks = np.zeros((2, 60, 80), np.uint8)
        masks[0, 5:20, 5:20] = 255
        masks[1, 5:20, 55:70] = 255
        return masks

    monkeypatch.setattr(window.engine, "detect", detect)
    monkeypatch.setattr(window.engine, "face_masks", face_masks)
    window.detect_current()
    qtbot.waitUntil(lambda: not window.batch)
    assert window.subjects.count() == 1
    window.selection_buttons["face"].click()
    assert [window.subjects.item(row).text() for row in range(2)] == ["Face 1", "Face 2"]
    window.toggle_person(1)
    assert window.document.face_selected == [True, False]
    assert window.document.selected == [True]
    output = tmp_path / "output"
    window.crop_exports.setChecked(crop)
    window.start_batch([source], output)
    qtbot.waitUntil(lambda: not window.batch)
    exported = next(output.glob("*.png"))
    assert exported.name == "photo_png_face_cutout.png"
    alpha = np.array(Image.open(exported))[:, :, 3]
    if crop:
        assert alpha.shape == (15, 15) and (alpha == 255).all()
    else:
        assert alpha[10, 10] == 255 and alpha[40, 10] == 0 and alpha[10, 60] == 0
    window.close()
    reopened = Window()
    qtbot.addWidget(reopened)
    assert reopened.selection_buttons["face"].isChecked()
    reopened.close()


def test_detect_current_runs_while_preview_is_still_loading(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    source = tmp_path / "photo.png"
    Image.new("RGB", (80, 60), "red").save(source)
    window = Window(tmp_path)
    qtbot.addWidget(window)
    window.timer.stop()
    assert window.document is None
    monkeypatch.setattr(
        window.engine,
        "detect",
        lambda rgb, requested: (
            np.full((1, 60, 80), 255, np.uint8),
            np.array([[0, 0, 80, 60]]),
            np.empty((0, 15)),
            [],
            "cpu",
        ),
    )
    window.detect_current()
    assert window.batch
    qtbot.waitUntil(lambda: not window.batch)
    assert window.document.detected and window.subjects.count() == 1
    window.close()


def test_no_person_review_and_manual_export(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
    source = tmp_path / "empty.png"
    Image.new("RGB", (80, 60), "red").save(source)
    window = Window(tmp_path)
    qtbot.addWidget(window)
    qtbot.waitUntil(lambda: window.document is not None)
    window.timer.stop()
    monkeypatch.setattr(
        window.engine,
        "detect",
        lambda rgb, requested: (
            np.empty((0, 60, 80), np.uint8),
            np.empty((0, 4)),
            np.empty((0, 15)),
            [],
            "cpu",
        ),
    )
    output = tmp_path / "output"
    window.start_batch([source], output)
    qtbot.waitUntil(lambda: not window.batch)
    assert window.document.detected
    assert "Needs review" in window.batch_review[0]
    assert not output.exists()
    window.document.begin_stroke()
    window.document.brush((30, 20), (30, 20), 8, True)
    window.document.end_stroke()
    window.edited()
    window.crop_exports.setChecked(True)
    window.start_batch([source], output)
    qtbot.waitUntil(lambda: not window.batch)
    assert "no kept detection boxes" in window.batch_review[0]
    assert not output.exists()
    window.crop_exports.setChecked(False)
    window.start_batch([source], output)
    qtbot.waitUntil(lambda: not window.batch)
    assert len(list(output.glob("*.png"))) == 1
    window.close()


def test_batch_cancel_keeps_queued_preview(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    sources = [tmp_path / f"{index}.png" for index in range(3)]
    for source in sources:
        Image.new("RGB", (80, 60), "red").save(source)
    window = Window(tmp_path)
    qtbot.addWidget(window)
    window.timer.stop()
    qtbot.waitUntil(lambda: window.document is not None)
    started, release = threading.Event(), threading.Event()
    calls = []

    def detect(rgb, requested):
        calls.append(requested)
        started.set()
        assert release.wait(5)
        return np.full((1, 60, 80), 255, np.uint8), [[0, 0, 80, 60]], [], [], "cpu"

    monkeypatch.setattr(window.engine, "detect", detect)
    window.start_batch(sources[:2], tmp_path / "out")
    try:
        qtbot.waitUntil(started.is_set)
        window.navigate(1)
        window.navigate(1)
        window.cancel()
    finally:
        release.set()
    qtbot.waitUntil(lambda: not window.batch)
    assert calls == ["cpu"]
    qtbot.waitUntil(lambda: window.document is not None)
    assert window.document.path == sources[2]
    assert not (tmp_path / "out").exists()
    assert "2 cancelled" in window.statusBar().currentMessage()
    window.close()


def test_detection_discards_results_when_source_is_replaced(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
    source = tmp_path / "photo.png"
    Image.new("RGB", (80, 60), "red").save(source)
    window = Window(tmp_path)
    qtbot.addWidget(window)
    window.timer.stop()
    qtbot.waitUntil(lambda: window.document is not None)
    started, release = threading.Event(), threading.Event()

    def detect(rgb, requested):
        started.set()
        assert release.wait(5)
        return np.full((1, 60, 80), 255, np.uint8), [[0, 0, 80, 60]], [], [], "cpu"

    monkeypatch.setattr(window.engine, "detect", detect)
    output = tmp_path / "out"
    window.start_batch([source], output)
    try:
        qtbot.waitUntil(started.is_set)
        replacement = tmp_path / "replacement.png"
        Image.new("RGB", (80, 60), "blue").save(replacement)
        replacement.replace(source)
    finally:
        release.set()
    qtbot.waitUntil(lambda: not window.batch)
    assert "Source changed while processing" in window.batch_errors[0]
    assert not output.exists()
    qtbot.waitUntil(lambda: window.document is not None)
    assert not window.document.detected
    assert window.document.rgba[0, 0].tolist() == [0, 0, 255, 255]
    window.close()


def test_canvas_brush_alignment_after_zoom(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    Image.new("RGB", (80, 60), "red").save(tmp_path / "photo.png")
    window = Window(tmp_path)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(lambda: window.document is not None)
    window.timer.stop()
    window.mode.setCurrentText("Restore")
    window.canvas.fit()
    point = window.canvas.mapFromScene(40, 30)
    qtbot.mouseClick(window.canvas.viewport(), Qt.MouseButton.LeftButton, pos=point)
    assert window.document.edits[30, 40] == 1
    window.undo()
    assert not window.document.edits.any()
    window.canvas.scale(2, 2)
    point = window.canvas.mapFromScene(40, 30)
    window.original.setChecked(True)
    qtbot.mouseClick(window.canvas.viewport(), Qt.MouseButton.LeftButton, pos=point)
    assert window.document.edits[30, 40] == 1
    assert not window.original.isChecked()
    qtbot.waitUntil(lambda: not window.jobs.busy and not window.loader.busy)
    window.close()


def test_gallery_lazy_thumbnails_and_eviction(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    for index in range(30):
        Image.new("RGB", (80, 60), "red").save(tmp_path / f"{index:02}.png")
    window = Window(tmp_path)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(lambda: window.document is not None)
    qtbot.waitUntil(lambda: 0 in window.thumbnails.icons)
    window.timer.stop()
    qtbot.waitUntil(lambda: not window.jobs.busy and not window.loader.busy)
    initial_count = len(window.thumbnails.icons)
    assert 0 < initial_count < window.gallery.count()
    window.gallery.scrollToBottom()
    qtbot.waitUntil(
        lambda: any(window.thumbnails.is_visible(row) for row in window.thumbnails.requested)
    )
    window.load_visible_thumbnail()
    qtbot.waitUntil(lambda: len(window.thumbnails.icons) > initial_count)
    qtbot.waitUntil(lambda: not window.jobs.busy and not window.loader.busy)
    assert 0 in window.thumbnails.icons
    assert len(window.thumbnails.icons) <= window.gallery.count()
    window.gallery.scrollToTop()
    assert 0 in window.thumbnails.icons
    window.close()


def test_styled_workspace_has_clear_empty_state_and_settings(qtbot):
    window = Window()
    qtbot.addWidget(window)
    window.show()
    assert window.findChild(QToolButton, "exportAction").text() == "Export PNGs"
    assert window.library.objectName() == "libraryPanel"
    assert window.empty_title.text() == "Make your first cutout"
    assert window.empty_open.isVisible()
    assert window.cuda_action.text() == "CUDA (if available)"
    window.close()


def test_dark_workspace_has_readable_text_with_a_conflicting_desktop_palette(
    qapp, qtbot, tmp_path, monkeypatch
):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    roles = QPalette.ColorRole
    original_palette = qapp.palette()
    original_style = qapp.style().objectName()
    hostile_palette = QPalette(original_palette)
    for role in (roles.WindowText, roles.Text, roles.ButtonText, roles.ToolTipText):
        hostile_palette.setColor(role, QColor("black"))
    qapp.setPalette(hostile_palette)

    def luminance(color):
        srgb = color.getRgbF()[:3]
        linear = [(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4) for v in srgb]
        return sum(a * b for a, b in zip(linear, (0.2126, 0.7152, 0.0722), strict=True))

    try:
        configure_theme_palette(qapp)
        window = Window()
        qtbot.addWidget(window)
        window.show()
        settings = window.findChild(QToolButton, "settingsButton").menu()
        export = window.findChild(QToolButton, "exportAction")
        for widget, foreground, background in (
            (window.empty_title, roles.WindowText, roles.Shadow),
            (window.empty_hint, roles.WindowText, roles.Shadow),
            (window.original, roles.WindowText, roles.Window),
            (window.mode, roles.ButtonText, roles.Button),
            (window.mode.view(), roles.Text, roles.Base),
            (window.gallery, roles.Text, roles.Base),
            (window.gallery, roles.HighlightedText, roles.Highlight),
            (export, roles.ButtonText, roles.Button),
            (settings, roles.WindowText, roles.Window),
            (window.statusBar(), roles.WindowText, roles.Window),
            (window, roles.ToolTipText, roles.ToolTipBase),
        ):
            widget.ensurePolished()
            palette = widget.palette()
            dark, light = sorted(
                (luminance(palette.color(foreground)), luminance(palette.color(background)))
            )
            assert (light + 0.05) / (dark + 0.05) >= 4.5, widget.metaObject().className()
        window.close()
    finally:
        qapp.setStyle(original_style)
        qapp.setPalette(original_palette)
