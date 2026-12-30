import threading

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QCheckBox, QMessageBox, QToolButton

from unframe_me.app import Window
from unframe_me.imaging import Document
from unframe_me.jobs import Queue
from unframe_me.pdf_dialog import PdfExportDialog
from unframe_me.theme import configure_theme_palette


@pytest.fixture(autouse=True)
def isolate_preferences(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


def test_gallery_cursor_follows_arrows_without_changing_selection(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    for row in range(3):
        Image.new("RGB", (80, 60), "red").save(tmp_path / f"{row}.png")
    window = Window(tmp_path)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitUntil(window.isActiveWindow)
    gallery = window.gallery
    gallery.item(0).setSelected(True)
    gallery.item(2).setSelected(True)
    window.canvas.setFocus()

    def has_cursor(row):
        rect = gallery.visualItemRect(gallery.item(row))
        image = gallery.viewport().grab(rect).toImage()
        return image.pixelColor(image.width() // 2, round(2 * image.devicePixelRatio())) == QColor(
            "#8ce2bf"
        )

    assert has_cursor(0) and not has_cursor(1)
    qtbot.keyClick(window.canvas, Qt.Key.Key_Right)
    assert not has_cursor(0) and has_cursor(1)
    qtbot.keyClick(window.canvas, Qt.Key.Key_Left)
    assert has_cursor(0) and not has_cursor(1)
    assert sorted(map(gallery.row, gallery.selectedItems())) == [0, 2]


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
    buttons = {button.accessibleName(): button for button in window.findChildren(QToolButton)}
    qtbot.mouseClick(buttons["Next"], Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.document is not None and window.document.path.name == "b.png")
    assert set(window.selected_paths()) == selected
    qtbot.mouseClick(buttons["Previous"], Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: window.document is not None and window.document.path.name == "a.png")
    assert set(window.selected_paths()) == selected
    qtbot.mouseClick(buttons["Fullscreen"], Qt.MouseButton.LeftButton)
    assert window.isFullScreen()
    qtbot.mouseClick(buttons["Fullscreen"], Qt.MouseButton.LeftButton)
    assert not window.isFullScreen()
    window.timer.stop()
    qtbot.waitUntil(lambda: not window.jobs.busy and not window.loader.busy)
    window.close()


@pytest.mark.parametrize("selected_rows", [[1, 2], []])
def test_run_selected_processes_only_selection_or_current(
    qtbot, tmp_path, monkeypatch, selected_rows
):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    for index in range(3):
        Image.new("RGB", (80, 60), (40 + index, 0, 0)).save(tmp_path / f"{index}.png")
    window = Window(tmp_path)
    qtbot.addWidget(window)
    window.timer.stop()
    qtbot.waitUntil(lambda: window.document is not None and not window.loader.busy)
    window.gallery.clearSelection()
    for row in selected_rows:
        window.gallery.item(row).setSelected(True)
    calls = []

    def detect(rgb, requested):
        calls.append(int(rgb[0, 0, 0]))
        return np.full((1, 60, 80), 255, np.uint8), [[0, 0, 80, 60]], [], [], "cpu"

    monkeypatch.setattr(window.engine, "detect", detect)
    window.run_selected_action.trigger()
    qtbot.waitUntil(lambda: not window.batch and not window.jobs.busy)
    assert sorted(calls) == [40 + row for row in selected_rows or [0]]
    window.close()


def test_pdf_export_action_replaces_existing_file_after_confirmation(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    Image.new("RGB", (80, 60), "red").save(tmp_path / "photo.png")
    Image.new("RGB", (80, 60), "blue").save(tmp_path / "second.png")
    target = tmp_path / "existing.pdf"
    target.write_bytes(b"existing")
    window = Window(tmp_path)
    qtbot.addWidget(window)
    window.timer.stop()
    qtbot.waitUntil(lambda: window.document is not None and not window.loader.busy)
    errors = []
    monkeypatch.setattr(window, "error", errors.append)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)

    def accept_dialog(dialog):
        dialog.destination.setText(str(target))
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(PdfExportDialog, "exec", accept_dialog)
    window.gallery.selectAll()
    counts = []
    window.pdf_progress.connect(lambda *args: counts.append(window.work_progress.text()))
    window.pdf_action.trigger()
    qtbot.waitUntil(lambda: not window.batch and not window.jobs.busy)
    assert not errors
    assert target.read_bytes().startswith(b"%PDF-")
    assert counts == ["1 / 2 photos", "2 / 2 photos", "", "1 / 2 pages", "2 / 2 pages"]
    window.close()


def test_pdf_preferences_survive_restart_and_cancel(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    Image.new("RGB", (80, 60), "red").save(tmp_path / "photo.png")
    target = tmp_path / "layout.pdf"

    def skip_render(*args, **kwargs):
        raise InterruptedError

    monkeypatch.setattr("unframe_me.app.export_pdf", skip_render)

    def choose(dialog):
        dialog.destination.setText(str(target))
        dialog.paper.setCurrentText("Letter")
        dialog.orientation.setCurrentIndex(1)
        dialog.mode.setCurrentIndex(dialog.mode.findData("custom"))
        dialog.max_images.setValue(9)
        dialog.padding.setText("2mm 4mm")
        dialog.auto_resize.setChecked(True)
        dialog.fit_stretch.setChecked(True)
        dialog.accept()
        return dialog.result()

    window = Window(tmp_path)
    qtbot.addWidget(window)
    qtbot.waitUntil(lambda: window.document is not None)
    monkeypatch.setattr(PdfExportDialog, "exec", choose)
    window.pdf_action.trigger()
    qtbot.waitUntil(lambda: not window.batch)
    window.close()

    reopened = Window(tmp_path)
    qtbot.addWidget(reopened)
    qtbot.waitUntil(lambda: reopened.document is not None)
    target.touch()
    seen = []

    def cancel(dialog):
        seen.append(dialog.options())
        assert dialog.destination.text() == str(target) and not dialog.overwrite
        assert dialog.auto_resize.isChecked() and not dialog.auto_resize.isEnabled()
        dialog.paper.setCurrentText("A3")
        dialog.reject()
        return dialog.result()

    monkeypatch.setattr(PdfExportDialog, "exec", cancel)
    reopened.pdf_action.trigger()
    reopened.pdf_action.trigger()
    assert len(seen) == 2 and seen[0] == seen[1]
    options = seen[0]
    assert options.paper == "Letter" and options.landscape and options.mode == "custom"
    assert options.max_per_page == 9 and options.padding == "2mm 4mm" and options.fit_stretch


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

    def face_and_head_masks(rgb, found):
        masks = np.zeros((2, 60, 80), np.uint8)
        masks[0, 5:20, 5:20] = 255
        masks[1, 5:20, 55:70] = 255
        heads = masks.copy()
        heads[0, :20, 2:23] = 255
        return masks, heads

    monkeypatch.setattr(window.engine, "detect", detect)
    monkeypatch.setattr(window.engine, "face_and_head_masks", face_and_head_masks)
    window.detect_current()
    qtbot.waitUntil(lambda: not window.batch)
    assert window.subjects.count() == 1
    window.selection_buttons["head"].click()
    assert window.subjects.item(0).text() == "Head 1"
    window.toggle_person(0)
    window.selection_buttons["face"].click()
    assert [window.subjects.item(row).text() for row in range(2)] == ["Face 1", "Face 2"]
    window.toggle_person(1)
    assert window.document.face_selected == [True, False]
    assert window.document.head_selected == [False, True]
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
        assert not window.work_progress.isHidden()
        assert window.work_progress.maximum() == 2
        assert window.work_progress.value() == 0
        window.navigate(1)
        window.navigate(1)
        window.cancel()
        assert not window.work_progress.isHidden()
    finally:
        release.set()
    qtbot.waitUntil(lambda: not window.batch)
    assert calls == ["cpu"]
    qtbot.waitUntil(lambda: window.document is not None)
    assert window.document.path == sources[2]
    assert not (tmp_path / "out").exists()
    assert "2 cancelled" in window.statusBar().currentMessage()
    assert window.work_progress.isHidden()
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
    buttons = {button.accessibleName(): button for button in window.findChildren(QToolButton)}
    point = window.canvas.mapFromScene(40, 30)
    qtbot.mouseClick(window.canvas.viewport(), Qt.MouseButton.LeftButton, pos=point)
    assert window.document.edits[30, 40] == 1
    qtbot.mouseClick(buttons["Undo brush"], Qt.MouseButton.LeftButton)
    assert not window.document.edits.any()
    window.canvas.scale(2, 2)
    point = window.canvas.mapFromScene(40, 30)
    window.original.setChecked(True)
    qtbot.mouseClick(window.canvas.viewport(), Qt.MouseButton.LeftButton, pos=point)
    assert window.document.edits[30, 40] == 1
    assert not window.original.isChecked()
    qtbot.mouseClick(buttons["Reset brushes"], Qt.MouseButton.LeftButton)
    assert not window.document.edits.any()
    qtbot.mouseClick(buttons["Undo brush"], Qt.MouseButton.LeftButton)
    assert window.document.edits[30, 40] == 1
    zoomed = window.canvas.transform().m11()
    qtbot.mouseClick(buttons["Fit"], Qt.MouseButton.LeftButton)
    assert window.canvas.fitted
    assert window.canvas.transform().m11() < zoomed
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
    assert not window.run_current_action.isEnabled()
    assert not window.run_selected_action.isEnabled()
    assert not window.cancel_action.isEnabled()
    assert not window.export_action.isEnabled()
    assert not window.pdf_action.isEnabled()
    buttons = [button for button in window.findChildren(QToolButton) if button.accessibleName()]
    assert {button.accessibleName() for button in buttons} == {
        "Open folder",
        "Run current",
        "Run selected",
        "Cancel",
        "Export PNGs",
        "Export PDF",
        "Settings",
        "Previous",
        "Next",
        "Fit",
        "Fullscreen",
        "Undo brush",
        "Reset brushes",
    }
    assert isinstance(window.crop_exports, QCheckBox)
    assert window.crop_exports.text() == "Crop to subjects"
    assert "combined detection boxes" in window.crop_exports.toolTip()
    for button in buttons:
        assert not button.icon().isNull()
        assert button.size() == QSize(40, 40)
        assert button.iconSize() == QSize(24, 24)
        assert button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
        assert button.toolTip()
        assert button.isVisibleTo(window)
    window.close()


@pytest.mark.parametrize("operation", ["current", "selected", "export", "setup"])
@pytest.mark.parametrize("outcome", ["success", "failure", "cancel"])
def test_toolbar_commands_follow_processing_lifecycle(
    qtbot, tmp_path, monkeypatch, operation, outcome
):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    for index in range(3):
        Image.new("RGB", (80, 60), (40 + index, 0, 0)).save(tmp_path / f"{index}.png")
    window = Window(tmp_path)
    qtbot.addWidget(window)
    window.show()
    window.timer.stop()
    qtbot.waitUntil(lambda: window.document is not None and not window.loader.busy)
    window.gallery.clearSelection()
    window.gallery.item(2).setSelected(True)
    started, release = threading.Event(), threading.Event()
    calls = []

    def work():
        started.set()
        assert release.wait(5)
        if outcome == "failure":
            raise RuntimeError("processing failed")

    def detect(rgb, requested):
        calls.append(int(rgb[0, 0, 0]))
        work()
        return np.full((1, 60, 80), 255, np.uint8), [[0, 0, 80, 60]], [], [], "cpu"

    def provision(progress, cancelled):
        work()
        return tmp_path

    monkeypatch.setattr(window.engine, "detect", detect)
    monkeypatch.setattr("unframe_me.app.provision_models", provision)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
    monkeypatch.setattr(window, "error", lambda message: None)
    monkeypatch.setattr(
        "unframe_me.app.QFileDialog.getExistingDirectory", lambda *args: str(tmp_path / "out")
    )
    commands = {
        "current": window.run_current_action.trigger,
        "selected": window.run_selected_action.trigger,
        "export": window.export_action.trigger,
        "setup": window.setup_models,
    }
    try:
        commands[operation]()
        qtbot.waitUntil(started.is_set)
        assert window.cancel_action.isEnabled()
        assert not window.work_progress.isHidden() and window.work_progress.maximum() == 0
        assert not window.run_current_action.isEnabled()
        assert not window.run_selected_action.isEnabled()
        assert not window.export_action.isEnabled()
        assert not window.pdf_action.isEnabled()
        assert not window.folder_action.isEnabled()
        assert not window.crop_exports.isEnabled()
        assert not window.settings_button.isEnabled()
        assert not any(button.isEnabled() for button in window.selection_buttons.values())
        pending = len(window.jobs.pending)
        window.detect_selected()
        window.start_batch(window.paths, tmp_path / "other")
        window.setup_models()
        assert len(window.jobs.pending) == pending
        if outcome == "cancel":
            window.cancel_action.trigger()
            assert not window.cancel_action.isEnabled()
            assert not window.work_progress.isHidden()
            assert not window.run_selected_action.isEnabled()
    finally:
        release.set()
    qtbot.waitUntil(lambda: not window.batch and not window.jobs.busy)
    assert window.work_progress.isHidden()
    assert not window.cancel_action.isEnabled()
    assert window.run_current_action.isEnabled()
    assert window.run_selected_action.isEnabled()
    assert window.export_action.isEnabled()
    assert window.pdf_action.isEnabled()
    assert window.folder_action.isEnabled()
    assert window.crop_exports.isEnabled()
    assert window.settings_button.isEnabled()
    assert all(button.isEnabled() for button in window.selection_buttons.values())
    if operation == "selected":
        assert calls == [42]
    elif operation == "current":
        assert calls == [40]
    elif operation == "export":
        assert calls == [42]
        assert len(list((tmp_path / "out").glob("*.png"))) == (outcome == "success")
    else:
        assert not calls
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
