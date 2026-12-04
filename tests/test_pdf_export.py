import copy
import random

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QSize
from PySide6.QtGui import QPageLayout, QPageSize
from PySide6.QtPdf import QPdfDocument
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox

from unframe_me.imaging import FACE_MODE, Document
from unframe_me.pdf_dialog import PdfExportDialog
from unframe_me.pdf_export import (
    DEFAULT_PADDING,
    MARGIN,
    POINTS_PER_PIXEL,
    PdfOptions,
    export_pdf,
    layout_pages,
    parse_padding,
)


def make_document(tmp_path, name, size=(600, 400), color="red", box=None):
    path = tmp_path / name
    Image.new("RGB", size, color).save(path)
    doc = Document.open(path)
    if box is not None:
        masks = np.zeros((1, size[1], size[0]), np.uint8)
        x0, y0, x1, y1 = box
        masks[0, y0:y1, x0:x1] = 255
        doc.update_detection(masks, [box], [], [])
    return doc


def assert_complete_layout(pages, sizes, bounds, limit=None, padding=DEFAULT_PADDING):
    top, right, bottom, left = parse_padding(padding)
    assert sorted(item.index for page in pages for item in page) == list(range(len(sizes)))
    for page in pages:
        assert page
        if limit is not None:
            assert len(page) <= limit
        for item in page:
            assert item.x >= left and item.y >= top
            assert item.x + item.width + right <= bounds[0] + 1e-6
            assert item.y + item.height + bottom <= bounds[1] + 1e-6
            assert item.width / item.height == pytest.approx(
                sizes[item.index][0] / sizes[item.index][1]
            )
        for index, first in enumerate(page):
            for second in page[index + 1 :]:
                assert (
                    first.x + first.width + right + left <= second.x + 1e-6
                    or second.x + second.width + right + left <= first.x + 1e-6
                    or first.y + first.height + bottom + top <= second.y + 1e-6
                    or second.y + second.height + bottom + top <= first.y + 1e-6
                )


@pytest.mark.parametrize(
    "text,expected",
    [
        ("0", (0, 0, 0, 0)),
        ("2pt", (2, 2, 2, 2)),
        ("2pt 4pt", (2, 4, 2, 4)),
        ("2pt 4pt 6pt", (2, 4, 6, 4)),
        ("1pt 2pt 3pt 4pt", (1, 2, 3, 4)),
        (" 25.4mm 2.54cm 1in 96px ", (72, 72, 72, 72)),
        (".5PT 0", (0.5, 0, 0.5, 0)),
    ],
)
def test_css_padding_shorthand(text, expected):
    assert parse_padding(text) == pytest.approx(expected)


@pytest.mark.parametrize(
    "text", ["", "-1mm", "2", "10%", "auto", "nan", "1em", "1pt 2pt 3pt 4pt 5pt", "9" * 400 + "mm"]
)
def test_invalid_css_padding_is_rejected(text):
    with pytest.raises(ValueError, match="Padding"):
        PdfOptions(padding=text)


@pytest.mark.parametrize("auto_resize", [False, True])
@pytest.mark.parametrize("padding", ["0", "2mm 4mm", "1pt 20pt 30pt 4pt"])
def test_packing_reserves_each_cutouts_padding(auto_resize, padding):
    sizes = [(300, 400), (500, 300), (600, 300), (300, 300), (300, 400)]
    options = PdfOptions(mode="custom", auto_resize=auto_resize, max_per_page=3, padding=padding)
    pages = layout_pages(sizes, (300, 400), options)
    assert_complete_layout(pages, sizes, (300, 400), limit=3, padding=padding)
    top, _, _, left = parse_padding(padding)
    assert min(item.x for item in pages[0]) == pytest.approx(left)
    assert min(item.y for item in pages[0]) == pytest.approx(top)


def test_padding_changes_page_count_and_zero_allows_touching_cutouts():
    sizes = [(100, 100)] * 2
    touching = layout_pages(sizes, (48, 25), PdfOptions(mode="cropped", padding="0"))
    assert len(touching) == 1
    assert_complete_layout(touching, sizes, (48, 25), padding="0")
    assert touching[0][1].x == pytest.approx(touching[0][0].x + touching[0][0].width)
    padded = layout_pages(sizes, (48, 25), PdfOptions(mode="cropped", padding="1pt"))
    assert len(padded) == 2
    assert_complete_layout(padded, sizes, (48, 25), padding="1pt")


@pytest.mark.parametrize("auto_resize", [False, True])
def test_padding_cannot_consume_the_printable_area(auto_resize):
    with pytest.raises(ValueError, match="Padding leaves no room"):
        layout_pages(
            [(100, 100)],
            (50, 100),
            PdfOptions(mode="cropped", auto_resize=auto_resize, padding="0 25pt"),
        )


def test_uncropped_layout_ignores_padding():
    sizes = [(200, 100)]
    assert layout_pages(sizes, (50, 100), PdfOptions(padding="100mm")) == layout_pages(
        sizes, (50, 100), PdfOptions(padding="0")
    )


def test_native_packing_preserves_300_dpi_and_uses_free_space():
    sizes = [(800, 400), (400, 400), (400, 400)]
    pages = layout_pages(sizes, (210, 210), PdfOptions(mode="cropped"))
    assert len(pages) == 1
    assert_complete_layout(pages, sizes, (210, 210))
    for item in pages[0]:
        assert item.width == pytest.approx(sizes[item.index][0] * POINTS_PER_PIXEL)
        assert item.height == pytest.approx(sizes[item.index][1] * POINTS_PER_PIXEL)


@pytest.mark.parametrize("auto_resize", [False, True])
def test_custom_packing_limits_each_page_without_dropping_images(auto_resize):
    sizes = [(300, 400), (500, 300), (600, 300), (300, 300), (300, 400)]
    options = PdfOptions(mode="custom", auto_resize=auto_resize, max_per_page=2)
    pages = layout_pages(sizes, (500, 700), options)
    assert len(pages) == 3
    assert_complete_layout(pages, sizes, (500, 700), limit=2)
    if auto_resize:
        assert all(
            item.width > sizes[item.index][0] * POINTS_PER_PIXEL for page in pages for item in page
        )


def test_native_packing_shrinks_oversize_images_and_adds_pages():
    sizes = [(6000, 9000), (6000, 3000), (200, 300)]
    pages = layout_pages(sizes, (500, 700), PdfOptions(mode="cropped"))
    assert len(pages) >= 2
    assert_complete_layout(pages, sizes, (500, 700))
    large = next(item for page in pages for item in page if item.index == 0)
    top, _, bottom, _ = parse_padding(DEFAULT_PADDING)
    assert large.height == pytest.approx(700 - top - bottom)
    small = next(item for page in pages for item in page if item.index == 2)
    assert small.width == pytest.approx(48)


def test_automatic_cropped_layout_fits_all_images_without_splitting():
    sizes = [(600, 1200), (1200, 600), (800, 800), (400, 800)]
    pages = layout_pages(sizes, (500, 700), PdfOptions(mode="cropped", auto_resize=True))
    assert len(pages) == 1
    assert_complete_layout(pages, sizes, (500, 700))


@pytest.mark.parametrize("auto_resize", [False, True])
def test_mixed_aspect_ratios_stay_inside_pages_without_overlap(auto_resize):
    randomizer = random.Random(42)
    sizes = [(randomizer.randint(100, 4000), randomizer.randint(100, 4000)) for _ in range(35)]
    options = PdfOptions(mode="custom", auto_resize=auto_resize, max_per_page=7)
    pages = layout_pages(sizes, (538, 785), options)
    assert_complete_layout(pages, sizes, (538, 785), limit=7)


@pytest.mark.parametrize("mode", ["cropped", "custom"])
@pytest.mark.parametrize("padding", ["0", "2mm 4mm", "1pt 20pt 30pt 4pt"])
def test_fit_stretch_shrinks_large_crop_and_enlarges_small_crop_equally(mode, padding):
    sizes = [(6000, 3000), (40, 20)]
    options = PdfOptions(mode=mode, max_per_page=2, padding=padding, fit_stretch=True)
    pages = layout_pages(sizes, (500, 700), options)
    assert len(pages) == 1
    assert_complete_layout(pages, sizes, (500, 700), limit=2, padding=padding)
    first, second = sorted(pages[0], key=lambda item: item.index)
    assert first.width == pytest.approx(second.width)
    assert first.height == pytest.approx(second.height)
    assert first.width < sizes[0][0] * POINTS_PER_PIXEL
    assert second.width > sizes[1][0] * POINTS_PER_PIXEL
    _, right, _, left = parse_padding(padding)
    assert first.width == pytest.approx(500 - left - right, abs=1e-4)


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_fit_stretch_balances_mixed_crops_and_resizes_each_page_independently(limit):
    sizes = [(6000, 3000), (40, 60), (100, 100), (20, 10), (2000, 4000)]
    options = PdfOptions(
        mode="custom", max_per_page=limit, padding="2pt 4pt 6pt 8pt", fit_stretch=True
    )
    pages = layout_pages(sizes, (500, 700), options)
    assert len(pages) == (len(sizes) + limit - 1) // limit
    assert_complete_layout(pages, sizes, (500, 700), limit, options.padding)
    for page in pages:
        areas = [item.width * item.height for item in page]
        assert all(area == pytest.approx(areas[0]) for area in areas)
    last_sizes = [sizes[item.index] for item in pages[-1]]
    last_alone = layout_pages(last_sizes, (500, 700), options)[0]
    for item, alone in zip(pages[-1], last_alone, strict=True):
        assert item.width == pytest.approx(alone.width)
        assert item.height == pytest.approx(alone.height)


def test_fit_stretch_pdf_renders_large_and_tiny_crops_at_comparable_sizes(qapp, tmp_path):
    large = make_document(
        tmp_path, "large.png", size=(2400, 1200), color="green", box=(0, 0, 2400, 1200)
    )
    tiny = make_document(tmp_path, "tiny.png", size=(20, 10), color="blue", box=(0, 0, 20, 10))
    docs = {doc.path: doc for doc in (large, tiny)}
    options = PdfOptions(mode="custom", max_per_page=2, fit_stretch=True)
    result = export_pdf(
        list(docs), tmp_path / "balanced.pdf", options, lambda path: copy.deepcopy(docs[path])
    )
    assert result.images == 2 and result.pages == 1 and not result.skipped
    pdf = QPdfDocument()
    assert pdf.load(str(result.path)) == QPdfDocument.Error.None_
    page_size = pdf.pagePointSize(0)
    rendered = pdf.render(0, QSize(round(page_size.width()), round(page_size.height())))
    bounds = options.page_layout().paintRect(QPageLayout.Unit.Point)
    placements = layout_pages(
        [doc.original_size for doc in docs.values()], (bounds.width(), bounds.height()), options
    )[0]
    for item in placements:
        color = ("#008000", "#0000ff")[item.index]
        for fraction in (0.1, 0.5, 0.9):
            assert (
                rendered.pixelColor(
                    round(MARGIN + item.x + fraction * item.width),
                    round(MARGIN + item.y + item.height / 2),
                ).name()
                == color
            )
    pdf.close()


@pytest.mark.parametrize("paper,landscape", [("A4", False), ("Letter", True)])
def test_uncropped_pdf_includes_originals_and_full_size_processed_results(
    qapp, tmp_path, paper, landscape
):
    raw = make_document(tmp_path, "original.png", color="red")
    processed = make_document(tmp_path, "processed.png", color="green", box=(200, 100, 400, 300))
    documents = {doc.path: doc for doc in (raw, processed)}
    before = {path: path.read_bytes() for path in documents}
    result = export_pdf(
        list(documents),
        tmp_path / "out.pdf",
        PdfOptions(paper=paper, landscape=landscape),
        lambda path: copy.deepcopy(documents[path]),
    )
    assert result.images == 2 and result.pages == 2 and not result.skipped
    pdf = QPdfDocument()
    assert pdf.load(str(result.path)) == QPdfDocument.Error.None_
    assert pdf.pageCount() == 2
    page_id = QPageSize.PageSizeId.A4 if paper == "A4" else QPageSize.PageSizeId.Letter
    expected = QPageSize(page_id).size(QPageSize.Unit.Point)
    width, height = expected.width(), expected.height()
    if landscape:
        width, height = height, width
    assert pdf.pagePointSize(0).width() == pytest.approx(width)
    assert pdf.pagePointSize(0).height() == pytest.approx(height)
    for index, color in enumerate(("#ff0000", "#008000")):
        rendered = pdf.render(index, QSize(round(width), round(height)))
        assert rendered.pixelColor(round(width / 2), round(height / 2)).name() == color
        if index:
            assert rendered.pixelColor(round(MARGIN + 5), round(height / 2)).name() == "#ffffff"
    pdf.close()
    assert all(path.read_bytes() == data for path, data in before.items())


@pytest.mark.parametrize(
    "mode,auto_resize,expected_pages",
    [
        ("cropped", False, 1),
        ("custom", False, 2),
        ("custom", True, 2),
    ],
)
def test_cropped_pdf_skips_unprocessed_and_excluded_images(
    qapp, tmp_path, mode, auto_resize, expected_pages
):
    raw = make_document(tmp_path, "raw.png")
    kept = make_document(tmp_path, "kept.png", color="green", box=(200, 100, 400, 300))
    second = make_document(tmp_path, "second.png", color="blue", box=(100, 100, 300, 300))
    excluded = make_document(tmp_path, "excluded.png", box=(100, 100, 300, 300))
    excluded.toggle(0, False)
    excluded.edits[350, 550] = 1
    docs = {doc.path: doc for doc in (raw, kept, second, excluded)}
    result = export_pdf(
        list(docs),
        tmp_path / "out.pdf",
        PdfOptions(mode=mode, auto_resize=auto_resize, max_per_page=1),
        lambda path: copy.deepcopy(docs[path]),
    )
    assert result.images == 2 and result.pages == expected_pages
    assert len(result.skipped) == 2
    assert result.skipped[0].startswith("raw.png:")
    assert result.skipped[1].startswith("excluded.png:")
    pdf = QPdfDocument()
    assert pdf.load(str(result.path)) == QPdfDocument.Error.None_
    assert pdf.pageCount() == expected_pages
    rendered = pdf.render(0, QSize(595, 842))
    # Cropping removes the original's transparent margins before placement.
    assert rendered.pixelColor(round(MARGIN + 5), round(MARGIN + 5)).name() == "#008000"
    pdf.close()


def test_pdf_face_crop_uses_face_selection_not_person_selection(qapp, tmp_path):
    doc = make_document(tmp_path, "face.png", color="blue", box=(0, 0, 600, 400))
    doc.faces = np.zeros((1, 15), np.float32)
    doc.faces[0, :4] = (200, 100, 100, 100)
    doc.face_masks = np.zeros((1, 400, 600), np.uint8)
    doc.face_masks[0, 100:200, 200:300] = 255
    doc.face_selected = [True]
    doc.faces_parsed = True
    doc.selected = [False]
    result = export_pdf(
        [doc.path],
        tmp_path / "face.pdf",
        PdfOptions(mode="cropped"),
        lambda path: copy.deepcopy(doc),
        mode=FACE_MODE,
    )
    assert result.images == 1
    pdf = QPdfDocument()
    pdf.load(str(result.path))
    rendered = pdf.render(0, QSize(595, 842))
    assert rendered.pixelColor(36, 36).name() == "#0000ff"
    assert rendered.pixelColor(60, 60).name() == "#ffffff"
    pdf.close()


def test_pdf_renders_cutout_inside_asymmetric_padding(qapp, tmp_path):
    doc = make_document(tmp_path, "kept.png", color="green", box=(200, 100, 400, 300))
    result = export_pdf(
        [doc.path],
        tmp_path / "padded.pdf",
        PdfOptions(mode="cropped", padding="10pt 20pt 30pt 40pt"),
        lambda path: copy.deepcopy(doc),
    )
    pdf = QPdfDocument()
    assert pdf.load(str(result.path)) == QPdfDocument.Error.None_
    rendered = pdf.render(0, QSize(595, 842))
    assert rendered.pixelColor(round(MARGIN + 45), round(MARGIN + 15)).name() == "#008000"
    assert rendered.pixelColor(round(MARGIN + 5), round(MARGIN + 15)).name() == "#ffffff"
    assert rendered.pixelColor(round(MARGIN + 45), round(MARGIN + 5)).name() == "#ffffff"
    assert rendered.pixelColor(round(MARGIN + 95), round(MARGIN + 15)).name() == "#ffffff"
    pdf.close()


@pytest.mark.parametrize("phase", ["Preparing PDF", "Arranging PDF", "Writing PDF"])
@pytest.mark.parametrize("overwrite", [False, True])
def test_cancelled_pdf_never_publishes_or_leaves_temporary_files(qapp, tmp_path, phase, overwrite):
    doc = make_document(tmp_path, "raw.png")
    cancelled = False

    def progress(message):
        nonlocal cancelled
        if message.startswith(phase):
            cancelled = True

    target = tmp_path / "out" / "cancelled.pdf"
    if overwrite:
        target.parent.mkdir()
        target.write_bytes(b"existing")
    with pytest.raises(InterruptedError, match="Cancelled"):
        export_pdf(
            [doc.path],
            target,
            PdfOptions(),
            overwrite=overwrite,
            progress=progress,
            cancelled=lambda: cancelled,
        )
    if overwrite:
        assert target.read_bytes() == b"existing"
        assert list(target.parent.iterdir()) == [target]
    else:
        assert not target.exists()
        assert not list(target.parent.glob("*"))


def test_no_eligible_images_do_not_create_empty_pdf(qapp, tmp_path):
    doc = make_document(tmp_path, "raw.png")
    with pytest.raises(ValueError, match="No eligible"):
        export_pdf([doc.path], tmp_path / "none.pdf", PdfOptions(mode="cropped"))
    assert not (tmp_path / "none.pdf").exists()


def test_pdf_checks_source_changes_and_preserves_existing_output(qapp, tmp_path, monkeypatch):
    doc = make_document(tmp_path, "raw.png")
    target = tmp_path / "out.pdf"
    target.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        export_pdf([doc.path], target, PdfOptions())
    assert target.read_bytes() == b"existing"
    from unframe_me import pdf_export

    write_pdf = pdf_export._write_pdf

    def changing_write(*args):
        write_pdf(*args)
        Image.new("RGB", (600, 400), "blue").save(doc.path)

    monkeypatch.setattr(pdf_export, "_write_pdf", changing_write)
    new_target = tmp_path / "new.pdf"
    with pytest.raises(ValueError, match="source changed"):
        export_pdf([doc.path], new_target, PdfOptions())
    assert not new_target.exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["out.pdf", "raw.png"]


@pytest.mark.parametrize("overwrite", [False, True])
def test_pdf_write_failure_discards_incomplete_output(qapp, tmp_path, monkeypatch, overwrite):
    doc = make_document(tmp_path, "raw.png")
    target = tmp_path / "out.pdf"
    if overwrite:
        target.write_bytes(b"existing")
    monkeypatch.setattr("unframe_me.pdf_export.QFile.flush", lambda self: False)
    with pytest.raises(OSError, match="Could not finish PDF export"):
        export_pdf([doc.path], target, PdfOptions(), overwrite=overwrite)
    if overwrite:
        assert target.read_bytes() == b"existing"
        assert sorted(path.name for path in tmp_path.iterdir()) == ["out.pdf", "raw.png"]
    else:
        assert sorted(path.name for path in tmp_path.iterdir()) == ["raw.png"]


def test_confirmed_pdf_replacement_keeps_old_file_until_complete(qapp, tmp_path):
    doc = make_document(tmp_path, "raw.png")
    target = tmp_path / "out.pdf"
    target.write_bytes(b"existing")
    original = doc.path.read_bytes()

    def progress(message):
        assert target.read_bytes() == b"existing"

    result = export_pdf([doc.path], target, PdfOptions(), overwrite=True, progress=progress)
    pdf = QPdfDocument()
    assert pdf.load(str(result.path)) == QPdfDocument.Error.None_
    assert pdf.pageCount() == 1
    pdf.close()
    assert doc.path.read_bytes() == original
    assert sorted(path.name for path in tmp_path.iterdir()) == ["out.pdf", "raw.png"]


def test_pdf_overwrite_cannot_replace_an_original(qapp, tmp_path):
    doc = make_document(tmp_path, "raw.png")
    original = doc.path.read_bytes()
    with pytest.raises(ValueError, match="Cannot export onto an original"):
        export_pdf([doc.path], doc.path, PdfOptions(), overwrite=True)
    assert doc.path.read_bytes() == original


def test_pdf_dialog_exposes_modes_and_keeps_automatic_resizing_opt_in(qtbot, tmp_path, monkeypatch):
    dialog = PdfExportDialog(destination=tmp_path / "cutouts")
    qtbot.addWidget(dialog)
    assert dialog.options() == PdfOptions()
    assert not dialog.auto_resize.isChecked()
    assert not dialog.auto_resize.isEnabled()
    assert not dialog.fit_stretch.isChecked()
    assert not dialog.fit_stretch.isEnabled()
    assert not dialog.max_images.isEnabled()
    assert not dialog.padding.isEnabled()
    dialog.mode.setCurrentIndex(dialog.mode.findData("cropped"))
    assert dialog.padding.isEnabled()
    assert dialog.fit_stretch.isEnabled()
    assert dialog.auto_resize.isEnabled() and not dialog.auto_resize.isChecked()
    assert not dialog.max_images.isEnabled()
    dialog.mode.setCurrentIndex(dialog.mode.findData("custom"))
    assert dialog.max_images.isEnabled()
    dialog.max_images.setValue(3)
    dialog.auto_resize.setChecked(True)
    dialog.paper.setCurrentText("Letter")
    dialog.orientation.setCurrentIndex(1)
    dialog.padding.setText("2mm 4mm")
    assert dialog.options() == PdfOptions("Letter", True, "custom", True, 3, "2mm 4mm")
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *args, **kwargs: (str(tmp_path / "chosen"), "PDF files (*.pdf)"),
    )
    dialog.browse()
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.destination.text() == str(tmp_path / "chosen.pdf")


def test_pdf_dialog_rejects_invalid_padding_only_in_cropped_modes(qtbot, tmp_path, monkeypatch):
    dialog = PdfExportDialog(destination=tmp_path / "out.pdf")
    qtbot.addWidget(dialog)
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: messages.append(args[-1]))
    dialog.mode.setCurrentIndex(dialog.mode.findData("cropped"))
    dialog.padding.setText("-2mm")
    dialog.accept()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert len(messages) == 1 and "Padding" in messages[0]
    dialog.mode.setCurrentIndex(dialog.mode.findData("uncropped"))
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted


def test_fit_stretch_dialog_enables_page_limit_and_overrides_shared_resizing(qtbot):
    dialog = PdfExportDialog()
    qtbot.addWidget(dialog)
    dialog.mode.setCurrentIndex(dialog.mode.findData("cropped"))
    dialog.auto_resize.setChecked(True)
    dialog.fit_stretch.setChecked(True)
    dialog.max_images.setValue(2)
    options = dialog.options()
    assert options.fit_stretch and not options.auto_resize
    assert options.max_per_page == 2
    assert dialog.max_images.isEnabled() and not dialog.auto_resize.isEnabled()
    dialog.mode.setCurrentIndex(dialog.mode.findData("uncropped"))
    assert not dialog.options().fit_stretch
    assert not dialog.fit_stretch.isEnabled()
    assert not dialog.max_images.isEnabled()
    dialog.mode.setCurrentIndex(dialog.mode.findData("custom"))
    assert dialog.options().fit_stretch
    assert dialog.max_images.isEnabled() and not dialog.auto_resize.isEnabled()
    dialog.fit_stretch.setChecked(False)
    assert not dialog.options().fit_stretch
    assert dialog.auto_resize.isEnabled() and dialog.options().auto_resize
    dialog.mode.setCurrentIndex(dialog.mode.findData("cropped"))
    assert not dialog.max_images.isEnabled()


def test_pdf_dialog_rejects_empty_or_directory_destinations(qtbot, tmp_path, monkeypatch):
    dialog = PdfExportDialog()
    qtbot.addWidget(dialog)
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: messages.append(args[-1]))
    dialog.destination.clear()
    dialog.accept()
    assert dialog.result() != QDialog.DialogCode.Accepted
    dialog.destination.setText(str(tmp_path))
    dialog.accept()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert len(messages) == 2


@pytest.mark.parametrize("browse", [False, True])
@pytest.mark.parametrize("answer", [QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No])
def test_pdf_dialog_confirms_existing_destination(qtbot, tmp_path, monkeypatch, browse, answer):
    target = tmp_path / "existing.pdf"
    target.write_bytes(b"keep")
    dialog = PdfExportDialog()
    qtbot.addWidget(dialog)
    questions = []

    def question(*args):
        questions.append(args)
        return answer

    monkeypatch.setattr(QMessageBox, "question", question)
    if browse:
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(target), "")
        )
        dialog.browse()
    else:
        dialog.destination.setText(str(target.with_suffix("")))
    dialog.accept()
    assert len(questions) == 1
    assert target.name in questions[0][2]
    assert questions[0][-1] == QMessageBox.StandardButton.No
    assert dialog.overwrite == (answer == QMessageBox.StandardButton.Yes)
    assert (dialog.result() == QDialog.DialogCode.Accepted) == dialog.overwrite
    assert target.read_bytes() == b"keep"
