import math
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QFile, QIODevice, QMarginsF, QRectF, Qt
from PySide6.QtGui import QImage, QPageLayout, QPageSize, QPainter, QPdfWriter

from .imaging import PERSON_MODE, Document, export_image, source_signature
from .publishing import publish_no_replace

PAPER_SIZES = {
    "A4": QPageSize.PageSizeId.A4,
    "A3": QPageSize.PageSizeId.A3,
    "A5": QPageSize.PageSizeId.A5,
    "Letter": QPageSize.PageSizeId.Letter,
    "Legal": QPageSize.PageSizeId.Legal,
}
MODES = {
    "uncropped": "Uncropped",
    "cropped": "Cropped",
    "custom": "Custom cropped",
}
POINTS_PER_PIXEL = 72 / 300
MARGIN = 10 * 72 / 25.4
DEFAULT_PADDING = "1.5mm"


def parse_padding(value):
    units = {"mm": 72 / 25.4, "cm": 72 / 2.54, "in": 72, "pt": 1, "px": 72 / 96}
    parts = value.split()
    error = "Padding needs 1-4 non-negative CSS lengths (mm, cm, in, pt, px); use 0 for none."
    if not 1 <= len(parts) <= 4:
        raise ValueError(error)
    lengths = []
    for part in parts:
        match = re.fullmatch(r"(\d+(?:\.\d*)?|\.\d+)(mm|cm|in|pt|px)?", part, re.IGNORECASE)
        if not match:
            raise ValueError(error)
        number, unit = match.groups()
        length = float(number)
        if unit is None and length != 0:
            raise ValueError(error)
        length *= units[unit.lower()] if unit else 1
        if not math.isfinite(length):
            raise ValueError(error)
        lengths.append(length)
    if len(lengths) == 1:
        return tuple(lengths * 4)
    if len(lengths) == 2:
        return tuple(lengths * 2)
    if len(lengths) == 3:
        return (*lengths, lengths[1])
    return tuple(lengths)


@dataclass(frozen=True)
class PdfOptions:
    paper: str = "A4"
    landscape: bool = False
    mode: str = "uncropped"
    auto_resize: bool = False
    max_per_page: int = 6
    padding: str = DEFAULT_PADDING
    fit_stretch: bool = False

    def __post_init__(self):
        if self.paper not in PAPER_SIZES or self.mode not in MODES or self.max_per_page < 1:
            raise ValueError("Invalid PDF export settings")
        parse_padding(self.padding)

    def page_layout(self):
        orientation = (
            QPageLayout.Orientation.Landscape
            if self.landscape
            else QPageLayout.Orientation.Portrait
        )
        return QPageLayout(
            QPageSize(PAPER_SIZES[self.paper]),
            orientation,
            QMarginsF(MARGIN, MARGIN, MARGIN, MARGIN),
            QPageLayout.Unit.Point,
        )


@dataclass(frozen=True)
class Placement:
    index: int
    x: float
    y: float
    width: float
    height: float


@dataclass
class PdfResult:
    path: Path
    pages: int
    images: int
    skipped: list


@dataclass(frozen=True)
class _Source:
    path: Path
    signature: tuple
    fingerprint: str
    revision: int
    size: tuple
    processed: bool


def _check_cancelled(cancelled):
    if cancelled():
        raise InterruptedError("Cancelled")


def _split_free(free, used):
    ux, uy, uw, uh = used
    split = []
    for x, y, width, height in free:
        if ux >= x + width or ux + uw <= x or uy >= y + height or uy + uh <= y:
            split.append((x, y, width, height))
            continue
        if ux > x:
            split.append((x, y, ux - x, height))
        if ux + uw < x + width:
            split.append((ux + uw, y, x + width - ux - uw, height))
        if uy > y:
            split.append((x, y, width, uy - y))
        if uy + uh < y + height:
            split.append((x, uy + uh, width, y + height - uy - uh))
    unique = list(dict.fromkeys(split))
    return [
        rect
        for rect in unique
        if not any(
            other != rect
            and other[0] <= rect[0]
            and other[1] <= rect[1]
            and other[0] + other[2] >= rect[0] + rect[2]
            and other[1] + other[3] >= rect[1] + rect[3]
            for other in unique
        )
    ]


def _pack_page(indices, sizes, bounds, limit, padding, cancelled):
    top, right, bottom, left = padding
    free = [(0.0, 0.0, *bounds)]
    placed = []
    for index in sorted(
        indices,
        key=lambda i: (sizes[i][0] + left + right) * (sizes[i][1] + top + bottom),
        reverse=True,
    ):
        _check_cancelled(cancelled)
        if limit is not None and len(placed) >= limit:
            break
        width, height = sizes[index]
        outer_width, outer_height = width + left + right, height + top + bottom
        candidates = [
            (min(w - outer_width, h - outer_height), max(w - outer_width, h - outer_height), y, x)
            for x, y, w, h in free
            if outer_width <= w + 1e-7 and outer_height <= h + 1e-7
        ]
        if not candidates:
            continue
        _, _, y, x = min(candidates)
        placed.append(Placement(index, x + left, y + top, width, height))
        # Split every intersecting free rectangle, not just the chosen one.
        free = _split_free(free, (x, y, outer_width, outer_height))
    return placed


def layout_pages(image_sizes, bounds, options, cancelled=lambda: False):
    if not image_sizes:
        return []
    width, height = bounds
    if width <= 0 or height <= 0 or any(w <= 0 or h <= 0 for w, h in image_sizes):
        raise ValueError("Images and paper must have positive dimensions")
    if options.mode == "uncropped":
        pages = []
        for index, (w, h) in enumerate(image_sizes):
            _check_cancelled(cancelled)
            scale = min(width / w, height / h)
            w, h = w * scale, h * scale
            pages.append([Placement(index, (width - w) / 2, (height - h) / 2, w, h)])
        return pages
    padding = parse_padding(options.padding)
    top, right, bottom, left = padding
    content_width, content_height = width - left - right, height - top - bottom
    if content_width <= 0 or content_height <= 0:
        raise ValueError("Padding leaves no room for cutouts on the chosen paper")
    sizes = [(w * POINTS_PER_PIXEL, h * POINTS_PER_PIXEL) for w, h in image_sizes]
    if options.fit_stretch:
        # Equalize printed area before fitting, regardless of the source pixel count.
        sizes = [(math.sqrt(w / h), math.sqrt(h / w)) for w, h in image_sizes]
    limit = options.max_per_page if options.mode == "custom" or options.fit_stretch else None
    if options.auto_resize or options.fit_stretch:
        pages = []
        group_size = limit or len(sizes)
        for start in range(0, len(sizes), group_size):
            indices = list(range(start, min(start + group_size, len(sizes))))
            low = 0.0
            high = min(
                min(content_width / sizes[i][0], content_height / sizes[i][1]) for i in indices
            )
            best = []
            for _ in range(24):
                _check_cancelled(cancelled)
                scale = (low + high) / 2
                scaled = [(w * scale, h * scale) for w, h in sizes]
                trial = _pack_page(indices, scaled, bounds, limit, padding, cancelled)
                if len(trial) == len(indices):
                    low, best = scale, trial
                else:
                    high = scale
            if not best:
                raise ValueError("Too many images to fit on a page; reduce the per-page limit")
            pages.append(best)
        return pages
    sizes = [
        (
            w * min(1, content_width / w, content_height / h),
            h * min(1, content_width / w, content_height / h),
        )
        for w, h in sizes
    ]
    remaining = list(range(len(sizes)))
    pages = []
    while remaining:
        _check_cancelled(cancelled)
        page = _pack_page(remaining, sizes, bounds, limit, padding, cancelled)
        if not page:
            raise ValueError("An image could not fit on the chosen paper")
        pages.append(page)
        placed = {item.index for item in page}
        remaining = [index for index in remaining if index not in placed]
    return pages


def export_pdf(
    paths,
    destination,
    options,
    load_document=Document.open,
    *,
    mode=PERSON_MODE,
    overwrite=False,
    progress=lambda message: None,
    progress_counts=lambda current, total, unit: None,
    cancelled=lambda: False,
):
    destination = Path(destination)
    if destination.exists() and not overwrite:
        raise FileExistsError("Confirm replacement before overwriting an existing PDF")
    sources, skipped = [], []
    cropped = options.mode != "uncropped"
    for index, path in enumerate(paths):
        _check_cancelled(cancelled)
        path = Path(path)
        if path.resolve() == destination.resolve():
            raise ValueError("Cannot export onto an original")
        progress(f"Preparing PDF {index + 1}/{len(paths)}: {path.name}")
        progress_counts(index + 1, len(paths), "photos")
        document = load_document(path)
        document.mode = mode
        processed = document.analyzed() or bool(document.current_edits().any())
        size = document.original_size
        if cropped:
            if not processed or not any(document.subject_selected()) or not document.alpha().any():
                skipped.append(f"{path.name}: no processed foreground with kept detection boxes")
                continue
            left, top, right, bottom = document.crop_box(size)
            size = right - left, bottom - top
        sources.append(
            _Source(
                document.path,
                document.signature,
                document.fingerprint,
                document.revision,
                size,
                processed,
            )
        )
    if not sources:
        raise ValueError(
            "No eligible images to export. Cropped modes need processed, kept subjects."
        )
    layout = options.page_layout()
    bounds = layout.paintRect(QPageLayout.Unit.Point).size()
    progress("Arranging PDF pages...")
    progress_counts(0, 0, "")
    pages = layout_pages(
        [source.size for source in sources], (bounds.width(), bounds.height()), options, cancelled
    )
    _check_cancelled(cancelled)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, suffix=".pdf", delete=False
        ) as stream:
            temporary = Path(stream.name)
        _write_pdf(
            temporary,
            sources,
            pages,
            layout,
            load_document,
            mode,
            cropped,
            progress,
            cancelled,
            progress_counts,
        )
        for source in sources:
            _check_cancelled(cancelled)
            if source_signature(source.path) != source.signature:
                raise ValueError(f"{source.path.name}: source changed while preparing PDF")
        _check_cancelled(cancelled)
        if overwrite:
            temporary.replace(destination)
        else:
            publish_no_replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return PdfResult(destination, len(pages), len(sources), skipped)


def _write_pdf(
    target,
    sources,
    pages,
    layout,
    load_document,
    mode,
    cropped,
    progress,
    cancelled,
    progress_counts,
):
    device = QFile(str(target))
    if not device.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(device.errorString())
    writer = QPdfWriter(device)
    painter = QPainter()
    try:
        writer.setResolution(300)
        writer.setTitle("Unframe Me cutouts")
        writer.setCreator("Unframe Me")
        if not writer.setPageLayout(layout):
            raise ValueError("Unsupported PDF page layout")
        if not painter.begin(writer):
            raise OSError("Could not start PDF export")
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.RenderHint.LosslessImageRendering)
        scale = writer.resolution() / 72
        painter.scale(scale, scale)
        for page_index, page in enumerate(pages):
            _check_cancelled(cancelled)
            if page_index and not writer.newPage():
                raise OSError("Could not write PDF page")
            painter.fillRect(
                layout.fullRect(QPageLayout.Unit.Point).translated(
                    -layout.paintRect(QPageLayout.Unit.Point).topLeft()
                ),
                Qt.GlobalColor.white,
            )
            progress(f"Writing PDF page {page_index + 1}/{len(pages)}")
            progress_counts(page_index + 1, len(pages), "pages")
            for item in page:
                _check_cancelled(cancelled)
                source = sources[item.index]
                document = load_document(source.path)
                document.mode = mode
                if (
                    document.signature != source.signature
                    or document.fingerprint != source.fingerprint
                    or document.revision != source.revision
                ):
                    raise ValueError(
                        f"{source.path.name}: image or edits changed during PDF export"
                    )
                image = export_image(
                    document, crop=cropped, original=not source.processed, allow_empty=not cropped
                )
                if image.size != source.size:
                    raise ValueError(f"{source.path.name}: image bounds changed during PDF export")
                rgba = image.tobytes()
                qimage = QImage(
                    rgba, image.width, image.height, image.width * 4, QImage.Format.Format_RGBA8888
                )
                painter.drawImage(QRectF(item.x, item.y, item.width, item.height), qimage)
    finally:
        finished = not painter.isActive() or painter.end()
        del painter
        del writer
        flushed = device.flush()
        error = device.errorString()
        device.close()
        if not finished or not flushed:
            raise OSError(f"Could not finish PDF export: {error}")
