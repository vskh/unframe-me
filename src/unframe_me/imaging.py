import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pi_heif import register_heif_opener
from PIL import Image, ImageDraw, ImageOps

from .inference import box_overlap, digest
from .publishing import publish_no_replace

register_heif_opener()

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
WORK_SIZE = 1280


def list_images(folder):
    return sorted(
        (
            path
            for path in Path(folder).iterdir()
            if path.is_file()
            and path.suffix.lower() in EXTENSIONS
            and not path.stem.endswith("_cutout")
        ),
        key=lambda path: (path.name.casefold(), path.name),
    )


def read_image(path):
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("Animated and multipage images are not supported")
        return ImageOps.exif_transpose(image).convert("RGBA")


def thumbnail(path):
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("Animated and multipage images are not supported")
        image.draft("RGB", (360, 360))
        image = ImageOps.exif_transpose(image).convert("RGBA")
    image.thumbnail((180, 130))
    return image


def source_signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


PERSON_MODE = "person"
HEAD_MODE = "head"
FACE_MODE = "face"


def match_selection(old_boxes, old_selected, new_boxes):
    """Carry keep/exclude choices over to re-detected subjects that overlap old ones."""
    selected = [True] * len(new_boxes)
    matches = sorted(
        (
            (box_overlap(old, new), old_index, new_index)
            for old_index, old in enumerate(old_boxes)
            for new_index, new in enumerate(new_boxes)
        ),
        reverse=True,
    )
    matched_old, matched_new = set(), set()
    for overlap, old_index, new_index in matches:
        if overlap < 0.5:
            break
        if old_index not in matched_old and new_index not in matched_new:
            selected[new_index] = old_selected[old_index]
            matched_old.add(old_index)
            matched_new.add(new_index)
    return selected


def face_boxes(faces):
    faces = np.asarray(faces, dtype=np.float64).reshape(-1, 15)
    return np.column_stack(
        (faces[:, 0], faces[:, 1], faces[:, 0] + faces[:, 2], faces[:, 1] + faces[:, 3])
    )


@dataclass
class Document:
    path: Path
    fingerprint: str
    signature: tuple
    rgba: np.ndarray
    original_size: tuple
    masks: np.ndarray
    boxes: np.ndarray
    faces: np.ndarray
    associations: list
    selected: list
    edits: np.ndarray
    detected: bool = False
    revision: int = 0
    undo: list = field(default_factory=list)
    stroke_before: np.ndarray | None = None
    face_masks: np.ndarray | None = None
    face_selected: list = field(default_factory=list)
    face_edits: np.ndarray | None = None
    faces_parsed: bool = False
    head_masks: np.ndarray | None = None
    head_selected: list = field(default_factory=list)
    head_edits: np.ndarray | None = None
    heads_parsed: bool = False
    mode: str = PERSON_MODE
    alpha_cache: tuple | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        height, width = self.edits.shape
        if self.face_masks is None:
            self.face_masks = np.empty((0, height, width), np.uint8)
        if self.face_edits is None:
            self.face_edits = np.zeros((height, width), np.int8)
        if self.head_masks is None:
            self.head_masks = np.empty((0, height, width), np.uint8)
        if self.head_edits is None:
            self.head_edits = np.zeros((height, width), np.int8)

    @classmethod
    def open(cls, path):
        path = Path(path).resolve()
        signature = source_signature(path)
        fingerprint = digest(path)
        image = read_image(path)
        if source_signature(path) != signature:
            raise ValueError("Source changed while opening")
        original_size = image.size
        image.thumbnail((WORK_SIZE, WORK_SIZE))
        rgba = np.array(image)
        height, width = rgba.shape[:2]
        return cls(
            path,
            fingerprint,
            signature,
            rgba,
            original_size,
            np.empty((0, height, width), np.uint8),
            np.empty((0, 4)),
            np.empty((0, 15)),
            [],
            [],
            np.zeros((height, width), np.int8),
        )

    @property
    def uses_parser(self):
        return self.mode in (FACE_MODE, HEAD_MODE)

    def subject_masks(self):
        if self.mode == HEAD_MODE:
            return self.head_masks
        return self.face_masks if self.mode == FACE_MODE else self.masks

    def subject_selected(self):
        if self.mode == HEAD_MODE:
            return self.head_selected
        return self.face_selected if self.mode == FACE_MODE else self.selected

    def subject_boxes(self):
        if not self.uses_parser:
            return self.boxes
        boxes = face_boxes(self.faces)
        if self.mode == HEAD_MODE:
            if not self.heads_parsed:
                return boxes[:0]
            # Extend the detector box to include hair and ears, never brush strokes.
            for box, mask in zip(boxes, self.head_masks, strict=True):
                bounds = Image.fromarray(mask > 115).getbbox()
                if bounds:
                    box[:2] = np.minimum(box[:2], bounds[:2])
                    box[2:] = np.maximum(box[2:], bounds[2:])
        return boxes

    def crop_box(self, size):
        boxes = np.asarray(
            [
                box
                for box, keep in zip(self.subject_boxes(), self.subject_selected(), strict=True)
                if keep
            ],
            dtype=np.float64,
        )
        if not boxes.size:
            raise ValueError(
                "No kept detection boxes; disable cropping or select a detected subject"
            )
        if not np.isfinite(boxes).all():
            raise ValueError("Invalid detection boxes; detect again before cropping")
        height, width = self.rgba.shape[:2]
        scale = np.array([size[0] / width, size[1] / height])
        lower = np.floor(boxes[:, :2].min(axis=0) * scale)
        upper = np.ceil(boxes[:, 2:].max(axis=0) * scale)
        lower = np.clip(lower, 0, size).astype(int)
        upper = np.clip(upper, 0, size).astype(int)
        if (upper <= lower).any():
            raise ValueError("Detection boxes are outside the image; detect again before cropping")
        return (*lower, *upper)

    def current_edits(self):
        if self.mode == HEAD_MODE:
            return self.head_edits
        return self.face_edits if self.mode == FACE_MODE else self.edits

    def analyzed(self):
        if self.mode == HEAD_MODE:
            return self.heads_parsed
        return self.faces_parsed if self.mode == FACE_MODE else self.detected

    def selection_alpha(self):
        masks, selected = self.subject_masks(), self.subject_selected()
        key = (masks, tuple(selected))
        cached = self.alpha_cache
        if cached is None or cached[0] is not key[0] or cached[1] != key[1]:
            kept = [mask for mask, keep in zip(masks, selected, strict=True) if keep]
            if kept:
                raw = np.maximum.reduce(kept).astype(np.int32)
                # Face parsing edges are softer than person masks, so they get a steeper ramp.
                low, span = (115, 75) if self.uses_parser else (80, 100)
                alpha = np.clip((raw - low) * 255 // span, 0, 255).astype(np.uint8)
            else:
                alpha = np.zeros(self.edits.shape, np.uint8)
            alpha.flags.writeable = False
            self.alpha_cache = cached = (*key, alpha)
        return cached[2]

    def alpha(self):
        alpha = self.selection_alpha().copy()
        edits = self.current_edits()
        if edits.any():
            alpha[edits < 0] = 0
            alpha[edits > 0] = 255
        return alpha

    def result(self):
        rgba = self.rgba.copy()
        alpha = self.alpha()
        if self.rgba[:, :, 3].min() == 255:
            rgba[:, :, 3] = alpha
        else:
            rgba[:, :, 3] = (rgba[:, :, 3].astype(np.uint16) * alpha // 255).astype(np.uint8)
        return rgba

    def toggle(self, index, value):
        self.subject_selected()[index] = bool(value)
        self.revision += 1

    def update_detection(self, masks, boxes, faces, associations, face_masks=None, head_masks=None):
        boxes = np.asarray(boxes).reshape(-1, 4)
        faces = np.asarray(faces, dtype=np.float32).reshape(-1, 15)
        self.selected = match_selection(self.boxes, self.selected, boxes)
        self.head_selected = match_selection(
            face_boxes(self.faces) if self.heads_parsed else [],
            self.head_selected,
            face_boxes(faces),
        )
        self.heads_parsed = head_masks is not None
        if head_masks is None:
            self.head_selected = []
            head_masks = np.empty((0, *self.edits.shape), np.uint8)
        self.head_masks = head_masks
        self.face_selected = match_selection(
            face_boxes(self.faces) if self.faces_parsed else [],
            self.face_selected,
            face_boxes(faces),
        )
        self.masks, self.boxes, self.faces = masks, boxes, faces
        self.associations = associations
        self.detected = True
        if face_masks is not None:
            self.face_masks = face_masks
            self.faces_parsed = True
        else:
            self.face_masks = np.empty((0, *self.edits.shape), np.uint8)
            self.face_selected = []
            self.faces_parsed = False
        self.revision += 1

    def begin_stroke(self):
        self.stroke_before = self.current_edits().copy()

    def brush(self, start, end, radius, restore):
        edits = self.current_edits()
        layer = Image.new("L", (edits.shape[1], edits.shape[0]))
        draw = ImageDraw.Draw(layer)
        draw.line([start, end], fill=255, width=max(1, int(radius * 2)))
        for x, y in (start, end):
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
        edits[np.array(layer) > 0] = 1 if restore else -1

    def end_stroke(self):
        if self.stroke_before is None:
            return
        changed = np.argwhere(self.stroke_before != self.current_edits())
        if changed.size:
            y0, x0 = changed.min(axis=0)
            y1, x1 = changed.max(axis=0) + 1
            patch = self.stroke_before[y0:y1, x0:x1].copy()
            self.undo.append((self.mode, int(y0), int(x0), patch))
            self.undo = self.undo[-40:]
            while sum(entry[3].nbytes for entry in self.undo) > 32 * 1024**2:
                self.undo.pop(0)
            self.revision += 1
        self.stroke_before = None

    def undo_stroke(self):
        for position in range(len(self.undo) - 1, -1, -1):
            mode, y, x, patch = self.undo[position]
            if mode == self.mode:
                del self.undo[position]
                self.current_edits()[y : y + patch.shape[0], x : x + patch.shape[1]] = patch
                self.revision += 1
                return

    def reset_edits(self):
        self.begin_stroke()
        self.current_edits().fill(0)
        self.end_stroke()


def export_image(document, *, crop=False, original=False, allow_empty=False):
    if source_signature(document.path) != document.signature or (
        digest(document.path) != document.fingerprint
    ):
        raise ValueError("Source changed since it was opened; reload before exporting")
    alpha = None if original else document.alpha()
    if alpha is not None and not allow_empty and not alpha.any():
        raise ValueError("Empty mask; select people or restore foreground before exporting")
    image = read_image(document.path)
    if (
        image.size != document.original_size
        or source_signature(document.path) != document.signature
    ):
        raise ValueError("Source changed while preparing export")
    if original:
        return image
    mask = Image.fromarray(alpha).resize(image.size, Image.Resampling.LANCZOS)
    rgba = np.array(image)
    rgba[:, :, 3] = (rgba[:, :, 3].astype(np.uint16) * np.array(mask) // 255).astype(np.uint8)
    rgba[rgba[:, :, 3] == 0, :3] = 0
    image = Image.fromarray(rgba)
    if crop:
        image = image.crop(document.crop_box(image.size))
    return image


def export_png(document, destination, *, crop=False):
    destination = Path(destination)
    image = export_image(document, crop=crop)
    kind = f"_{document.mode}" if document.uses_parser else ""
    base = f"{document.path.stem}_{document.path.suffix[1:].lower()}{kind}_cutout"
    target = destination / f"{base}.png"
    temporary = None
    try:
        destination.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=destination, suffix=".png", delete=False) as stream:
            temporary = Path(stream.name)
        image.save(temporary, format="PNG")
        if source_signature(document.path) != document.signature:
            raise ValueError("Source changed while preparing export")
        counter = 1
        while True:
            if target.resolve() == document.path:
                raise ValueError("Cannot export onto an original")
            try:
                publish_no_replace(temporary, target)
                break
            except FileExistsError:
                target = destination / f"{base}_{counter}_cutout.png"
                counter += 1
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target
