"""Exercise frozen dependencies and, optionally, separately provisioned models."""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from PySide6.QtWidgets import QApplication, QWidget
from torchvision.ops import nms

from unframe_me.imaging import Document, export_png, read_image
from unframe_me.inference import Engine


def smoke_test():
    application = QApplication([])
    widget = QWidget()
    widget.resize(80, 60)
    widget.show()
    application.processEvents()
    if widget.grab().isNull():
        raise RuntimeError("Qt could not render a widget")
    indices = nms(torch.tensor([[0.0, 0.0, 2.0, 2.0]]), torch.tensor([1.0]), 0.5)
    if indices.tolist() != [0] or Engine().parser is not None:
        raise RuntimeError("Inference dependencies failed their smoke check")
    if cv2.cvtColor(np.zeros((2, 2, 3), np.uint8), cv2.COLOR_RGB2BGR).shape != (2, 2, 3):
        raise RuntimeError("OpenCV failed its smoke check")
    heic = Document.open(Path(__file__).with_name("rotated.heic"))
    if heic.original_size != (64, 96) or heic.rgba[16, 32, 0] < 240 or heic.rgba[80, 32, 2] < 240:
        raise RuntimeError("HEIC decoding or orientation failed its smoke check")
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "photo.png"
        Image.new("RGBA", (80, 60), (255, 0, 0, 255)).save(source)
        document = Document.open(source)
        document.begin_stroke()
        document.brush((20, 20), (20, 20), 5, True)
        document.end_stroke()
        output = export_png(document, Path(directory) / "output")
        result = np.array(read_image(output))
        if result[20, 20, 3] != 255 or result[0, 0, 3] != 0:
            raise RuntimeError("Image export failed its smoke check")
    widget.close()
    application.processEvents()
    print("Unframe Me smoke check passed (Qt, PyTorch, torchvision, OpenCV, HEIC, PNG export).")


def inference_smoke_test():
    """Run all three verified models on synthetic input."""
    engine = Engine()
    rgb = np.full((256, 256, 3), 127, dtype=np.uint8)
    masks, boxes, faces, associations, device = engine.detect(rgb)
    if masks.shape[1:] != rgb.shape[:2] or len(masks) != len(boxes):
        raise RuntimeError("Person detection produced invalid output")
    if len(faces) != len(associations) or device != "cpu":
        raise RuntimeError("Face detection produced invalid output")
    face = np.array(
        [[64, 64, 128, 128, 100, 110, 150, 110, 125, 130, 105, 155, 145, 155, 0.99]],
        dtype=np.float32,
    )
    face_masks, head_masks = engine.face_and_head_masks(rgb, face)
    if face_masks.shape != (1, *rgb.shape[:2]) or head_masks.shape != face_masks.shape:
        raise RuntimeError("Face parsing produced invalid output")
    print("Unframe Me inference smoke check passed (person detection, faces, face parsing).")
