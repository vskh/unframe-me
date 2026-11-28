"""Exercise frozen native dependencies and image export without model downloads."""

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
    print("Unframe Me smoke check passed (Qt, PyTorch, torchvision, OpenCV, PNG export).")
