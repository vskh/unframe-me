"""Opt-in real-model verification against a locally supplied portrait."""

import hashlib
import os
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from unframe_me import inference
from unframe_me.imaging import Document, export_png, read_image
from unframe_me.inference import Engine, detect_faces, load_person_weights
from unframe_me.storage import Store


def test_person_weights_are_verified_as_the_exact_bytes_loaded(tmp_path, monkeypatch):
    import torch

    path = tmp_path / "weights.pth"
    original = b"trusted weights"
    path.write_bytes(original)
    monkeypatch.setattr(inference, "PERSON_SHA256", hashlib.sha256(original).hexdigest())

    def load(stream, *, map_location, weights_only):
        path.write_bytes(b"replaced after verification")
        assert stream.read() == original
        assert map_location == "cpu" and weights_only
        return "loaded"

    monkeypatch.setattr(torch, "load", load)
    assert load_person_weights(path) == "loaded"
    with pytest.raises(RuntimeError, match="Missing or invalid model"):
        load_person_weights(path)


def test_face_detection_rescales_landmarks_and_merges_duplicate_faces():
    expected = np.array(
        [200, 100, 80, 120, 220, 135, 260, 135, 240, 165, 220, 190, 260, 190, 0.95],
        np.float32,
    )

    class Detector:
        def __init__(self):
            self.sizes = []

        def setInputSize(self, size):
            self.sizes.append(size)

        def detect(self, image):
            assert image.shape[:2] == self.sizes[-1][::-1]
            if len(self.sizes) == 1:
                return None, None
            face = expected.copy()
            face[:14] *= self.sizes[-1][0] / 960
            if len(self.sizes) == 2:
                face[14] = 0.9
            return None, face[None]

    detector = Detector()
    faces = detect_faces(detector, np.zeros((1280, 960, 3), np.uint8))
    assert detector.sizes == [(960, 1280), (480, 640), (240, 320)]
    assert faces.shape == (1, 15)
    np.testing.assert_allclose(faces[0], expected)


@pytest.mark.skipif(
    not os.environ.get("UNFRAME_ME_TEST_SAMPLES"),
    reason="Set UNFRAME_ME_TEST_SAMPLES to the existing local sample folder",
)
def test_real_model_recovers_closeup_people_and_faces(monkeypatch):
    def offline(*args, **kwargs):
        raise AssertionError("Inference must not access the network")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    engine = Engine()
    folder = Path(os.environ["UNFRAME_ME_TEST_SAMPLES"])
    for filename in ("closeup_002.jpg", "closeup_049.jpg"):
        document = Document.open(folder / filename)
        masks, boxes, faces, associations, _ = engine.detect(document.rgba[:, :, :3])
        assert len(masks) > 0, filename
        assert len(faces) > 0, filename
        assert any(person is not None for person in associations), filename
        face_masks = engine.face_masks(document.rgba[:, :, :3], faces)
        x, y, width, height = faces[0][:4].astype(int)
        assert face_masks[0][y + height // 2, x + width // 2] > 200, filename
        if filename == "closeup_002.jpg":
            # Hair above this face box must stay excluded in face-only mode.
            assert face_masks[0][y - height // 4, x + width // 2] < 50


@pytest.mark.skipif(
    not os.environ.get("UNFRAME_ME_TEST_IMAGE"),
    reason="Set UNFRAME_ME_TEST_IMAGE to a local single-person portrait with a visible face",
)
def test_offline_real_model_multi_person_edit_export(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise AssertionError("Inference must not access the network")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    portrait = read_image(Path(os.environ["UNFRAME_ME_TEST_IMAGE"])).convert("RGB")
    portrait.thumbnail((512, 512))
    pair = Image.new("RGB", (portrait.width * 2, portrait.height))
    pair.paste(portrait, (0, 0))
    pair.paste(portrait, (portrait.width, 0))
    source = tmp_path / "pair.png"
    pair.save(source)
    document = Document.open(source)
    engine = Engine()
    masks, boxes, faces, associations, device = engine.detect(document.rgba[:, :, :3])
    assert device == "cpu"
    assert len(masks) == 2
    assert len(faces) == 2
    assert set(associations) == {0, 1}
    document.masks, document.boxes, document.faces = masks, boxes, faces
    document.associations = associations
    document.selected = [True, True]
    document.detected = True
    excluded = int(np.argmax(boxes[:, 0]))
    document.toggle(excluded, False)
    mask = document.alpha()
    assert mask[:, : portrait.width].sum() > 0
    assert mask[:, portrait.width :].sum() < mask[:, : portrait.width].sum() / 10
    document.begin_stroke()
    document.brush((10, 10), (10, 10), 4, True)
    document.end_stroke()
    store = Store(tmp_path / "state")
    store.save(document)
    restored = Document.open(source)
    assert store.restore(restored)
    output = export_png(restored, tmp_path / "output")
    result = np.array(read_image(output))
    assert result[10, 10, 3] == 255
    assert result[:, portrait.width :, 3].sum() < result[:, : portrait.width, 3].sum() / 10
