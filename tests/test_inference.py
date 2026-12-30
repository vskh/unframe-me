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


def test_head_smooths_scalloped_skin_without_blurring_hair_or_ears():
    y, x = np.indices((128, 192))
    skin = y < 80 + 4 * np.cos(x * np.pi / 8)
    labels = skin.astype(np.uint8)
    labels[75:95, 20:23] = 17
    labels[75:90, 160:170] = 8
    mask = (labels != 0).astype(np.float32)
    result = inference.smooth_head_contour(mask, labels)
    jaw = result[:, 48:144]
    edge = (jaw > 0.6).sum(axis=0)
    assert np.ptp(edge) <= 2 and abs(edge.mean() - 80) < 1
    assert ((jaw > 0.45) & (jaw < 0.75)).sum(axis=0).max() <= 2
    np.testing.assert_array_equal(result[:, 19:24], mask[:, 19:24])
    np.testing.assert_array_equal(result[:, 160:170], mask[:, 160:170])


def test_head_keeps_scalp_hair_and_ears_but_not_neck_or_neighbor():
    class Parser:
        def setInput(self, blob):
            self.shape = blob.shape[-2:]

        def forward(self):
            logits = np.zeros((1, 19, *self.shape), np.float32)
            logits[0, 1, 80:360, 150:360] = 20
            logits[0, 17, 30:80, 150:360] = 20
            logits[0, 7, 210:290, 120:150] = 20
            logits[0, 8, 210:290, 360:390] = 20
            logits[0, 14, 360:430, 200:310] = 20
            logits[0, 17, 30:80, 410:460] = 20
            return logits

    engine = Engine()
    engine.parser = Parser()
    faces = np.zeros((1, 15), np.float32)
    faces[0, :4] = (114, 114, 284, 284)
    face, head = engine.face_and_head_masks(np.zeros((512, 512, 3), np.uint8), faces)
    for x, y in [(256, 50), (135, 245), (375, 245)]:
        assert head[0, y, x] == 255 and face[0, y, x] == 0
    assert head[0, 390, 256] == head[0, 50, 430] == 0
    assert face[0, 250, 256] == head[0, 250, 256] == 255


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
        face_masks, head_masks = engine.face_and_head_masks(document.rgba[:, :, :3], faces)
        x, y, width, height = faces[0][:4].astype(int)
        assert face_masks[0][y + height // 2, x + width // 2] > 200, filename
        if filename == "closeup_002.jpg":
            # Hair above this face box must stay excluded in face-only mode.
            assert face_masks[0][y - height // 4, x + width // 2] < 50
            assert head_masks[0][y - height // 4, x + width // 2] > 100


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
