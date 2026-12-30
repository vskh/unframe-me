import errno
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from unframe_me.imaging import (
    FACE_MODE,
    HEAD_MODE,
    PERSON_MODE,
    Document,
    export_png,
    list_images,
    read_image,
    thumbnail,
)
from unframe_me.inference import associate_faces
from unframe_me.paths import data_directory
from unframe_me.storage import Store


@pytest.fixture
def document(tmp_path):
    path = tmp_path / "people.png"
    rgba = np.full((40, 60, 4), 255, np.uint8)
    rgba[0, :, 3] = 0
    rgba[1, :, 3] = 128
    Image.fromarray(rgba).save(path)
    doc = Document.open(path)
    doc.masks = np.zeros((2, 40, 60), np.uint8)
    doc.masks[0, :, :25] = 255
    doc.masks[1, :, 35:] = 255
    doc.selected = [True, True]
    doc.boxes = np.array([[0, 0, 25, 40], [35, 0, 60, 40]])
    doc.detected = True
    return doc


@pytest.mark.parametrize("suffix", [".HEIC", ".heif"])
def test_heic_orientation_through_export(tmp_path, suffix):
    source = Path(__file__).with_name("fixtures") / "rotated.heic"
    path = tmp_path / f"photo{suffix}"
    path.write_bytes(source.read_bytes())
    assert list_images(tmp_path) == [path]

    doc = Document.open(path)
    assert doc.original_size == (64, 96)
    assert doc.rgba[16, 32, 0] > 240  # Red above blue after clockwise rotation.
    assert doc.rgba[80, 32, 2] > 240
    np.testing.assert_array_equal(thumbnail(path), doc.rgba)
    doc.edits[:] = 1
    np.testing.assert_array_equal(read_image(export_png(doc, tmp_path)), doc.rgba)


def test_selection_and_source_alpha(document):
    document.toggle(1, False)
    result = document.result()
    assert result[20, 10, 3] == 255
    assert result[20, 50, 3] == 0
    assert result[0, 10, 3] == 0
    assert result[1, 10, 3] == 128


def test_redetection_preserves_matching_exclusions_and_brushes(document):
    document.toggle(1, False)
    document.begin_stroke()
    document.brush((30, 20), (30, 20), 3, True)
    document.end_stroke()
    boxes = np.array([[35, 0, 60, 40], [0, 0, 25, 40], [27, 10, 32, 15]])
    masks = np.concatenate((document.masks[::-1], np.zeros((1, 40, 60), np.uint8)))
    document.update_detection(masks, boxes, np.empty((0, 15)), [])
    assert document.selected == [False, True, True]
    assert document.edits[20, 30] == 1
    assert document.alpha()[20, 50] == 0


def test_brush_restore_erase_and_undo(document):
    document.begin_stroke()
    document.brush((50, 20), (50, 20), 4, False)
    document.end_stroke()
    assert document.alpha()[20, 50] == 0
    document.undo_stroke()
    assert document.alpha()[20, 50] == 255
    document.selected = [False, False]
    document.begin_stroke()
    document.brush((30, 20), (30, 20), 4, True)
    document.end_stroke()
    assert document.alpha()[20, 30] == 255


def test_export_collisions_and_original_protection(document, tmp_path):
    before = document.path.read_bytes()
    outputs = [export_png(document, tmp_path) for _ in range(2)]
    assert outputs[0] != outputs[1]
    assert document.path.read_bytes() == before
    assert read_image(outputs[0]).size == document.original_size
    assert np.array(read_image(outputs[0]))[20, 30, 3] == 0
    assert list_images(tmp_path) == [document.path]


def test_export_discards_hidden_rgb_without_changing_source(document, tmp_path):
    before = document.path.read_bytes()
    document.toggle(1, False)
    result = np.array(read_image(export_png(document, tmp_path / "output")))
    assert not result[result[:, :, 3] == 0, :3].any()
    np.testing.assert_array_equal(result[20, 10], [255, 255, 255, 255])
    np.testing.assert_array_equal(result[1, 10], [255, 255, 255, 128])
    assert document.path.read_bytes() == before
    assert document.rgba[20, 50, :3].tolist() == [255, 255, 255]


def test_export_without_hardlinks_preserves_existing_files(document, tmp_path, monkeypatch):
    def unsupported_link(*args):
        raise OSError(errno.EOPNOTSUPP, "Hard links are not supported")

    monkeypatch.setattr(os, "link", unsupported_link)
    existing = tmp_path / "people_png_cutout.png"
    existing.write_bytes(b"existing output")
    outputs = [export_png(document, tmp_path) for _ in range(2)]
    assert len(set(outputs)) == 2
    assert existing.read_bytes() == b"existing output"
    for output in outputs:
        assert np.array(read_image(output))[20, 10, 3] == 255
    assert not list(tmp_path.glob("tmp*.png"))


def test_empty_and_changed_source_are_not_exported(document, tmp_path):
    document.selected = [False, False]
    with pytest.raises(ValueError, match="Empty mask"):
        export_png(document, tmp_path)
    Image.new("RGB", (60, 40), "red").save(document.path)
    with pytest.raises(ValueError, match="Source changed"):
        export_png(document, tmp_path)


def test_persistence_and_source_invalidation(document, tmp_path):
    store = Store(tmp_path / "state")
    document.toggle(1, False)
    document.begin_stroke()
    document.brush((30, 20), (30, 20), 3, True)
    document.end_stroke()
    store.save(document)
    loaded = Document.open(document.path)
    assert store.restore(loaded)
    assert loaded.selected == [True, False]
    np.testing.assert_array_equal(loaded.alpha(), document.alpha())
    Image.new("RGB", (60, 40), "blue").save(document.path)
    assert not store.restore(Document.open(document.path))


def test_restore_keeps_artifact_alive_during_concurrent_save(document, tmp_path, monkeypatch):
    store = Store(tmp_path / "state")
    other = Store(store.directory)
    store.save(document)
    revised = Document.open(document.path)
    assert other.restore(revised)
    revised.toggle(1, False)
    real_load = np.load
    writes = []

    def load_while_saving(*args, **kwargs):
        if not writes:
            writes.append(other.save_async(revised))
            try:
                writes[0].result(timeout=0.2)
            except TimeoutError:
                pass
        return real_load(*args, **kwargs)

    monkeypatch.setattr(np, "load", load_while_saving)
    loaded = Document.open(document.path)
    assert store.restore(loaded)
    assert loaded.selected == [True, True]
    writes[0].result(timeout=5)
    assert store.restore(loaded)
    assert loaded.selected == [True, False]


def test_face_mode_keeps_its_own_selection_and_edits(document, tmp_path):
    faces = np.zeros((1, 15), np.float32)
    faces[0, :4] = (5, 5, 15, 20)
    face_masks = np.zeros((1, 40, 60), np.uint8)
    face_masks[0, 8:22, 8:18] = 255
    document.update_detection(document.masks, document.boxes, faces, [0], face_masks)
    document.mode = FACE_MODE
    assert document.alpha()[15, 12] == 255
    assert document.alpha()[30, 12] == 0
    document.begin_stroke()
    document.brush((12, 30), (12, 30), 2, True)
    document.end_stroke()
    document.toggle(0, False)
    assert document.alpha()[15, 12] == 0
    assert document.alpha()[30, 12] == 255
    document.mode = PERSON_MODE
    assert document.selected == [True, True]
    assert not document.edits.any()
    document.undo_stroke()
    document.mode = FACE_MODE
    assert document.alpha()[30, 12] == 255
    assert export_png(document, tmp_path).name == "people_png_face_cutout.png"
    store = Store(tmp_path / "state")
    store.save(document)
    loaded = Document.open(document.path)
    assert store.restore(loaded)
    loaded.mode = FACE_MODE
    assert loaded.faces_parsed and loaded.face_selected == [False]
    np.testing.assert_array_equal(loaded.alpha(), document.alpha())


def test_head_crop_and_edits_survive_redetection_and_reload(document, tmp_path):
    faces = np.zeros((1, 15), np.float32)
    faces[0, :4] = (8, 8, 12, 16)
    head = np.zeros((1, 40, 60), np.uint8)
    head[0, 2:24, 4:23] = 255
    document.mode = HEAD_MODE
    document.update_detection(document.masks, document.boxes, faces, [0], head, head)
    document.toggle(0, False)
    document.update_detection(document.masks, document.boxes, faces, [0], head, head)
    assert not document.alpha().any()
    assert document.face_selected == [True]
    document.toggle(0, True)
    document.begin_stroke()
    document.brush((12, 12), (12, 12), 2, False)
    document.end_stroke()
    store = Store(tmp_path / "state")
    store.save(document)
    loaded = Document.open(document.path)
    assert store.restore(loaded)
    loaded.mode = HEAD_MODE
    assert loaded.analyzed() and not loaded.face_edits.any()
    path = export_png(loaded, tmp_path, crop=True)
    assert path.name == "people_png_head_cutout.png"
    image = read_image(path)
    assert image.size == (19, 22)
    assert image.getpixel((0, 0))[3] == 255 and image.getpixel((8, 10))[3] == 0


def test_legacy_face_edits_open_without_inventing_heads(document, tmp_path):
    store = Store(tmp_path / "state")
    document.face_edits[10, 10] = 1
    store.save(document)
    with store.connect() as database:
        metadata = json.loads(database.execute("SELECT metadata FROM edits").fetchone()[0])
        metadata["schema"] = 2
        del metadata["head_selected"], metadata["heads_parsed"]
        database.execute("UPDATE edits SET metadata=?", (json.dumps(metadata),))
    loaded = Document.open(document.path)
    assert store.restore(loaded)
    assert loaded.face_edits[10, 10] == 1
    loaded.mode = HEAD_MODE
    assert not loaded.analyzed() and not loaded.alpha().any()


def test_incomplete_edit_artifact_does_not_change_open_document(document, tmp_path):
    store = Store(tmp_path / "state")
    store.save(document)
    artifact = next(store.directory.glob("*.npz"))
    np.savez(artifact, edits=document.edits, masks=document.masks, boxes=document.boxes)
    loaded = Document.open(document.path)
    assert not store.restore(loaded)
    assert not len(loaded.masks)
    assert not loaded.detected


def test_face_association_does_not_guess_ambiguous_people():
    masks = np.full((2, 20, 20), 255, np.uint8)
    faces = np.array([[4, 4, 8, 8], [30, 30, 5, 5]])
    boxes = [[0, 0, 20, 20], [0, 0, 20, 20]]
    assert associate_faces(faces, boxes, masks) == [None, None]
    masks[1] = 0
    assert associate_faces(faces, boxes, masks) == [0, None]


def test_orientation_and_multipage(tmp_path):
    path = tmp_path / "rotated.jpg"
    image = Image.new("RGB", (10, 20))
    exif = Image.Exif()
    exif[274] = 6
    image.save(path, exif=exif)
    assert Document.open(path).original_size == (20, 10)
    frames = tmp_path / "frames.tiff"
    image.save(frames, save_all=True, append_images=[image])
    with pytest.raises(ValueError, match="multipage"):
        read_image(frames)


def test_export_uses_original_resolution(tmp_path):
    source = tmp_path / "large.png"
    Image.new("RGBA", (1600, 800), (200, 100, 50, 255)).save(source)
    doc = Document.open(source)
    assert doc.rgba.shape[1] < 1600
    doc.begin_stroke()
    doc.brush((600, 300), (600, 300), 50, True)
    doc.end_stroke()
    output = export_png(doc, tmp_path)
    assert read_image(output).size == (1600, 800)


@pytest.mark.parametrize("mode", [PERSON_MODE, FACE_MODE])
@pytest.mark.parametrize("selected", [[True, False], [True, True]])
def test_crop_exports_use_combined_kept_detection_boxes(document, tmp_path, mode, selected):
    document.boxes = np.array([[5.2, 4.8, 24.1, 30.2], [36.5, 10.1, 55.8, 35.6]])
    document.faces = np.zeros((2, 15), np.float32)
    document.faces[:, :4] = ((8.2, 6.8, 10, 12), (40.5, 12.1, 9, 10))
    document.face_masks = document.masks.copy()
    document.selected = selected.copy()
    document.face_selected = selected.copy()
    document.mode = mode
    before = document.path.read_bytes()
    full = read_image(export_png(document, tmp_path / "full"))
    cropped = read_image(export_png(document, tmp_path / "cropped", crop=True))
    if mode == PERSON_MODE:
        bounds = (5, 4, 56, 36) if selected[1] else (5, 4, 25, 31)
    else:
        bounds = (8, 6, 50, 23) if selected[1] else (8, 6, 19, 19)
    np.testing.assert_array_equal(np.array(cropped), np.array(full.crop(bounds)))
    assert document.path.read_bytes() == before
    assert document.rgba.shape == (40, 60, 4)


def test_crop_scales_outwards_to_original_resolution_and_clamps(tmp_path):
    source = tmp_path / "large.png"
    Image.new("RGB", (1600, 1000), "red").save(source)
    doc = Document.open(source)
    assert doc.rgba.shape[:2] == (800, 1280)
    doc.boxes = np.array([[-2.2, 10.2, 1270.1, 810.5]])
    doc.masks = np.full((1, 800, 1280), 255, np.uint8)
    doc.selected = [True]
    output = read_image(export_png(doc, tmp_path / "out", crop=True))
    assert output.size == (1588, 988)
    assert output.getpixel((1587, 987)) == (255, 0, 0, 255)


def test_crop_requires_a_kept_detection_box_even_with_restored_foreground(document, tmp_path):
    document.selected = [False, False]
    document.edits[20, 30] = 1
    destination = tmp_path / "out"
    with pytest.raises(ValueError, match="No kept detection boxes"):
        export_png(document, destination, crop=True)
    assert not destination.exists()
    assert read_image(export_png(document, destination)).size == document.original_size


@pytest.mark.parametrize("box", [[80, 50, 90, 60], [0, 0, np.nan, 40]])
def test_crop_rejects_invalid_detection_bounds(document, tmp_path, box):
    document.boxes = np.array([box, [35, 0, 60, 40]])
    document.selected = [True, False]
    with pytest.raises(ValueError, match="detect again"):
        export_png(document, tmp_path / "out", crop=True)
    assert not (tmp_path / "out").exists()


def test_legacy_bg_remover_data_is_migrated(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    (tmp_path / "bg-remover" / "models").mkdir(parents=True)
    assert data_directory() == tmp_path / "unframe-me"
    assert (tmp_path / "unframe-me" / "models").is_dir()
    assert not (tmp_path / "bg-remover").exists()
