"""Explicit model setup and local-only person/face inference."""

import hashlib
import io
import os
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .paths import data_directory

PERSON_FILE = "maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth"
PERSON_SHA256 = "bf2d0c1efbc936eeee2bc95a48e80ebc86b891f61b0106485937fc29f9315fc0"
FACE_FILE = "face_detection_yunet_2023mar.onnx"
PARSER_FILE = "face_parsing_resnet18.onnx"
# CelebAMask-HQ labels kept in face-only mode: skin, brows, eyes, glasses, nose, mouth, lips.
# Hair, hat, ears, earrings, neck, necklace and clothes are excluded.
FACE_CLASSES = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)
HEAD_EXTRAS = (7, 8, 17)  # Both ears and hair.
PARSER_SIZE = 512
PARSER_CROP = 1.8
MODEL_SPECS = (
    (
        PERSON_FILE,
        f"https://download.pytorch.org/models/{PERSON_FILE}",
        PERSON_SHA256,
    ),
    (
        FACE_FILE,
        f"https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
        f"face_detection_yunet/{FACE_FILE}",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    (
        PARSER_FILE,
        "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx",
        "0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f",
    ),
)


def model_directory():
    return Path(os.environ.get("UNFRAME_ME_MODELS", data_directory() / "models"))


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def verify_models(directory=None):
    directory = directory or model_directory()
    for filename, _, checksum in MODEL_SPECS:
        path = directory / filename
        if not path.is_file() or digest(path) != checksum:
            raise RuntimeError(f"Missing or invalid model: {filename}. Use Set up models first.")


def load_person_weights(path):
    """Hash the exact bytes loaded, including with older Intel macOS PyTorch."""
    import torch

    weights = Path(path).read_bytes()
    if hashlib.sha256(weights).hexdigest() != PERSON_SHA256:
        raise RuntimeError(f"Missing or invalid model: {PERSON_FILE}. Use Set up models first.")
    return torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)


def provision_models(progress=lambda message: None, cancelled=lambda: False):
    directory = model_directory()
    directory.mkdir(parents=True, exist_ok=True)
    for filename, url, checksum in MODEL_SPECS:
        if cancelled():
            raise InterruptedError("Model setup cancelled")
        target = directory / filename
        if target.exists() and digest(target) == checksum:
            progress(f"Verified {filename}")
            continue
        temporary = None
        try:
            with (
                urllib.request.urlopen(url, timeout=60) as response,
                tempfile.NamedTemporaryFile(
                    dir=directory, suffix=".download", delete=False
                ) as stream,
            ):
                temporary = Path(stream.name)
                total = int(response.headers.get("Content-Length", 0))
                received = 0
                while chunk := response.read(1024 * 1024):
                    if cancelled():
                        raise InterruptedError("Model setup cancelled")
                    stream.write(chunk)
                    received += len(chunk)
                    progress(f"{filename}: {received // 1024**2} / {total // 1024**2} MiB")
            if cancelled():
                raise InterruptedError("Model setup cancelled")
            if digest(temporary) != checksum:
                raise RuntimeError(f"Checksum mismatch for {filename}")
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return directory


def associate_faces(faces, boxes, masks):
    associations = []
    for face in faces:
        x, y, w, h = face[:4]
        cx, cy = int(x + w / 2), int(y + h / 2)
        candidates = []
        for index, box in enumerate(boxes):
            bx, by, ex, ey = box
            if bx <= cx <= ex and by <= cy <= ey:
                left, top = max(0, int(x)), max(0, int(y))
                right, bottom = min(masks.shape[2], int(x + w)), min(masks.shape[1], int(y + h))
                region = masks[index, top:bottom, left:right]
                overlap = float(np.mean(region > 100)) if region.size else 0
                if overlap > 0.25:
                    candidates.append((overlap, index))
        candidates.sort(reverse=True)
        if not candidates or (len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 0.15):
            associations.append(None)
        else:
            associations.append(candidates[0][1])
    return associations


def box_overlap(first, second):
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = first_area + second_area - intersection
    return float(intersection / union) if union else 0


def detect_faces(detector, rgb):
    height, width = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    sizes = []
    detections = []
    for limit in (max(height, width), 640, 320):
        ratio = min(1, limit / max(height, width))
        size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
        if size in sizes:
            continue
        sizes.append(size)
        image = (
            bgr if size == (width, height) else cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
        )
        detector.setInputSize(size)
        _, faces = detector.detect(image)
        if faces is not None:
            faces = faces.copy()
            faces[:, :14:2] *= width / size[0]
            faces[:, 1:14:2] *= height / size[1]
            detections.append(faces)
    if not detections:
        return np.empty((0, 15), np.float32)
    faces = np.concatenate(detections)
    keep = cv2.dnn.NMSBoxes(faces[:, :4].tolist(), faces[:, 14].tolist(), 0.75, 0.3)
    return faces[np.asarray(keep, dtype=int).reshape(-1)]


def face_alignment(face):
    """Affine transform mapping an upright, centered face into the parser input square."""
    right_eye, left_eye = face[4:6], face[6:8]
    angle = float(np.degrees(np.arctan2(left_eye[1] - right_eye[1], left_eye[0] - right_eye[0])))
    center = (float(face[0] + face[2] / 2), float(face[1] + face[3] / 2))
    scale = PARSER_SIZE / (max(float(face[2]), float(face[3]), 1.0) * PARSER_CROP)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    matrix[:, 2] += PARSER_SIZE / 2 - np.array(center)
    return matrix


def face_prior():
    """Soft ellipse around the detected face box; trims hands or shoulders touching the face."""
    radius = PARSER_SIZE / PARSER_CROP / 2
    y, x = np.mgrid[:PARSER_SIZE, :PARSER_SIZE].astype(np.float32) + 0.5 - PARSER_SIZE / 2
    distance = np.sqrt((x / (radius * 1.2)) ** 2 + (y / (radius * 1.3)) ** 2)
    return np.clip((1.12 - distance) / 0.12, 0, 1)


FACE_PRIOR = face_prior()


def central_component(labels):
    """Ignore disconnected subjects near the edges of the aligned crop."""
    labels = labels.astype(np.uint8)
    _, components = cv2.connectedComponents(labels)
    low, high = PARSER_SIZE * 2 // 5, PARSER_SIZE * 3 // 5
    central = np.unique(components[low:high, low:high])
    keep = np.isin(components, central[central > 0]).astype(np.uint8)
    return cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))


def smooth_head_contour(head, labels):
    """Smooth skin in the fixed-size parser crop, protecting hair and ear detail."""
    skin = (labels == 1).astype(np.uint8)
    detail = np.isin(labels, HEAD_EXTRAS).astype(np.uint8)
    neighborhood = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    weight = cv2.dilate(skin, neighborhood) * (1 - cv2.dilate(detail, neighborhood))
    weight = cv2.GaussianBlur(weight.astype(np.float32), (9, 9), 2)
    # Average the silhouette rather than the photo, then narrow the transition
    # around the midpoint of the head alpha ramp (115..190 out of 255).
    silhouette = (head > 0.6).astype(np.float32)
    smooth = cv2.GaussianBlur(silhouette, (0, 0), 6)
    refined = np.clip((smooth - 0.5) * 3 + 0.6, 0, 1)
    return head + weight * (refined - head)


def face_and_head_probabilities(logits):
    """Share one parser pass, but only constrain the face to the inner ellipse."""
    logits = logits - logits.max(axis=0, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=0, keepdims=True)
    labels = logits.argmax(axis=0)
    face = probabilities[list(FACE_CLASSES)].sum(axis=0)
    head = face + probabilities[list(HEAD_EXTRAS)].sum(axis=0)
    facial = np.isin(labels, FACE_CLASSES)
    face = face * central_component(facial) * FACE_PRIOR
    head *= central_component(facial | np.isin(labels, HEAD_EXTRAS))
    return face, smooth_head_contour(head, labels)


class Engine:
    def __init__(self):
        self.model = None
        self.face = None
        self.device = "cpu"
        self.cuda_usable = None
        self.parser = None

    def load(self, requested="cpu"):
        import torch
        from torchvision.models.detection import (
            MaskRCNN_ResNet50_FPN_Weights,
            maskrcnn_resnet50_fpn,
        )

        device = (
            "cuda"
            if requested == "cuda" and self.cuda_usable is not False and torch.cuda.is_available()
            else "cpu"
        )
        if self.model is not None and device == self.device:
            return
        verify_models()
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        model = maskrcnn_resnet50_fpn(
            weights=None,
            weights_backbone=None,
            min_size=640,
            max_size=960,
        )
        model.load_state_dict(load_person_weights(model_directory() / PERSON_FILE))
        model.eval()
        if device == "cuda":
            try:
                model.to(device)
                with torch.inference_mode():
                    model([torch.zeros(3, 128, 128, device=device)])
            except RuntimeError:
                self.cuda_usable = False
                device = "cpu"
                model.to(device)
        face = cv2.FaceDetectorYN.create(
            str(model_directory() / FACE_FILE), "", (320, 320), 0.75, 0.3, 5000
        )
        self.model, self.device, self.face = model, device, face
        self.person_class = MaskRCNN_ResNet50_FPN_Weights.DEFAULT.meta["categories"].index("person")

    def detect(self, rgb, requested="cpu"):
        import torch

        self.load(requested)
        tensor = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div_(255)
        with torch.inference_mode():
            prediction = self.model([tensor.to(self.device)])[0]
        keep = (prediction["labels"] == self.person_class) & (prediction["scores"] >= 0.5)
        masks = (prediction["masks"][keep, 0].detach().cpu().numpy() * 255).round().astype(np.uint8)
        boxes = prediction["boxes"][keep].detach().cpu().numpy()
        faces = detect_faces(self.face, rgb)
        return masks, boxes, faces, associate_faces(faces, boxes, masks), self.device

    def face_and_head_masks(self, rgb, faces):
        height, width = rgb.shape[:2]
        face_masks = np.zeros((len(faces), height, width), np.uint8)
        head_masks = np.zeros_like(face_masks)
        if not len(faces):
            return face_masks, head_masks
        if self.parser is None:
            verify_models()
            self.parser = cv2.dnn.readNetFromONNX(str(model_directory() / PARSER_FILE))
        mean = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
        std = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)
        rgb = np.ascontiguousarray(rgb)
        for index, face in enumerate(faces):
            matrix = face_alignment(face)
            crop = cv2.warpAffine(
                rgb,
                matrix,
                (PARSER_SIZE, PARSER_SIZE),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(124, 116, 104),
            )
            self.parser.setInput((cv2.dnn.blobFromImage(crop, 1 / 255) - mean) / std)
            probabilities = face_and_head_probabilities(self.parser.forward()[0])
            masks = cv2.warpAffine(
                np.round(np.stack(probabilities, axis=-1) * 255).astype(np.uint8),
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            face_masks[index], head_masks[index] = masks[:, :, 0], masks[:, :, 1]
        return face_masks, head_masks
