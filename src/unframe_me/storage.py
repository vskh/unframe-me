import json
import sqlite3
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .inference import data_directory


class Store:
    def __init__(self, directory=None):
        self.directory = Path(directory or data_directory())
        self.directory.mkdir(parents=True, exist_ok=True)
        with self.connect() as database:
            database.execute(
                "CREATE TABLE IF NOT EXISTS edits "
                "(path TEXT PRIMARY KEY, fingerprint TEXT, artifact TEXT, metadata TEXT)"
            )

        self.writer = ThreadPoolExecutor(1, thread_name_prefix="unframe-me-store")
        self.pending = {}
        self.lock = threading.Lock()

    def connect(self):
        return sqlite3.connect(self.directory / "edits.sqlite3")

    def save(self, document):
        self.save_async(document).result()

    def save_async(self, document):
        """Snapshot the document now; write it later on a single ordered writer thread."""
        snapshot = (
            str(document.path),
            document.fingerprint,
            json.dumps(
                {
                    "schema": 3,
                    "head_selected": list(document.head_selected),
                    "heads_parsed": document.heads_parsed,
                    "selected": list(document.selected),
                    "face_selected": list(document.face_selected),
                    "faces_parsed": document.faces_parsed,
                    "associations": list(document.associations),
                    "detected": document.detected,
                    "revision": document.revision,
                }
            ),
            {
                "masks": document.masks,
                "boxes": document.boxes,
                "faces": document.faces,
                "edits": document.edits.copy(),
                "face_masks": document.face_masks,
                "face_edits": document.face_edits.copy(),
                "head_masks": document.head_masks,
                "head_edits": document.head_edits.copy(),
            },
        )
        with self.lock:
            future = self.writer.submit(self._write, *snapshot)
            self.pending[snapshot[0]] = future
        future.add_done_callback(lambda done, path=snapshot[0]: self._settled(path, done))
        return future

    def _settled(self, path, future):
        with self.lock:
            if self.pending.get(path) is future:
                del self.pending[path]

    def flush(self):
        """Wait for queued writes; callers handle failures through each save's future."""
        self.writer.submit(lambda: None).result()

    def _write(self, path, fingerprint, metadata, arrays):
        artifact = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=self.directory, suffix=".npz", delete=False
            ) as stream:
                artifact = Path(stream.name)
                np.savez_compressed(stream, **arrays)
            with self.connect() as database:
                database.execute("BEGIN IMMEDIATE")
                previous = database.execute(
                    "SELECT artifact FROM edits WHERE path=?", (path,)
                ).fetchone()
                database.execute(
                    "INSERT OR REPLACE INTO edits VALUES (?,?,?,?)",
                    (path, fingerprint, artifact.name, metadata),
                )
        except BaseException:
            if artifact is not None:
                with suppress(OSError):
                    artifact.unlink(missing_ok=True)
            raise
        if previous:
            with suppress(OSError):
                (self.directory / previous[0]).unlink(missing_ok=True)

    def restore(self, document):
        with self.lock:
            pending = self.pending.get(str(document.path))
        if pending is not None:
            with suppress(Exception):
                pending.result()
        try:
            with self.connect() as database:
                # Keep writers from replacing/deleting this artifact until its arrays are loaded.
                database.execute("BEGIN IMMEDIATE")
                record = database.execute(
                    "SELECT fingerprint,artifact,metadata FROM edits WHERE path=?",
                    (str(document.path),),
                ).fetchone()
                if not record or record[0] != document.fingerprint:
                    return False
                metadata = json.loads(record[2])
                schema = metadata["schema"]
                if schema not in (1, 2, 3):
                    return False
                with np.load(self.directory / record[1], allow_pickle=False) as arrays:
                    masks, boxes, faces, edits = (
                        arrays[key] for key in ("masks", "boxes", "faces", "edits")
                    )
                    if schema >= 2:
                        face_masks, face_edits = arrays["face_masks"], arrays["face_edits"]
                    else:
                        face_masks = np.empty((0, *edits.shape), np.uint8)
                        face_edits = np.zeros(edits.shape, np.int8)
                    if schema >= 3:
                        head_masks, head_edits = arrays["head_masks"], arrays["head_edits"]
                        head_selected, heads_parsed = (
                            metadata["head_selected"],
                            metadata["heads_parsed"],
                        )
                    else:
                        head_masks = np.empty((0, *edits.shape), np.uint8)
                        head_edits = np.zeros(edits.shape, np.int8)
                        head_selected, heads_parsed = [], False
            face_selected = metadata.get("face_selected", [])
            faces_parsed = metadata.get("faces_parsed", False)
            selected = metadata["selected"]
            associations = metadata["associations"]
            detected = metadata["detected"]
            revision = metadata["revision"]
            if not (
                edits.shape == document.edits.shape
                and masks.shape == (len(selected), *edits.shape)
                and boxes.shape == (len(selected), 4)
                and faces.shape == (len(associations), 15)
                and face_edits.shape == edits.shape
                and face_masks.shape == (len(face_selected), *edits.shape)
                and (not faces_parsed or len(face_selected) == len(faces))
                and head_edits.shape == edits.shape
                and head_masks.shape == (len(head_selected), *edits.shape)
                and len(head_selected) == (len(faces) if heads_parsed else 0)
            ):
                return False
            document.masks, document.boxes, document.faces, document.edits = (
                masks,
                boxes,
                faces,
                edits,
            )
            document.selected, document.associations = selected, associations
            document.detected, document.revision = detected, revision
            document.face_masks, document.face_edits = face_masks, face_edits
            document.face_selected, document.faces_parsed = face_selected, faces_parsed
            document.head_masks, document.head_edits = head_masks, head_edits
            document.head_selected, document.heads_parsed = head_selected, heads_parsed
            document.alpha_cache = None
            return True
        except (OSError, ValueError, KeyError, TypeError, BadZipFile):
            return False
