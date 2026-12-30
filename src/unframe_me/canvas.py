import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView

from .theme import PREVIEW_MATTE


def pixmap(rgba):
    array = np.ascontiguousarray(rgba)
    image = QImage(
        array.data, array.shape[1], array.shape[0], array.strides[0], QImage.Format.Format_RGBA8888
    ).copy()
    return QPixmap.fromImage(image)


class Canvas(QGraphicsView):
    changed = Signal()
    person_clicked = Signal(int)
    original_changed = Signal(bool)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        tile = QPixmap(32, 32)
        tile.fill(QColor("#242a33"))
        painter = QPainter(tile)
        painter.fillRect(0, 0, 16, 16, QColor("#343d49"))
        painter.fillRect(16, 16, 16, 16, QColor("#343d49"))
        painter.end()
        self.matte = QColor(PREVIEW_MATTE)
        self.transparency = QBrush(tile)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.document = None
        self.mode = "Select people"
        self.radius = 18
        self.original = False
        self.overlays = True
        self.drawing = False
        self.last_point = None
        self.fitted = True
        self.picture = self.scene().addPixmap(QPixmap())
        self.decoration = []
        self.redraw = QTimer(self, singleShot=True, interval=16)
        self.redraw.timeout.connect(self.refresh_picture)

    def drawBackground(self, painter, rect):
        painter.fillRect(rect, self.matte)
        if self.document is not None:
            painter.fillRect(rect.intersected(self.picture.sceneBoundingRect()), self.transparency)

    def show_document(self, document):
        self.document = document
        self.original = False
        self.refresh()
        self.fit()

    def refresh_picture(self):
        self.redraw.stop()
        if self.document is None:
            self.picture.setPixmap(QPixmap())
            return
        document = self.document
        rgba = (
            document.rgba
            if self.original or not document.analyzed() and not document.current_edits().any()
            else document.result()
        )
        self.picture.setPixmap(pixmap(rgba))
        self.scene().setSceneRect(0, 0, rgba.shape[1], rgba.shape[0])

    def refresh(self):
        for item in self.decoration:
            self.scene().removeItem(item)
        self.decoration = []
        self.refresh_picture()
        if self.document is None:
            return
        document = self.document
        if not self.overlays:
            return
        if document.uses_parser:
            if document.analyzed():
                for index, box in enumerate(document.subject_boxes()):
                    label = f"{document.mode.title()} {index + 1}"
                    self.outline(box, label, document.subject_selected()[index])
            return
        for index, box in enumerate(document.boxes):
            self.outline(box, f"Person {index + 1}", document.selected[index])
        for face, association in zip(document.faces, document.associations, strict=True):
            x, y, width, height = map(float, face[:4])
            color = QColor("#6ccfff" if association is not None else "#ffc966")
            self.decoration.append(
                self.scene().addRect(x, y, width, height, QPen(color, 2, Qt.PenStyle.DashLine))
            )

    def outline(self, box, text, selected):
        color = QColor("#63e6a3" if selected else "#ff7777")
        x, y, right, bottom = map(float, box)
        rect = self.scene().addRect(x, y, right - x, bottom - y, QPen(color, 2))
        label = self.scene().addText(text)
        label.setDefaultTextColor(color)
        label.setPos(x, y)
        self.decoration.extend([rect, label])

    def fit(self):
        if self.document is not None:
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self.fitted = True

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.fitted:
            self.fit()

    def wheelEvent(self, event):
        scale = self.transform().m11()
        factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        if 0.05 < scale * factor < 16:
            self.scale(factor, factor)
            self.fitted = False
        event.accept()

    def set_mode(self, mode):
        self.mode = mode
        self.setDragMode(
            QGraphicsView.DragMode.ScrollHandDrag
            if mode == "Pan"
            else QGraphicsView.DragMode.NoDrag
        )

    def point(self, event):
        position = self.mapToScene(event.position().toPoint())
        return position.x(), position.y()

    def mousePressEvent(self, event):
        if (
            self.document is None
            or event.button() != Qt.MouseButton.LeftButton
            or self.mode == "Pan"
        ):
            super().mousePressEvent(event)
            return
        x, y = self.point(event)
        document = self.document
        if not (0 <= x < document.rgba.shape[1] and 0 <= y < document.rgba.shape[0]):
            return
        if self.mode in ("Erase", "Restore"):
            if self.original:
                self.original = False
                self.original_changed.emit(False)
            self.drawing = True
            self.last_point = (x, y)
            document.begin_stroke()
            document.brush((x, y), (x, y), self.radius, self.mode == "Restore")
            self.refresh_picture()
            return
        if document.uses_parser:
            if document.analyzed():
                hits = [
                    index
                    for index, (left, top, right, bottom) in enumerate(document.subject_boxes())
                    if left <= x <= right and top <= y <= bottom
                ]
                if len(hits) == 1:
                    self.person_clicked.emit(hits[0])
            return
        for face, association in zip(document.faces, document.associations, strict=True):
            fx, fy, width, height = face[:4]
            if fx <= x <= fx + width and fy <= y <= fy + height:
                if association is not None:
                    self.person_clicked.emit(association)
                return
        hits = [index for index, mask in enumerate(document.masks) if mask[int(y), int(x)] >= 100]
        if len(hits) == 1:
            self.person_clicked.emit(hits[0])

    def mouseMoveEvent(self, event):
        if self.drawing:
            point = self.point(event)
            self.document.brush(self.last_point, point, self.radius, self.mode == "Restore")
            self.last_point = point
            if not self.redraw.isActive():
                self.redraw.start()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.drawing and event.button() == Qt.MouseButton.LeftButton:
            self.finish_stroke()
            self.changed.emit()
        else:
            super().mouseReleaseEvent(event)

    def finish_stroke(self):
        if self.drawing:
            self.drawing = False
            self.last_point = None
            self.document.end_stroke()
