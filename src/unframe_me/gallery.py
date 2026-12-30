from collections import OrderedDict

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPen, QPixmap
from PySide6.QtWidgets import QStyledItemDelegate, QStyleOptionViewItem

THUMBNAIL_CACHE_SIZE = 256


class ThumbnailDelegate(QStyledItemDelegate):
    def __init__(self, gallery):
        super().__init__(gallery)
        self.gallery = gallery
        self.icons = OrderedDict()
        self.requested = set()
        self.failed = set()
        placeholder = QPixmap(gallery.iconSize())
        placeholder.fill(Qt.GlobalColor.transparent)
        self.placeholder = QIcon(placeholder)

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        option.features |= QStyleOptionViewItem.ViewItemFeature.HasDecoration
        option.decorationSize = self.gallery.iconSize()
        option.icon = self.icons.get(index.row(), self.placeholder)

    def paint(self, painter, option, index):
        row = index.row()
        if row in self.icons:
            self.icons.move_to_end(row)
        elif row not in self.failed:
            self.requested.add(row)
        super().paint(painter, option, index)
        if index == self.gallery.currentIndex():
            painter.save()
            painter.setPen(QPen(QColor("#8ce2bf"), 3))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(option.rect.adjusted(2, 2, -2, -2), 4, 4)
            painter.restore()

    def next_row(self):
        self.trim_cache()
        self.requested = {row for row in self.requested if self.is_visible(row)}
        if self.requested:
            row = min(self.requested)
            self.requested.remove(row)
            return row
        return None

    def loaded(self, row, image):
        self.requested.discard(row)
        self.icons[row] = QIcon(image)
        self.trim_cache()
        self.gallery.viewport().update(self.gallery.visualItemRect(self.gallery.item(row)))

    def failed_to_load(self, row, error):
        self.requested.discard(row)
        self.failed.add(row)
        self.gallery.item(row).setToolTip(error)

    def clear(self):
        self.icons.clear()
        self.requested.clear()
        self.failed.clear()

    def is_visible(self, row):
        viewport = self.gallery.viewport()
        if not viewport.isVisible():
            return False
        item = self.gallery.item(row)
        return item is not None and viewport.rect().intersects(self.gallery.visualItemRect(item))

    def trim_cache(self):
        if len(self.icons) <= THUMBNAIL_CACHE_SIZE:
            return
        for row in tuple(self.icons):
            if not self.is_visible(row):
                del self.icons[row]
                if len(self.icons) <= THUMBNAIL_CACHE_SIZE:
                    return
