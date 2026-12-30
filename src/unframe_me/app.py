import argparse
import copy
import sqlite3
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QItemSelectionModel, QSettings, QSize, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStackedWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .canvas import Canvas, pixmap
from .gallery import ThumbnailDelegate
from .icons import toolbar_icon
from .imaging import (
    FACE_MODE,
    HEAD_MODE,
    PERSON_MODE,
    Document,
    export_png,
    list_images,
    source_signature,
    thumbnail,
)
from .inference import Engine, provision_models
from .jobs import Queue
from .paths import config_directory
from .pdf_dialog import PdfExportDialog
from .pdf_export import export_pdf
from .storage import Store
from .theme import WORKSPACE_STYLE, configure_theme_palette


class Window(QMainWindow):
    save_failed = Signal(str)
    save_succeeded = Signal(object, int)
    pdf_progress = Signal(int, int, str)

    def __init__(self, folder=None):
        super().__init__()
        self.setWindowTitle("Unframe Me")
        self.resize(1280, 820)
        self.store = Store()
        self.settings = QSettings(
            str(config_directory() / "preferences.ini"), QSettings.Format.IniFormat
        )
        self.engine = Engine()
        # Inference runs at lower CPU priority so painting and input stay responsive.
        self.jobs = Queue(self, niceness=10)
        self.jobs.completed.connect(self.completed)
        self.jobs.progress.connect(self.statusBar().showMessage)
        self.jobs.idle.connect(self.idle)
        self.work_progress = QProgressBar()
        self.work_progress.setMinimumWidth(240)
        self.pdf_progress.connect(self.update_progress)
        self.work_progress.setAccessibleName("Background work")
        self.statusBar().addPermanentWidget(self.work_progress)
        self.work_progress.hide()
        # Thumbnails and previews never wait behind detection.
        self.loader = Queue(self)
        self.loader.completed.connect(self.completed)
        self.loader.idle.connect(self.loader_idle)
        self.save_failed.connect(self.save_error)
        self.save_succeeded.connect(self.mark_saved)
        self.folder = None
        self.paths = []
        self.document = None
        self.saved_revision = 0
        self.pending_save = None
        self.generation = 0
        self.navigation = 0
        self.batch = False
        self.pdf_exporting = False
        self.batch_total = 0
        self.batch_done = 0
        self.batch_errors = []
        self.batch_review = []
        self.batch_devices = set()
        self.closing = False
        self.cancelling = False
        self.build_ui()
        self.update_toolbar_state()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.load_visible_thumbnail)
        self.timer.start(40)
        if folder:
            self.open_folder(folder)

    def command_button(self, text, icon, tip, *, callback=None, shortcut=None, name="", color=None):
        button = QToolButton(objectName=name)
        button.setProperty("commandIcon", True)
        button.setFixedSize(40, 40)
        button.setIconSize(QSize(24, 24))
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        button.setAccessibleName(text)
        button.setToolTip(tip)
        if callback is None:
            button.setText(text)
            button.setIcon(toolbar_icon(icon))
            return button
        action = QAction(text, self)
        action.setIcon(toolbar_icon(icon, color) if color else toolbar_icon(icon))
        action.setToolTip(tip)
        action.triggered.connect(callback)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        self.addAction(action)
        button.setDefaultAction(action)
        return button

    def toolbar_section(self, toolbar, title, widgets, *, reserve=0):
        section = QWidget(objectName="toolbarSection")
        layout = QVBoxLayout(section)
        layout.setContentsMargins(2, 0, 2, 0)
        layout.setSpacing(4)
        controls = QWidget()
        controls.setMinimumHeight(40)
        row = QHBoxLayout(controls)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)
        for widget in widgets:
            row.addWidget(widget, alignment=Qt.AlignmentFlag.AlignVCenter)
        if reserve:
            row.addSpacing(reserve)
        layout.addWidget(controls)
        label = QLabel(title, objectName="toolbarSectionTitle")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(label)
        toolbar.addWidget(section)
        return section

    def build_toolbar(self):
        toolbar = QToolBar("Folder and processing")
        toolbar.setObjectName("commandBar")
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        self.addToolBar(toolbar)
        toolbar.addWidget(QLabel("Unframe Me", objectName="brand"))
        toolbar.addSeparator()
        folder = self.command_button(
            "Open folder",
            "folder",
            "Open a folder of photos. Images stay on this computer. (Ctrl+O)",
            callback=self.choose_folder,
            shortcut="Ctrl+O",
        )
        self.folder_action = folder.defaultAction()
        self.toolbar_section(toolbar, "Open", [folder])
        toolbar.addSeparator()
        self.toolbar_section(toolbar, "Mode", [self.build_selection_toggle()])
        toolbar.addSeparator()
        current = self.command_button(
            "Run current",
            "current",
            "Detect people and faces again in the current photo, using the selected mode. (Ctrl+D)",
            callback=self.detect_current,
            shortcut="Ctrl+D",
        )
        self.run_current_action = current.defaultAction()
        run_selected = self.command_button(
            "Run selected",
            "all",
            "Detect people and faces in selected photos, "
            "or the current photo if none are selected.",
            callback=self.detect_selected,
        )
        self.run_selected_action = run_selected.defaultAction()
        cancel = self.command_button(
            "Cancel",
            "cancel",
            "Cancel processing and skip queued photos. "
            "The current processing step may finish first.",
            callback=self.cancel,
        )
        self.cancel_action = cancel.defaultAction()
        self.toolbar_section(toolbar, "Process", [current, run_selected, cancel])
        toolbar.addSeparator()
        export = self.command_button(
            "Export PNGs",
            "export",
            "Export selected photos as transparent PNGs, "
            "or the current photo if none are selected. "
            "Photos are detected first if needed. Originals are never overwritten. (Ctrl+E)",
            callback=self.export_selected,
            shortcut="Ctrl+E",
            name="exportAction",
            color="#10251c",
        )
        self.export_action = export.defaultAction()
        self.crop_exports = QCheckBox("Crop to subjects", objectName="cropExports")
        self.crop_exports.setToolTip(
            "Crop exported PNGs to the combined detection boxes of kept subjects. "
            "Brush edits do not expand the crop. The preview stays full size."
        )
        self.crop_exports.setChecked(self.settings.value("crop_exports", False, type=bool))
        self.crop_exports.toggled.connect(
            lambda checked: self.settings.setValue("crop_exports", checked)
        )
        pdf = self.command_button(
            "Export PDF",
            "pdf",
            "Export selected photos to a PDF. Choose paper size, image packing, "
            "and output file in the PDF export dialog. Detection is not run.",
            callback=self.export_pdf_selected,
            name="pdfExportAction",
        )
        self.pdf_action = pdf.defaultAction()
        self.toolbar_section(toolbar, "Export", [export, self.crop_exports, pdf])

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)
        settings = self.command_button(
            "Settings",
            "settings",
            "Set up local detection models and choose the processing device.",
            name="settingsButton",
        )
        self.settings_button = settings
        settings.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(settings)
        menu.addAction("Set up models...", self.setup_models)
        device_menu = menu.addMenu("Processing device")
        device_group = QActionGroup(device_menu)
        cpu_action = device_menu.addAction("CPU (default)")
        self.cuda_action = device_menu.addAction("CUDA (if available)")
        for device_action in (cpu_action, self.cuda_action):
            device_action.setCheckable(True)
            device_group.addAction(device_action)
        cpu_action.setChecked(True)
        settings.setMenu(menu)
        self.toolbar_section(toolbar, "Settings", [settings])

    def update_toolbar_state(self):
        busy = self.batch or self.jobs.busy or self.closing
        self.folder_action.setEnabled(not busy)
        self.run_current_action.setEnabled(not busy and self.gallery.currentItem() is not None)
        self.run_selected_action.setEnabled(not busy and bool(self.selected_paths()))
        self.cancel_action.setEnabled(busy and not self.cancelling and not self.closing)
        self.export_action.setEnabled(not busy and bool(self.selected_paths()))
        self.pdf_action.setEnabled(not busy and bool(self.selected_paths()))
        self.crop_exports.setEnabled(not busy)
        self.settings_button.setEnabled(not busy)
        for button in self.selection_buttons.values():
            button.setEnabled(not busy)

    def build_selection_toggle(self):
        toggle = QWidget(objectName="selectionToggle")
        layout = QHBoxLayout(toggle)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.selection_group = QButtonGroup(toggle)
        self.selection_buttons = {}
        for mode, text, tip, position in (
            (PERSON_MODE, "Person", "Keep entire people, including hair and body.", "left"),
            (HEAD_MODE, "Head", "Keep the face, scalp, hair and ears without the neck.", "middle"),
            (FACE_MODE, "Face", "Keep just the face, without hair, ears or neck.", "right"),
        ):
            button = QPushButton(text, objectName="segment")
            button.setProperty("position", position)
            button.setCheckable(True)
            button.setToolTip(tip)
            self.selection_group.addButton(button)
            self.selection_buttons[mode] = button
            layout.addWidget(button)
        saved = self.settings.value("selection_mode", PERSON_MODE, type=str)
        self.selection_mode = saved if saved in self.selection_buttons else PERSON_MODE
        self.selection_buttons[self.selection_mode].setChecked(True)
        self.selection_group.buttonToggled.connect(self.selection_toggled)
        return toggle

    def selection_toggled(self, button, checked):
        if not checked:
            return
        mode = next(mode for mode, item in self.selection_buttons.items() if item is button)
        self.set_selection_mode(mode)

    def set_selection_mode(self, mode):
        if mode == self.selection_mode:
            return
        self.canvas.finish_stroke()
        self.selection_mode = mode
        self.settings.setValue("selection_mode", mode)
        self.selection_buttons[mode].setChecked(True)
        if self.document:
            self.document.mode = mode
            self.canvas.refresh()
            self.fill_subjects()
            self.describe(self.document)

    def build_ui(self):
        self.build_toolbar()
        self.library = QFrame(objectName="libraryPanel")
        library_layout = QVBoxLayout(self.library)
        library_layout.setContentsMargins(12, 14, 12, 10)
        library_layout.setSpacing(8)
        library_layout.addWidget(QLabel("Library", objectName="sectionTitle"))
        self.folder_name = QLabel("No folder open")
        self.folder_name.setTextFormat(Qt.TextFormat.PlainText)
        self.folder_name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        library_layout.addWidget(self.folder_name)
        self.library_summary = QLabel()
        self.library_summary.setProperty("muted", True)
        library_layout.addWidget(self.library_summary)

        self.gallery = QListWidget(objectName="gallery")
        self.gallery.setViewMode(QListWidget.ViewMode.IconMode)
        self.gallery.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.gallery.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.gallery.setIconSize(QSize(180, 130))
        self.gallery.setGridSize(QSize(200, 165))
        self.gallery.setMinimumWidth(230)
        self.gallery.currentItemChanged.connect(self.current_changed)
        self.gallery.itemSelectionChanged.connect(self.update_library_summary)
        self.thumbnails = ThumbnailDelegate(self.gallery)
        self.gallery.setItemDelegate(self.thumbnails)
        library_layout.addWidget(self.gallery, 1)
        hint = QLabel("Ctrl or Shift to select more photos")
        hint.setProperty("muted", True)
        library_layout.addWidget(hint)

        self.canvas = Canvas()
        self.canvas.setObjectName("previewCanvas")
        self.canvas.changed.connect(self.edited)
        self.canvas.person_clicked.connect(self.toggle_person)
        self.subjects = QListWidget(objectName="subjects")
        self.subjects.setMaximumHeight(96)
        self.subjects.itemChanged.connect(self.subject_changed)
        self.subjects.hide()
        self.info = QLabel()
        self.info.setProperty("muted", True)
        self.info.setTextFormat(Qt.TextFormat.PlainText)
        self.info.setWordWrap(True)

        preview = QWidget()
        layout = QVBoxLayout(preview)
        layout.setContentsMargins(8, 2, 0, 0)
        layout.setSpacing(8)
        header = QHBoxLayout()
        self.preview_title = QLabel("Preview", objectName="previewTitle")
        self.preview_title.setTextFormat(Qt.TextFormat.PlainText)
        self.preview_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        header.addWidget(self.preview_title, 1)
        self.position = QLabel()
        self.position.setProperty("muted", True)
        header.addWidget(self.position)
        layout.addLayout(header)

        controls = QHBoxLayout()
        for text, icon, function, tip in (
            ("Previous", "previous", lambda: self.navigate(-1), "Previous photo (Left arrow)"),
            ("Next", "next", lambda: self.navigate(1), "Next photo (Right arrow)"),
            ("Fit", "fit", self.canvas.fit, "Fit the entire photo to the preview and reset zoom."),
            (
                "Fullscreen",
                "fullscreen",
                self.fullscreen,
                "Enter or leave fullscreen (F11). Press Escape to return to the window.",
            ),
        ):
            controls.addWidget(self.command_button(text, icon, tip, callback=function))
        controls.addStretch()
        self.original = QCheckBox("Original")
        self.original.toggled.connect(self.show_original)
        self.canvas.original_changed.connect(self.original.setChecked)
        controls.addWidget(self.original)
        self.overlays = QCheckBox("Outlines")
        self.overlays.setChecked(True)
        self.overlays.setToolTip("Show outlines for people and faces.")
        self.overlays.toggled.connect(self.show_overlays)
        controls.addWidget(self.overlays)
        layout.addLayout(controls)

        self.stage = QStackedWidget(objectName="previewStage")
        self.empty_preview = QWidget()
        empty_layout = QVBoxLayout(self.empty_preview)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.setSpacing(8)
        self.empty_title = QLabel(objectName="emptyTitle")
        self.empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(self.empty_title)
        self.empty_hint = QLabel()
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_hint.setProperty("muted", True)
        self.empty_hint.setWordWrap(True)
        empty_layout.addWidget(self.empty_hint)
        self.empty_open = QPushButton("Open folder", objectName="openPhotosButton")
        self.empty_open.clicked.connect(self.choose_folder)
        empty_layout.addWidget(self.empty_open, alignment=Qt.AlignmentFlag.AlignHCenter)
        self.stage.addWidget(self.empty_preview)
        self.stage.addWidget(self.canvas)
        layout.addWidget(self.stage, 1)
        self.show_empty_preview(
            "Make your first cutout",
            "Open a folder to find people and remove backgrounds without uploading your photos.",
            allow_open=True,
        )

        edit_controls = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.addItems(["Select people", "Pan", "Erase", "Restore"])
        self.mode.currentTextChanged.connect(self.canvas.set_mode)
        edit_controls.addWidget(self.mode)
        brush_label = QLabel("Brush size")
        brush_label.setProperty("muted", True)
        edit_controls.addWidget(brush_label)
        self.brush = QSlider(Qt.Orientation.Horizontal)
        self.brush.setRange(1, 100)
        self.brush.setValue(18)
        self.brush.setMaximumWidth(140)
        self.brush.setAccessibleName("Brush size")
        self.brush.valueChanged.connect(lambda value: setattr(self.canvas, "radius", value))
        edit_controls.addWidget(self.brush)
        edit_controls.addStretch()
        for text, icon, function, tip in (
            (
                "Undo brush",
                "undo",
                self.undo,
                "Undo the last brush correction in the current selection mode (Ctrl+Z).",
            ),
            (
                "Reset brushes",
                "reset",
                self.reset_brushes,
                "Clear all brush corrections in the current selection mode. "
                "Kept and excluded subjects are unchanged. Undo brush can restore the corrections.",
            ),
        ):
            edit_controls.addWidget(self.command_button(text, icon, tip, callback=function))
        layout.addLayout(edit_controls)
        layout.addWidget(self.info)
        layout.addWidget(self.subjects)
        self.splitter = QSplitter()
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(self.library)
        self.splitter.addWidget(preview)
        self.splitter.setSizes([420, 860])
        self.setCentralWidget(self.splitter)
        for key, callback in (
            ("Left", lambda: self.navigate(-1)),
            ("Right", lambda: self.navigate(1)),
            ("F11", self.fullscreen),
            ("Escape", self.leave_fullscreen),
            ("Ctrl+Z", self.undo),
        ):
            action = QAction(self)
            action.setShortcut(QKeySequence(key))
            action.triggered.connect(callback)
            self.addAction(action)
        self.setStyleSheet(WORKSPACE_STYLE)

    def update_library_summary(self):
        count = self.gallery.count()
        selected = len(self.gallery.selectedItems())
        self.library_summary.setText(
            f"{count} {'photo' if count == 1 else 'photos'}  /  {selected} selected"
        )

    def show_empty_preview(self, title, hint, *, allow_open=False):
        self.empty_title.setText(title)
        self.empty_hint.setText(hint)
        self.empty_open.setVisible(allow_open)
        self.stage.setCurrentWidget(self.empty_preview)

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select image folder", self.settings.value("input_folder", "", type=str)
        )
        if folder:
            self.open_folder(folder)

    def open_folder(self, folder):
        if self.batch or self.jobs.busy:
            return
        if not self.persist(wait=True):
            return
        try:
            folder = Path(folder).resolve()
            paths = list_images(folder)
        except (OSError, sqlite3.Error) as error:
            self.error(str(error))
            return
        self.jobs.cancel()
        self.loader.cancel()
        self.generation += 1
        self.folder = folder
        self.settings.setValue("input_folder", str(folder))
        self.paths = paths
        self.document = None
        self.canvas.show_document(None)
        self.subjects.clear()
        self.subjects.hide()
        self.gallery.clear()
        self.thumbnails.clear()
        for path in paths:
            item = QListWidgetItem(path.name)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setToolTip(path.name)
            self.gallery.addItem(item)
        self.folder_name.setText(folder.name or str(folder))
        self.folder_name.setToolTip(str(folder))
        self.update_library_summary()
        if paths:
            self.gallery.setCurrentRow(0)
        else:
            self.preview_title.setText("Preview")
            self.preview_title.setToolTip("")
            self.position.clear()
            self.info.clear()
            self.show_empty_preview(
                "No photos found", "Choose another folder to get started.", allow_open=True
            )
        self.update_toolbar_state()

    def load_visible_thumbnail(self):
        if self.loader.busy or self.closing:
            return
        row = self.thumbnails.next_row()
        if row is not None:
            path = self.gallery.item(row).data(Qt.ItemDataRole.UserRole)
            self.loader.submit(
                ("thumb", self.generation, row),
                lambda progress, cancelled: np.array(thumbnail(path)),
            )

    def current_changed(self, item, previous=None):
        if item is None:
            return
        if not self.persist(wait=True):
            if previous is not None:
                self.gallery.blockSignals(True)
                self.gallery.setCurrentItem(previous, QItemSelectionModel.SelectionFlag.NoUpdate)
                self.gallery.blockSignals(False)
            return
        self.navigation += 1
        navigation = self.navigation
        path = item.data(Qt.ItemDataRole.UserRole)
        self.document = None
        self.canvas.show_document(None)
        self.subjects.clear()
        self.subjects.hide()
        self.preview_title.setText(item.text())
        self.preview_title.setToolTip(item.text())
        self.position.setText(f"{self.gallery.row(item) + 1} / {self.gallery.count()}")
        self.info.clear()
        self.show_empty_preview("Loading photo...", "")
        self.loader.cancel(lambda token: token[0] == "open", active=False)
        self.loader.submit(
            ("open", self.generation, navigation, path),
            lambda progress, cancelled: self.load_document(path),
            urgent=True,
        )
        self.update_toolbar_state()

    def load_document(self, path):
        document = Document.open(path)
        self.store.restore(document)
        return document

    def display(self, document):
        self.document = document
        self.saved_revision = document.revision
        self.pending_save = None
        self.original.blockSignals(True)
        self.original.setChecked(False)
        self.original.blockSignals(False)
        self.stage.setCurrentWidget(self.canvas)
        document.mode = self.selection_mode
        self.canvas.show_document(document)
        self.fill_subjects()
        self.describe(document)

    def describe(self, document):
        if not document.detected:
            message = "Not detected yet. Detect current, or use Restore to select manually."
        elif document.uses_parser:
            subject = document.mode
            count = len(document.subject_masks())
            if not document.analyzed():
                message = f"Use Detect current to find {subject}s in this photo."
            elif not count:
                message = f"No {subject}s detected. Restore brush can select foreground."
            else:
                message = (
                    f"{count} {subject}{'s' if count != 1 else ''} found. "
                    f"Check the {subject}s you want to keep."
                )
        elif not len(document.masks):
            message = "No people detected - needs review. Restore brush can select foreground."
        else:
            people, faces = len(document.masks), len(document.faces)
            message = (
                f"{people} {'person' if people == 1 else 'people'} found, "
                f"{faces} {'face' if faces == 1 else 'faces'}. "
                "Check the people you want to keep."
            )
        self.info.setText(message)

    def fill_subjects(self):
        self.subjects.blockSignals(True)
        self.subjects.clear()
        if self.document:
            label = self.document.mode.title()
            for index, selected in enumerate(self.document.subject_selected()):
                item = QListWidgetItem(f"{label} {index + 1}")
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setData(Qt.ItemDataRole.UserRole, index)
                item.setCheckState(Qt.CheckState.Checked if selected else Qt.CheckState.Unchecked)
                self.subjects.addItem(item)
        self.subjects.blockSignals(False)
        self.subjects.setVisible(self.subjects.count() > 0)

    def toggle_person(self, index):
        if not self.batch and self.document:
            self.document.toggle(index, not self.document.subject_selected()[index])
            self.fill_subjects()
            self.edited()

    def subject_changed(self, item):
        if not self.batch and self.document:
            self.document.toggle(
                item.data(Qt.ItemDataRole.UserRole), item.checkState() == Qt.CheckState.Checked
            )
            self.edited()

    def edited(self):
        self.canvas.refresh()
        self.persist()

    @Slot(str)
    def save_error(self, message):
        self.error(f"Could not save edits: {message}")

    @Slot(object, int)
    def mark_saved(self, document, revision):
        if self.document is document:
            self.saved_revision = max(self.saved_revision, revision)

    def persist(self, *, wait=False):
        if self.document and not self.batch:
            self.canvas.finish_stroke()
            if self.document.revision == self.saved_revision:
                return True
            document, revision = self.document, self.document.revision
            pending = self.pending_save
            if (
                pending is None
                or pending[0] is not document
                or pending[1] != revision
                or (pending[2].done() and pending[2].exception() is not None)
            ):
                future = self.store.save_async(document)
                self.pending_save = (document, revision, future)

                def finished(done):
                    error = done.exception()
                    if error is None:
                        self.save_succeeded.emit(document, revision)
                    else:
                        self.save_failed.emit(str(error))

                future.add_done_callback(finished)
            else:
                future = pending[2]
            if wait:
                try:
                    future.result()
                except Exception:
                    return False
                self.mark_saved(document, revision)
        return True

    def undo(self):
        if self.document and not self.batch:
            self.canvas.finish_stroke()
            self.document.undo_stroke()
            self.edited()

    def reset_brushes(self):
        if self.document and not self.batch:
            self.canvas.finish_stroke()
            self.document.reset_edits()
            self.edited()

    def navigate(self, step):
        row = self.gallery.currentRow() + step
        if 0 <= row < self.gallery.count():
            item = self.gallery.item(row)
            self.gallery.setCurrentItem(item, QItemSelectionModel.SelectionFlag.NoUpdate)
            self.gallery.scrollToItem(item)

    def fullscreen(self):
        if self.isFullScreen():
            self.leave_fullscreen()
        else:
            self.library.hide()
            self.showFullScreen()

    def leave_fullscreen(self):
        self.library.show()
        self.showNormal()

    def show_original(self, value):
        self.canvas.original = value
        self.canvas.refresh()

    def show_overlays(self, value):
        self.canvas.overlays = value
        self.canvas.refresh()

    def setup_models(self):
        if self.batch or self.jobs.busy:
            return
        answer = QMessageBox.question(
            self,
            "Download local models",
            "Download approximately 225 MiB of verified model weights? "
            "Images are never uploaded.\n\n"
            "YuNet: MIT (OpenCV Zoo). Mask R-CNN: torchvision pretrained COCO weights. "
            "Face parsing: yakhyo/face-parsing BiSeNet (MIT code, trained on CelebAMask-HQ, "
            "non-commercial research dataset terms). See README for upstream terms. "
            "Models are not bundled with this application.\n\n"
            "An existing model folder can be supplied through UNFRAME_ME_MODELS.",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.show_progress()
            self.jobs.submit(
                ("setup",), lambda progress, cancelled: provision_models(progress, cancelled)
            )
            self.update_toolbar_state()

    def detect_current(self):
        item = self.gallery.currentItem()
        if item and not self.batch:
            self.start_batch([Path(item.data(Qt.ItemDataRole.UserRole))], None)

    def selected_paths(self):
        paths = [Path(item.data(Qt.ItemDataRole.UserRole)) for item in self.gallery.selectedItems()]
        if not paths and (item := self.gallery.currentItem()):
            paths = [Path(item.data(Qt.ItemDataRole.UserRole))]
        return paths

    def detect_selected(self):
        if not self.batch:
            self.start_batch(self.selected_paths(), None)

    def export_selected(self):
        if self.batch or self.jobs.busy or not self.selected_paths():
            return
        destination = QFileDialog.getExistingDirectory(
            self, "Choose PNG output folder", self.settings.value("output_folder", "", type=str)
        )
        if destination:
            self.settings.setValue("output_folder", destination)
            self.start_batch(self.selected_paths(), Path(destination))

    def export_pdf_selected(self):
        if self.batch or self.jobs.busy or not self.selected_paths():
            return
        if not self.persist(wait=True):
            return
        default = str((self.folder or Path.home()) / "cutouts.pdf")
        dialog = PdfExportDialog(self, self.settings.value("pdf_file", default, type=str))
        dialog.restore_settings(self.settings)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        paths = self.selected_paths()
        destination = Path(dialog.destination.text())
        options = dialog.options()
        overwrite = dialog.overwrite
        mode = self.selection_mode
        self.settings.setValue("pdf_file", str(destination))
        dialog.save_settings(self.settings)
        self.batch = True
        self.pdf_exporting = True
        self.show_progress()
        self.set_edit_enabled(False)
        self.jobs.submit(
            ("pdf", self.generation),
            lambda progress, cancelled: export_pdf(
                paths,
                destination,
                options,
                self.load_document,
                mode=mode,
                overwrite=overwrite,
                progress=progress,
                progress_counts=self.pdf_progress.emit,
                cancelled=cancelled,
            ),
        )

    def show_progress(self, total=0):
        self.update_progress(0, total if total > 1 else 0, "photos")
        self.work_progress.show()

    @Slot(int, int, str)
    def update_progress(self, current, total, unit):
        self.work_progress.setFormat(f"%v / %m {unit}")
        self.work_progress.setRange(0, total)
        self.work_progress.setValue(current)

    def start_batch(self, paths, destination):
        if self.batch or self.jobs.busy or not paths:
            return
        if not self.persist(wait=True):
            return
        self.batch = True
        self.batch_done = 0
        self.batch_total = len(paths)
        self.show_progress(self.batch_total)
        self.batch_errors = []
        self.batch_review = []
        self.batch_devices = set()
        self.set_edit_enabled(False)
        requested = "cuda" if self.cuda_action.isChecked() else "cpu"
        mode = self.selection_mode
        crop = self.crop_exports.isChecked()
        for path in paths:
            try:
                signature = source_signature(path)
                canonical_path = path.resolve()
            except OSError as error:
                self.batch_errors.append(f"{path.name}: {error}")
                self.batch_done += 1
                self.work_progress.setValue(self.batch_done)
                continue
            snapshot = (
                copy.deepcopy(self.document)
                if self.document
                and self.document.path == canonical_path
                and self.document.signature == signature
                else None
            )
            token = ("process", self.generation, str(path), destination is not None)

            def operation(
                progress, cancelled, path=path, snapshot=snapshot, signature=signature, mode=mode
            ):
                progress(f"Processing {path.name}")
                if source_signature(path) != signature:
                    raise ValueError("Source changed while queued")
                document = snapshot or self.load_document(path)
                if document.signature != signature:
                    raise ValueError("Source changed while loading")
                document.mode = mode
                device = None
                if destination is None or (
                    not document.analyzed() and not (document.current_edits() > 0).any()
                ):
                    rgb = document.rgba[:, :, :3]
                    masks, boxes, faces, associations, device = self.engine.detect(rgb, requested)
                    if cancelled():
                        raise InterruptedError("Cancelled after inference")
                    face_masks, head_masks = self.engine.face_and_head_masks(rgb, faces)
                    if cancelled():
                        raise InterruptedError("Cancelled after face parsing")
                    document.update_detection(
                        masks, boxes, faces, associations, face_masks, head_masks
                    )
                if cancelled():
                    raise InterruptedError("Cancelled")
                if source_signature(path) != signature:
                    raise ValueError("Source changed while processing; result discarded")
                self.store.save(document)
                if cancelled():
                    raise InterruptedError("Cancelled")
                output = None
                review = ""
                if destination:
                    if not document.alpha().any():
                        review = "Needs review: no selected foreground; export skipped"
                    elif crop and not any(document.subject_selected()):
                        review = (
                            "Needs review: no kept detection boxes; disable cropping "
                            "or select a detected subject; export skipped"
                        )
                    else:
                        output = export_png(document, destination, crop=crop)
                elif not len(document.subject_masks()):
                    subjects = f"{mode}s" if document.uses_parser else "people"
                    review = f"Needs review: no detected {subjects}"
                return document, output, device, review

            self.jobs.submit(token, operation)
        if not self.jobs.busy:
            self.idle()

    def set_edit_enabled(self, enabled):
        self.canvas.setEnabled(enabled)
        self.subjects.setEnabled(enabled)
        self.mode.setEnabled(enabled)
        self.update_toolbar_state()

    def cancel(self):
        if self.jobs.busy:
            self.cancelling = True
            self.jobs.cancel(lambda token: token[0] in ("process", "setup", "pdf"))
            self.update_toolbar_state()
            self.statusBar().showMessage("Cancelling - the current processing step may finish.")

    def completed(self, token, result, error):
        kind = token[0]
        if kind == "setup":
            if error == "Cancelled" or self.closing:
                return
            if error:
                self.error(error)
            else:
                self.statusBar().showMessage(
                    f"Models ready in {result}. Processing is now offline."
                )
            return
        if token[1] != self.generation:
            return
        if kind == "pdf":
            if self.closing:
                return
            if error == "Cancelled":
                self.statusBar().showMessage("PDF export cancelled; no file was saved.")
            elif error:
                self.statusBar().showMessage("PDF export failed; no file was saved.")
                self.error(error)
            else:
                message = (
                    f"PDF saved: {result.path} "
                    f"({result.images} images on {result.pages} pages, "
                    f"{len(result.skipped)} skipped)."
                )
                self.statusBar().showMessage(message)
                if result.skipped:
                    QMessageBox.information(
                        self, "PDF export", message + "\n\n" + "\n".join(result.skipped)
                    )
        elif kind == "thumb":
            if error:
                self.thumbnails.failed_to_load(token[2], error)
            else:
                self.thumbnails.loaded(token[2], pixmap(result))
        elif kind == "open":
            if token[2] != self.navigation:
                return
            if error:
                self.info.setText(error)
                self.show_empty_preview(
                    "Preview unavailable", "Try another photo from the library."
                )
            else:
                self.display(result)
        elif kind == "process":
            if error == "Cancelled":
                return
            self.batch_done += 1
            self.work_progress.setValue(self.batch_done)
            path = Path(token[2])
            if error:
                self.batch_errors.append(f"{path.name}: {error}")
            else:
                document, output, device, review = result
                if review:
                    self.batch_review.append(f"{path.name}: {review}")
                if device:
                    self.batch_devices.add(device.upper())
                backend = f" ({device})" if device else ""
                self.statusBar().showMessage(
                    f"{self.batch_done}/{self.batch_total}: {output or path.name}{backend}"
                )
            item = self.gallery.currentItem()
            if not self.closing and item and item.data(Qt.ItemDataRole.UserRole) == str(path):
                try:
                    signature = source_signature(path)
                except OSError:
                    signature = None
                if not error and document.signature == signature:
                    # A preview load that started before this result is now stale.
                    self.navigation += 1
                    self.display(document)
                elif self.document and self.document.signature != signature:
                    self.current_changed(item)

    def idle(self):
        self.work_progress.hide()
        self.cancelling = False
        if self.closing:
            self.close()
            return
        if self.pdf_exporting:
            self.pdf_exporting = False
            self.batch = False
            self.set_edit_enabled(True)
        if self.batch:
            self.batch = False
            self.set_edit_enabled(True)
            succeeded = self.batch_done - len(self.batch_errors) - len(self.batch_review)
            cancelled = self.batch_total - self.batch_done
            message = (
                f"{succeeded} succeeded, {len(self.batch_review)} need review, "
                f"{len(self.batch_errors)} failed, {cancelled} cancelled."
            )
            if self.batch_devices:
                message += f" Inference: {', '.join(sorted(self.batch_devices))}."
            self.statusBar().showMessage(message)
            if self.batch_errors or self.batch_review:
                details = "\n".join(self.batch_review + self.batch_errors)
                QMessageBox.information(self, "Batch results", f"{message}\n\n{details}")
        self.update_toolbar_state()

    def loader_idle(self):
        if self.closing and not self.jobs.busy:
            self.close()

    def error(self, message):
        QMessageBox.warning(self, "Unframe Me", message)

    def closeEvent(self, event):
        if not self.persist(wait=True):
            self.closing = False
            self.timer.start(40)
            event.ignore()
            return
        if self.jobs.busy or self.loader.busy:
            self.closing = True
            self.timer.stop()
            self.jobs.cancel()
            self.loader.cancel()
            self.statusBar().showMessage("Waiting for current work before closing...")
            event.ignore()
        else:
            self.store.flush()
            self.settings.sync()
            event.accept()


def main():
    parser = argparse.ArgumentParser(description="Offline person cutouts")
    parser.add_argument("folder", nargs="?", help="Initial image folder")
    parser.add_argument(
        "--setup-models", action="store_true", help="Explicitly download verified models"
    )
    arguments = parser.parse_args()
    if arguments.setup_models:
        provision_models(print)
        return
    application = QApplication(sys.argv[:1])
    application.setApplicationName("Unframe Me")
    configure_theme_palette(application)
    window = Window(arguments.folder)
    window.show()
    sys.exit(application.exec())


if __name__ == "__main__":
    main()
