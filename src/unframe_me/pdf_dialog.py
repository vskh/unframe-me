from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from .pdf_export import DEFAULT_PADDING, MODES, PAPER_SIZES, PdfOptions


class PdfExportDialog(QDialog):
    def __init__(self, parent=None, destination="cutouts.pdf"):
        super().__init__(parent)
        self.overwrite = False
        self.setWindowTitle("Export to PDF")
        self.setMinimumWidth(530)
        layout = QVBoxLayout(self)
        layout.setSpacing(14)
        intro = QLabel(
            "Export selected photos, or the current photo if none are selected. "
            "PDF export never runs detection. Transparent areas print white."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        form.setSpacing(10)
        self.paper = QComboBox()
        self.paper.addItems(PAPER_SIZES)
        form.addRow("Paper size", self.paper)
        self.orientation = QComboBox()
        self.orientation.addItems(["Portrait", "Landscape"])
        form.addRow("Orientation", self.orientation)
        self.mode = QComboBox()
        for value, label in MODES.items():
            self.mode.addItem(label, value)
        form.addRow("Export mode", self.mode)
        self.description = QLabel()
        self.description.setWordWrap(True)
        self.description.setProperty("muted", True)
        form.addRow(self.description)
        self.max_images = QSpinBox()
        self.max_images.setRange(1, 1000)
        self.max_images.setValue(6)
        self.max_images.setToolTip(
            "An upper limit, not a required count. All eligible photos are exported; "
            "additional pages are added as needed."
        )
        form.addRow("Maximum images per page", self.max_images)
        self.auto_resize = QCheckBox("Automatically resize to fill each page")
        self.auto_resize.setToolTip(
            "Off: preserve 300-DPI print size, shrinking only images too large for the paper. "
            "On: resize cropped images together for a tight layout, preserving aspect ratios."
        )
        form.addRow(self.auto_resize)
        self.fit_stretch = QCheckBox("Fit and enlarge to similar sizes")
        self.fit_stretch.setToolTip(
            "Resize each crop independently to a similar printed area, then fit them "
            "together to maximize page use, up to Maximum images per page. "
            "Small crops are enlarged with smooth interpolation; large crops shrink to fit. "
            "Aspect ratios and padding are preserved. Enlargement cannot restore missing detail."
        )
        form.addRow(self.fit_stretch)
        self.padding = QLineEdit(DEFAULT_PADDING)
        self.padding.setAccessibleName("Cutout padding")
        self.padding.setToolTip(
            "CSS shorthand: 1 value for all sides; 2 for vertical/horizontal; "
            "3 for top/horizontal/bottom; 4 for top/right/bottom/left. "
            "Use mm, cm, in, pt or px (96 DPI), or 0 for no padding. "
            "Padding stays fixed when images are resized and replaces the fixed gap."
        )
        form.addRow("Cutout padding", self.padding)
        self.sizing_hint = QLabel(
            "Default: 300 DPI, 10 mm page margins and 1.5 mm padding per side. "
            "Images are never split across pages."
        )
        self.sizing_hint.setWordWrap(True)
        self.sizing_hint.setProperty("muted", True)
        form.addRow(self.sizing_hint)
        output = QHBoxLayout()
        self.destination = QLineEdit(str(destination))
        self.destination.setAccessibleName("PDF output file")
        self.destination.setToolTip(
            "Save a PDF file. Replacing an existing file needs confirmation."
        )
        output.addWidget(self.destination, 1)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self.browse)
        output.addWidget(browse)
        form.addRow("Output file", output)
        layout.addLayout(form)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setText("Export PDF")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.mode.currentIndexChanged.connect(self.update_mode)
        self.fit_stretch.toggled.connect(self.update_mode)
        self.update_mode()

    def restore_settings(self, settings):
        defaults = PdfOptions()
        self.paper.setCurrentText(settings.value("pdf/paper", defaults.paper, type=str))
        landscape = settings.value("pdf/landscape", defaults.landscape, type=bool)
        self.orientation.setCurrentIndex(int(landscape))
        mode = settings.value("pdf/mode", defaults.mode, type=str)
        self.mode.setCurrentIndex(max(0, self.mode.findData(mode)))
        self.max_images.setValue(
            settings.value("pdf/max_per_page", defaults.max_per_page, type=int)
        )
        self.padding.setText(settings.value("pdf/padding", defaults.padding, type=str))
        self.auto_resize.setChecked(settings.value("pdf/auto_resize", False, type=bool))
        self.fit_stretch.setChecked(settings.value("pdf/fit_stretch", False, type=bool))

    def save_settings(self, settings):
        settings.setValue("pdf/paper", self.paper.currentText())
        settings.setValue("pdf/landscape", self.orientation.currentIndex() == 1)
        settings.setValue("pdf/mode", self.mode.currentData())
        settings.setValue("pdf/max_per_page", self.max_images.value())
        if self.padding.isEnabled():
            settings.setValue("pdf/padding", self.padding.text())
        settings.setValue("pdf/auto_resize", self.auto_resize.isChecked())
        settings.setValue("pdf/fit_stretch", self.fit_stretch.isChecked())

    def update_mode(self):
        mode = self.mode.currentData()
        self.fit_stretch.setEnabled(mode != "uncropped")
        fit_stretch = self.fit_stretch.isEnabled() and self.fit_stretch.isChecked()
        self.max_images.setEnabled(mode == "custom" or fit_stretch)
        self.auto_resize.setEnabled(mode != "uncropped" and not fit_stretch)
        self.padding.setEnabled(mode != "uncropped")
        if mode == "uncropped":
            hint = "One image per page, fitted to the paper without cropping. 10 mm margins."
        elif fit_stretch:
            hint = (
                "Crops are independently sized to similar printed areas, up to the per-page "
                "limit. Small crops may look softer when enlarged. Margins and padding stay fixed."
            )
        else:
            hint = (
                "Default: 300 DPI, 10 mm page margins and 1.5 mm padding per side. "
                "Images are never split across pages."
            )
        self.sizing_hint.setText(hint)
        self.description.setText(
            {
                "uncropped": "Include original photos and existing cutouts, one per page. "
                "The PNG crop checkbox does not affect PDF export.",
                "cropped": "Include only processed photos with kept subjects. Crop to their "
                "combined detection boxes and pack as many images as fit on each page.",
                "custom": "Pack cropped, processed photos with a maximum image count per page. "
                "Fewer may fit at 300 DPI; all remaining photos continue on later pages.",
            }[mode]
        )

    def browse(self):
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save PDF",
            self.destination.text(),
            "PDF files (*.pdf)",
            options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if path:
            self.destination.setText(path)

    def accept(self):
        self.overwrite = False
        try:
            self.options()
        except ValueError as error:
            QMessageBox.warning(self, "Export to PDF", str(error))
            return
        text = self.destination.text().strip()
        if not text:
            QMessageBox.warning(self, "Export to PDF", "Choose an output PDF file.")
            return
        path = Path(text).expanduser()
        if not path.name or path.is_dir():
            QMessageBox.warning(self, "Export to PDF", "Choose a PDF filename, not a folder.")
            return
        if path.suffix.lower() != ".pdf":
            path = path.with_suffix(".pdf")
        if path.exists():
            answer = QMessageBox.question(
                self,
                "Replace PDF?",
                f"{path.name} already exists. Replace it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            self.overwrite = True
        self.destination.setText(str(path))
        super().accept()

    def options(self):
        return PdfOptions(
            paper=self.paper.currentText(),
            landscape=self.orientation.currentIndex() == 1,
            mode=self.mode.currentData(),
            auto_resize=self.auto_resize.isEnabled() and self.auto_resize.isChecked(),
            max_per_page=self.max_images.value(),
            padding=self.padding.text() if self.padding.isEnabled() else DEFAULT_PADDING,
            fit_stretch=self.fit_stretch.isEnabled() and self.fit_stretch.isChecked(),
        )
