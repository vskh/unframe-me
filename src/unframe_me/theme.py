from PySide6.QtGui import QColor, QPalette

PREVIEW_MATTE = "#101319"

WORKSPACE_STYLE = """
QMainWindow { background: palette(window); }
QLabel, QCheckBox, QMessageBox { color: palette(window-text); }
QToolBar#commandBar {
    background: palette(alternate-base);
    border: 0;
    border-bottom: 1px solid #303743;
    spacing: 7px;
    padding: 8px 14px;
}
QToolBar::separator { background: #373f4b; width: 1px; margin: 4px 6px; }
QLabel#brand { font-size: 19px; font-weight: bold; padding-right: 4px; }
QLabel#offlineBadge {
    background: #203931; color: #a4e7c9; border-radius: 9px;
    padding: 3px 8px; font-weight: bold;
}
QToolButton, QPushButton, QComboBox {
    color: palette(button-text);
    background: palette(button); border: 1px solid #404957; border-radius: 7px;
    padding: 6px 9px; min-height: 16px;
}
QToolButton[commandIcon="true"], QWidget#toolbarSection QToolButton {
    padding: 7px; min-width: 24px; max-width: 24px; min-height: 24px; max-height: 24px;
}
QWidget#toolbarSection QToolButton::menu-indicator { image: none; }
QLabel#toolbarSectionTitle {
    color: #b5c2d3; font-size: 10px; font-weight: bold;
}
QToolButton:hover, QPushButton:hover, QComboBox:hover { background: #313a47; }
QToolButton:pressed, QPushButton:pressed, QComboBox:on { background: #394554; }
QToolButton:checked {
    background: #2c504b; color: #e2fff3; border-color: #5fb898;
}
QToolButton:checked:hover { background: #36645c; }
QToolButton#exportAction, QPushButton#openPhotosButton {
    background: #a0ebca; color: #10251c; border-color: #a0ebca;
    font-weight: bold; padding: 6px 14px;
}
QToolButton#exportAction:hover, QPushButton#openPhotosButton:hover { background: #baf5dc; }
QToolButton#exportAction:pressed, QPushButton#openPhotosButton:pressed { background: #7fd8b2; }
QToolButton:focus, QPushButton:focus, QComboBox:focus,
QToolButton#exportAction:focus, QPushButton#openPhotosButton:focus { border-color: #e2fff3; }
QToolButton:disabled, QPushButton:disabled, QComboBox:disabled, QToolButton#exportAction:disabled {
    background: palette(alternate-base); border-color: #303743; color: #9da9ba;
}
QPushButton#segment { border-radius: 0; padding: 6px 12px; min-width: 84px; }
QPushButton#segment[position="left"] {
    border-top-left-radius: 7px; border-bottom-left-radius: 7px; border-right: 0;
}
QPushButton#segment[position="middle"] { min-width: 44px; border-right: 0; }
QPushButton#segment[position="right"] {
    border-top-right-radius: 7px; border-bottom-right-radius: 7px;
}
QPushButton#segment:checked {
    background: #2c504b; color: #e2fff3; border-color: #5fb898; font-weight: bold;
}
QPushButton#segment:checked:disabled { background: #24302f; color: #9da9ba; }
QMenu {
    color: palette(window-text); background: palette(alternate-base);
    border: 1px solid #404957; padding: 4px;
}
QMenu::item { padding: 6px 24px; }
QMenu::item:selected {
    color: palette(highlighted-text); background: palette(highlight); border-radius: 4px;
}
QMenu::item:disabled, QCheckBox:disabled { color: #9da9ba; }
QToolTip {
    color: palette(tooltip-text); background: palette(tooltip-base);
    border: 1px solid #515e70; padding: 4px;
}
QFrame#libraryPanel {
    background: palette(alternate-base); border: 1px solid #303743; border-radius: 10px;
}
QLabel#sectionTitle { font-size: 16px; font-weight: bold; }
QLabel#previewTitle { font-size: 18px; font-weight: bold; }
QLabel#emptyTitle { font-size: 25px; font-weight: bold; }
QLabel[muted="true"] { color: #b5c2d3; }
QListWidget#gallery, QListWidget#subjects, QComboBox QAbstractItemView {
    color: palette(text); background: palette(base);
    selection-color: palette(highlighted-text); selection-background-color: palette(highlight);
    border: 1px solid #404957; border-radius: 6px;
}
QListWidget#gallery:focus, QListWidget#subjects:focus { border-color: #8ce2bf; }
QLineEdit, QSpinBox {
    color: palette(text); background: palette(base);
    border: 1px solid #404957; border-radius: 6px; padding: 6px;
}
QLineEdit:focus, QSpinBox:focus { border-color: #8ce2bf; }
QSpinBox:disabled { color: #9da9ba; background: palette(alternate-base); }
QListWidget::item:selected {
    color: palette(highlighted-text); background: palette(highlight); border-radius: 4px;
}
QListWidget::item:hover:!selected { color: palette(text); background: #283441; }
QListWidget#subjects::item { padding: 4px 6px; }
QStackedWidget#previewStage { background: palette(shadow); border-radius: 10px; }
QGraphicsView#previewCanvas { border: 0; }
QCheckBox { spacing: 5px; }
QStatusBar { color: #b5c2d3; background: palette(alternate-base); border-top: 1px solid #303743; }
"""


def configure_theme_palette(application):
    application.setStyle("Fusion")
    palette = application.style().standardPalette()
    colors = {
        QPalette.ColorRole.Window: "#15181e",
        QPalette.ColorRole.WindowText: "#f0f4fa",
        QPalette.ColorRole.Base: "#181d25",
        QPalette.ColorRole.AlternateBase: "#1d222b",
        QPalette.ColorRole.Text: "#f0f4fa",
        QPalette.ColorRole.PlaceholderText: "#b5c2d3",
        QPalette.ColorRole.Button: "#262e39",
        QPalette.ColorRole.ButtonText: "#f0f4fa",
        QPalette.ColorRole.BrightText: "#ffffff",
        QPalette.ColorRole.Light: "#515e70",
        QPalette.ColorRole.Midlight: "#404957",
        QPalette.ColorRole.Mid: "#373f4b",
        QPalette.ColorRole.Dark: "#181d25",
        QPalette.ColorRole.Shadow: PREVIEW_MATTE,
        QPalette.ColorRole.Highlight: "#2c504b",
        QPalette.ColorRole.HighlightedText: "#f5fbfb",
        QPalette.ColorRole.Accent: "#a0ebca",
        QPalette.ColorRole.Link: "#a0ebca",
        QPalette.ColorRole.LinkVisited: "#c5b8f5",
        QPalette.ColorRole.ToolTipBase: "#2a3441",
        QPalette.ColorRole.ToolTipText: "#f0f4fa",
    }
    for role, color in colors.items():
        palette.setColor(role, QColor(color))
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.ButtonText,
        QPalette.ColorRole.Text,
    ):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#9da9ba"))
    application.setPalette(palette)
