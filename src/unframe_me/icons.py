from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_SHAPES = {
    "folder": '<path d="M3 7V5h6l2 2h10v3M3 7v13h16l3-10H6L3 20"/>',
    "current": '<rect x="3" y="3" width="18" height="18" rx="3"/><path d="m10 8 6 4-6 4Z"/>',
    "all": '<path d="M7 3h12a2 2 0 0 1 2 2v12"/>'
    '<rect x="3" y="7" width="14" height="14" rx="2"/><path d="m8 11 5 3-5 3Z"/>',
    "cancel": '<rect x="5" y="5" width="14" height="14" rx="2"/>',
    "export": '<path d="M14 3H5v18h14V8l-5-5v5h5M12 11v7m-3-3 3 3 3-3"/>',
    "pdf": '<path d="M14 3H5v18h14V8l-5-5v5h5"/>'
    '<rect x="8" y="12" width="8" height="6" rx="1"/><path d="m8 17 3-3 2 2 2-1 1 1"/>',
    "settings": '<path d="M4 6h4m4 0h8M4 12h10m4 0h2M4 18h2m4 0h10"/>'
    '<circle cx="10" cy="6" r="2"/><circle cx="16" cy="12" r="2"/>'
    '<circle cx="8" cy="18" r="2"/>',
    "previous": '<path d="m14 5-7 7 7 7"/>',
    "next": '<path d="m10 5 7 7-7 7"/>',
    "fit": '<path d="M8 3H3v5m13-5h5v5M3 16v5h5m8 0h5v-5"/>'
    '<rect x="7" y="7" width="10" height="10" rx="1"/>',
    "fullscreen": '<path d="M9 3H3v6m12-6h6v6M3 15v6h6m6 0h6v-6"/>',
    "undo": '<path d="m9 4-6 6 6 6M3 10h11a6 6 0 0 1 0 12"/>',
    "reset": '<path d="M4 4v6h6M4 10a8 8 0 1 1 1 8"/>',
}


def toolbar_icon(name, color="#e3ebf5"):
    icon = QIcon()
    for mode, stroke in ((QIcon.Mode.Normal, color), (QIcon.Mode.Disabled, "#647080")):
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24">'
            f'<g fill="none" stroke="{stroke}" stroke-width="1.7" '
            f'stroke-linecap="round" stroke-linejoin="round">{_SHAPES[name]}</g></svg>'
        )
        renderer = QSvgRenderer(svg.encode("ascii"))
        for size in (24, 48, 72):
            image = QPixmap(size, size)
            image.fill(Qt.GlobalColor.transparent)
            painter = QPainter(image)
            renderer.render(painter)
            painter.end()
            icon.addPixmap(image, mode)
    return icon
