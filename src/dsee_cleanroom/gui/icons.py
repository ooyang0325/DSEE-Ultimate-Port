"""Crisp HiDPI vector SVG icon factory (consistent 1.65px stroke, zero emoji)."""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_SVG_PATHS: dict[str, str] = {
    "brand": (
        '<path d="M3 12h2.2M7.6 8v8M12 4.5v15M16.4 7v10M20.8 10.5v3"/>'
    ),
    "add_file": (
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<path d="M14 2v6h6M12 18v-6M9 15h6"/>'
    ),
    "add_folder": (
        '<path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/>'
        '<path d="M12 11v6M9 14h6"/>'
    ),
    "folder": (
        '<path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/>'
    ),
    "folder_open": (
        '<path d="M2 7a2 2 0 0 1 2-2h4.5l2 2.5H20a2 2 0 0 1 2 2v1.5"/>'
        '<path d="M2 10.5h17.5a2 2 0 0 1 1.9 2.5l-1.5 5.5a2 2 0 0 1-1.9 1.5H4a2 2 0 0 1-2-2z"/>'
    ),
    "trash": (
        '<path d="M3 6h18M8 6V4a1.5 1.5 0 0 1 1.5-1.5h5A1.5 1.5 0 0 1 16 4v2"/>'
        '<path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/>'
        '<path d="M10 11v6M14 11v6"/>'
    ),
    "clear": (
        '<path d="M18 6L6 18M6 6l12 12"/>'
    ),
    "retry": (
        '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>'
    ),
    "play": (
        '<polygon points="6,4 20,12 6,20" fill="currentColor" stroke="none"/>'
    ),
    "pause": (
        '<rect x="6" y="4" width="4" height="16" rx="1" fill="currentColor" stroke="none"/>'
        '<rect x="14" y="4" width="4" height="16" rx="1" fill="currentColor" stroke="none"/>'
    ),
    "stop": (
        '<rect x="5" y="5" width="14" height="14" rx="2" fill="currentColor" stroke="none"/>'
    ),
    "sliders": (
        '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3"/>'
        '<path d="M1 14h6M9 8h6M17 16h6"/>'
    ),
    "spectrum": (
        '<path d="M3 18h18M5 18v-5M9 18v-9M13 18v-12M17 18v-7M20 18v-3"/>'
    ),
    "terminal": (
        '<path d="M4 17l6-5-6-5M12 19h8"/>'
    ),
    "key": (
        '<circle cx="8" cy="15" r="4"/>'
        '<path d="M10.85 12.15L19 4M16 7l3 3M19 4l2 2"/>'
    ),
    "cloud_down": (
        '<path d="M20 16.2A4.5 4.5 0 0 0 17.5 8h-1.8A7 7 0 1 0 4 14.9"/>'
        '<path d="M12 12v9M8.5 17.5L12 21l3.5-3.5"/>'
    ),
    "chip": (
        '<rect x="6" y="6" width="12" height="12" rx="2"/>'
        '<path d="M9 1v3M15 1v3M9 20v3M15 20v3M1 9h3M1 15h3M20 9h3M20 15h3"/>'
    ),
    "sun": (
        '<circle cx="12" cy="12" r="4"/>'
        '<path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41'
        'M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/>'
    ),
    "moon": (
        '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>'
    ),
    "drop_audio": (
        '<path d="M12 16V4M7.5 8.5L12 4l4.5 4.5"/>'
        '<path d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>'
    ),
    "check": (
        '<path d="M20 6L9 17l-5-5"/>'
    ),
    "alert": (
        '<circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16.5h.01"/>'
    ),
    "chevron_right": (
        '<path d="M9 6l6 6-6 6"/>'
    ),
    "chevron_down": (
        '<path d="M6 9l6 6 6-6"/>'
    ),
}


def render_svg_pixmap(name: str, color: str, size: int = 18, dpr: float = 2.0) -> QPixmap:
    inner = _SVG_PATHS.get(name, "")
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="1.75" '
        f'stroke-linecap="round" stroke-linejoin="round" color="{color}">'
        f"{inner}</svg>"
    )
    px_size = max(16, int(round(size * dpr)))
    pm = QPixmap(px_size, px_size)
    pm.fill(Qt.GlobalColor.transparent)
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    renderer.render(painter, QRectF(0, 0, px_size, px_size))
    painter.end()
    pm.setDevicePixelRatio(dpr)
    return pm


def make_icon(name: str, color: str, size: int = 16, dpr: float = 2.0) -> QIcon:
    icon = QIcon()
    icon.addPixmap(render_svg_pixmap(name, color, size=size, dpr=dpr))
    return icon
