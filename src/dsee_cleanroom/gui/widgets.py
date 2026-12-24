"""Tactile Qt widgets with Apple HIG concentric geometry & Ribbon material craft."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, Property, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from .icons import render_svg_pixmap


class ToggleSwitch(QAbstractButton):
    """Apple HIG 38x22 capsule toggle switch with 2px concentric thumb inset."""

    def __init__(self, checked: bool = False, parent=None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(38, 22)

        self._pos = 1.0 if checked else 0.0
        self._track_off = QColor("#1f2533")
        self._track_border = QColor("#30384b")
        self._track_on = QColor("#d9a45b")
        self._knob_off = QColor("#ebe8e0")
        self._knob_on = QColor("#1a140c")

        self._anim = QPropertyAnimation(self, b"knobPos", self)
        self._anim.setDuration(150)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.toggled.connect(self._animate)

    def set_palette_colors(
        self,
        *,
        track_off: str,
        track_border: str,
        track_on: str,
        knob_off: str,
        knob_on: str,
    ) -> None:
        self._track_off = QColor(track_off)
        self._track_border = QColor(track_border)
        self._track_on = QColor(track_on)
        self._knob_off = QColor(knob_off)
        self._knob_on = QColor(knob_on)
        self.update()

    def _get_pos(self) -> float:
        return self._pos

    def _set_pos(self, val: float) -> None:
        self._pos = float(val)
        self.update()

    knobPos = Property(float, _get_pos, _set_pos)

    def _animate(self, checked: bool) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def sizeHint(self) -> QSize:
        return QSize(38, 22)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        rad = r.height() / 2.0

        if self.isChecked():
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(self._track_on if self.isEnabled() else self._track_on.darker(150))
            p.drawRoundedRect(r, rad, rad)
        else:
            p.setPen(QPen(self._track_border, 1.0))
            p.setBrush(self._track_off)
            p.drawRoundedRect(r, rad, rad)

        # Apple HIG concentric thumb: 2px inset -> 18px diameter circle inside 22px capsule
        inset = 2.0
        knob_d = self.height() - 2.0 * inset
        x = inset + self._pos * (self.width() - 2.0 * inset - knob_d)
        knob_rect = QRectF(x, inset, knob_d, knob_d)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._knob_on if self.isChecked() else self._knob_off)
        p.drawEllipse(knob_rect)
        p.end()


class SegmentedControl(QFrame):
    """Apple HIG concentric segmented control (10px outer radius, 3px padding -> 7px inner pills)."""

    currentChanged = Signal(object)

    def __init__(self, options: list[tuple[str, object]], parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("SegmentedControl")
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: list[tuple[QPushButton, object]] = []

        lay = QHBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(2)

        for idx, (label, val) in enumerate(options):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setObjectName("SegmentBtn")
            self._group.addButton(btn, idx)
            lay.addWidget(btn, 1)
            self._buttons.append((btn, val))

        if self._buttons:
            self._buttons[0][0].setChecked(True)
        self._group.idClicked.connect(self._on_clicked)

    def _on_clicked(self, idx: int) -> None:
        if 0 <= idx < len(self._buttons):
            self.currentChanged.emit(self._buttons[idx][1])

    def current_data(self):
        idx = self._group.checkedId()
        if 0 <= idx < len(self._buttons):
            return self._buttons[idx][1]
        return self._buttons[0][1] if self._buttons else None

    def set_current_data(self, target) -> None:
        for btn, val in self._buttons:
            if val == target or str(val) == str(target):
                btn.setChecked(True)
                return

    def set_labels(self, labels: list[str]) -> None:
        for (btn, _), text in zip(self._buttons, labels):
            btn.setText(text)


class DropZoneWidget(QFrame):
    """Empty-state interactive drop canvas with crisp 16px rounded dashed guide and icon actions."""

    files_dropped = Signal(list)
    add_files_clicked = Signal()
    add_folder_clicked = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("DropZone")
        self.setAcceptDrops(True)
        self._dragging = False
        self._icon_color = "#8892a6"
        self._accent_color = "#d9a45b"
        self._border_color = "#262e3e"
        self._fill_drag = QColor(217, 164, 91, 18)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(36, 36, 36, 36)
        outer.addStretch(1)

        self.icon_lbl = QLabel()
        self.icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(self.icon_lbl)
        outer.addSpacing(12)

        self.title_lbl = QLabel()
        self.title_lbl.setObjectName("DropTitle")
        self.title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(self.title_lbl)
        outer.addSpacing(18)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        btn_row.addStretch(1)
        self.file_btn = QPushButton()
        self.file_btn.setObjectName("DropActionBtn")
        self.file_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.file_btn.clicked.connect(self.add_files_clicked.emit)
        self.folder_btn = QPushButton()
        self.folder_btn.setObjectName("DropActionBtn")
        self.folder_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.folder_btn.clicked.connect(self.add_folder_clicked.emit)
        btn_row.addWidget(self.file_btn)
        btn_row.addWidget(self.folder_btn)
        btn_row.addStretch(1)
        outer.addLayout(btn_row)
        outer.addStretch(1)

        self._refresh_icon()

    def set_theme_colors(self, *, icon_color: str, accent_color: str, border_color: str, drag_tint: QColor) -> None:
        self._icon_color = icon_color
        self._accent_color = accent_color
        self._border_color = border_color
        self._fill_drag = drag_tint
        self._refresh_icon()
        self.update()

    def _refresh_icon(self) -> None:
        c = self._accent_color if self._dragging else self._icon_color
        self.icon_lbl.setPixmap(render_svg_pixmap("drop_audio", c, size=36, dpr=2.0))

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(18.5, 18.5, self.width() - 37.0, self.height() - 37.0)
        path = QPainterPath()
        path.addRoundedRect(r, 16.0, 16.0)
        if self._dragging:
            p.fillPath(path, self._fill_drag)
        pen = QPen(QColor(self._accent_color if self._dragging else self._border_color), 1.25)
        pen.setStyle(Qt.PenStyle.DashLine)
        pen.setDashPattern([5.0, 5.0])
        p.setPen(pen)
        p.drawPath(path)
        p.end()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            self._dragging = True
            self._refresh_icon()
            self.update()
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragLeaveEvent(self, event) -> None:
        self._dragging = False
        self._refresh_icon()
        self.update()
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self._dragging = False
        self._refresh_icon()
        self.update()
        if event.mimeData().hasUrls():
            paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
            if paths:
                self.files_dropped.emit(paths)
            event.acceptProposedAction()
        else:
            super().dropEvent(event)
