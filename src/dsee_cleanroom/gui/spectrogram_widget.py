"""Zero-matplotlib native PySide6 QPainter/QImage 0-48 kHz Spectrogram & PSD widget."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ..batch_processor import SpectrogramComparison, compute_spectrogram_comparison
from .i18n import Translator
from .icons import make_icon
from .themes import DARK_TOKENS, LIGHT_TOKENS


def _build_inferno_lut() -> np.ndarray:
    """Smooth 256-entry RGB Inferno colormap LUT (pure NumPy, zero matplotlib/PIL)."""
    stops_x = np.array([0.0, 0.14, 0.30, 0.48, 0.66, 0.84, 1.0], dtype=np.float32)
    stops_rgb = np.array(
        [
            [8, 10, 18],      # deep night floor
            [36, 14, 72],     # indigo
            [108, 24, 110],   # magenta
            [180, 54, 88],    # crimson
            [232, 112, 42],   # orange
            [250, 188, 52],   # amber gold
            [252, 248, 168],  # bright peak
        ],
        dtype=np.float32,
    )
    grid = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.empty((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(grid, stops_x, stops_rgb[:, c]), 0, 255).astype(np.uint8)
    return lut


_INFERNO_LUT = _build_inferno_lut()


def _spec_to_qimage(spec_db: np.ndarray, freqs_khz: np.ndarray, *, max_khz: float = 48.0) -> QImage:
    """Convert (F, T) dB spectrogram into a 0..48 kHz RGB888 QImage (top=48 kHz, bottom=0 kHz)."""
    vmin, vmax = -125.0, -25.0
    n_f, n_t = spec_db.shape
    out_h = 192
    # Map target rows (0=48 kHz .. out_h-1=0 kHz) to source frequency bins
    target_f = np.linspace(max_khz, 0.0, out_h, dtype=np.float32)
    src_max = float(freqs_khz[-1]) if len(freqs_khz) else 24.0
    idx = np.clip(np.searchsorted(freqs_khz, target_f), 0, max(0, n_f - 1))
    canvas_db = spec_db[idx, :].copy()
    canvas_db[target_f > src_max + 0.1] = vmin

    norm = np.clip((canvas_db - vmin) / (vmax - vmin), 0.0, 1.0)
    lut_idx = (norm * 255.0).astype(np.uint8)
    rgb = np.ascontiguousarray(_INFERNO_LUT[lut_idx])  # (H, T, 3)
    h, w, _ = rgb.shape
    img = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888)
    return img.copy()


class _NativeSpectrumCanvas(QWidget):
    """Crisp HiDPI QPainter canvas drawing Before/After 0-48 kHz spectrograms & PSD curves."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(380)
        self._comp: SpectrogramComparison | None = None
        self._before_img: QImage | None = None
        self._after_img: QImage | None = None
        self._dark = True
        self._lbl_before = "Before"
        self._lbl_after = "DSEE Ultimate"
        self._lbl_psd = "PSD (0–48 kHz)"

    def set_theme(self, dark: bool) -> None:
        self._dark = dark
        self.update()

    def set_labels(self, before: str, after: str, psd: str) -> None:
        self._lbl_before = before
        self._lbl_after = after
        self._lbl_psd = psd
        self.update()

    def set_comparison(self, comp: SpectrogramComparison | None) -> None:
        self._comp = comp
        if comp is not None:
            self._before_img = _spec_to_qimage(comp.in_spec_db, comp.in_freqs_khz)
            self._after_img = _spec_to_qimage(comp.out_spec_db, comp.out_freqs_khz)
        else:
            self._before_img = None
            self._after_img = None
        self.update()

    def paintEvent(self, event) -> None:
        tk = DARK_TOKENS if self._dark else LIGHT_TOKENS
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.fillRect(self.rect(), QColor(tk.paper_2))

        if self._comp is None or self._before_img is None or self._after_img is None:
            p.end()
            return

        w = float(self.width())
        h = float(self.height())
        pad_l = 34.0
        pad_r = 8.0
        gap = 24.0
        plot_w = max(60.0, w - pad_l - pad_r)
        panel_h = max(60.0, (h - 22.0 - 2.0 * gap - 18.0) / 3.0)

        title_font = QFont(self.font())
        title_font.setPointSizeF(8.5)
        title_font.setWeight(QFont.Weight.DemiBold)
        axis_font = QFont(self.font())
        axis_font.setPointSizeF(7.5)

        y0 = 16.0
        self._draw_spec_panel(
            p,
            QRectF(pad_l, y0, plot_w, panel_h),
            self._before_img,
            f"{self._lbl_before} · {self._comp.in_sr / 1000:.1f} kHz",
            tk,
            title_font,
            axis_font,
        )
        y1 = y0 + panel_h + gap
        self._draw_spec_panel(
            p,
            QRectF(pad_l, y1, plot_w, panel_h),
            self._after_img,
            f"{self._lbl_after} · {self._comp.out_sr / 1000:.1f} kHz",
            tk,
            title_font,
            axis_font,
        )
        y2 = y1 + panel_h + gap
        self._draw_psd_panel(
            p,
            QRectF(pad_l, y2, plot_w, panel_h),
            self._comp,
            tk,
            title_font,
            axis_font,
        )
        p.end()

    def _draw_spec_panel(
        self,
        p: QPainter,
        rect: QRectF,
        img: QImage,
        title: str,
        tk,
        title_font: QFont,
        axis_font: QFont,
    ) -> None:
        p.setFont(title_font)
        p.setPen(QColor(tk.ink))
        p.drawText(QRectF(rect.left(), rect.top() - 16.0, rect.width(), 14.0), Qt.AlignmentFlag.AlignLeft, title)

        clip = QPainterPath()
        clip.addRoundedRect(rect, 8.0, 8.0)
        p.save()
        p.setClipPath(clip)
        p.drawImage(rect, img)

        # Dashed 20 kHz & 24 kHz reference lines
        for khz, col in ((20.0, tk.accent), (24.0, tk.ok)):
            y_line = rect.bottom() - (khz / 48.0) * rect.height()
            pen = QPen(QColor(col), 1.0, Qt.PenStyle.DashLine)
            pen.setDashPattern([4.0, 4.0])
            p.setPen(pen)
            p.drawLine(int(rect.left()), int(y_line), int(rect.right()), int(y_line))
        p.restore()

        p.setPen(QPen(QColor(tk.rule), 1.0))
        p.drawRoundedRect(rect, 8.0, 8.0)

        # Y-axis kHz labels
        p.setFont(axis_font)
        p.setPen(QColor(tk.muted))
        for khz in (0, 24, 48):
            y_pos = rect.bottom() - (khz / 48.0) * rect.height()
            p.drawText(
                QRectF(0.0, y_pos - 6.0, rect.left() - 5.0, 12.0),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{khz}k",
            )

    def _draw_psd_panel(
        self,
        p: QPainter,
        rect: QRectF,
        comp: SpectrogramComparison,
        tk,
        title_font: QFont,
        axis_font: QFont,
    ) -> None:
        p.setFont(title_font)
        p.setPen(QColor(tk.ink))
        p.drawText(QRectF(rect.left(), rect.top() - 16.0, rect.width(), 14.0), Qt.AlignmentFlag.AlignLeft, self._lbl_psd)

        clip = QPainterPath()
        clip.addRoundedRect(rect, 8.0, 8.0)
        p.save()
        p.setClipPath(clip)
        p.fillRect(rect, QColor(tk.paper))

        db_min, db_max = -145.0, -15.0
        # Gridlines
        p.setPen(QPen(QColor(tk.rule), 0.8))
        for khz in (12, 24, 36):
            x = rect.left() + (khz / 48.0) * rect.width()
            p.drawLine(int(x), int(rect.top()), int(x), int(rect.bottom()))
        for db in (-120, -80, -40):
            y = rect.bottom() - ((db - db_min) / (db_max - db_min)) * rect.height()
            p.drawLine(int(rect.left()), int(y), int(rect.right()), int(y))

        def _plot_curve(freqs: np.ndarray, psd: np.ndarray, color: str, width: float) -> None:
            if len(freqs) < 2:
                return
            # Subsample to ~240 points for crisp smooth rendering
            step = max(1, len(freqs) // 240)
            fs = freqs[::step]
            ys = np.clip(psd[::step], db_min, db_max)
            path = QPainterPath()
            for i, (fv, dv) in enumerate(zip(fs, ys)):
                px = rect.left() + (float(fv) / 48.0) * rect.width()
                py = rect.bottom() - ((float(dv) - db_min) / (db_max - db_min)) * rect.height()
                if i == 0:
                    path.moveTo(px, py)
                else:
                    path.lineTo(px, py)
            p.setPen(QPen(QColor(color), width))
            p.drawPath(path)

        _plot_curve(comp.in_psd_freqs_khz, comp.in_psd_db, tk.muted, 1.3)
        _plot_curve(comp.out_psd_freqs_khz, comp.out_psd_db, tk.accent, 1.6)
        p.restore()

        p.setPen(QPen(QColor(tk.rule), 1.0))
        p.drawRoundedRect(rect, 8.0, 8.0)

        p.setFont(axis_font)
        p.setPen(QColor(tk.muted))
        for db in (-120, -80, -40):
            y = rect.bottom() - ((db - db_min) / (db_max - db_min)) * rect.height()
            p.drawText(
                QRectF(0.0, y - 6.0, rect.left() - 5.0, 12.0),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{db}",
            )
        for khz in (0, 12, 24, 36, 48):
            x = rect.left() + (khz / 48.0) * rect.width()
            align = Qt.AlignmentFlag.AlignLeft if khz == 0 else (Qt.AlignmentFlag.AlignRight if khz == 48 else Qt.AlignmentFlag.AlignHCenter)
            rx = x if khz == 0 else (x - 28.0 if khz == 48 else x - 16.0)
            p.drawText(QRectF(rx, rect.bottom() + 2.0, 32.0, 14.0), align, f"{khz}k")


class _SpectrogramWorker(QThread):
    ready = Signal(str, object)
    failed = Signal(str, str)

    def __init__(self, cache_key: str, input_path: Path, output_path: Path) -> None:
        super().__init__()
        self.cache_key = cache_key
        self.input_path = input_path
        self.output_path = output_path

    def run(self) -> None:
        try:
            comp = compute_spectrogram_comparison(self.input_path, self.output_path, max_sec=25.0)
            self.ready.emit(self.cache_key, comp)
        except Exception as exc:
            self.failed.emit(self.cache_key, str(exc))


class SpectrogramCompareWidget(QWidget):
    def __init__(self, translator: Translator, dark_mode: bool = True, parent=None) -> None:
        super().__init__(parent)
        self.tr_i18n = translator
        self.dark_mode = dark_mode
        self._cache: OrderedDict[str, SpectrogramComparison] = OrderedDict()
        self._worker: _SpectrogramWorker | None = None
        self._current_paths: tuple[Path, Path] | None = None
        self._current_comp: SpectrogramComparison | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.info_label = QLabel(self.tr_i18n.t("spec_empty"))
        self.info_label.setObjectName("MutedText")
        self.info_label.setWordWrap(True)
        self.refresh_btn = QPushButton()
        self.refresh_btn.setObjectName("IconBtn")
        self.refresh_btn.setToolTip(self.tr_i18n.t("spec_recompute"))
        self.refresh_btn.setEnabled(False)
        self.refresh_btn.clicked.connect(self._recompute)
        top.addWidget(self.info_label, 1)
        top.addWidget(self.refresh_btn)
        layout.addLayout(top)

        self.canvas = _NativeSpectrumCanvas()
        layout.addWidget(self.canvas, 1)

        self.stats_label = QLabel("")
        self.stats_label.setObjectName("MutedText")
        self.stats_label.setTextFormat(Qt.TextFormat.RichText)
        self.stats_label.setWordWrap(True)
        layout.addWidget(self.stats_label)

        self.set_theme(dark_mode)
        self.retranslate()

    def set_theme(self, dark_mode: bool) -> None:
        self.dark_mode = dark_mode
        tk = DARK_TOKENS if dark_mode else LIGHT_TOKENS
        self.refresh_btn.setIcon(make_icon("retry", tk.muted, size=15))
        self.canvas.set_theme(dark_mode)

    def retranslate(self) -> None:
        self.refresh_btn.setToolTip(self.tr_i18n.t("spec_recompute"))
        self.canvas.set_labels(
            self.tr_i18n.t("spec_before"),
            self.tr_i18n.t("spec_after"),
            self.tr_i18n.t("spec_psd_title"),
        )
        if self._current_paths is None:
            self.info_label.setText(self.tr_i18n.t("spec_empty"))

    def show_track(self, input_path: Path, output_path: Path, *, force: bool = False) -> None:
        self._current_paths = (input_path, output_path)
        self.refresh_btn.setEnabled(True)
        key = f"{input_path.resolve()}|{output_path.resolve()}"
        if not force and key in self._cache:
            self._cache.move_to_end(key)
            self._current_comp = self._cache[key]
            self.info_label.setText(f"{input_path.name} → {output_path.name}")
            self._render(self._current_comp)
            return

        self.info_label.setText(self.tr_i18n.t("spec_computing"))
        self.stats_label.setText("")
        self._worker = _SpectrogramWorker(key, input_path, output_path)
        self._worker.ready.connect(self._on_ready)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _recompute(self) -> None:
        if self._current_paths is not None:
            self.show_track(self._current_paths[0], self._current_paths[1], force=True)

    def _on_ready(self, key: str, comp: SpectrogramComparison) -> None:
        self._cache[key] = comp
        self._cache.move_to_end(key)
        while len(self._cache) > 12:
            self._cache.popitem(last=False)
        if self._current_paths is not None:
            cur_key = f"{self._current_paths[0].resolve()}|{self._current_paths[1].resolve()}"
            if cur_key != key:
                return
            self.info_label.setText(f"{self._current_paths[0].name} → {self._current_paths[1].name}")
        self._current_comp = comp
        self._render(comp)

    def _on_failed(self, key: str, err: str) -> None:
        self.info_label.setText(f"Error: {err}")

    def _render(self, comp: SpectrogramComparison) -> None:
        self.canvas.set_comparison(comp)
        parts = []
        for label, (v_in, v_out) in comp.band_stats.items():
            s_in = f"{v_in:.1f}" if v_in is not None else "—"
            s_out = f"{v_out:.1f}" if v_out is not None else "—"
            parts.append(f"<b>{label}</b> {s_in}→{s_out}")
        self.stats_label.setText(" &nbsp;·&nbsp; ".join(parts))
