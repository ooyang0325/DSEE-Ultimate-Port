"""On-demand cached Before/After 0-48 kHz Spectrogram & PSD comparison widget."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ..batch_processor import SpectrogramComparison, compute_spectrogram_comparison
from .i18n import Translator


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

        self.figure = Figure(figsize=(5.2, 5.8), dpi=110)
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout.addWidget(self.canvas, 1)

        self.stats_label = QLabel("")
        self.stats_label.setObjectName("MutedText")
        self.stats_label.setTextFormat(Qt.TextFormat.RichText)
        self.stats_label.setWordWrap(True)
        layout.addWidget(self.stats_label)

        self.set_theme(dark_mode)

    def set_theme(self, dark_mode: bool) -> None:
        from .icons import make_icon
        from .themes import DARK_TOKENS, LIGHT_TOKENS

        self.dark_mode = dark_mode
        tk = DARK_TOKENS if dark_mode else LIGHT_TOKENS
        self.refresh_btn.setIcon(make_icon("retry", tk.muted, size=15))
        if self._current_comp is not None:
            self._render(self._current_comp)
        else:
            self._draw_empty()

    def retranslate(self) -> None:
        self.refresh_btn.setToolTip(self.tr_i18n.t("spec_recompute"))
        if self._current_comp is not None:
            self._render(self._current_comp)
        elif self._current_paths is None:
            self.info_label.setText(self.tr_i18n.t("spec_empty"))

    def show_track(self, input_path: Path, output_path: Path, *, force: bool = False) -> None:
        self._current_paths = (input_path, output_path)
        self.refresh_btn.setEnabled(True)
        key = f"{input_path.resolve()}|{output_path.resolve()}"
        if not force and key in self._cache:
            self._cache.move_to_end(key)
            self._current_comp = self._cache[key]
            self.info_label.setText(f"{input_path.name}  →  {output_path.name}")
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
            self.info_label.setText(f"{self._current_paths[0].name}  →  {self._current_paths[1].name}")
        self._current_comp = comp
        self._render(comp)

    def _on_failed(self, key: str, err: str) -> None:
        self.info_label.setText(f"Spectrogram error: {err}")

    def _draw_empty(self) -> None:
        from .themes import DARK_TOKENS, LIGHT_TOKENS

        tk = DARK_TOKENS if self.dark_mode else LIGHT_TOKENS
        self.figure.clear()
        self.figure.patch.set_facecolor(tk.paper_2)
        self.canvas.draw_idle()

    def _render(self, comp: SpectrogramComparison) -> None:
        from .themes import DARK_TOKENS, LIGHT_TOKENS

        tk = DARK_TOKENS if self.dark_mode else LIGHT_TOKENS
        bg = tk.paper_2
        ax_bg = tk.paper
        fg = tk.ink
        muted = tk.muted
        grid_c = tk.rule
        accent = tk.accent

        self.figure.clear()
        self.figure.patch.set_facecolor(bg)
        gs = self.figure.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 1.05], hspace=0.45)

        ax1 = self.figure.add_subplot(gs[0])
        ax2 = self.figure.add_subplot(gs[1])
        ax3 = self.figure.add_subplot(gs[2])

        vmin, vmax = -125.0, -25.0
        for ax, t, f, s, title, sr in (
            (ax1, comp.in_times, comp.in_freqs_khz, comp.in_spec_db, self.tr_i18n.t("spec_before"), comp.in_sr),
            (ax2, comp.out_times, comp.out_freqs_khz, comp.out_spec_db, self.tr_i18n.t("spec_after"), comp.out_sr),
        ):
            ax.set_facecolor(ax_bg)
            if len(t) > 1 and len(f) > 1:
                ax.pcolormesh(t, f, s, shading="auto", cmap="inferno", vmin=vmin, vmax=vmax)
            ax.set_ylim(0.0, 48.0)
            ax.axhline(20.0, color=accent, ls="--", lw=0.75, alpha=0.7)
            ax.axhline(24.0, color=tk.ok, ls="--", lw=0.75, alpha=0.7)
            ax.set_title(f"{title} · {sr / 1000:.1f} kHz", color=fg, fontsize=9.0, pad=4, loc="left")
            ax.set_ylabel("kHz", color=muted, fontsize=8.0)
            ax.tick_params(colors=muted, labelsize=7.5)
            for spine in ax.spines.values():
                spine.set_color(grid_c)

        ax3.set_facecolor(ax_bg)
        ax3.plot(comp.in_psd_freqs_khz, comp.in_psd_db, color=muted, lw=1.15, label=f"{comp.in_sr/1000:.1f}k")
        ax3.plot(comp.out_psd_freqs_khz, comp.out_psd_db, color=accent, lw=1.45, label=f"{comp.out_sr/1000:.1f}k")
        ax3.axvline(20.0, color=accent, ls=":", lw=0.8, alpha=0.65)
        ax3.axvline(24.0, color=tk.ok, ls=":", lw=0.8, alpha=0.65)
        ax3.set_xlim(0.0, 48.0)
        ax3.set_ylim(-145.0, -15.0)
        ax3.set_title(self.tr_i18n.t("spec_psd_title"), color=fg, fontsize=9.0, pad=4, loc="left")
        ax3.set_xlabel("kHz", color=muted, fontsize=8.0)
        ax3.set_ylabel("dB", color=muted, fontsize=8.0)
        ax3.grid(True, color=grid_c, alpha=0.5, lw=0.6)
        ax3.tick_params(colors=muted, labelsize=7.5)
        for spine in ax3.spines.values():
            spine.set_color(grid_c)
        leg = ax3.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor=bg, edgecolor=grid_c)
        for txt in leg.get_texts():
            txt.set_color(fg)

        self.figure.subplots_adjust(left=0.12, right=0.97, top=0.94, bottom=0.08)
        self.canvas.draw_idle()

        parts = []
        for label, (v_in, v_out) in comp.band_stats.items():
            s_in = f"{v_in:.1f}" if v_in is not None else "—"
            s_out = f"{v_out:.1f}" if v_out is not None else "—"
            parts.append(f"<b>{label}</b> {s_in}→{s_out}")
        self.stats_label.setText(" &nbsp;·&nbsp; ".join(parts))
