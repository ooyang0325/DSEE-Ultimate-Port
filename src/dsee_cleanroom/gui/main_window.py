"""DSEE Ultimate — Ribbon x Apple HIG concentric desktop interface (PySide6 / Qt6)."""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PySide6.QtCore import QSettings, QSize, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QDragEnterEvent, QDropEvent, QFont, QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..audio_io import SUPPORTED_AUDIO_EXTS
from ..backends import detect_accelerators
from ..batch_processor import (
    PRESETS,
    BatchSettings,
    PipelineCache,
    TrackItem,
    discover_audio_files,
    inspect_track_preview,
    process_single_track,
    resolve_effective_workers,
    resolve_output_path,
)
from ..weight_selector import ALL_DRANGEPARA_FILES
from ..weight_sync import inspect_weights_dir
from .i18n import Translator
from .icons import make_icon, render_svg_pixmap
from .spectrogram_widget import SpectrogramCompareWidget
from .themes import DARK_TOKENS, LIGHT_TOKENS, ThemeTokens, build_stylesheet
from .weights_dialog import WeightsSyncDialog
from .widgets import DropZoneWidget, SegmentedControl, ToggleSwitch


def enable_hidpi_sharp_text() -> None:
    """Configure Windows PerMonitorV2 DPI awareness + Qt6 PassThrough rounding before QApplication."""
    if os.name == "nt":
        try:
            # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
            ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except Exception:
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                pass
    try:
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
    except Exception:
        pass


def configure_sharp_app_font(app: QApplication) -> None:
    """Use crisp platform UI fonts in pt units with full ClearType/DirectWrite hinting."""
    font = QFont()
    if sys.platform == "win32":
        font.setFamilies(["Segoe UI Variable Text", "Segoe UI", "Microsoft JhengHei UI"])
    elif sys.platform == "darwin":
        font.setFamilies(["SF Pro Text", "PingFang TC", "Helvetica Neue"])
    else:
        font.setFamilies(["Inter", "Noto Sans CJK TC", "DejaVu Sans"])
    font.setPointSizeF(9.5)
    font.setHintingPreference(QFont.HintingPreference.PreferFullHinting)
    font.setStyleStrategy(
        QFont.StyleStrategy.PreferAntialias | QFont.StyleStrategy.PreferQuality
    )
    app.setFont(font)


def _fmt_duration(sec: float) -> str:
    s = max(0, int(round(sec)))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def _default_weights_dir() -> Path:
    candidates = [Path.cwd() / "vendor"]
    if getattr(sys, "frozen", False):
        candidates.insert(0, Path(sys.executable).resolve().parent / "vendor")
    for c in candidates:
        if (c / "dsx_param_file.bin").is_file():
            return c
    return candidates[0]


def _make_hairline() -> QFrame:
    line = QFrame()
    line.setObjectName("Hairline")
    return line


def _short_backend_label(name: str) -> str:
    mapping = {
        "xpu": "Intel XPU",
        "cuda": "CUDA",
        "rocm": "ROCm",
        "mps": "Apple MPS",
        "mlx": "Apple MLX",
        "directml": "DirectML",
        "coreml": "CoreML",
        "tensorrt": "TensorRT",
        "openvino": "OpenVINO",
        "torch-cpu": "PyTorch CPU",
        "ort-cpu": "ORT CPU",
        "numpy": "NumPy CPU",
    }
    return mapping.get(name.lower(), name.upper())


class _ProbeFilesThread(QThread):
    track_ready = Signal(object)
    finished_all = Signal(int)

    def __init__(self, raw_entries: list[tuple[Path, Path | None]], start_id: int, settings: BatchSettings) -> None:
        super().__init__()
        self.raw_entries = raw_entries
        self.start_id = start_id
        self.settings = settings
        self._cancel = False

    def stop(self) -> None:
        self._cancel = True

    def run(self) -> None:
        count = 0
        for idx, (fp, root_dir) in enumerate(self.raw_entries):
            if self._cancel:
                break
            item = TrackItem(track_id=self.start_id + idx, input_path=fp, root_dir=root_dir)
            try:
                inspect_track_preview(item, self.settings)
            except Exception as exc:
                item.status = "error"
                item.message = str(exc)
            self.track_ready.emit(item)
            count += 1
        self.finished_all.emit(count)


class _BatchRunnerThread(QThread):
    track_progress = Signal(int, float)
    track_updated = Signal(object)
    log_message = Signal(str)
    batch_finished = Signal(int, int, int, float)

    def __init__(self, tracks: list[TrackItem], settings: BatchSettings, cache: PipelineCache) -> None:
        super().__init__()
        self.tracks = tracks
        self.settings = settings
        self.cache = cache
        self.cancel_event = threading.Event()
        self.pause_event = threading.Event()

    def set_paused(self, paused: bool) -> None:
        if paused:
            self.pause_event.set()
        else:
            self.pause_event.clear()

    def cancel(self) -> None:
        self.cancel_event.set()
        self.pause_event.clear()

    def run(self) -> None:
        t0 = time.perf_counter()
        workers = resolve_effective_workers(self.settings)
        self.log_message.emit(
            f"[START] {len(self.tracks)} tracks · {self.settings.backend} · "
            f"{self.settings.output_rate // 1000} kHz {self.settings.output_format} · {workers}w"
        )

        ok_cnt = 0
        skip_cnt = 0
        err_cnt = 0

        def _run_one(track: TrackItem) -> TrackItem:
            if self.cancel_event.is_set():
                track.status = "cancelled"
                return track
            self.track_updated.emit(track)

            def _prog(pct: float) -> None:
                self.track_progress.emit(track.track_id, pct)

            return process_single_track(
                track,
                self.settings,
                self.cache,
                progress_cb=_prog,
                cancel_event=self.cancel_event,
                pause_event=self.pause_event,
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_one, tr) for tr in self.tracks]
            for fut in as_completed(futs):
                tr = fut.result()
                self.track_updated.emit(tr)
                if tr.status == "done":
                    ok_cnt += 1
                    self.log_message.emit(
                        f"[OK] {tr.input_path.name} -> {tr.output_path.name if tr.output_path else ''} "
                        f"({tr.detected_weight}, B{tr.detected_cutoff}, {tr.speed_rt:.1f}x RT)"
                    )
                elif tr.status == "skipped":
                    skip_cnt += 1
                    self.log_message.emit(f"[SKIP] {tr.input_path.name}: {tr.message}")
                elif tr.status == "cancelled":
                    self.log_message.emit(f"[CANCEL] {tr.input_path.name}")
                else:
                    err_cnt += 1
                    self.log_message.emit(f"[ERR] {tr.input_path.name}: {tr.message}")

        self.batch_finished.emit(ok_cnt, skip_cnt, err_cnt, time.perf_counter() - t0)


class _DropQueueTable(QTableWidget):
    files_dropped = Signal(list)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DropOnly)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        if event.mimeData().hasUrls():
            paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
            if paths:
                self.files_dropped.emit(paths)
            event.acceptProposedAction()
        else:
            super().dropEvent(event)


class DseeMainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.qsettings = QSettings("DseeUltimatePort", "DseeUltimate")
        self.lang = str(self.qsettings.value("ui/lang", "zh_TW"))
        self.dark_mode = str(self.qsettings.value("ui/theme", "dark")) != "light"
        self.tr_i18n = Translator(self.lang)
        self._weights_dir: Path = _default_weights_dir()

        self._tracks: list[TrackItem] = []
        self._track_row_by_id: dict[int, int] = {}
        self._next_track_id = 1
        self._pipeline_cache = PipelineCache(max_entries=4)
        self._probe_thread: _ProbeFilesThread | None = None
        self._batch_thread: _BatchRunnerThread | None = None
        self._batch_total_count = 0
        self._batch_done_count = 0
        self._batch_rt_samples: list[float] = []
        self._batch_audio_remaining = 0.0
        self._switches: list[ToggleSwitch] = []
        self._adv_open = False

        self.setAcceptDrops(True)
        self.resize(1240, 780)
        self.setMinimumSize(980, 620)

        self._build_ui()
        self._restore_settings()
        self._apply_theme()
        self._retranslate_ui()
        self._refresh_weights_pill()

    def _tokens(self) -> ThemeTokens:
        return DARK_TOKENS if self.dark_mode else LIGHT_TOKENS

    # ------------------------------------------------------------------ UI Layout
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 1. Slim 50px Top Bar (hairline bottom rule, zero card wrapper)
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(52)
        tb = QHBoxLayout(top_bar)
        tb.setContentsMargins(18, 0, 14, 0)
        tb.setSpacing(10)

        self.brand_icon_lbl = QLabel()
        self.brand_title_lbl = QLabel("DSEE Ultimate")
        self.brand_title_lbl.setObjectName("BrandTitle")
        tb.addWidget(self.brand_icon_lbl)
        tb.addWidget(self.brand_title_lbl)
        tb.addSpacing(14)

        # Compact preset segmented switcher (32px height -> 10px vertical breathing room in 52px TopBar)
        self.preset_seg = SegmentedControl(
            [
                ("192k FLAC 32", "hires_192_flac32"),
                ("192k FLAC 24", "hires_192_flac"),
                ("96k FLAC", "balanced_96_flac"),
                ("192k WAV", "master_192_wav32"),
            ]
        )
        self.preset_seg.setFixedHeight(32)
        self.preset_seg.currentChanged.connect(self._on_preset_selected)
        tb.addWidget(self.preset_seg, 0, Qt.AlignmentFlag.AlignVCenter)
        tb.addStretch(1)

        # Weights capsule button (opens unified local/sync dialog)
        self.weights_btn = QPushButton()
        self.weights_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.weights_btn.setIconSize(QSize(14, 14))
        self.weights_btn.clicked.connect(self._open_weights_dialog)
        tb.addWidget(self.weights_btn)

        # Quiet hardware indicator pill (vector chip icon + concise name, zero emoji)
        self._accelerators = detect_accelerators()
        hw_pill = QFrame()
        hw_pill.setObjectName("HwPill")
        hw_lay = QHBoxLayout(hw_pill)
        hw_lay.setContentsMargins(10, 3, 11, 3)
        hw_lay.setSpacing(6)
        self.hw_icon_lbl = QLabel()
        self.hw_text_lbl = QLabel(_short_backend_label(self._accelerators[0].name))
        self.hw_text_lbl.setObjectName("HwPillText")
        hw_lay.addWidget(self.hw_icon_lbl)
        hw_lay.addWidget(self.hw_text_lbl)
        tb.addWidget(hw_pill)

        # Language & Theme minimal utility buttons
        self.lang_btn = QPushButton("EN" if self.lang == "zh_TW" else "繁")
        self.lang_btn.setObjectName("IconBtn")
        self.lang_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lang_btn.clicked.connect(self._toggle_lang)
        tb.addWidget(self.lang_btn)

        self.theme_btn = QPushButton()
        self.theme_btn.setObjectName("IconBtn")
        self.theme_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.theme_btn.setIconSize(QSize(16, 16))
        self.theme_btn.clicked.connect(self._toggle_theme)
        tb.addWidget(self.theme_btn)

        root.addWidget(top_bar)

        # 2. Main Split Body (Left Primary Queue Canvas | Right 380px Inspector Rail)
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        root.addLayout(body, 1)

        # ---- Left Canvas ----
        left = QWidget()
        l_lay = QVBoxLayout(left)
        l_lay.setContentsMargins(0, 0, 0, 0)
        l_lay.setSpacing(0)

        # Slim Queue Toolbar
        qbar_wrap = QWidget()
        qbar = QHBoxLayout(qbar_wrap)
        qbar.setContentsMargins(16, 10, 14, 8)
        qbar.setSpacing(4)

        self.add_files_btn = QPushButton()
        self.add_files_btn.setObjectName("GhostBtn")
        self.add_files_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.add_files_btn.setIconSize(QSize(15, 15))
        self.add_files_btn.clicked.connect(self._add_files_dialog)

        self.add_folder_btn = QPushButton()
        self.add_folder_btn.setObjectName("GhostBtn")
        self.add_folder_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.add_folder_btn.setIconSize(QSize(15, 15))
        self.add_folder_btn.clicked.connect(self._add_folder_dialog)

        self.remove_btn = QPushButton()
        self.remove_btn.setObjectName("IconBtn")
        self.remove_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.remove_btn.setIconSize(QSize(15, 15))
        self.remove_btn.clicked.connect(self._remove_selected)

        self.clear_btn = QPushButton()
        self.clear_btn.setObjectName("IconBtn")
        self.clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_btn.setIconSize(QSize(15, 15))
        self.clear_btn.clicked.connect(self._clear_queue)

        self.retry_btn = QPushButton()
        self.retry_btn.setObjectName("IconBtn")
        self.retry_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.retry_btn.setIconSize(QSize(15, 15))
        self.retry_btn.clicked.connect(self._retry_failed)

        self.open_out_btn = QPushButton()
        self.open_out_btn.setObjectName("IconBtn")
        self.open_out_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_out_btn.setIconSize(QSize(15, 15))
        self.open_out_btn.clicked.connect(self._open_output_folder)

        qbar.addWidget(self.add_files_btn)
        qbar.addWidget(self.add_folder_btn)
        qbar.addSpacing(8)
        qbar.addWidget(self.remove_btn)
        qbar.addWidget(self.clear_btn)
        qbar.addWidget(self.retry_btn)
        qbar.addStretch(1)
        qbar.addWidget(self.open_out_btn)
        l_lay.addWidget(qbar_wrap)

        # Stacked Queue View: Page 0 = Empty Drop Zone, Page 1 = Hairline Table
        self.queue_stack = QStackedWidget()

        self.drop_zone = DropZoneWidget()
        self.drop_zone.files_dropped.connect(self.enqueue_paths)
        self.drop_zone.add_files_clicked.connect(self._add_files_dialog)
        self.drop_zone.add_folder_clicked.connect(self._add_folder_dialog)
        self.queue_stack.addWidget(self.drop_zone)

        self.queue_table = _DropQueueTable()
        self.queue_table.setColumnCount(6)
        self.queue_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.queue_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.queue_table.setShowGrid(False)
        self.queue_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.queue_table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.queue_table.verticalHeader().setVisible(False)
        self.queue_table.verticalHeader().setDefaultSectionSize(38)
        hdr = self.queue_table.horizontalHeader()
        hdr.setHighlightSections(False)
        hdr.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col, width in ((1, 148), (2, 108), (3, 74), (4, 86), (5, 84)):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
            self.queue_table.setColumnWidth(col, width)
        self.queue_table.files_dropped.connect(self.enqueue_paths)
        self.queue_table.itemSelectionChanged.connect(self._on_queue_selection_changed)
        self.queue_stack.addWidget(self.queue_table)

        l_lay.addWidget(self.queue_stack, 1)

        # Integrated Bottom Transport Bar (3px top progress hairline + single primary CTA)
        self.overall_bar = QProgressBar()
        self.overall_bar.setObjectName("ThinProgress")
        self.overall_bar.setTextVisible(False)
        self.overall_bar.setRange(0, 100)
        self.overall_bar.setValue(0)
        l_lay.addWidget(self.overall_bar)

        transport = QFrame()
        transport.setObjectName("TransportBar")
        transport.setFixedHeight(58)
        tr_lay = QHBoxLayout(transport)
        tr_lay.setContentsMargins(18, 0, 18, 0)
        tr_lay.setSpacing(8)

        self.summary_lbl = QLabel()
        self.summary_lbl.setObjectName("MutedText")
        tr_lay.addWidget(self.summary_lbl, 1)

        self.pause_btn = QPushButton()
        self.pause_btn.setObjectName("IconBtn")
        self.pause_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pause_btn.setIconSize(QSize(15, 15))
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self._toggle_pause)

        self.cancel_btn = QPushButton()
        self.cancel_btn.setObjectName("IconBtn")
        self.cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cancel_btn.setIconSize(QSize(14, 14))
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_batch)

        self.start_btn = QPushButton()
        self.start_btn.setObjectName("PrimaryBtn")
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_btn.setIconSize(QSize(13, 13))
        self.start_btn.clicked.connect(self._start_batch)

        tr_lay.addWidget(self.pause_btn)
        tr_lay.addWidget(self.cancel_btn)
        tr_lay.addSpacing(4)
        tr_lay.addWidget(self.start_btn)
        l_lay.addWidget(transport)

        body.addWidget(left, 1)

        # ---- Right Inspector Rail (fixed 390px, flat hairlines, zero QGroupBox cards) ----
        rail = QFrame()
        rail.setObjectName("InspectorRail")
        rail.setFixedWidth(390)
        r_lay = QVBoxLayout(rail)
        r_lay.setContentsMargins(0, 0, 0, 0)
        r_lay.setSpacing(0)

        self.right_tabs = QTabWidget()
        self.right_tabs.setDocumentMode(True)
        r_lay.addWidget(self.right_tabs, 1)

        # Tab 0: Settings
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        settings_pane = QWidget()
        settings_pane.setObjectName("InspectorPane")
        sp = QVBoxLayout(settings_pane)
        sp.setContentsMargins(18, 16, 18, 18)
        sp.setSpacing(12)

        # Section: Output
        self.sec_output_lbl = QLabel()
        self.sec_output_lbl.setObjectName("SectionTitle")
        sp.addWidget(self.sec_output_lbl)

        out_form = QFormLayout()
        out_form.setContentsMargins(0, 0, 0, 0)
        out_form.setVerticalSpacing(10)
        out_form.setHorizontalSpacing(12)
        out_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        self.rate_seg = SegmentedControl([("48k", 48_000), ("96k", 96_000), ("192k", 192_000)])
        self.rate_seg.set_current_data(192_000)

        self.format_seg = SegmentedControl(
            [("FLAC 32", "flac_32"), ("FLAC 24", "flac_24"), ("WAV 32", "wav_32"), ("WAV 24", "wav_24")]
        )
        self.format_seg.set_current_data("flac_32")

        self.out_mode_seg = SegmentedControl([("鏡像目錄", "mirror_dir"), ("原資料夾", "alongside")])
        self.out_mode_seg.set_current_data("mirror_dir")
        self.out_mode_seg.currentChanged.connect(self._update_output_mode_fields)

        self.out_dir_widget = QWidget()
        od_lay = QHBoxLayout(self.out_dir_widget)
        od_lay.setContentsMargins(0, 0, 0, 0)
        od_lay.setSpacing(6)
        self.out_dir_edit = QLineEdit(str(Path.home() / "Music" / "DSEE_Output"))
        self.out_dir_btn = QPushButton()
        self.out_dir_btn.setObjectName("IconBtn")
        self.out_dir_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.out_dir_btn.setIconSize(QSize(15, 15))
        self.out_dir_btn.clicked.connect(self._browse_output_dir)
        od_lay.addWidget(self.out_dir_edit, 1)
        od_lay.addWidget(self.out_dir_btn)

        self.suffix_edit = QLineEdit("_DSEE_192k")

        self.conflict_seg = SegmentedControl([("跳過", "skip"), ("覆蓋", "overwrite"), ("另存", "rename")])
        self.conflict_seg.set_current_data("skip")

        self.lbl_rate = QLabel()
        self.lbl_format = QLabel()
        self.lbl_out_mode = QLabel()
        self.lbl_out_dir = QLabel()
        self.lbl_suffix = QLabel()
        self.lbl_conflict = QLabel()
        for lb in (self.lbl_rate, self.lbl_format, self.lbl_out_mode, self.lbl_out_dir, self.lbl_suffix, self.lbl_conflict):
            lb.setObjectName("FieldLabel")

        out_form.addRow(self.lbl_rate, self.rate_seg)
        out_form.addRow(self.lbl_format, self.format_seg)
        out_form.addRow(self.lbl_out_mode, self.out_mode_seg)
        out_form.addRow(self.lbl_out_dir, self.out_dir_widget)
        out_form.addRow(self.lbl_suffix, self.suffix_edit)
        out_form.addRow(self.lbl_conflict, self.conflict_seg)
        sp.addLayout(out_form)

        sp.addSpacing(4)
        sp.addWidget(_make_hairline())
        sp.addSpacing(4)

        # Section: Processing
        self.sec_engine_lbl = QLabel()
        self.sec_engine_lbl.setObjectName("SectionTitle")
        sp.addWidget(self.sec_engine_lbl)

        eng_form = QFormLayout()
        eng_form.setContentsMargins(0, 0, 0, 0)
        eng_form.setVerticalSpacing(10)
        eng_form.setHorizontalSpacing(12)
        eng_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        self.backend_combo = QComboBox()
        self.backend_combo.addItem(f"Auto · {_short_backend_label(self._accelerators[0].name)}", "auto")
        for acc in self._accelerators:
            self.backend_combo.addItem(_short_backend_label(acc.name), acc.name)

        self.peak_seg = SegmentedControl([("自動", "auto"), ("-1 dB", "headroom_1db"), ("原廠", "hard_clip")])
        self.peak_seg.set_current_data("auto")

        self.workers_seg = SegmentedControl([("自動", 0), ("1", 1), ("2", 2), ("4", 4)])
        self.workers_seg.set_current_data(0)

        self.lbl_backend = QLabel()
        self.lbl_peak = QLabel()
        self.lbl_workers = QLabel()
        for lb in (self.lbl_backend, self.lbl_peak, self.lbl_workers):
            lb.setObjectName("FieldLabel")

        eng_form.addRow(self.lbl_backend, self.backend_combo)
        eng_form.addRow(self.lbl_peak, self.peak_seg)
        eng_form.addRow(self.lbl_workers, self.workers_seg)
        sp.addLayout(eng_form)

        # Clean ToggleSwitch Rows (zero prose, Apple HIG switch on right)
        self.preserve_meta_sw, self.lbl_preserve_meta = self._add_switch_row(sp, checked=True)
        self.skip_hires_sw, self.lbl_skip_hires = self._add_switch_row(sp, checked=True)
        self.copy_sidecars_sw, self.lbl_copy_sidecars = self._add_switch_row(sp, checked=True)
        self.allow_mono_sw, self.lbl_allow_mono = self._add_switch_row(sp, checked=True)

        sp.addSpacing(4)
        sp.addWidget(_make_hairline())

        # Collapsible Advanced Disclosure (keeps inspector uncluttered by default)
        self.adv_btn = QPushButton()
        self.adv_btn.setObjectName("DisclosureBtn")
        self.adv_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.adv_btn.setIconSize(QSize(13, 13))
        self.adv_btn.clicked.connect(self._toggle_advanced)
        sp.addWidget(self.adv_btn)

        self.adv_container = QWidget()
        adv_lay = QVBoxLayout(self.adv_container)
        adv_lay.setContentsMargins(0, 4, 0, 0)
        adv_lay.setSpacing(10)

        self.enable_drx_sw, self.lbl_enable_drx = self._add_switch_row(adv_lay, checked=True)
        self.enable_dsx_sw, self.lbl_enable_dsx = self._add_switch_row(adv_lay, checked=True)

        adv_form = QFormLayout()
        adv_form.setContentsMargins(0, 0, 0, 0)
        adv_form.setVerticalSpacing(9)
        adv_form.setHorizontalSpacing(12)

        self.drx_strength_spin = QDoubleSpinBox()
        self.drx_strength_spin.setRange(0.0, 2.0)
        self.drx_strength_spin.setSingleStep(0.1)
        self.drx_strength_spin.setValue(1.0)

        self.dsx_mix_spin = QDoubleSpinBox()
        self.dsx_mix_spin.setRange(0.0, 2.0)
        self.dsx_mix_spin.setSingleStep(0.1)
        self.dsx_mix_spin.setValue(1.0)

        self.override_weight_combo = QComboBox()
        self.override_weight_combo.addItem("自動", "")
        for fn in ALL_DRANGEPARA_FILES:
            self.override_weight_combo.addItem(fn.replace("Drangepara", "").replace(".bin", ""), fn)
        self.override_weight_combo.currentIndexChanged.connect(self._refresh_queue_weight_previews)

        self.override_cutoff_combo = QComboBox()
        self.override_cutoff_combo.addItem("自動", -1)
        for band in range(8, 16):
            self.override_cutoff_combo.addItem(f"B{band} · {band * 1.5:.1f} kHz", band)
        self.override_cutoff_combo.currentIndexChanged.connect(self._refresh_queue_weight_previews)

        self.lbl_drx_str = QLabel()
        self.lbl_dsx_mix = QLabel()
        self.lbl_ovr_weight = QLabel()
        self.lbl_ovr_cutoff = QLabel()
        for lb in (self.lbl_drx_str, self.lbl_dsx_mix, self.lbl_ovr_weight, self.lbl_ovr_cutoff):
            lb.setObjectName("FieldLabel")

        adv_form.addRow(self.lbl_drx_str, self.drx_strength_spin)
        adv_form.addRow(self.lbl_dsx_mix, self.dsx_mix_spin)
        adv_form.addRow(self.lbl_ovr_weight, self.override_weight_combo)
        adv_form.addRow(self.lbl_ovr_cutoff, self.override_cutoff_combo)
        adv_lay.addLayout(adv_form)

        self.add_encoder_tag_sw, self.lbl_encoder_tag = self._add_switch_row(adv_lay, checked=True)
        self.emulate_bug_sw, self.lbl_emulate_bug = self._add_switch_row(adv_lay, checked=False)

        self.adv_container.setVisible(False)
        sp.addWidget(self.adv_container)
        sp.addStretch(1)

        scroll.setWidget(settings_pane)
        self.right_tabs.addTab(scroll, "")

        # Tab 1: Spectrogram
        self.spec_widget = SpectrogramCompareWidget(self.tr_i18n, dark_mode=self.dark_mode)
        self.spec_widget.setObjectName("TabPane")
        self.right_tabs.addTab(self.spec_widget, "")

        # Tab 2: Log
        log_tab = QWidget()
        log_tab.setObjectName("TabPane")
        log_lay = QVBoxLayout(log_tab)
        log_lay.setContentsMargins(14, 12, 14, 12)
        log_lay.setSpacing(8)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.clear_log_btn = QPushButton()
        self.clear_log_btn.setObjectName("GhostBtn")
        self.clear_log_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_log_btn.clicked.connect(self.log_view.clear)
        log_lay.addWidget(self.log_view, 1)
        log_lay.addWidget(self.clear_log_btn, 0, Qt.AlignmentFlag.AlignRight)
        self.right_tabs.addTab(log_tab, "")

        body.addWidget(rail)
        self._update_output_mode_fields()

    def _add_switch_row(self, parent_layout: QVBoxLayout, *, checked: bool) -> tuple[ToggleSwitch, QLabel]:
        row = QHBoxLayout()
        row.setContentsMargins(0, 2, 0, 2)
        lbl = QLabel()
        lbl.setObjectName("FieldLabel")
        sw = ToggleSwitch(checked=checked)
        self._switches.append(sw)
        row.addWidget(lbl, 1)
        row.addWidget(sw)
        parent_layout.addLayout(row)
        return sw, lbl

    def _toggle_advanced(self) -> None:
        self._adv_open = not self._adv_open
        self.adv_container.setVisible(self._adv_open)
        self._refresh_icons()

    # ------------------------------------------------------------------ Theme, Icons & i18n
    def _apply_theme(self) -> None:
        tk = self._tokens()
        self.setStyleSheet(build_stylesheet(tk))
        for sw in self._switches:
            sw.set_palette_colors(
                track_off=tk.paper_3,
                track_border=tk.rule_strong,
                track_on=tk.accent,
                knob_off=tk.ink,
                knob_on=tk.accent_ink,
            )
        drag_tint = QColor(217, 164, 91, 18) if self.dark_mode else QColor(34, 104, 112, 16)
        self.drop_zone.set_theme_colors(
            icon_color=tk.muted,
            accent_color=tk.accent,
            border_color=tk.rule_strong,
            drag_tint=drag_tint,
        )
        self.spec_widget.set_theme(self.dark_mode)
        self._refresh_icons()
        self._refresh_weights_pill()
        self._refresh_all_status_cells()

    def _refresh_icons(self) -> None:
        tk = self._tokens()
        self.brand_icon_lbl.setPixmap(render_svg_pixmap("brand", tk.accent, size=18, dpr=2.0))
        self.hw_icon_lbl.setPixmap(render_svg_pixmap("chip", tk.muted, size=14, dpr=2.0))
        self.theme_btn.setIcon(make_icon("sun" if self.dark_mode else "moon", tk.ink_2, size=15))

        self.add_files_btn.setIcon(make_icon("add_file", tk.ink_2, size=15))
        self.add_folder_btn.setIcon(make_icon("add_folder", tk.ink_2, size=15))
        self.drop_zone.file_btn.setIcon(make_icon("add_file", tk.ink_2, size=15))
        self.drop_zone.folder_btn.setIcon(make_icon("add_folder", tk.ink_2, size=15))
        self.remove_btn.setIcon(make_icon("trash", tk.muted, size=15))
        self.clear_btn.setIcon(make_icon("clear", tk.muted, size=15))
        self.retry_btn.setIcon(make_icon("retry", tk.muted, size=15))
        self.open_out_btn.setIcon(make_icon("folder_open", tk.muted, size=15))
        self.out_dir_btn.setIcon(make_icon("folder", tk.ink_2, size=15))

        self.start_btn.setIcon(make_icon("play", tk.accent_ink, size=13))
        is_paused = self._batch_thread is not None and self._batch_thread.pause_event.is_set()
        self.pause_btn.setIcon(make_icon("play" if is_paused else "pause", tk.ink_2, size=14))
        self.cancel_btn.setIcon(make_icon("stop", tk.err, size=13))

        self.right_tabs.setTabIcon(0, make_icon("sliders", tk.muted, size=14))
        self.right_tabs.setTabIcon(1, make_icon("spectrum", tk.muted, size=14))
        self.right_tabs.setTabIcon(2, make_icon("terminal", tk.muted, size=14))
        self.adv_btn.setIcon(make_icon("chevron_down" if self._adv_open else "chevron_right", tk.muted, size=13))

    def _retranslate_ui(self) -> None:
        t = self.tr_i18n.t
        self.setWindowTitle(t("app_title"))
        self.brand_title_lbl.setText(t("app_title"))
        self.lang_btn.setText("EN" if self.lang == "zh_TW" else "繁")
        self.lang_btn.setToolTip(t("tip_lang"))
        self.theme_btn.setToolTip(t("tip_theme"))
        self.weights_btn.setToolTip(t("tip_weights"))

        self.preset_seg.set_labels(["192k FLAC 32", "192k FLAC 24", "96k FLAC", "192k WAV"])

        self.add_files_btn.setText(t("add_files"))
        self.add_files_btn.setToolTip(t("tip_add_files"))
        self.add_folder_btn.setText(t("add_folder"))
        self.add_folder_btn.setToolTip(t("tip_add_folder"))
        self.remove_btn.setToolTip(t("tip_remove"))
        self.clear_btn.setToolTip(t("tip_clear"))
        self.retry_btn.setToolTip(t("tip_retry"))
        self.open_out_btn.setToolTip(t("tip_open_out"))

        self.drop_zone.title_lbl.setText(t("drop_title"))
        self.drop_zone.file_btn.setText(t("add_files"))
        self.drop_zone.folder_btn.setText(t("add_folder"))

        self.queue_table.setHorizontalHeaderLabels(
            [t("col_file"), t("col_info"), t("col_weight"), t("col_status"), t("col_progress"), t("col_speed")]
        )
        self.start_btn.setText(t("start_batch"))
        self.pause_btn.setToolTip(t("pause"))
        self.cancel_btn.setToolTip(t("cancel"))
        if self._batch_thread is None or not self._batch_thread.isRunning():
            self._update_idle_summary()

        self.right_tabs.setTabText(0, t("tab_settings"))
        self.right_tabs.setTabText(1, t("tab_spectrogram"))
        self.right_tabs.setTabText(2, t("tab_log"))

        self.sec_output_lbl.setText(t("sec_output"))
        self.lbl_rate.setText(t("output_rate"))
        self.lbl_format.setText(t("output_format"))
        self.lbl_out_mode.setText(t("output_mode"))
        self.out_mode_seg.set_labels([t("mode_mirror"), t("mode_alongside")])
        self.lbl_out_dir.setText(t("output_dir"))
        self.out_dir_btn.setToolTip(t("browse"))
        self.lbl_suffix.setText(t("filename_suffix"))
        self.lbl_conflict.setText(t("conflict_policy"))
        self.conflict_seg.set_labels([t("conflict_skip"), t("conflict_overwrite"), t("conflict_rename")])

        self.sec_engine_lbl.setText(t("sec_engine"))
        self.lbl_backend.setText(t("accelerator"))
        self.lbl_peak.setText(t("peak_guard"))
        self.peak_seg.set_labels([t("peak_auto"), t("peak_headroom"), t("peak_hard")])
        self.lbl_workers.setText(t("workers"))
        self.workers_seg.set_labels([t("workers_auto"), "1", "2", "4"])

        self.lbl_preserve_meta.setText(t("preserve_meta"))
        self.lbl_skip_hires.setText(t("skip_hires"))
        self.lbl_copy_sidecars.setText(t("copy_sidecars"))
        self.lbl_allow_mono.setText(t("allow_mono"))

        self.adv_btn.setText(t("sec_advanced"))
        self.lbl_enable_drx.setText(t("enable_drx"))
        self.lbl_enable_dsx.setText(t("enable_dsx"))
        self.lbl_drx_str.setText(t("drx_strength"))
        self.lbl_dsx_mix.setText(t("dsx_mix"))
        self.lbl_ovr_weight.setText(t("override_weight"))
        self.lbl_ovr_cutoff.setText(t("override_cutoff"))
        self.override_weight_combo.setItemText(0, t("auto_option"))
        self.override_cutoff_combo.setItemText(0, t("auto_option"))
        self.lbl_encoder_tag.setText(t("add_encoder_tag"))
        self.lbl_emulate_bug.setText(t("emulate_bug"))

        self.clear_log_btn.setText(t("clear_log"))
        self.spec_widget.retranslate()
        self._refresh_weights_pill()
        self._refresh_all_status_cells()

    def _toggle_theme(self) -> None:
        self.dark_mode = not self.dark_mode
        self._apply_theme()

    def _toggle_lang(self) -> None:
        self.lang = "en" if self.lang == "zh_TW" else "zh_TW"
        self.tr_i18n.lang = self.lang
        self._retranslate_ui()

    # ------------------------------------------------------------------ Drag & Drop
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        if event.mimeData().hasUrls():
            paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
            if paths:
                self.enqueue_paths(paths)
            event.acceptProposedAction()
        else:
            super().dropEvent(event)

    # ------------------------------------------------------------------ Settings & Presets
    def current_settings(self) -> BatchSettings:
        ovr_w = str(self.override_weight_combo.currentData() or "")
        ovr_c = int(self.override_cutoff_combo.currentData())
        return BatchSettings(
            weights_dir=self._weights_dir,
            backend=str(self.backend_combo.currentData()),
            output_rate=int(self.rate_seg.current_data()),
            output_format=str(self.format_seg.current_data()),
            output_mode=str(self.out_mode_seg.current_data()),
            output_dir=Path(self.out_dir_edit.text().strip()) if self.out_dir_edit.text().strip() else None,
            filename_suffix=self.suffix_edit.text().strip() or "_DSEE",
            copy_sidecars=self.copy_sidecars_sw.isChecked(),
            conflict_policy=str(self.conflict_seg.current_data()),
            skip_hires=self.skip_hires_sw.isChecked(),
            allow_mono_upmix=self.allow_mono_sw.isChecked(),
            preserve_metadata=self.preserve_meta_sw.isChecked(),
            add_encoder_tag=self.add_encoder_tag_sw.isChecked(),
            peak_guard=str(self.peak_seg.current_data()),
            enable_drx=self.enable_drx_sw.isChecked(),
            enable_dsx=self.enable_dsx_sw.isChecked(),
            emulate_xperia_bug=self.emulate_bug_sw.isChecked(),
            drx_strength=float(self.drx_strength_spin.value()),
            dsx_mix=float(self.dsx_mix_spin.value()),
            override_drangepara=ovr_w or None,
            override_cutoff_band=ovr_c if ovr_c >= 8 else None,
            workers=int(self.workers_seg.current_data()),
        )

    def _on_preset_selected(self, key: object) -> None:
        preset = PRESETS.get(str(key))
        if preset is None:
            return
        self.rate_seg.set_current_data(preset.output_rate)
        self.format_seg.set_current_data(preset.output_format)
        self.peak_seg.set_current_data(preset.peak_guard)
        self.enable_drx_sw.setChecked(preset.enable_drx)
        self.enable_dsx_sw.setChecked(preset.enable_dsx)
        self.drx_strength_spin.setValue(preset.drx_strength)
        self.dsx_mix_spin.setValue(preset.dsx_mix)
        self.suffix_edit.setText(preset.filename_suffix)

    def _update_output_mode_fields(self, *_args) -> None:
        is_mirror = self.out_mode_seg.current_data() == "mirror_dir"
        self.out_dir_widget.setVisible(is_mirror)
        self.lbl_out_dir.setVisible(is_mirror)
        self.suffix_edit.setVisible(not is_mirror)
        self.lbl_suffix.setVisible(not is_mirror)
        self.copy_sidecars_sw.setEnabled(is_mirror)

    def _save_settings(self) -> None:
        qs = self.qsettings
        qs.setValue("ui/lang", self.lang)
        qs.setValue("ui/theme", "dark" if self.dark_mode else "light")
        qs.setValue("ui/geometry", self.saveGeometry())
        qs.setValue("paths/weights_dir", str(self._weights_dir))
        qs.setValue("paths/output_dir", self.out_dir_edit.text().strip())
        qs.setValue("batch/output_rate", self.rate_seg.current_data())
        qs.setValue("batch/output_format", self.format_seg.current_data())
        qs.setValue("batch/output_mode", self.out_mode_seg.current_data())
        qs.setValue("batch/conflict_policy", self.conflict_seg.current_data())
        qs.setValue("batch/backend", self.backend_combo.currentData())
        qs.setValue("batch/peak_guard", self.peak_seg.current_data())
        qs.setValue("batch/skip_hires", self.skip_hires_sw.isChecked())
        qs.setValue("batch/copy_sidecars", self.copy_sidecars_sw.isChecked())
        qs.setValue("batch/preserve_meta", self.preserve_meta_sw.isChecked())

    def _restore_settings(self) -> None:
        qs = self.qsettings
        geom = qs.value("ui/geometry")
        if geom is not None:
            self.restoreGeometry(geom)
        wdir = qs.value("paths/weights_dir")
        if wdir and Path(str(wdir)).exists():
            self._weights_dir = Path(str(wdir))
        odir = qs.value("paths/output_dir")
        if odir:
            self.out_dir_edit.setText(str(odir))
        for seg, key in (
            (self.rate_seg, "batch/output_rate"),
            (self.format_seg, "batch/output_format"),
            (self.out_mode_seg, "batch/output_mode"),
            (self.conflict_seg, "batch/conflict_policy"),
            (self.peak_seg, "batch/peak_guard"),
        ):
            val = qs.value(key)
            if val is not None:
                seg.set_current_data(int(val) if str(val).isdigit() else val)
        bval = qs.value("batch/backend")
        if bval is not None:
            idx = self.backend_combo.findData(bval)
            if idx >= 0:
                self.backend_combo.setCurrentIndex(idx)
        for sw, key in (
            (self.skip_hires_sw, "batch/skip_hires"),
            (self.copy_sidecars_sw, "batch/copy_sidecars"),
            (self.preserve_meta_sw, "batch/preserve_meta"),
        ):
            val = qs.value(key)
            if val is not None:
                sw.setChecked(str(val).lower() in ("true", "1"))
        self._update_output_mode_fields()
        self._sync_preset_from_controls()

    def _sync_preset_from_controls(self) -> None:
        rate = int(self.rate_seg.current_data())
        fmt = str(self.format_seg.current_data())
        if rate == 192_000 and fmt == "flac_32":
            self.preset_seg.set_current_data("hires_192_flac32")
        elif rate == 192_000 and fmt == "flac_24":
            self.preset_seg.set_current_data("hires_192_flac")
        elif rate == 96_000 and fmt == "flac_24":
            self.preset_seg.set_current_data("balanced_96_flac")
        elif rate == 192_000 and fmt == "wav_32":
            self.preset_seg.set_current_data("master_192_wav32")

    # ------------------------------------------------------------------ Weights Dialog
    def _browse_output_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, self.tr_i18n.t("output_dir"), self.out_dir_edit.text())
        if d:
            self.out_dir_edit.setText(d)

    def _open_weights_dialog(self) -> None:
        repo = str(self.qsettings.value("sync/repo", "ooyang0325/dsee-weights-private"))
        tag = str(self.qsettings.value("sync/tag", "v1"))
        dlg = WeightsSyncDialog(
            self.tr_i18n,
            default_dest=self._weights_dir,
            default_repo=repo,
            default_tag=tag,
            dark_mode=self.dark_mode,
            parent=self,
        )
        dlg.setStyleSheet(self.styleSheet())
        dlg.exec()
        self.qsettings.setValue("sync/repo", dlg.repo_edit.text().strip())
        self.qsettings.setValue("sync/tag", dlg.tag_edit.text().strip())
        self._weights_dir = dlg.selected_dir
        self._refresh_weights_pill()

    def _refresh_weights_pill(self) -> None:
        tk = self._tokens()
        inv = inspect_weights_dir(self._weights_dir) if self._weights_dir.exists() else None
        if inv is not None and inv.is_ready:
            self.weights_btn.setObjectName("WeightsPillOk")
            self.weights_btn.setText(self.tr_i18n.t("weights_ready", n=len(inv.verified_files)))
            self.weights_btn.setIcon(make_icon("key", tk.ok, size=14))
        elif inv is not None and inv.mismatched_files:
            self.weights_btn.setObjectName("WeightsPillWarn")
            self.weights_btn.setText(self.tr_i18n.t("weights_mismatch"))
            self.weights_btn.setIcon(make_icon("alert", tk.warn, size=14))
        else:
            self.weights_btn.setObjectName("WeightsPillWarn")
            self.weights_btn.setText(self.tr_i18n.t("weights_missing"))
            self.weights_btn.setIcon(make_icon("key", tk.warn, size=14))
        self.weights_btn.style().unpolish(self.weights_btn)
        self.weights_btn.style().polish(self.weights_btn)

    # ------------------------------------------------------------------ Queue Management
    def _sync_queue_view_state(self) -> None:
        self.queue_stack.setCurrentIndex(1 if self._tracks else 0)
        if self._batch_thread is None or not self._batch_thread.isRunning():
            self._update_idle_summary()

    def _update_idle_summary(self) -> None:
        pending_n = sum(1 for tr in self._tracks if tr.status in ("pending", "error", "cancelled"))
        if pending_n > 0:
            self.summary_lbl.setText(self.tr_i18n.t("ready", n=pending_n))
        else:
            self.summary_lbl.setText(self.tr_i18n.t("ready_empty"))

    def _add_files_dialog(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_AUDIO_EXTS))
        files, _ = QFileDialog.getOpenFileNames(
            self,
            self.tr_i18n.t("tip_add_files"),
            "",
            f"Audio ({exts});;All (*)",
        )
        if files:
            self.enqueue_paths([Path(f) for f in files])

    def _add_folder_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, self.tr_i18n.t("tip_add_folder"))
        if folder:
            self.enqueue_paths([Path(folder)])

    def enqueue_paths(self, paths: list[Path]) -> None:
        discovered = discover_audio_files(paths)
        existing = {tr.input_path.resolve() for tr in self._tracks}
        fresh = [(fp, rd) for fp, rd in discovered if fp.resolve() not in existing]
        if not fresh:
            return

        self.summary_lbl.setText(self.tr_i18n.t("probing_files", n=len(fresh)))
        start_id = self._next_track_id
        self._next_track_id += len(fresh)

        if self._probe_thread is not None and self._probe_thread.isRunning():
            self._probe_thread.wait(2000)

        self._probe_thread = _ProbeFilesThread(fresh, start_id, self.current_settings())
        self._probe_thread.track_ready.connect(self._append_track_row)
        self._probe_thread.finished_all.connect(lambda _n: self._update_idle_summary())
        self._probe_thread.start()

    def _append_track_row(self, track: TrackItem) -> None:
        row = self.queue_table.rowCount()
        self.queue_table.insertRow(row)
        self._tracks.append(track)
        self._track_row_by_id[track.track_id] = row

        rel_display = (
            str(track.input_path.relative_to(track.root_dir))
            if track.root_dir is not None
            else track.input_path.name
        )
        name_item = QTableWidgetItem(rel_display)
        name_item.setToolTip(str(track.input_path))
        name_item.setData(Qt.ItemDataRole.UserRole, track.track_id)

        if track.audio_info is not None:
            info = track.audio_info
            ext_tag = track.input_path.suffix.lstrip(".").upper() or info.codec.upper()
            sr_str = f"{info.sample_rate/1000:.1f}k".replace(".0k", "k")
            if info.codec in ("aac", "mp3", "mp2", "opus", "vorbis", "wma") and info.bitrate_bps:
                spec_str = f"{ext_tag} {info.bitrate_bps // 1000}k · {_fmt_duration(info.duration_sec)}"
            else:
                spec_str = f"{ext_tag} {sr_str} · {_fmt_duration(info.duration_sec)}"
        else:
            spec_str = "—"

        w_str = (
            f"{track.detected_weight.replace('Drangepara', '').replace('.bin', '')} B{track.detected_cutoff}"
            if track.detected_weight
            else "—"
        )

        self.queue_table.setItem(row, 0, name_item)
        self.queue_table.setItem(row, 1, QTableWidgetItem(spec_str))
        self.queue_table.setItem(row, 2, QTableWidgetItem(w_str))
        self.queue_table.setItem(row, 3, QTableWidgetItem(self._status_label(track.status)))

        bar_wrap = QWidget()
        bw_lay = QHBoxLayout(bar_wrap)
        bw_lay.setContentsMargins(6, 0, 6, 0)
        bar = QProgressBar()
        bar.setObjectName("RowProgress")
        bar.setTextVisible(False)
        bar.setRange(0, 100)
        bar.setValue(0 if track.status == "skipped" else int(track.progress_pct))
        bw_lay.addWidget(bar)
        self.queue_table.setCellWidget(row, 4, bar_wrap)

        speed_txt = f"{track.speed_rt:.1f}× RT" if (track.status == "done" and track.speed_rt > 0) else track.message
        self.queue_table.setItem(row, 5, QTableWidgetItem(speed_txt))
        self._color_status_item(row, track.status)
        self._sync_queue_view_state()

    def _row_progress_bar(self, row: int) -> QProgressBar | None:
        wrap = self.queue_table.cellWidget(row, 4)
        return wrap.findChild(QProgressBar) if wrap is not None else None

    def _status_label(self, status: str) -> str:
        return self.tr_i18n.t(f"status_{status}")

    def _color_status_item(self, row: int, status: str) -> None:
        item = self.queue_table.item(row, 3)
        if item is None:
            return
        tk = self._tokens()
        colors = {
            "done": tk.ok,
            "processing": tk.accent,
            "skipped": tk.warn,
            "error": tk.err,
            "cancelled": tk.muted,
            "pending": tk.muted,
        }
        item.setForeground(QColor(colors.get(status, tk.muted)))

    def _refresh_all_status_cells(self) -> None:
        for tr in self._tracks:
            row = self._track_row_by_id.get(tr.track_id)
            if row is not None and row < self.queue_table.rowCount():
                self.queue_table.item(row, 3).setText(self._status_label(tr.status))
                self._color_status_item(row, tr.status)

    def _refresh_queue_weight_previews(self) -> None:
        settings = self.current_settings()
        for tr in self._tracks:
            if tr.status == "pending" and tr.audio_info is not None:
                inspect_track_preview(tr, settings)
                row = self._track_row_by_id.get(tr.track_id)
                if row is not None:
                    w_str = f"{tr.detected_weight.replace('Drangepara', '').replace('.bin', '')} B{tr.detected_cutoff}"
                    self.queue_table.item(row, 2).setText(w_str)

    def _remove_selected(self) -> None:
        if self._batch_thread is not None and self._batch_thread.isRunning():
            return
        rows = sorted({idx.row() for idx in self.queue_table.selectedIndexes()}, reverse=True)
        for r in rows:
            item = self.queue_table.item(r, 0)
            if item is None:
                continue
            tid = int(item.data(Qt.ItemDataRole.UserRole))
            self.queue_table.removeRow(r)
            self._tracks = [tr for tr in self._tracks if tr.track_id != tid]
        self._rebuild_row_index()
        self._sync_queue_view_state()

    def _clear_queue(self) -> None:
        if self._batch_thread is not None and self._batch_thread.isRunning():
            return
        self.queue_table.setRowCount(0)
        self._tracks.clear()
        self._track_row_by_id.clear()
        self.overall_bar.setValue(0)
        self._sync_queue_view_state()

    def _retry_failed(self) -> None:
        if self._batch_thread is not None and self._batch_thread.isRunning():
            return
        for tr in self._tracks:
            if tr.status in ("error", "cancelled"):
                tr.status = "pending"
                tr.progress_pct = 0.0
                tr.message = ""
                row = self._track_row_by_id.get(tr.track_id)
                if row is not None:
                    self.queue_table.item(row, 3).setText(self._status_label("pending"))
                    self._color_status_item(row, "pending")
                    bar = self._row_progress_bar(row)
                    if bar is not None:
                        bar.setValue(0)
                    self.queue_table.item(row, 5).setText("")
        self._update_idle_summary()

    def _rebuild_row_index(self) -> None:
        self._track_row_by_id.clear()
        for r in range(self.queue_table.rowCount()):
            it = self.queue_table.item(r, 0)
            if it is not None:
                self._track_row_by_id[int(it.data(Qt.ItemDataRole.UserRole))] = r

    def _open_output_folder(self) -> None:
        settings = self.current_settings()
        target = settings.output_dir if settings.output_mode == "mirror_dir" and settings.output_dir else None
        if target is None and self._tracks:
            target = self._tracks[0].input_path.parent
        if target is not None:
            target.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(target.resolve())))

    def _on_queue_selection_changed(self) -> None:
        rows = sorted({idx.row() for idx in self.queue_table.selectedIndexes()})
        if not rows:
            return
        it = self.queue_table.item(rows[0], 0)
        if it is None:
            return
        tid = int(it.data(Qt.ItemDataRole.UserRole))
        track = next((tr for tr in self._tracks if tr.track_id == tid), None)
        if track is not None and track.status == "done" and track.output_path and track.output_path.is_file():
            self.spec_widget.show_track(track.input_path, track.output_path)

    # ------------------------------------------------------------------ Batch Execution
    def _start_batch(self) -> None:
        if self._batch_thread is not None and self._batch_thread.isRunning():
            return
        settings = self.current_settings()
        inv = inspect_weights_dir(settings.weights_dir) if settings.weights_dir.exists() else None
        if inv is None or not inv.is_ready:
            QMessageBox.warning(self, self.tr_i18n.t("app_title"), self.tr_i18n.t("warn_no_weights"))
            self._open_weights_dialog()
            return
        if settings.output_mode == "mirror_dir" and settings.output_dir is None:
            QMessageBox.warning(self, self.tr_i18n.t("app_title"), self.tr_i18n.t("warn_no_outdir"))
            return

        pending = [tr for tr in self._tracks if tr.status in ("pending", "error", "cancelled")]
        if not pending:
            QMessageBox.information(self, self.tr_i18n.t("app_title"), self.tr_i18n.t("warn_no_files"))
            return

        for tr in pending:
            tr.output_path = resolve_output_path(tr, settings)

        self._batch_total_count = len(pending)
        self._batch_done_count = 0
        self._batch_rt_samples.clear()
        self._batch_audio_remaining = sum((tr.audio_info.duration_sec if tr.audio_info else 0.0) for tr in pending)

        self.overall_bar.setRange(0, 100)
        self.overall_bar.setValue(0)
        self._set_running_ui(True)

        self._batch_thread = _BatchRunnerThread(pending, settings, self._pipeline_cache)
        self._batch_thread.track_progress.connect(self._on_track_progress)
        self._batch_thread.track_updated.connect(self._on_track_updated)
        self._batch_thread.log_message.connect(self.log_view.appendPlainText)
        self._batch_thread.batch_finished.connect(self._on_batch_finished)
        self._batch_thread.start()

    def _toggle_pause(self) -> None:
        if self._batch_thread is None or not self._batch_thread.isRunning():
            return
        now_paused = not self._batch_thread.pause_event.is_set()
        self._batch_thread.set_paused(now_paused)
        self.pause_btn.setToolTip(self.tr_i18n.t("resume") if now_paused else self.tr_i18n.t("pause"))
        self._refresh_icons()

    def _cancel_batch(self) -> None:
        if self._batch_thread is not None and self._batch_thread.isRunning():
            self._batch_thread.cancel()
            self.cancel_btn.setEnabled(False)

    def _set_running_ui(self, running: bool) -> None:
        self.start_btn.setEnabled(not running)
        self.pause_btn.setEnabled(running)
        self.cancel_btn.setEnabled(running)
        self.remove_btn.setEnabled(not running)
        self.clear_btn.setEnabled(not running)
        self.retry_btn.setEnabled(not running)
        self._refresh_icons()

    def _on_track_progress(self, track_id: int, pct: float) -> None:
        row = self._track_row_by_id.get(track_id)
        if row is not None:
            bar = self._row_progress_bar(row)
            if bar is not None:
                bar.setValue(int(pct))

    def _on_track_updated(self, track: TrackItem) -> None:
        row = self._track_row_by_id.get(track.track_id)
        if row is not None:
            w_str = (
                f"{track.detected_weight.replace('Drangepara', '').replace('.bin', '')} B{track.detected_cutoff}"
                if track.detected_weight
                else "—"
            )
            self.queue_table.item(row, 2).setText(w_str)
            self.queue_table.item(row, 3).setText(self._status_label(track.status))
            self._color_status_item(row, track.status)
            bar = self._row_progress_bar(row)
            if bar is not None:
                bar.setValue(0 if track.status == "skipped" else int(track.progress_pct))
            speed_txt = f"{track.speed_rt:.1f}× RT" if track.status == "done" else track.message
            self.queue_table.item(row, 5).setText(speed_txt)
            self.queue_table.item(row, 5).setToolTip(track.message)

        if track.status in ("done", "skipped", "error", "cancelled"):
            self._batch_done_count += 1
            if track.audio_info:
                self._batch_audio_remaining = max(0.0, self._batch_audio_remaining - track.audio_info.duration_sec)
            if track.status == "done" and track.speed_rt > 0:
                self._batch_rt_samples.append(track.speed_rt)
            avg_rt = (sum(self._batch_rt_samples) / len(self._batch_rt_samples)) if self._batch_rt_samples else 0.0
            eta_sec = (self._batch_audio_remaining / avg_rt) if avg_rt > 0.05 else 0.0
            pct = int(round(100.0 * self._batch_done_count / max(1, self._batch_total_count)))
            self.overall_bar.setValue(pct)
            self.summary_lbl.setText(
                self.tr_i18n.t(
                    "running_summary",
                    done=self._batch_done_count,
                    total=self._batch_total_count,
                    rt=avg_rt,
                    eta=_fmt_duration(eta_sec) if eta_sec > 0 else "—",
                )
            )

    def _on_batch_finished(self, ok_cnt: int, skip_cnt: int, err_cnt: int, elapsed: float) -> None:
        self._set_running_ui(False)
        self.overall_bar.setValue(100)
        summary = self.tr_i18n.t(
            "done_summary",
            ok=ok_cnt,
            skip=skip_cnt,
            err=err_cnt,
            elapsed=_fmt_duration(elapsed),
        )
        self.summary_lbl.setText(summary)
        self.log_view.appendPlainText(f"[DONE] {summary}\n")
        done_tracks = [tr for tr in self._tracks if tr.status == "done" and tr.output_path and tr.output_path.is_file()]
        if done_tracks:
            last = done_tracks[-1]
            self.spec_widget.show_track(last.input_path, last.output_path)

    def closeEvent(self, event) -> None:
        self._save_settings()
        if self._probe_thread is not None and self._probe_thread.isRunning():
            self._probe_thread.stop()
            self._probe_thread.wait(2000)
        if self._batch_thread is not None and self._batch_thread.isRunning():
            self._batch_thread.cancel()
            self._batch_thread.wait(5000)
        super().closeEvent(event)


def launch_gui(argv: list[str] | None = None) -> int:
    enable_hidpi_sharp_text()
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("DSEE Ultimate")
    app.setOrganizationName("DseeUltimatePort")
    configure_sharp_app_font(app)
    win = DseeMainWindow()
    win.show()
    return app.exec()
