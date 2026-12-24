"""Main PySide6 GUI window for DSEE Ultimate Batch Studio."""

from __future__ import annotations

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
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
    QSplitter,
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
from .spectrogram_widget import SpectrogramCompareWidget
from .themes import DARK_STYLESHEET, LIGHT_STYLESHEET
from .weights_dialog import WeightsSyncDialog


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
            f"[BATCH] Starting {len(self.tracks)} tracks | backend={self.settings.backend} | "
            f"rate={self.settings.output_rate} Hz | format={self.settings.output_format} | workers={workers}"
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

            res = process_single_track(
                track,
                self.settings,
                self.cache,
                progress_cb=_prog,
                cancel_event=self.cancel_event,
                pause_event=self.pause_event,
            )
            return res

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_one, tr) for tr in self.tracks]
            for fut in as_completed(futs):
                tr = fut.result()
                self.track_updated.emit(tr)
                if tr.status == "done":
                    ok_cnt += 1
                    self.log_message.emit(
                        f"[OK] {tr.input_path.name} -> {tr.output_path.name if tr.output_path else ''} "
                        f"({tr.detected_weight}, band={tr.detected_cutoff}, {tr.speed_rt:.1f}x RT, {tr.elapsed_sec:.2f}s)"
                    )
                elif tr.status == "skipped":
                    skip_cnt += 1
                    self.log_message.emit(f"[SKIP] {tr.input_path.name}: {tr.message}")
                elif tr.status == "cancelled":
                    self.log_message.emit(f"[CANCEL] {tr.input_path.name}")
                else:
                    err_cnt += 1
                    self.log_message.emit(f"[ERROR] {tr.input_path.name}: {tr.message}")

        elapsed = time.perf_counter() - t0
        self.batch_finished.emit(ok_cnt, skip_cnt, err_cnt, elapsed)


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
        self.qsettings = QSettings("DseeUltimatePort", "BatchStudio")
        self.lang = str(self.qsettings.value("ui/lang", "zh_TW"))
        self.dark_mode = str(self.qsettings.value("ui/theme", "dark")) != "light"
        self.tr_i18n = Translator(self.lang)

        self._tracks: list[TrackItem] = []
        self._track_row_by_id: dict[int, int] = {}
        self._next_track_id = 1
        self._pipeline_cache = PipelineCache(max_entries=4)
        self._probe_thread: _ProbeFilesThread | None = None
        self._batch_thread: _BatchRunnerThread | None = None
        self._batch_start_time = 0.0
        self._batch_total_count = 0
        self._batch_done_count = 0
        self._batch_rt_samples: list[float] = []
        self._batch_audio_remaining = 0.0

        self.setAcceptDrops(True)
        self.resize(1360, 840)
        self.setMinimumSize(1020, 660)

        self._build_ui()
        self._restore_settings()
        self._apply_theme()
        self._retranslate_ui()
        self._refresh_weights_badge()

    # ------------------------------------------------------------------ UI Construction
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(10)

        # 1. Header Card
        header = QFrame()
        header.setObjectName("HeaderCard")
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(14, 10, 14, 10)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        self.title_lbl = QLabel()
        self.title_lbl.setObjectName("AppTitle")
        self.subtitle_lbl = QLabel()
        self.subtitle_lbl.setObjectName("AppSubtitle")
        title_col.addWidget(self.title_lbl)
        title_col.addWidget(self.subtitle_lbl)
        h_lay.addLayout(title_col, 1)

        accels = detect_accelerators()
        self._accelerators = accels
        self.hw_badge = QLabel(f"⚡ {accels[0].name.upper()} — {accels[0].description}")
        self.hw_badge.setObjectName("HwBadge")
        h_lay.addWidget(self.hw_badge)

        self.lang_combo = QComboBox()
        self.lang_combo.addItem("繁體中文", "zh_TW")
        self.lang_combo.addItem("English", "en")
        self.lang_combo.setCurrentIndex(0 if self.lang == "zh_TW" else 1)
        self.lang_combo.currentIndexChanged.connect(self._on_lang_changed)
        h_lay.addWidget(self.lang_combo)

        self.theme_btn = QPushButton()
        self.theme_btn.clicked.connect(self._toggle_theme)
        h_lay.addWidget(self.theme_btn)
        outer.addWidget(header)

        # 2. Top Weights & Preset Strip
        strip = QFrame()
        strip.setObjectName("TopStrip")
        s_lay = QHBoxLayout(strip)
        s_lay.setContentsMargins(14, 8, 14, 8)
        s_lay.setSpacing(8)

        self.weights_lbl = QLabel()
        self.weights_edit = QLineEdit(str(_default_weights_dir()))
        self.weights_edit.textChanged.connect(self._refresh_weights_badge)
        self.weights_browse_btn = QPushButton()
        self.weights_browse_btn.clicked.connect(self._browse_weights)
        self.weights_sync_btn = QPushButton()
        self.weights_sync_btn.clicked.connect(self._open_sync_dialog)
        self.weights_pill = QLabel()

        self.preset_lbl = QLabel()
        self.preset_combo = QComboBox()
        for key, p in PRESETS.items():
            self.preset_combo.addItem(p.name_zh, key)
        self.preset_combo.currentIndexChanged.connect(self._apply_selected_preset)

        s_lay.addWidget(self.weights_lbl)
        s_lay.addWidget(self.weights_edit, 2)
        s_lay.addWidget(self.weights_browse_btn)
        s_lay.addWidget(self.weights_sync_btn)
        s_lay.addWidget(self.weights_pill)
        s_lay.addSpacing(12)
        s_lay.addWidget(self.preset_lbl)
        s_lay.addWidget(self.preset_combo, 1)
        outer.addWidget(strip)

        # 3. Main Splitter (Left Queue | Right Settings & Spectrogram & Log)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(splitter, 1)

        # Left Panel
        left = QWidget()
        l_lay = QVBoxLayout(left)
        l_lay.setContentsMargins(0, 0, 4, 0)
        l_lay.setSpacing(8)

        q_bar = QHBoxLayout()
        self.add_files_btn = QPushButton()
        self.add_files_btn.clicked.connect(self._add_files_dialog)
        self.add_folder_btn = QPushButton()
        self.add_folder_btn.clicked.connect(self._add_folder_dialog)
        self.remove_btn = QPushButton()
        self.remove_btn.clicked.connect(self._remove_selected)
        self.clear_btn = QPushButton()
        self.clear_btn.clicked.connect(self._clear_queue)
        self.retry_btn = QPushButton()
        self.retry_btn.clicked.connect(self._retry_failed)
        self.open_out_btn = QPushButton()
        self.open_out_btn.clicked.connect(self._open_output_folder)

        for b in (self.add_files_btn, self.add_folder_btn, self.remove_btn, self.clear_btn, self.retry_btn):
            q_bar.addWidget(b)
        q_bar.addStretch(1)
        q_bar.addWidget(self.open_out_btn)
        l_lay.addLayout(q_bar)

        self.drop_hint_lbl = QLabel()
        self.drop_hint_lbl.setObjectName("AppSubtitle")
        l_lay.addWidget(self.drop_hint_lbl)

        self.queue_table = _DropQueueTable()
        self.queue_table.setColumnCount(6)
        self.queue_table.setAlternatingRowColors(True)
        self.queue_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.queue_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.queue_table.verticalHeader().setVisible(False)
        hdr = self.queue_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.queue_table.setColumnWidth(4, 110)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.queue_table.files_dropped.connect(self.enqueue_paths)
        self.queue_table.itemSelectionChanged.connect(self._on_queue_selection_changed)
        l_lay.addWidget(self.queue_table, 1)

        # Transport Card
        transport = QFrame()
        transport.setObjectName("TransportCard")
        t_lay = QVBoxLayout(transport)
        t_lay.setContentsMargins(12, 10, 12, 10)
        t_lay.setSpacing(6)

        self.summary_lbl = QLabel()
        self.overall_bar = QProgressBar()
        self.overall_bar.setRange(0, 100)
        self.overall_bar.setValue(0)
        t_lay.addWidget(self.summary_lbl)
        t_lay.addWidget(self.overall_bar)

        ctrl_row = QHBoxLayout()
        self.start_btn = QPushButton()
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.clicked.connect(self._start_batch)
        self.pause_btn = QPushButton()
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self._toggle_pause)
        self.cancel_btn = QPushButton()
        self.cancel_btn.setObjectName("DangerButton")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_batch)
        ctrl_row.addWidget(self.start_btn)
        ctrl_row.addWidget(self.pause_btn)
        ctrl_row.addWidget(self.cancel_btn)
        ctrl_row.addStretch(1)
        t_lay.addLayout(ctrl_row)
        l_lay.addWidget(transport)

        splitter.addWidget(left)

        # Right Panel (Tabs)
        self.right_tabs = QTabWidget()
        splitter.addWidget(self.right_tabs)
        splitter.setSizes([760, 560])

        # Tab 1: Settings Scroll Area
        settings_scroll = QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_inner = QWidget()
        set_lay = QVBoxLayout(settings_inner)
        set_lay.setContentsMargins(10, 8, 10, 12)
        set_lay.setSpacing(10)

        # Group 1: Output
        self.grp_output = QGroupBox()
        f_out = QFormLayout(self.grp_output)
        f_out.setSpacing(8)

        self.rate_combo = QComboBox()
        self.rate_combo.addItem("192 kHz (4× Hi-Res)", 192_000)
        self.rate_combo.addItem("96 kHz (2× Hi-Res)", 96_000)
        self.rate_combo.addItem("48 kHz (1× Baseband)", 48_000)

        self.format_combo = QComboBox()
        self.format_combo.addItem("FLAC 24-bit (Lossless + Full Tags)", "flac_24")
        self.format_combo.addItem("WAV 32-bit PCM (Sony Native Precision)", "wav_32")
        self.format_combo.addItem("WAV 24-bit PCM", "wav_24")

        self.out_mode_combo = QComboBox()
        self.out_mode_combo.addItem("", "mirror_dir")
        self.out_mode_combo.addItem("", "alongside")
        self.out_mode_combo.currentIndexChanged.connect(self._update_output_mode_fields)

        out_dir_row = QHBoxLayout()
        self.out_dir_edit = QLineEdit(str(Path.home() / "Music" / "DSEE_Output"))
        self.out_dir_btn = QPushButton()
        self.out_dir_btn.clicked.connect(self._browse_output_dir)
        out_dir_row.addWidget(self.out_dir_edit, 1)
        out_dir_row.addWidget(self.out_dir_btn)

        self.suffix_edit = QLineEdit("_DSEE_192k")

        self.conflict_combo = QComboBox()
        self.conflict_combo.addItem("", "skip")
        self.conflict_combo.addItem("", "overwrite")
        self.conflict_combo.addItem("", "rename")

        self.copy_sidecars_chk = QCheckBox()
        self.copy_sidecars_chk.setChecked(True)

        self.lbl_rate = QLabel()
        self.lbl_format = QLabel()
        self.lbl_out_mode = QLabel()
        self.lbl_out_dir = QLabel()
        self.lbl_suffix = QLabel()
        self.lbl_conflict = QLabel()

        f_out.addRow(self.lbl_rate, self.rate_combo)
        f_out.addRow(self.lbl_format, self.format_combo)
        f_out.addRow(self.lbl_out_mode, self.out_mode_combo)
        f_out.addRow(self.lbl_out_dir, out_dir_row)
        f_out.addRow(self.lbl_suffix, self.suffix_edit)
        f_out.addRow(self.lbl_conflict, self.conflict_combo)
        f_out.addRow("", self.copy_sidecars_chk)
        set_lay.addWidget(self.grp_output)

        # Group 2: Accelerator & Quality
        self.grp_engine = QGroupBox()
        f_eng = QFormLayout(self.grp_engine)
        f_eng.setSpacing(8)

        self.backend_combo = QComboBox()
        self.backend_combo.addItem(f"auto ({accels[0].name}: {accels[0].description})", "auto")
        for acc in accels:
            self.backend_combo.addItem(f"{acc.name} — {acc.description}", acc.name)

        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(0, max(8, os.cpu_count() or 8))
        self.workers_spin.setValue(0)

        self.peak_combo = QComboBox()
        self.peak_combo.addItem("", "auto")
        self.peak_combo.addItem("", "headroom_1db")
        self.peak_combo.addItem("", "hard_clip")

        self.skip_hires_chk = QCheckBox()
        self.skip_hires_chk.setChecked(True)
        self.allow_mono_chk = QCheckBox()
        self.allow_mono_chk.setChecked(True)
        self.preserve_meta_chk = QCheckBox()
        self.preserve_meta_chk.setChecked(True)
        self.add_encoder_tag_chk = QCheckBox()
        self.add_encoder_tag_chk.setChecked(True)

        self.lbl_backend = QLabel()
        self.lbl_workers = QLabel()
        self.lbl_peak = QLabel()

        f_eng.addRow(self.lbl_backend, self.backend_combo)
        f_eng.addRow(self.lbl_workers, self.workers_spin)
        f_eng.addRow(self.lbl_peak, self.peak_combo)
        f_eng.addRow("", self.skip_hires_chk)
        f_eng.addRow("", self.allow_mono_chk)
        f_eng.addRow("", self.preserve_meta_chk)
        f_eng.addRow("", self.add_encoder_tag_chk)
        set_lay.addWidget(self.grp_engine)

        # Group 3: Advanced Overrides
        self.grp_adv = QGroupBox()
        f_adv = QFormLayout(self.grp_adv)
        f_adv.setSpacing(8)

        self.enable_drx_chk = QCheckBox()
        self.enable_drx_chk.setChecked(True)
        self.enable_dsx_chk = QCheckBox()
        self.enable_dsx_chk.setChecked(True)

        self.drx_strength_spin = QDoubleSpinBox()
        self.drx_strength_spin.setRange(0.0, 2.0)
        self.drx_strength_spin.setSingleStep(0.1)
        self.drx_strength_spin.setValue(1.0)

        self.dsx_mix_spin = QDoubleSpinBox()
        self.dsx_mix_spin.setRange(0.0, 2.0)
        self.dsx_mix_spin.setSingleStep(0.1)
        self.dsx_mix_spin.setValue(1.0)

        self.override_weight_combo = QComboBox()
        self.override_weight_combo.addItem("", "")
        for fn in ALL_DRANGEPARA_FILES:
            self.override_weight_combo.addItem(fn, fn)
        self.override_weight_combo.currentIndexChanged.connect(self._refresh_queue_weight_previews)

        self.override_cutoff_combo = QComboBox()
        self.override_cutoff_combo.addItem("", -1)
        for band in range(8, 16):
            self.override_cutoff_combo.addItem(f"Band {band} (~{band * 1.5:.1f} kHz)", band)
        self.override_cutoff_combo.currentIndexChanged.connect(self._refresh_queue_weight_previews)

        self.emulate_bug_chk = QCheckBox()
        self.emulate_bug_chk.setChecked(False)

        self.lbl_drx_str = QLabel()
        self.lbl_dsx_mix = QLabel()
        self.lbl_ovr_weight = QLabel()
        self.lbl_ovr_cutoff = QLabel()

        f_adv.addRow("", self.enable_drx_chk)
        f_adv.addRow("", self.enable_dsx_chk)
        f_adv.addRow(self.lbl_drx_str, self.drx_strength_spin)
        f_adv.addRow(self.lbl_dsx_mix, self.dsx_mix_spin)
        f_adv.addRow(self.lbl_ovr_weight, self.override_weight_combo)
        f_adv.addRow(self.lbl_ovr_cutoff, self.override_cutoff_combo)
        f_adv.addRow("", self.emulate_bug_chk)
        set_lay.addWidget(self.grp_adv)
        set_lay.addStretch(1)

        settings_scroll.setWidget(settings_inner)
        self.right_tabs.addTab(settings_scroll, "")

        # Tab 2: Spectrogram Comparison
        self.spec_widget = SpectrogramCompareWidget(self.tr_i18n, dark_mode=self.dark_mode)
        self.right_tabs.addTab(self.spec_widget, "")

        # Tab 3: Execution Log
        log_tab = QWidget()
        log_lay = QVBoxLayout(log_tab)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.clear_log_btn = QPushButton()
        self.clear_log_btn.clicked.connect(self.log_view.clear)
        log_lay.addWidget(self.log_view, 1)
        log_lay.addWidget(self.clear_log_btn, 0, Qt.AlignmentFlag.AlignRight)
        self.right_tabs.addTab(log_tab, "")

        self._update_output_mode_fields()

    # ------------------------------------------------------------------ Translation & Theme
    def _retranslate_ui(self) -> None:
        t = self.tr_i18n.t
        self.setWindowTitle(t("app_title"))
        self.title_lbl.setText(t("app_title"))
        self.subtitle_lbl.setText(t("app_subtitle"))
        self.theme_btn.setText(t("theme_light") if self.dark_mode else t("theme_dark"))

        self.weights_lbl.setText(t("weights_dir"))
        self.weights_browse_btn.setText(t("browse"))
        self.weights_sync_btn.setText(t("sync_weights"))
        self.preset_lbl.setText(t("preset"))
        for i, (_, p) in enumerate(PRESETS.items()):
            self.preset_combo.setItemText(i, p.name_zh if self.lang == "zh_TW" else p.name_en)

        self.add_files_btn.setText(t("add_files"))
        self.add_folder_btn.setText(t("add_folder"))
        self.remove_btn.setText(t("remove_selected"))
        self.clear_btn.setText(t("clear_queue"))
        self.retry_btn.setText(t("retry_failed"))
        self.open_out_btn.setText(t("open_output"))
        self.drop_hint_lbl.setText(t("drop_hint"))

        self.queue_table.setHorizontalHeaderLabels(
            [t("col_file"), t("col_info"), t("col_weight"), t("col_status"), t("col_progress"), t("col_speed")]
        )
        self.start_btn.setText(t("start_batch"))
        is_paused = self._batch_thread is not None and self._batch_thread.pause_event.is_set()
        self.pause_btn.setText(t("resume") if is_paused else t("pause"))
        self.cancel_btn.setText(t("cancel"))
        if self._batch_thread is None or not self._batch_thread.isRunning():
            self.summary_lbl.setText(t("ready"))

        self.right_tabs.setTabText(0, t("tab_settings"))
        self.right_tabs.setTabText(1, t("tab_spectrogram"))
        self.right_tabs.setTabText(2, t("tab_log"))

        self.grp_output.setTitle(t("grp_output"))
        self.lbl_rate.setText(t("output_rate"))
        self.lbl_format.setText(t("output_format"))
        self.lbl_out_mode.setText(t("output_mode"))
        self.out_mode_combo.setItemText(0, t("mode_mirror"))
        self.out_mode_combo.setItemText(1, t("mode_alongside"))
        self.lbl_out_dir.setText(t("output_dir"))
        self.out_dir_btn.setText(t("browse"))
        self.lbl_suffix.setText(t("filename_suffix"))
        self.lbl_conflict.setText(t("conflict_policy"))
        self.conflict_combo.setItemText(0, t("conflict_skip"))
        self.conflict_combo.setItemText(1, t("conflict_overwrite"))
        self.conflict_combo.setItemText(2, t("conflict_rename"))
        self.copy_sidecars_chk.setText(t("copy_sidecars"))

        self.grp_engine.setTitle(t("grp_engine"))
        self.lbl_backend.setText(t("accelerator"))
        self.lbl_workers.setText(t("workers"))
        self.workers_spin.setSpecialValueText(t("workers_auto"))
        self.lbl_peak.setText(t("peak_guard"))
        self.peak_combo.setItemText(0, t("peak_auto"))
        self.peak_combo.setItemText(1, t("peak_headroom"))
        self.peak_combo.setItemText(2, t("peak_hard"))
        self.skip_hires_chk.setText(t("skip_hires"))
        self.allow_mono_chk.setText(t("allow_mono"))
        self.preserve_meta_chk.setText(t("preserve_meta"))
        self.add_encoder_tag_chk.setText(t("add_encoder_tag"))

        self.grp_adv.setTitle(t("grp_advanced"))
        self.enable_drx_chk.setText(t("enable_drx"))
        self.enable_dsx_chk.setText(t("enable_dsx"))
        self.lbl_drx_str.setText(t("drx_strength"))
        self.lbl_dsx_mix.setText(t("dsx_mix"))
        self.lbl_ovr_weight.setText(t("override_weight"))
        self.lbl_ovr_cutoff.setText(t("override_cutoff"))
        self.override_weight_combo.setItemText(0, t("auto_per_track"))
        self.override_cutoff_combo.setItemText(0, t("auto_per_track"))
        self.emulate_bug_chk.setText(t("emulate_bug"))

        self.clear_log_btn.setText(t("clear_log"))
        self.spec_widget.retranslate()
        self._refresh_weights_badge()
        self._refresh_all_status_cells()

    def _apply_theme(self) -> None:
        self.setStyleSheet(DARK_STYLESHEET if self.dark_mode else LIGHT_STYLESHEET)
        self.spec_widget.set_theme(self.dark_mode)
        self.theme_btn.setText(self.tr_i18n.t("theme_light") if self.dark_mode else self.tr_i18n.t("theme_dark"))

    def _toggle_theme(self) -> None:
        self.dark_mode = not self.dark_mode
        self._apply_theme()

    def _on_lang_changed(self) -> None:
        self.lang = str(self.lang_combo.currentData())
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
            weights_dir=Path(self.weights_edit.text().strip()),
            backend=str(self.backend_combo.currentData()),
            output_rate=int(self.rate_combo.currentData()),
            output_format=str(self.format_combo.currentData()),
            output_mode=str(self.out_mode_combo.currentData()),
            output_dir=Path(self.out_dir_edit.text().strip()) if self.out_dir_edit.text().strip() else None,
            filename_suffix=self.suffix_edit.text().strip() or "_DSEE",
            copy_sidecars=self.copy_sidecars_chk.isChecked(),
            conflict_policy=str(self.conflict_combo.currentData()),
            skip_hires=self.skip_hires_chk.isChecked(),
            allow_mono_upmix=self.allow_mono_chk.isChecked(),
            preserve_metadata=self.preserve_meta_chk.isChecked(),
            add_encoder_tag=self.add_encoder_tag_chk.isChecked(),
            peak_guard=str(self.peak_combo.currentData()),
            enable_drx=self.enable_drx_chk.isChecked(),
            enable_dsx=self.enable_dsx_chk.isChecked(),
            emulate_xperia_bug=self.emulate_bug_chk.isChecked(),
            drx_strength=float(self.drx_strength_spin.value()),
            dsx_mix=float(self.dsx_mix_spin.value()),
            override_drangepara=ovr_w or None,
            override_cutoff_band=ovr_c if ovr_c >= 8 else None,
            workers=int(self.workers_spin.value()),
        )

    def _apply_selected_preset(self) -> None:
        key = str(self.preset_combo.currentData())
        preset = PRESETS.get(key)
        if preset is None:
            return
        idx_r = self.rate_combo.findData(preset.output_rate)
        if idx_r >= 0:
            self.rate_combo.setCurrentIndex(idx_r)
        idx_f = self.format_combo.findData(preset.output_format)
        if idx_f >= 0:
            self.format_combo.setCurrentIndex(idx_f)
        idx_p = self.peak_combo.findData(preset.peak_guard)
        if idx_p >= 0:
            self.peak_combo.setCurrentIndex(idx_p)
        self.enable_drx_chk.setChecked(preset.enable_drx)
        self.enable_dsx_chk.setChecked(preset.enable_dsx)
        self.drx_strength_spin.setValue(preset.drx_strength)
        self.dsx_mix_spin.setValue(preset.dsx_mix)
        self.suffix_edit.setText(preset.filename_suffix)

    def _update_output_mode_fields(self) -> None:
        is_mirror = self.out_mode_combo.currentData() == "mirror_dir"
        self.out_dir_edit.setEnabled(is_mirror)
        self.out_dir_btn.setEnabled(is_mirror)
        self.copy_sidecars_chk.setEnabled(is_mirror)
        self.suffix_edit.setEnabled(not is_mirror)

    def _save_settings(self) -> None:
        qs = self.qsettings
        qs.setValue("ui/lang", self.lang)
        qs.setValue("ui/theme", "dark" if self.dark_mode else "light")
        qs.setValue("ui/geometry", self.saveGeometry())
        qs.setValue("paths/weights_dir", self.weights_edit.text().strip())
        qs.setValue("paths/output_dir", self.out_dir_edit.text().strip())
        qs.setValue("batch/output_rate", self.rate_combo.currentData())
        qs.setValue("batch/output_format", self.format_combo.currentData())
        qs.setValue("batch/output_mode", self.out_mode_combo.currentData())
        qs.setValue("batch/conflict_policy", self.conflict_combo.currentData())
        qs.setValue("batch/backend", self.backend_combo.currentData())
        qs.setValue("batch/peak_guard", self.peak_combo.currentData())
        qs.setValue("batch/skip_hires", self.skip_hires_chk.isChecked())
        qs.setValue("batch/copy_sidecars", self.copy_sidecars_chk.isChecked())
        qs.setValue("batch/preserve_meta", self.preserve_meta_chk.isChecked())

    def _restore_settings(self) -> None:
        qs = self.qsettings
        geom = qs.value("ui/geometry")
        if geom is not None:
            self.restoreGeometry(geom)
        wdir = qs.value("paths/weights_dir")
        if wdir and Path(str(wdir)).exists():
            self.weights_edit.setText(str(wdir))
        odir = qs.value("paths/output_dir")
        if odir:
            self.out_dir_edit.setText(str(odir))
        for combo, key in (
            (self.rate_combo, "batch/output_rate"),
            (self.format_combo, "batch/output_format"),
            (self.out_mode_combo, "batch/output_mode"),
            (self.conflict_combo, "batch/conflict_policy"),
            (self.backend_combo, "batch/backend"),
            (self.peak_combo, "batch/peak_guard"),
        ):
            val = qs.value(key)
            if val is not None:
                # QSettings may return ints as strings on some platforms
                idx = combo.findData(val)
                if idx < 0 and str(val).isdigit():
                    idx = combo.findData(int(val))
                if idx >= 0:
                    combo.setCurrentIndex(idx)
        for chk, key in (
            (self.skip_hires_chk, "batch/skip_hires"),
            (self.copy_sidecars_chk, "batch/copy_sidecars"),
            (self.preserve_meta_chk, "batch/preserve_meta"),
        ):
            val = qs.value(key)
            if val is not None:
                chk.setChecked(str(val).lower() in ("true", "1"))
        self._update_output_mode_fields()

    # ------------------------------------------------------------------ Weights Actions
    def _browse_weights(self) -> None:
        d = QFileDialog.getExistingDirectory(self, self.tr_i18n.t("weights_dir"), self.weights_edit.text())
        if d:
            self.weights_edit.setText(d)

    def _browse_output_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, self.tr_i18n.t("output_dir"), self.out_dir_edit.text())
        if d:
            self.out_dir_edit.setText(d)

    def _open_sync_dialog(self) -> None:
        repo = str(self.qsettings.value("sync/repo", "ooyang0325/dsee-weights-private"))
        tag = str(self.qsettings.value("sync/tag", "v1"))
        dest = Path(self.weights_edit.text().strip() or str(_default_weights_dir()))
        dlg = WeightsSyncDialog(self.tr_i18n, default_dest=dest, default_repo=repo, default_tag=tag, parent=self)
        dlg.exec()
        self.qsettings.setValue("sync/repo", dlg.repo_edit.text().strip())
        self.qsettings.setValue("sync/tag", dlg.tag_edit.text().strip())
        if dlg.synced_dest is not None:
            self.weights_edit.setText(str(dlg.synced_dest))
        self._refresh_weights_badge()

    def _refresh_weights_badge(self) -> None:
        wdir = Path(self.weights_edit.text().strip())
        inv = inspect_weights_dir(wdir) if wdir.exists() else None
        if inv is not None and inv.is_ready:
            self.weights_pill.setObjectName("StatusPillOk")
            self.weights_pill.setText(self.tr_i18n.t("weights_ok", n=len(inv.verified_files)))
        elif inv is not None and inv.mismatched_files:
            self.weights_pill.setObjectName("StatusPillWarn")
            self.weights_pill.setText(self.tr_i18n.t("weights_mismatch", n=len(inv.mismatched_files)))
        else:
            self.weights_pill.setObjectName("StatusPillWarn")
            self.weights_pill.setText(self.tr_i18n.t("weights_missing"))
        self.weights_pill.style().unpolish(self.weights_pill)
        self.weights_pill.style().polish(self.weights_pill)

    # ------------------------------------------------------------------ Queue Management
    def _add_files_dialog(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_AUDIO_EXTS))
        files, _ = QFileDialog.getOpenFileNames(
            self,
            self.tr_i18n.t("add_files"),
            "",
            f"Audio Files ({exts});;All Files (*)",
        )
        if files:
            self.enqueue_paths([Path(f) for f in files])

    def _add_folder_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, self.tr_i18n.t("add_folder"))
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

        # Wait for any previous probe before launching a new one
        if self._probe_thread is not None and self._probe_thread.isRunning():
            self._probe_thread.wait(2000)

        self._probe_thread = _ProbeFilesThread(fresh, start_id, self.current_settings())
        self._probe_thread.track_ready.connect(self._append_track_row)
        self._probe_thread.finished_all.connect(
            lambda n: self.summary_lbl.setText(self.tr_i18n.t("ready"))
        )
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
            br_str = f"{info.bitrate_bps // 1000}k" if info.bitrate_bps else "—"
            spec_str = f"{info.codec.upper()} | {info.sample_rate/1000:.1f}k | {info.channels}ch | {br_str} | {_fmt_duration(info.duration_sec)}"
        else:
            spec_str = "—"

        w_str = f"{track.detected_weight.replace('Drangepara', '').replace('.bin', '')} (B{track.detected_cutoff})" if track.detected_weight else "—"

        self.queue_table.setItem(row, 0, name_item)
        self.queue_table.setItem(row, 1, QTableWidgetItem(spec_str))
        self.queue_table.setItem(row, 2, QTableWidgetItem(w_str))
        self.queue_table.setItem(row, 3, QTableWidgetItem(self._status_label(track.status)))

        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(int(track.progress_pct))
        self.queue_table.setCellWidget(row, 4, bar)
        self.queue_table.setItem(row, 5, QTableWidgetItem(track.message))
        self._color_status_item(row, track.status)

    def _status_label(self, status: str) -> str:
        return self.tr_i18n.t(f"status_{status}")

    def _color_status_item(self, row: int, status: str) -> None:
        item = self.queue_table.item(row, 3)
        if item is None:
            return
        colors = {
            "done": "#4ade80" if self.dark_mode else "#15803d",
            "processing": "#60a5fa" if self.dark_mode else "#1d4ed8",
            "skipped": "#fbbf24" if self.dark_mode else "#b45309",
            "error": "#f87171" if self.dark_mode else "#b91c1c",
            "cancelled": "#94a3b8",
            "pending": "#cbd5e1" if self.dark_mode else "#475569",
        }
        item.setForeground(QColor(colors.get(status, "#cbd5e1")))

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
                    w_str = f"{tr.detected_weight.replace('Drangepara', '').replace('.bin', '')} (B{tr.detected_cutoff})"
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

    def _clear_queue(self) -> None:
        if self._batch_thread is not None and self._batch_thread.isRunning():
            return
        self.queue_table.setRowCount(0)
        self._tracks.clear()
        self._track_row_by_id.clear()
        self.overall_bar.setValue(0)
        self.summary_lbl.setText(self.tr_i18n.t("ready"))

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
                    bar = self.queue_table.cellWidget(row, 4)
                    if isinstance(bar, QProgressBar):
                        bar.setValue(0)
                    self.queue_table.item(row, 5).setText("")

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

        self._batch_start_time = time.perf_counter()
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
        self.pause_btn.setText(self.tr_i18n.t("resume") if now_paused else self.tr_i18n.t("pause"))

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
        if not running:
            self.pause_btn.setText(self.tr_i18n.t("pause"))

    def _on_track_progress(self, track_id: int, pct: float) -> None:
        row = self._track_row_by_id.get(track_id)
        if row is not None:
            bar = self.queue_table.cellWidget(row, 4)
            if isinstance(bar, QProgressBar):
                bar.setValue(int(pct))

    def _on_track_updated(self, track: TrackItem) -> None:
        row = self._track_row_by_id.get(track.track_id)
        if row is not None:
            w_str = f"{track.detected_weight.replace('Drangepara', '').replace('.bin', '')} (B{track.detected_cutoff})" if track.detected_weight else "—"
            self.queue_table.item(row, 2).setText(w_str)
            self.queue_table.item(row, 3).setText(self._status_label(track.status))
            self._color_status_item(row, track.status)
            bar = self.queue_table.cellWidget(row, 4)
            if isinstance(bar, QProgressBar):
                bar.setValue(int(track.progress_pct))
            if track.status == "done":
                speed_txt = f"{track.speed_rt:.1f}× RT | {track.message}"
            else:
                speed_txt = track.message
            self.queue_table.item(row, 5).setText(speed_txt)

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
        # Auto-display spectrogram for the last completed track if none is selected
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
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("DSEE Ultimate Batch Studio")
    app.setOrganizationName("DseeUltimatePort")
    win = DseeMainWindow()
    win.show()
    return app.exec()
