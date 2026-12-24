"""Private GitHub Release weight sync dialog supporting gh CLI (ignoring GH_TOKEN) and PAT."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..weight_sync import (
    EXPECTED_WEIGHT_CHECKSUMS,
    WeightInventory,
    check_gh_status,
    inspect_weights_dir,
    sync_weights_via_gh,
    sync_weights_via_pat,
)
from .i18n import Translator
from .icons import make_icon
from .themes import DARK_TOKENS, LIGHT_TOKENS
from .widgets import SegmentedControl, ToggleSwitch


class _SyncWorker(QThread):
    log_line = Signal(str)
    progress = Signal(int, int)
    finished_inv = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        *,
        mode: str,
        repo: str,
        tag: str,
        dest: Path,
        ignore_env: bool,
        account: str,
        pat: str,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.repo = repo
        self.tag = tag
        self.dest = dest
        self.ignore_env = ignore_env
        self.account = account
        self.pat = pat

    def run(self) -> None:
        try:
            if self.mode == "gh":
                inv = sync_weights_via_gh(
                    repo=self.repo,
                    tag=self.tag,
                    dest_dir=self.dest,
                    ignore_env_token=self.ignore_env,
                    account=self.account or None,
                    log_cb=self.log_line.emit,
                )
            else:
                inv = sync_weights_via_pat(
                    repo=self.repo,
                    tag=self.tag,
                    dest_dir=self.dest,
                    pat_token=self.pat,
                    log_cb=self.log_line.emit,
                    progress_cb=self.progress.emit,
                )
            self.finished_inv.emit(inv)
        except Exception as exc:
            self.failed.emit(str(exc))


class WeightsSyncDialog(QDialog):
    """Unified Weights Management & Private GitHub Release Sync dialog (Apple HIG concentric layout)."""

    def __init__(
        self,
        translator: Translator,
        *,
        default_dest: Path,
        default_repo: str = "ooyang0325/dsee-weights-private",
        default_tag: str = "v1",
        dark_mode: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.tr_i18n = translator
        self.dark_mode = dark_mode
        self.selected_dir: Path = Path(default_dest)
        self._worker: _SyncWorker | None = None

        tk = DARK_TOKENS if dark_mode else LIGHT_TOKENS

        self.setWindowTitle(self.tr_i18n.t("sync_title"))
        self.resize(560, 460)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)

        form = QFormLayout()
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        # Local folder row
        dest_row = QHBoxLayout()
        dest_row.setSpacing(6)
        self.dest_edit = QLineEdit(str(default_dest))
        self.dest_edit.textChanged.connect(self._on_dir_changed)
        self.dest_btn = QPushButton()
        self.dest_btn.setObjectName("IconBtn")
        self.dest_btn.setToolTip(self.tr_i18n.t("browse"))
        self.dest_btn.setIcon(make_icon("folder", tk.ink_2, size=15))
        self.dest_btn.clicked.connect(self._browse_dest)
        dest_row.addWidget(self.dest_edit, 1)
        dest_row.addWidget(self.dest_btn)

        self.inv_label = QLabel()
        self.inv_label.setObjectName("MutedText")

        form.addRow(self.tr_i18n.t("sync_local_dir"), dest_row)
        form.addRow("", self.inv_label)

        # Hairline divider
        sep = QFrame()
        sep.setObjectName("Hairline")
        root.addLayout(form)
        root.addWidget(sep)

        sync_form = QFormLayout()
        sync_form.setSpacing(10)
        sync_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.repo_edit = QLineEdit(default_repo)
        self.tag_edit = QLineEdit(default_tag)

        self.mode_seg = SegmentedControl(
            [
                (self.tr_i18n.t("sync_mode_gh"), "gh"),
                (self.tr_i18n.t("sync_mode_pat"), "pat"),
            ]
        )
        self.mode_seg.currentChanged.connect(self._on_mode_changed)

        self.ignore_env_switch = ToggleSwitch(checked=True)
        self.ignore_env_switch.set_palette_colors(
            track_off=tk.paper_3,
            track_border=tk.rule_strong,
            track_on=tk.accent,
            knob_off=tk.ink,
            knob_on=tk.accent_ink,
        )
        self.ignore_row_widget = QWidget()
        ign_lay = QHBoxLayout(self.ignore_row_widget)
        ign_lay.setContentsMargins(0, 0, 0, 0)
        ign_lay.addWidget(self.ignore_env_switch)
        ign_lay.addSpacing(8)
        ign_lbl = QLabel(self.tr_i18n.t("sync_ignore_env"))
        ign_lbl.setObjectName("FieldLabel")
        ign_lay.addWidget(ign_lbl)
        ign_lay.addStretch(1)

        self.account_edit = QLineEdit()
        self.account_edit.setPlaceholderText("ooyang0325")
        self.account_label = QLabel(self.tr_i18n.t("sync_account"))

        self.pat_edit = QLineEdit()
        self.pat_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.pat_edit.setPlaceholderText("ghp_… / github_pat_…")
        self.pat_label = QLabel(self.tr_i18n.t("sync_pat_label"))

        sync_form.addRow(self.tr_i18n.t("sync_repo"), self.repo_edit)
        sync_form.addRow(self.tr_i18n.t("sync_tag"), self.tag_edit)
        sync_form.addRow(self.tr_i18n.t("sync_auth_mode"), self.mode_seg)
        sync_form.addRow("", self.ignore_row_widget)
        sync_form.addRow(self.account_label, self.account_edit)
        sync_form.addRow(self.pat_label, self.pat_edit)
        root.addLayout(sync_form)

        gh_row = QHBoxLayout()
        gh_row.setSpacing(8)
        self.check_gh_btn = QPushButton(self.tr_i18n.t("sync_check_gh"))
        self.check_gh_btn.setObjectName("GhostBtn")
        self.check_gh_btn.clicked.connect(self._check_gh)
        self.login_gh_btn = QPushButton(self.tr_i18n.t("sync_gh_login"))
        self.login_gh_btn.setObjectName("GhostBtn")
        self.login_gh_btn.clicked.connect(self._launch_gh_login)
        gh_row.addWidget(self.check_gh_btn)
        gh_row.addWidget(self.login_gh_btn)
        gh_row.addStretch(1)
        root.addLayout(gh_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("RowProgress")
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        root.addWidget(self.progress_bar)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        root.addWidget(self.log_box, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.addStretch(1)
        self.close_btn = QPushButton(self.tr_i18n.t("sync_close"))
        self.close_btn.clicked.connect(self.accept)
        self.start_btn = QPushButton(self.tr_i18n.t("sync_start"))
        self.start_btn.setObjectName("PrimaryBtn")
        self.start_btn.setIcon(make_icon("cloud_down", tk.accent_ink, size=15))
        self.start_btn.clicked.connect(self._start_sync)
        btn_row.addWidget(self.close_btn)
        btn_row.addWidget(self.start_btn)
        root.addLayout(btn_row)

        self._on_mode_changed()
        self._refresh_inv()

    def _on_dir_changed(self, text: str) -> None:
        self.selected_dir = Path(text.strip()) if text.strip() else self.selected_dir
        self._refresh_inv()

    def _refresh_inv(self) -> None:
        p = Path(self.dest_edit.text().strip())
        if p.exists():
            inv = inspect_weights_dir(p)
            self.inv_label.setText(f"{len(inv.verified_files)}/{len(EXPECTED_WEIGHT_CHECKSUMS)} SHA-256 OK")
        else:
            self.inv_label.setText("0/9")

    def _browse_dest(self) -> None:
        d = QFileDialog.getExistingDirectory(self, self.tr_i18n.t("sync_local_dir"), self.dest_edit.text())
        if d:
            self.dest_edit.setText(d)

    def _on_mode_changed(self, *_args) -> None:
        is_gh = self.mode_seg.current_data() == "gh"
        self.ignore_row_widget.setVisible(is_gh)
        self.account_label.setVisible(is_gh)
        self.account_edit.setVisible(is_gh)
        self.check_gh_btn.setVisible(is_gh)
        self.login_gh_btn.setVisible(is_gh)
        self.pat_label.setVisible(not is_gh)
        self.pat_edit.setVisible(not is_gh)

    def _check_gh(self) -> None:
        ok, msg = check_gh_status(self.ignore_env_switch.isChecked())
        prefix = "[OK]" if ok else "[AUTH]"
        self.log_box.appendPlainText(f"{prefix} {msg}\n")

    def _launch_gh_login(self) -> None:
        gh = shutil.which("gh")
        if not gh:
            self.log_box.appendPlainText("[ERROR] gh CLI not found.\n")
            return
        env = os.environ.copy()
        if self.ignore_env_switch.isChecked():
            env.pop("GH_TOKEN", None)
            env.pop("GITHUB_TOKEN", None)
        cmd = [gh, "auth", "login", "-h", "github.com", "--web", "--git-protocol", "https", "--scopes", "repo"]
        self.log_box.appendPlainText("Launching `gh auth login --web`...\n")
        if os.name == "nt":
            # Launch gh.exe directly in a new console window — avoids cmd.exe /c start quote mangling
            subprocess.Popen(
                cmd,
                env=env,
                creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0x00000010),
            )
        else:
            subprocess.Popen(cmd, env=env)

    def _start_sync(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        repo = self.repo_edit.text().strip()
        tag = self.tag_edit.text().strip()
        dest = Path(self.dest_edit.text().strip())
        mode = str(self.mode_seg.current_data())

        self.start_btn.setEnabled(False)
        self.progress_bar.setRange(0, 0)
        self.log_box.clear()

        self._worker = _SyncWorker(
            mode=mode,
            repo=repo,
            tag=tag,
            dest=dest,
            ignore_env=self.ignore_env_switch.isChecked(),
            account=self.account_edit.text().strip(),
            pat=self.pat_edit.text().strip(),
        )
        self._worker.log_line.connect(self.log_box.appendPlainText)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_inv.connect(self._on_done)
        self._worker.failed.connect(self._on_fail)
        self._worker.start()

    def _on_progress(self, cur: int, total: int) -> None:
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(cur)

    def _on_done(self, inv: WeightInventory) -> None:
        self.start_btn.setEnabled(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.selected_dir = inv.weights_dir
        self._refresh_inv()
        self.log_box.appendPlainText(
            f"\n[OK] {len(inv.verified_files)}/{len(EXPECTED_WEIGHT_CHECKSUMS)} verified."
        )
        if inv.missing_files:
            self.log_box.appendPlainText(f"[MISSING] {', '.join(inv.missing_files)}")
        if inv.mismatched_files:
            self.log_box.appendPlainText(f"[MISMATCH] {', '.join(inv.mismatched_files)}")

    def _on_fail(self, err: str) -> None:
        self.start_btn.setEnabled(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.log_box.appendPlainText(f"\n[ERROR] {err}")
