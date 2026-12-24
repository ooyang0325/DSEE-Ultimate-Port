"""Private GitHub Release weight sync dialog supporting gh CLI (ignoring GH_TOKEN) and PAT."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from ..weight_sync import (
    EXPECTED_WEIGHT_CHECKSUMS,
    WeightInventory,
    check_gh_status,
    sync_weights_via_gh,
    sync_weights_via_pat,
)
from .i18n import Translator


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
    def __init__(
        self,
        translator: Translator,
        *,
        default_dest: Path,
        default_repo: str = "ooyang0325/dsee-weights-private",
        default_tag: str = "v1",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.tr_i18n = translator
        self.synced_dest: Path | None = None
        self._worker: _SyncWorker | None = None

        self.setWindowTitle(self.tr_i18n.t("sync_title"))
        self.resize(620, 460)

        root = QVBoxLayout(self)
        form = QFormLayout()

        self.repo_edit = QLineEdit(default_repo)
        self.tag_edit = QLineEdit(default_tag)

        dest_row = QHBoxLayout()
        self.dest_edit = QLineEdit(str(default_dest))
        self.dest_btn = QPushButton(self.tr_i18n.t("browse"))
        self.dest_btn.clicked.connect(self._browse_dest)
        dest_row.addWidget(self.dest_edit, 1)
        dest_row.addWidget(self.dest_btn)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem(self.tr_i18n.t("sync_mode_gh"), "gh")
        self.mode_combo.addItem(self.tr_i18n.t("sync_mode_pat"), "pat")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)

        self.ignore_env_chk = QCheckBox(self.tr_i18n.t("sync_ignore_env"))
        self.ignore_env_chk.setChecked(True)
        self.account_edit = QLineEdit()
        self.account_edit.setPlaceholderText("e.g. ooyang0325")

        self.pat_edit = QLineEdit()
        self.pat_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.pat_edit.setPlaceholderText("ghp_... / github_pat_...")

        form.addRow(self.tr_i18n.t("sync_repo"), self.repo_edit)
        form.addRow(self.tr_i18n.t("sync_tag"), self.tag_edit)
        form.addRow(self.tr_i18n.t("sync_dest"), dest_row)
        form.addRow(self.tr_i18n.t("sync_auth_mode"), self.mode_combo)
        form.addRow("", self.ignore_env_chk)
        self.account_label = QLabel(self.tr_i18n.t("sync_account"))
        form.addRow(self.account_label, self.account_edit)
        self.pat_label = QLabel(self.tr_i18n.t("sync_pat_label"))
        form.addRow(self.pat_label, self.pat_edit)
        root.addLayout(form)

        gh_btn_row = QHBoxLayout()
        self.check_gh_btn = QPushButton(self.tr_i18n.t("sync_check_gh"))
        self.check_gh_btn.clicked.connect(self._check_gh)
        self.login_gh_btn = QPushButton(self.tr_i18n.t("sync_gh_login"))
        self.login_gh_btn.clicked.connect(self._launch_gh_login)
        gh_btn_row.addWidget(self.check_gh_btn)
        gh_btn_row.addWidget(self.login_gh_btn)
        gh_btn_row.addStretch(1)
        root.addLayout(gh_btn_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        root.addWidget(self.progress_bar)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        root.addWidget(self.log_box, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.start_btn = QPushButton(self.tr_i18n.t("sync_start"))
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.clicked.connect(self._start_sync)
        self.close_btn = QPushButton(self.tr_i18n.t("sync_close"))
        self.close_btn.clicked.connect(self.accept)
        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.close_btn)
        root.addLayout(btn_row)

        self._on_mode_changed()

    def _browse_dest(self) -> None:
        d = QFileDialog.getExistingDirectory(self, self.tr_i18n.t("sync_dest"), self.dest_edit.text())
        if d:
            self.dest_edit.setText(d)

    def _on_mode_changed(self) -> None:
        is_gh = self.mode_combo.currentData() == "gh"
        self.ignore_env_chk.setVisible(is_gh)
        self.account_label.setVisible(is_gh)
        self.account_edit.setVisible(is_gh)
        self.check_gh_btn.setVisible(is_gh)
        self.login_gh_btn.setVisible(is_gh)
        self.pat_label.setVisible(not is_gh)
        self.pat_edit.setVisible(not is_gh)

    def _check_gh(self) -> None:
        ok, msg = check_gh_status(self.ignore_env_chk.isChecked())
        prefix = "[OK]" if ok else "[NOT LOGGED IN]"
        self.log_box.appendPlainText(f"{prefix} {msg}\n")

    def _launch_gh_login(self) -> None:
        gh = shutil.which("gh")
        if not gh:
            self.log_box.appendPlainText("[ERROR] `gh` CLI not found. Switch to PAT mode or install gh.\n")
            return
        env = os.environ.copy()
        if self.ignore_env_chk.isChecked():
            env.pop("GH_TOKEN", None)
            env.pop("GITHUB_TOKEN", None)
        self.log_box.appendPlainText("Launching interactive terminal for `gh auth login --web`...\n")
        if os.name == "nt":
            subprocess.Popen(
                ["cmd.exe", "/c", "start", "cmd", "/k", f'"{gh}" auth login --web --git-protocol https --scopes repo'],
                env=env,
            )
        else:
            subprocess.Popen([gh, "auth", "login", "--web", "--git-protocol", "https", "--scopes", "repo"], env=env)

    def _start_sync(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        repo = self.repo_edit.text().strip()
        tag = self.tag_edit.text().strip()
        dest = Path(self.dest_edit.text().strip())
        mode = self.mode_combo.currentData()

        self.start_btn.setEnabled(False)
        self.progress_bar.setRange(0, 0)
        self.log_box.clear()

        self._worker = _SyncWorker(
            mode=mode,
            repo=repo,
            tag=tag,
            dest=dest,
            ignore_env=self.ignore_env_chk.isChecked(),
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
        self.synced_dest = inv.weights_dir
        self.log_box.appendPlainText(
            f"\n[DONE] Ready={inv.is_ready} | Verified {len(inv.verified_files)}/{len(EXPECTED_WEIGHT_CHECKSUMS)} files."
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
