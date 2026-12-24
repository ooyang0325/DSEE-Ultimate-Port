#!/usr/bin/env python3
"""Top-level launcher & PyInstaller entry point for DSEE Ultimate Batch Studio."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Support running directly from source repo without `pip install -e .`
_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# Ensure Qt/matplotlib use non-interactive QtAgg backend cleanly inside frozen bundles
os.environ.setdefault("MPLBACKEND", "QtAgg")

from dsee_cleanroom.gui.main_window import launch_gui


def main(argv: list[str] | None = None) -> int:
    args = sys.argv if argv is None else argv
    if "--smoke-test" in args:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import av
        import matplotlib
        import mutagen
        import soundfile
        from PySide6.QtWidgets import QApplication

        from dsee_cleanroom.backends import detect_accelerators
        from dsee_cleanroom.gui.main_window import DseeMainWindow

        app = QApplication.instance() or QApplication([])
        win = DseeMainWindow()
        accels = [a.name for a in detect_accelerators()]
        win.close()
        app.processEvents()
        print(
            f"[smoke-test OK] frozen={getattr(sys, 'frozen', False)} | "
            f"av={av.__version__} | backends={accels}"
        )
        return 0
    return launch_gui(args)


if __name__ == "__main__":
    sys.exit(main())
