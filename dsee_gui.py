#!/usr/bin/env python3
"""Top-level launcher & PyInstaller entry point for DSEE Ultimate."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

# Enable Windows Per-Monitor DPI Awareness V2 BEFORE importing Qt for razor-sharp HiDPI text
if os.name == "nt":
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        pass

# Support running directly from source repo without `pip install -e .`
_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

os.environ.setdefault("MPLBACKEND", "QtAgg")

from dsee_cleanroom.gui.main_window import configure_sharp_app_font, enable_hidpi_sharp_text, launch_gui


def main(argv: list[str] | None = None) -> int:
    args = sys.argv if argv is None else argv
    if "--smoke-test" in args:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        enable_hidpi_sharp_text()
        import av
        import matplotlib
        import mutagen
        import soundfile
        from PySide6.QtWidgets import QApplication

        from dsee_cleanroom.backends import detect_accelerators
        from dsee_cleanroom.gui.main_window import DseeMainWindow

        app = QApplication.instance() or QApplication([])
        configure_sharp_app_font(app)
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
