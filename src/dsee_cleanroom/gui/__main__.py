"""Allow running the GUI via `python -m dsee_cleanroom.gui`."""

from __future__ import annotations

import sys

from .main_window import launch_gui

if __name__ == "__main__":
    sys.exit(launch_gui(sys.argv))
