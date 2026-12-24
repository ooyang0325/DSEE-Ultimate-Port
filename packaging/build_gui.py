#!/usr/bin/env python3
"""Cross-platform PyInstaller build script for DSEE Ultimate Batch Studio.

Supports Windows (.exe), macOS (.app), and Linux executables with two profiles:
  - `lite`: PySide6 + PyAV + soundfile + mutagen + matplotlib + ONNX Runtime (DirectML/CoreML) + NumPy (~150 MB)
  - `full`: Everything in `lite` + PyTorch GPU/CPU (CUDA / Intel XPU / Apple MPS, ~84x RT)

Never bundles any Sony proprietary *.bin / *.so / *.apk files.
"""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "dsee_gui.py"
APP_NAME = "DSEE-Ultimate"
WIN_MANIFEST = ROOT / "packaging" / "dpi_aware.manifest"

COMMON_EXCLUDES = [
    "tkinter",
    "PyQt5",
    "PyQt6",
    "wx",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "capstone",
    "elftools",
]

LITE_EXTRA_EXCLUDES = [
    "torch",
    "torchvision",
    "torchaudio",
    "triton",
    "intel_extension_for_pytorch",
    "mlx",
    "coremltools",
    "scipy",
]


def build_cmd(profile: str, mode: str, *, clean: bool, console: bool) -> list[str]:
    is_mac = platform.system() == "Darwin"
    dist_name = f"{APP_NAME}-{profile}"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        f"--name={dist_name}",
        f"--paths={ROOT / 'src'}",
        f"--distpath={ROOT / 'dist'}",
        f"--workpath={ROOT / 'build' / f'pyinstaller_{profile}_{mode}'}",
        f"--specpath={ROOT / 'build'}",
    ]
    if clean:
        cmd.append("--clean")
    cmd.append("--onefile" if mode == "onefile" else "--onedir")
    if not console:
        cmd.append("--windowed")
    if is_mac and mode == "onedir":
        cmd.append("--osx-bundle-identifier=com.dseeultimateport.app")
    if platform.system() == "Windows" and WIN_MANIFEST.is_file():
        cmd.extend(["--manifest", str(WIN_MANIFEST)])

    # Hidden imports & native DLL/dylib collections
    for pkg in ("dsee_cleanroom", "av", "soundfile", "_soundfile_data", "mutagen", "onnxruntime", "onnx"):
        cmd.extend(["--collect-all", pkg])

    cmd.extend(["--hidden-import", "matplotlib.backends.backend_qtagg", "--hidden-import", "PySide6.QtSvg"])

    if profile == "full":
        cmd.extend(["--collect-all", "torch"])

    excludes = list(COMMON_EXCLUDES) + (LITE_EXTRA_EXCLUDES if profile == "lite" else [])
    for mod in excludes:
        cmd.extend(["--exclude-module", mod])

    cmd.append(str(ENTRY))
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build standalone DSEE Ultimate Batch Studio executable")
    parser.add_argument(
        "--profile",
        choices=("lite", "full"),
        default="lite",
        help="lite = ORT DirectML/CoreML + NumPy (~150 MB); full = includes PyTorch GPU/CPU",
    )
    parser.add_argument(
        "--mode",
        choices=("onedir", "onefile"),
        default="onedir",
        help="onedir = instant launch (default, recommended); onefile = single self-extracting binary",
    )
    parser.add_argument("--clean", action="store_true", help="Clean PyInstaller cache before building")
    parser.add_argument("--console", action="store_true", help="Keep console window open for debugging")
    args = parser.parse_args(argv)

    cmd = build_cmd(args.profile, args.mode, clean=args.clean, console=args.console)
    print(f"[build] Platform={platform.system()} | Profile={args.profile} | Mode={args.mode}")
    print("[build] Running:", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        return res.returncode

    out_dir = ROOT / "dist" / f"{APP_NAME}-{args.profile}"
    print(f"\n[build] SUCCESS -> {out_dir}")
    print("[build] Reminder: place your private Sony *.bin weights in a 'vendor/' folder beside the executable,")
    print("        or use the 'Sync Private Weights' button inside the GUI.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
