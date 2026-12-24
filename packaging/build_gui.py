#!/usr/bin/env python3
"""Cross-platform PyInstaller build script for DSEE Ultimate.

Supports Windows (.exe), macOS (.app), and Linux executables with three slimmed profiles:
  - `lite`:     PySide6 (pruned) + PyAV + soundfile + mutagen + NumPy (~175 MB; multi-core batch ~20x RT)
  - `directml`: `lite` + ONNX Runtime DirectML GPU (~260 MB)
  - `full`:     `lite` + PyTorch GPU/CPU (CUDA / Intel XPU / Apple MPS ~84x RT)

Never bundles matplotlib, PIL, or any Sony proprietary *.bin / *.so / *.apk files.
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "dsee_gui.py"
APP_NAME = "DSEE-Ultimate"
WIN_MANIFEST = ROOT / "packaging" / "dpi_aware.manifest"

COMMON_EXCLUDES = [
    "tkinter",
    "matplotlib",
    "PIL",
    "Pillow",
    "lxml",
    "contourpy",
    "cycler",
    "fontTools",
    "kiwisolver",
    "pyparsing",
    "PyQt5",
    "PyQt6",
    "wx",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "capstone",
    "elftools",
    "scipy",
    # Unused PySide6 modules (we only use QtCore, QtGui, QtWidgets, QtSvg)
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuickControls2",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtNetwork",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebChannel",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.Qt3DCore",
    "PySide6.QtCharts",
    "PySide6.QtGraphs",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtPrintSupport",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtWebSockets",
]

NON_TORCH_EXCLUDES = [
    "torch",
    "torchvision",
    "torchaudio",
    "triton",
    "intel_extension_for_pytorch",
    "mlx",
    "coremltools",
]

LITE_EXTRA_EXCLUDES = [
    "onnxruntime",
    "onnx",
    "ml_dtypes",
    "google",
    "protobuf",
    "flatbuffers",
    "sympy",
    "mpmath",
]

# Post-build safe Qt6 file prune list (software GL, QML/Quick/Pdf/Network DLLs & unused plugins)
_QT_PRUNE_FILES = (
    "opengl32sw.dll",
    "d3dcompiler_47.dll",
    "Qt6Quick.dll",
    "Qt6QuickWidgets.dll",
    "Qt6Qml.dll",
    "Qt6QmlModels.dll",
    "Qt6QmlMeta.dll",
    "Qt6QmlWorkerScript.dll",
    "Qt6Pdf.dll",
    "Qt6OpenGL.dll",
    "Qt6OpenGLWidgets.dll",
    "Qt6Network.dll",
    "Qt6VirtualKeyboard.dll",
    "QtNetwork.pyd",
    "qdirect2d.dll",
    "qminimal.dll",
    "qtiff.dll",
    "qwebp.dll",
    "qgif.dll",
    "qwbmp.dll",
    "qicns.dll",
    "qpdf.dll",
    "qtga.dll",
)

_QT_PRUNE_DIRS = (
    "translations",
    "qml",
    "qmltooling",
    "networkinformation",
    "tls",
    "generic",
    "geoservices",
    "multimedia",
    "position",
    "sceneparsers",
    "sqldrivers",
    "webview",
)


def prune_unused_qt_files(dist_dir: Path) -> float:
    """Remove unused Qt6 DLLs, QML assets, and translations from an onedir bundle. Returns MB freed."""
    pyside_dirs = list(dist_dir.rglob("PySide6"))
    freed = 0
    for root in pyside_dirs:
        if not root.is_dir():
            continue
        for dname in _QT_PRUNE_DIRS:
            for d in list(root.rglob(dname)):
                if d.is_dir():
                    freed += sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
                    shutil.rmtree(d, ignore_errors=True)
        for fname in _QT_PRUNE_FILES:
            for f in list(root.rglob(fname)):
                if f.is_file():
                    freed += f.stat().st_size
                    f.unlink(missing_ok=True)
    return freed / (1024.0 * 1024.0)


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

    # Minimal required runtime packages
    collect_pkgs = ["dsee_cleanroom", "av", "soundfile", "_soundfile_data", "mutagen"]
    if profile == "directml":
        collect_pkgs.extend(["onnxruntime", "onnx"])
    elif profile == "full":
        collect_pkgs.append("torch")

    for pkg in collect_pkgs:
        cmd.extend(["--collect-all", pkg])

    cmd.extend(["--hidden-import", "PySide6.QtSvg"])

    excludes = list(COMMON_EXCLUDES)
    if profile == "lite":
        excludes.extend(NON_TORCH_EXCLUDES)
        excludes.extend(LITE_EXTRA_EXCLUDES)
    elif profile == "directml":
        excludes.extend(NON_TORCH_EXCLUDES)
    elif profile == "full":
        excludes.extend(LITE_EXTRA_EXCLUDES)

    for mod in excludes:
        cmd.extend(["--exclude-module", mod])

    cmd.append(str(ENTRY))
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build standalone DSEE Ultimate executable")
    parser.add_argument(
        "--profile",
        choices=("lite", "directml", "full"),
        default="lite",
        help="lite = slim multi-core NumPy (~175 MB); directml = +ORT DirectML; full = +PyTorch GPU",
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
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        return res.returncode

    out_dir = ROOT / "dist" / f"{APP_NAME}-{args.profile}"
    app_bundle = ROOT / "dist" / f"{APP_NAME}-{args.profile}.app"
    if args.mode == "onedir":
        targets = [p for p in (out_dir, app_bundle) if p.is_dir()]
        for tgt in targets:
            freed_mb = prune_unused_qt_files(tgt)
            if platform.system() == "Darwin" and tgt.suffix == ".app":
                subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(tgt)], check=False)
            total_mb = sum(f.stat().st_size for f in tgt.rglob("*") if f.is_file()) / (1024.0 * 1024.0)
            print(f"[slim] {tgt.name}: pruned {freed_mb:.1f} MB -> final size: {total_mb:.1f} MB")

    print(f"\n[build] SUCCESS -> {app_bundle if app_bundle.is_dir() else out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
