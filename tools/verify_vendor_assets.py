#!/usr/bin/env python3
"""Verify SHA-256 checksums of externally supplied Sony Xperia 10 IV vendor assets."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

EXPECTED_ASSETS: dict[str, tuple[int, str, str]] = {
    "libsonydseehxwrapper.so": (
        462_064,
        "810b3bdfd84c231a379c95de778b662bdd62f88f2d9123215b61a97004cb0f9f",
        "/vendor/lib64/libsonydseehxwrapper.so",
    ),
    "audio.primary.holi.so": (
        914_384,
        "6ab2bbf30697a25982732050e85883ebe4f86a936c5e892178acc95530bf1b24",
        "/vendor/lib64/hw/audio.primary.holi.so",
    ),
    "dsx_param_file.bin": (
        60_000,
        "dfc87d4b071c8b6a295690daefc2df889e827c393ae0411d54bcd14d5d3956f4",
        "/vendor/etc/dsx_param_file.bin",
    ),
    "DrangeparaAAC64.bin": (
        426_576,
        "4452cf2604dfc802ddc9a9289cdfd2af03a9675d015a5dcf8bc6446744febc84",
        "/vendor/etc/DrangeparaAAC64.bin",
    ),
    "DrangeparaAAC128.bin": (
        426_576,
        "6094fc762f13976c6c1816e4c73dd3a4ef7e6bdec1011971f4a331639f25e48d",
        "/vendor/etc/DrangeparaAAC128.bin",
    ),
    "DrangeparaAAC256.bin": (
        426_576,
        "f39d91152c820d666416b2e2b3dd9b4e2eea8bdbec0da9b3a82399e5ae95ad7f",
        "/vendor/etc/DrangeparaAAC256.bin",
    ),
    "DrangeparaMP3_128.bin": (
        426_576,
        "ebd94f7abcd86ecd5d97810b114890c177ce02b8e2bb2c3c92415665d7323aaf",
        "/vendor/etc/DrangeparaMP3_128.bin",
    ),
    "DrangeparaMP3_160.bin": (
        426_576,
        "4209df6dc9e3fb86b1322f6223faf62d97fd02ad1f7f65fb85159c7d7700bff0",
        "/vendor/etc/DrangeparaMP3_160.bin",
    ),
    "DrangeparaMP3_192.bin": (
        426_576,
        "7b8da318ebf14b7d0672c453ac22f9ba9313eba264b2daea9985f2676c8b6114",
        "/vendor/etc/DrangeparaMP3_192.bin",
    ),
    "DrangeparaPCM441.bin": (
        426_576,
        "552984320b2c131bbb8bf9d4bc52c058afb22b389888f2dfbfa1265de43e9a4b",
        "/vendor/etc/DrangeparaPCM441.bin",
    ),
    "DrangeparaPCM48.bin": (
        426_576,
        "a915e3899841af760e40a8f4325c3522356f178a68e2a462dde39680947cfe45",
        "/vendor/etc/DrangeparaPCM48.bin",
    ),
    "audio_effects.xml": (
        6_622,
        "08632c0ec0e07cc340f15e6157f0da6cc328c7d0175af8109a4a55c60d333b69",
        "/vendor/etc/audio_effects.xml",
    ),
    "audio_policy_configuration.xml": (
        19_062,
        "01e286ce17051c5d4a68e91350c3aadac1771623214b0d583ba2d53734de3351",
        "/vendor/etc/audio_policy_configuration.xml",
    ),
    "SoundEnhancement.apk": (
        17_528_612,
        "db21e6216690db5300f518dca40cb59ed23fd1b6901074f1582bd0ba09e2c688",
        "/system_ext/priv-app/SoundEnhancement/SoundEnhancement.apk",
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Xperia 10 IV vendor assets.")
    parser.add_argument("asset_dir", type=Path, help="Directory containing extracted vendor files")
    args = parser.parse_args()

    ok = True
    for name, (exp_size, exp_sha, origin) in EXPECTED_ASSETS.items():
        path = args.asset_dir / name
        if not path.is_file():
            print(f"[MISSING] {name} ({origin})")
            ok = False
            continue
        actual_size = path.stat().st_size
        actual_sha = sha256_file(path)
        if actual_size != exp_size or actual_sha != exp_sha:
            print(f"[MISMATCH] {name}: size={actual_size} (exp {exp_size}), sha256={actual_sha}")
            ok = False
        else:
            print(f"[OK] {name} ({actual_size:,} bytes)")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
