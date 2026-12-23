"""Automatic DSEE Ultimate weight & cutoff-band selector based on audio format, bitrate, and sample rate.

Matches the exact codec/bitrate thresholds reverse-engineered from SonyDseeHx::SonyDseeHx
(0x01631c..0x016468 in libsonydseehxwrapper.so).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

ALL_DRANGEPARA_FILES: tuple[str, ...] = (
    "DrangeparaAAC64.bin",
    "DrangeparaAAC128.bin",
    "DrangeparaAAC256.bin",
    "DrangeparaMP3_128.bin",
    "DrangeparaMP3_160.bin",
    "DrangeparaMP3_192.bin",
    "DrangeparaPCM441.bin",
    "DrangeparaPCM48.bin",
)

_EXT_TO_CODEC: dict[str, str] = {
    ".aac": "aac",
    ".m4a": "aac",
    ".mp4": "aac",
    ".mp3": "mp3",
    ".mp2": "mp2",
    ".opus": "opus",
    ".ogg": "vorbis",
    ".wav": "pcm",
    ".pcm": "pcm",
    ".flac": "pcm",
    ".aif": "pcm",
    ".aiff": "pcm",
    ".alac": "pcm",
    ".wma": "wma",
}

# MPEG-1 Layer III bitrate table (kbps) indexed by 4-bit header field
_MPEG1_L3_BITRATES = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0)
_MPEG1_SAMPLE_RATES = (44100, 48000, 32000, 0)


@dataclass(frozen=True)
class WeightSelection:
    codec: str
    bitrate_bps: int | None
    sample_rate: int
    dsx_param_path: Path
    drangepara_filename: str
    drangepara_path: Path
    cutoff_band: int
    fallback_used: bool = False


def normalize_codec(codec: str | None, input_path: Path | None = None) -> str:
    if codec and codec.strip().lower() != "auto":
        c = codec.strip().lower()
        aliases = {"m4a": "aac", "mp4": "aac", "wav": "pcm", "flac": "pcm", "alac": "pcm"}
        return aliases.get(c, c)
    if input_path is not None:
        return _EXT_TO_CODEC.get(input_path.suffix.lower(), "pcm")
    return "pcm"


def _probe_mp3_header(path: Path) -> tuple[int | None, int | None]:
    """Lightweight pure-Python MPEG-1 Layer III frame header probe (returns bitrate_bps, sample_rate)."""
    data = path.read_bytes()[:65536]
    start = 0
    if data[:3] == b"ID3" and len(data) >= 10:
        tag_size = (
            ((data[6] & 0x7F) << 21)
            | ((data[7] & 0x7F) << 14)
            | ((data[8] & 0x7F) << 7)
            | (data[9] & 0x7F)
        )
        start = min(len(data), 10 + tag_size)
    for i in range(start, max(start, len(data) - 4)):
        if data[i] == 0xFF and (data[i + 1] & 0xE0) == 0xE0:
            version = (data[i + 1] >> 3) & 0x03
            layer = (data[i + 1] >> 1) & 0x03
            if version == 3 and layer == 1:  # MPEG-1 Layer III
                br_idx = (data[i + 2] >> 4) & 0x0F
                sr_idx = (data[i + 2] >> 2) & 0x03
                br = _MPEG1_L3_BITRATES[br_idx]
                sr = _MPEG1_SAMPLE_RATES[sr_idx]
                if br > 0 and sr > 0:
                    return br * 1000, sr
    return None, None


def _probe_with_ffprobe(path: Path) -> tuple[str | None, int | None, int | None]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None, None, None
    try:
        res = subprocess.run(
            [ffprobe, "-v", "quiet", "-print_format", "json", "-show_streams", "-select_streams", "a:0", str(path)],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode != 0:
            return None, None, None
        streams = json.loads(res.stdout).get("streams", [])
        if not streams:
            return None, None, None
        st = streams[0]
        cname = st.get("codec_name")
        br = int(st["bit_rate"]) if st.get("bit_rate") else None
        sr = int(st["sample_rate"]) if st.get("sample_rate") else None
        return cname, br, sr
    except Exception:
        return None, None, None


def detect_audio_metadata(path: Path) -> tuple[str, int | None, int]:
    """Inspect an audio file to infer (codec, bitrate_bps, sample_rate)."""
    ext = path.suffix.lower()
    codec = _EXT_TO_CODEC.get(ext, "pcm")
    bitrate: int | None = None
    sample_rate = 48_000

    if ext == ".wav" and path.is_file():
        try:
            with wave.open(str(path), "rb") as wf:
                sample_rate = wf.getframerate()
                bitrate = sample_rate * wf.getnchannels() * wf.getsampwidth() * 8
            return "pcm", bitrate, sample_rate
        except Exception:
            pass

    if ext == ".mp3" and path.is_file():
        br, sr = _probe_mp3_header(path)
        if br is not None and sr is not None:
            return "mp3", br, sr

    if path.is_file():
        cname, br, sr = _probe_with_ffprobe(path)
        if cname:
            codec = normalize_codec(cname, path)
        if br:
            bitrate = br
        if sr:
            sample_rate = sr

    return codec, bitrate, sample_rate


def select_drangepara_filename(
    codec: str,
    bitrate_bps: int | None = None,
    sample_rate: int = 48_000,
) -> str:
    """Select exact Drangepara*.bin filename following SonyDseeHx::SonyDseeHx rules."""
    c = normalize_codec(codec)
    br = -1 if bitrate_bps is None else int(bitrate_bps)

    if c == "aac":
        if br < 0:
            return "DrangeparaAAC256.bin"
        if br < 64_001:
            return "DrangeparaAAC64.bin"
        if br < 128_001:
            return "DrangeparaAAC128.bin"
        return "DrangeparaAAC256.bin"

    if c == "opus":
        return "DrangeparaAAC128.bin"

    if c in ("mp3", "mp2"):
        if br < 0:
            return "DrangeparaMP3_192.bin"
        if br < 128_001:
            return "DrangeparaMP3_128.bin"
        if br < 160_001:
            return "DrangeparaMP3_160.bin"
        return "DrangeparaMP3_192.bin"

    # PCM / FLAC / lossless / other
    if sample_rate == 44_100:
        return "DrangeparaPCM441.bin"
    return "DrangeparaPCM48.bin"


def select_cutoff_band(codec: str, bitrate_bps: int | None = None) -> int:
    """Select DSX v2 Envelope Model cutoff_band (8..15) based on codec and bitrate."""
    c = normalize_codec(codec)
    br = -1 if bitrate_bps is None else int(bitrate_bps)

    if c == "aac":
        if br > 0 and br < 64_001:
            return 8  # ~12.0 kHz
        if br > 0 and br < 128_001:
            return 9  # ~13.5 kHz
        return 12  # ~18.0 kHz (256k+)

    if c in ("mp3", "mp2"):
        if br > 0 and br < 128_001:
            return 9  # ~13.5 kHz
        if br > 0 and br < 160_001:
            return 10  # ~15.0 kHz
        return 11  # ~16.5 kHz (192k+)

    if c == "opus":
        return 12

    # PCM / lossless (CD 44.1/48 kHz -> extend uppermost band + Hi-Res UHF)
    return 14


def resolve_weights(
    weights_dir: str | Path,
    *,
    input_path: str | Path | None = None,
    codec: str | None = None,
    bitrate_bps: int | None = None,
    sample_rate: int | None = None,
    cutoff_band: int | None = None,
) -> WeightSelection:
    """Resolve dsx_param_file.bin and best matching Drangepara*.bin in `weights_dir`."""
    wdir = Path(weights_dir)
    dsx_path = wdir / "dsx_param_file.bin"
    if not dsx_path.is_file():
        raise FileNotFoundError(f"dsx_param_file.bin not found in {wdir}")

    in_p = Path(input_path) if input_path is not None else None
    det_codec, det_br, det_sr = detect_audio_metadata(in_p) if in_p is not None else ("pcm", None, 48_000)

    eff_codec = normalize_codec(codec, in_p) if (codec and codec.lower() != "auto") else det_codec
    eff_br = bitrate_bps if bitrate_bps is not None else det_br
    eff_sr = sample_rate if sample_rate is not None else det_sr

    target_name = select_drangepara_filename(eff_codec, eff_br, eff_sr)
    target_path = wdir / target_name
    fallback_used = False

    if not target_path.is_file():
        # Graceful fallback if the exact variant has not been extracted/downloaded yet
        fallback_order = (
            ("DrangeparaAAC128.bin", "DrangeparaPCM48.bin")
            if eff_codec in ("aac", "mp3", "mp2", "opus")
            else ("DrangeparaPCM48.bin", "DrangeparaAAC128.bin")
        )
        for fb in fallback_order:
            cand = wdir / fb
            if cand.is_file():
                target_path = cand
                fallback_used = True
                break
        else:
            raise FileNotFoundError(f"Neither {target_name} nor fallback Drangepara*.bin found in {wdir}")

    eff_cutoff = cutoff_band if cutoff_band is not None else select_cutoff_band(eff_codec, eff_br)
    return WeightSelection(
        codec=eff_codec,
        bitrate_bps=eff_br,
        sample_rate=eff_sr,
        dsx_param_path=dsx_path,
        drangepara_filename=target_path.name,
        drangepara_path=target_path,
        cutoff_band=eff_cutoff,
        fallback_used=fallback_used,
    )
