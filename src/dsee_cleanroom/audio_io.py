"""Universal audio I/O, high-quality resampling, metadata preservation, and peak protection.

Supports:
  - Decoding: FLAC, WAV, MP3, M4A (AAC/ALAC), AAC, OGG, Opus, AIFF, WMA via soundfile + PyAV (FFmpeg)
  - Encoding: FLAC 24-bit, WAV 32-bit PCM, WAV 24-bit PCM via soundfile (atomic temp-file write)
  - Resampling: High-precision 44.1 kHz / arbitrary -> 48 kHz via PyAV libswresample
  - Metadata: Full tag + embedded cover art preservation across FLAC/MP3/M4A/OGG/WAV/AIFF via mutagen
  - Peak Guard: Hybrid uniform whole-track attenuation (<=15 min) + pump-free soft-knee limiter (>15 min)
"""

from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SUPPORTED_AUDIO_EXTS: frozenset[str] = frozenset(
    {
        ".flac",
        ".wav",
        ".mp3",
        ".m4a",
        ".aac",
        ".mp4",
        ".ogg",
        ".opus",
        ".aif",
        ".aiff",
        ".alac",
        ".wma",
    }
)

SIDECAR_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".lrc", ".txt", ".cue"})

OUTPUT_FORMATS: dict[str, tuple[str, str, str]] = {
    # key -> (file extension, backend format, subtype)
    "flac_32": (".flac", "AV_FLAC_32", "s32"),
    "flac_24": (".flac", "FLAC", "PCM_24"),
    "wav_32": (".wav", "WAV", "PCM_32"),
    "wav_24": (".wav", "WAV", "PCM_24"),
}


class UnsupportedChannelLayoutError(ValueError):
    """Raised when an audio file has an unsupported channel layout (e.g. >2ch surround)."""


@dataclass(frozen=True)
class AudioInfo:
    path: Path
    codec: str
    sample_rate: int
    channels: int
    bitrate_bps: int | None
    duration_sec: float
    n_frames: int


def _normalize_av_codec(name: str | None, ext: str) -> str:
    if name:
        n = name.lower()
        if n.startswith("pcm_"):
            return "pcm"
        if n in ("flac", "alac", "wavpack", "ape"):
            return "pcm"
        if n in ("aac", "aac_latm"):
            return "aac"
        if n in ("mp3", "mp3float"):
            return "mp3"
        if n in ("mp2", "mp2float"):
            return "mp2"
        if n == "opus":
            return "opus"
        if n == "vorbis":
            return "vorbis"
        if n.startswith("wma"):
            return "wma"
        return n
    ext_map = {
        ".aac": "aac",
        ".m4a": "aac",
        ".mp4": "aac",
        ".mp3": "mp3",
        ".mp2": "mp2",
        ".opus": "opus",
        ".ogg": "vorbis",
        ".wav": "pcm",
        ".flac": "pcm",
        ".aif": "pcm",
        ".aiff": "pcm",
        ".alac": "pcm",
        ".wma": "wma",
    }
    return ext_map.get(ext.lower(), "pcm")


def probe_audio_file(path: str | Path) -> AudioInfo:
    """Inspect audio file metadata (codec, sample_rate, channels, bitrate, duration)."""
    p = Path(path)
    ext = p.suffix.lower()

    # Try PyAV first for universal format accuracy (M4A/ALAC/Opus/MP3/FLAC/WAV)
    try:
        import av

        with av.open(str(p)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if audio_streams:
                st = audio_streams[0]
                cc = st.codec_context
                sr = int((cc.rate if cc else None) or 48_000)
                ch = int((cc.channels if cc else None) or 2)
                br = int(cc.bit_rate) if (cc and cc.bit_rate) else (int(container.bit_rate) if container.bit_rate else None)
                codec = _normalize_av_codec(cc.name if cc else None, ext)
                if st.duration is not None and st.time_base is not None:
                    dur = float(st.duration * st.time_base)
                elif container.duration is not None:
                    dur = float(container.duration) / 1_000_000.0
                else:
                    dur = 0.0
                n_frames = int(round(dur * sr)) if dur > 0 else 0
                return AudioInfo(
                    path=p,
                    codec=codec,
                    sample_rate=sr,
                    channels=ch,
                    bitrate_bps=br,
                    duration_sec=dur,
                    n_frames=n_frames,
                )
    except Exception:
        pass

    # Fallback: soundfile
    import soundfile as sf

    info = sf.info(str(p))
    sr = int(info.samplerate)
    ch = int(info.channels)
    n_frames = int(info.frames)
    dur = float(n_frames) / float(sr) if sr > 0 else 0.0
    codec = _normalize_av_codec(info.format.lower(), ext)
    br = int(p.stat().st_size * 8 / dur) if dur > 0 and p.is_file() else None
    return AudioInfo(
        path=p,
        codec=codec,
        sample_rate=sr,
        channels=ch,
        bitrate_bps=br,
        duration_sec=dur,
        n_frames=n_frames,
    )


def _check_channels(channels: int, allow_mono_upmix: bool) -> None:
    if channels > 2:
        raise UnsupportedChannelLayoutError(
            f"Unsupported channel count ({channels} ch): Sony DSEE Ultimate requires 2ch stereo."
        )
    if channels == 1 and not allow_mono_upmix:
        raise UnsupportedChannelLayoutError("Mono (1ch) input disabled by settings.")
    if channels < 1:
        raise UnsupportedChannelLayoutError(f"Invalid channel count: {channels}")


def _frame_to_stereo_f32(frame) -> np.ndarray:
    arr = frame.to_ndarray()
    # Planar float32 ('fltp') comes out as (channels, n_samples)
    if arr.ndim == 2:
        if arr.shape[0] == 2:
            out = arr.T
        elif arr.shape[0] == 1:
            out = np.repeat(arr.T, 2, axis=1)
        elif arr.shape[1] == 2:
            out = arr
        else:
            out = arr[:2].T
    else:
        mono = arr.reshape(-1, 1)
        out = np.repeat(mono, 2, axis=1)
    return np.ascontiguousarray(out, dtype=np.float32)


def read_audio_stereo_48k(
    path: str | Path,
    *,
    target_rate: int = 48_000,
    allow_mono_upmix: bool = True,
) -> tuple[np.ndarray, AudioInfo]:
    """Decode any supported audio file to float32 (N, 2) stereo at `target_rate` (48 kHz)."""
    p = Path(path)
    info = probe_audio_file(p)
    _check_channels(info.channels, allow_mono_upmix)

    # Fast path: soundfile when already at target_rate and natively supported
    if info.sample_rate == target_rate and p.suffix.lower() in (".wav", ".flac", ".ogg", ".aif", ".aiff"):
        try:
            import soundfile as sf

            data, sr = sf.read(str(p), dtype="float32", always_2d=True)
            if sr == target_rate:
                if data.shape[1] == 1:
                    data = np.repeat(data, 2, axis=1)
                return np.ascontiguousarray(data[:, :2], dtype=np.float32), info
        except Exception:
            pass

    # Universal path: PyAV decode + libswresample high-precision resampling
    import av

    resampler = av.AudioResampler(format="fltp", layout="stereo", rate=target_rate)
    chunks: list[np.ndarray] = []
    with av.open(str(p)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError(f"No audio stream found in {p}")
        for frame in container.decode(stream):
            for rf in resampler.resample(frame):
                if rf.samples > 0:
                    chunks.append(_frame_to_stereo_f32(rf))
        for rf in resampler.resample(None):
            if rf.samples > 0:
                chunks.append(_frame_to_stereo_f32(rf))

    if not chunks:
        return np.zeros((0, 2), dtype=np.float32), info
    return np.concatenate(chunks, axis=0), info


def read_audio_segment_f32(
    path: str | Path,
    *,
    start_sec: float = 0.0,
    max_sec: float = 30.0,
) -> tuple[np.ndarray, int]:
    """Read a stereo float32 segment at the file's NATIVE sample rate (for spectrogram inspection)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".wav", ".flac", ".ogg", ".aif", ".aiff"):
        try:
            import soundfile as sf

            with sf.SoundFile(str(p), "r") as f:
                sr = f.samplerate
                start_frame = min(max(0, int(start_sec * sr)), max(0, len(f) - 1))
                f.seek(start_frame)
                n_read = int(max_sec * sr)
                data = f.read(n_read, dtype="float32", always_2d=True)
                if data.shape[1] == 1:
                    data = np.repeat(data, 2, axis=1)
                return np.ascontiguousarray(data[:, :2], dtype=np.float32), sr
        except Exception:
            pass

    import av

    with av.open(str(p)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError(f"No audio stream found in {p}")
        cc = stream.codec_context
        sr = int((cc.rate if cc else None) or 48_000)
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=sr)
        if start_sec > 0 and stream.time_base is not None:
            try:
                container.seek(int(start_sec / float(stream.time_base)), stream=stream)
            except Exception:
                pass
        target_samples = int(max_sec * sr)
        chunks: list[np.ndarray] = []
        collected = 0
        for frame in container.decode(stream):
            for rf in resampler.resample(frame):
                if rf.samples > 0:
                    arr = _frame_to_stereo_f32(rf)
                    chunks.append(arr)
                    collected += arr.shape[0]
            if collected >= target_samples:
                break
        if not chunks:
            return np.zeros((0, 2), dtype=np.float32), sr
        out = np.concatenate(chunks, axis=0)[:target_samples]
        return out, sr


def iter_audio_chunks_48k(
    path: str | Path,
    *,
    chunk_frames: int,
    target_rate: int = 48_000,
    allow_mono_upmix: bool = True,
) -> Iterator[np.ndarray]:
    """Stream-decode and resample any audio file to 48 kHz stereo float32 chunks in constant RAM."""
    p = Path(path)
    info = probe_audio_file(p)
    _check_channels(info.channels, allow_mono_upmix)

    # Fast streaming path via soundfile if already 48 kHz
    if info.sample_rate == target_rate and p.suffix.lower() in (".wav", ".flac", ".ogg", ".aif", ".aiff"):
        try:
            import soundfile as sf

            with sf.SoundFile(str(p), "r") as f:
                if f.samplerate == target_rate:
                    while True:
                        blk = f.read(chunk_frames, dtype="float32", always_2d=True)
                        if blk.shape[0] == 0:
                            break
                        if blk.shape[1] == 1:
                            blk = np.repeat(blk, 2, axis=1)
                        yield np.ascontiguousarray(blk[:, :2], dtype=np.float32)
                    return
        except Exception:
            pass

    import av

    resampler = av.AudioResampler(format="fltp", layout="stereo", rate=target_rate)
    buf: list[np.ndarray] = []
    buffered = 0

    with av.open(str(p)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError(f"No audio stream found in {p}")
        for frame in container.decode(stream):
            for rf in resampler.resample(frame):
                if rf.samples > 0:
                    arr = _frame_to_stereo_f32(rf)
                    buf.append(arr)
                    buffered += arr.shape[0]
            while buffered >= chunk_frames:
                joined = np.concatenate(buf, axis=0)
                yield np.ascontiguousarray(joined[:chunk_frames], dtype=np.float32)
                rem = joined[chunk_frames:]
                buf = [rem] if rem.shape[0] > 0 else []
                buffered = rem.shape[0]
        for rf in resampler.resample(None):
            if rf.samples > 0:
                arr = _frame_to_stereo_f32(rf)
                buf.append(arr)
                buffered += arr.shape[0]
        while buffered > 0:
            joined = np.concatenate(buf, axis=0)
            take = min(chunk_frames, joined.shape[0])
            yield np.ascontiguousarray(joined[:take], dtype=np.float32)
            rem = joined[take:]
            buf = [rem] if rem.shape[0] > 0 else []
            buffered = rem.shape[0]


def apply_uniform_peak_guard(
    pcm: np.ndarray,
    mode: str = "auto",
    ceiling_db: float = -0.3,
) -> tuple[np.ndarray, float]:
    """Apply whole-track peak protection. Returns (protected_pcm, gain_applied_db)."""
    x = np.asarray(pcm, dtype=np.float32)
    if x.size == 0:
        return x, 0.0

    if mode == "hard_clip":
        return np.clip(x, -1.0, 1.0), 0.0

    if mode == "headroom_1db":
        gain = float(10.0 ** (-1.0 / 20.0))
        return np.clip(x * gain, -1.0, 1.0), -1.0

    # mode == "auto": uniform attenuation only if peak exceeds ceiling_db (-0.3 dBFS)
    ceiling_lin = float(10.0 ** (ceiling_db / 20.0))
    peak = float(np.max(np.abs(x)))
    if peak > ceiling_lin:
        gain = ceiling_lin / peak
        gain_db = float(20.0 * np.log10(gain))
        return np.clip(x * gain, -1.0, 1.0), gain_db
    return np.clip(x, -1.0, 1.0), 0.0


def apply_streaming_soft_knee_limiter(
    pcm: np.ndarray,
    mode: str = "auto",
    ceiling_db: float = -0.3,
    knee_db: float = 3.0,
) -> tuple[np.ndarray, float]:
    """Stateless, pump-free soft-knee true-peak limiter for chunked streaming (>15 min tracks).

    Transparent (unity gain) below `ceiling_db - knee_db/2`, then asymptotically saturates
    smoothly toward `ceiling_db` via tanh so inter-chunk boundaries never pump or click.
    """
    x = np.asarray(pcm, dtype=np.float32)
    if x.size == 0:
        return x, 0.0

    if mode == "hard_clip":
        return np.clip(x, -1.0, 1.0), 0.0

    if mode == "headroom_1db":
        gain = float(10.0 ** (-1.0 / 20.0))
        return np.clip(x * gain, -1.0, 1.0), -1.0

    ceiling = float(10.0 ** (ceiling_db / 20.0))
    thresh = float(10.0 ** ((ceiling_db - knee_db * 0.5) / 20.0))
    peak_before = float(np.max(np.abs(x)))
    if peak_before <= thresh:
        return x, 0.0

    headroom = ceiling - thresh
    ax = np.abs(x)
    over = ax > thresh
    out = x.copy()
    excess = (ax[over] - thresh) / max(headroom, 1e-6)
    shaped = thresh + headroom * np.tanh(excess)
    out[over] = np.sign(x[over]) * shaped
    peak_after = float(np.max(np.abs(out)))
    gain_db = float(20.0 * np.log10((peak_after + 1e-12) / (peak_before + 1e-12))) if peak_before > ceiling else 0.0
    return np.clip(out, -1.0, 1.0), gain_db


class AtomicAudioWriter:
    """Context-managed streaming writer that writes to a temp file and atomically renames on commit.

    Supports FLAC 32-bit integer (via PyAV/FFmpeg FLAC 1.4+ s32), FLAC 24-bit, WAV 32-bit, WAV 24-bit.
    """

    def __init__(self, target_path: str | Path, sample_rate: int, output_format: str = "flac_24") -> None:
        if output_format not in OUTPUT_FORMATS:
            raise ValueError(f"Unsupported output_format: {output_format}")
        self.target_path = Path(target_path)
        self.sample_rate = int(sample_rate)
        self.output_format = output_format
        self.ext, self.sf_format, self.sf_subtype = OUTPUT_FORMATS[output_format]
        self.tmp_path = self.target_path.with_name(f".{self.target_path.stem}.dsee_tmp{self.ext}")
        self._sf = None
        self._av_container = None
        self._av_stream = None
        self._committed = False

    def __enter__(self) -> AtomicAudioWriter:
        self.target_path.parent.mkdir(parents=True, exist_ok=True)
        if self.sf_format == "AV_FLAC_32":
            import av

            self._av_container = av.open(str(self.tmp_path), mode="w", format="flac")
            st = self._av_container.add_stream(
                "flac",
                rate=self.sample_rate,
                options={"strict": "experimental"},
            )
            st.codec_context.layout = "stereo"
            st.codec_context.format = "s32"
            st.codec_context.bits_per_raw_sample = 32
            self._av_stream = st
            return self

        import soundfile as sf

        self._sf = sf.SoundFile(
            str(self.tmp_path),
            mode="w",
            samplerate=self.sample_rate,
            channels=2,
            format=self.sf_format,
            subtype=self.sf_subtype,
        )
        return self

    def write(self, pcm_f32: np.ndarray) -> None:
        arr = np.asarray(pcm_f32, dtype=np.float32)
        if arr.shape[0] == 0:
            return
        if self._av_container is not None and self._av_stream is not None:
            import av

            clipped = np.clip(arr, -1.0, 1.0)
            i32 = np.rint(clipped * 2147483647.0).astype(np.int32)
            # Feed fixed 4096-sample frames so streaming memory stays bounded
            step = 4096
            for pos in range(0, i32.shape[0], step):
                blk = np.ascontiguousarray(i32[pos : pos + step].reshape(1, -1))
                frame = av.AudioFrame.from_ndarray(blk, format="s32", layout="stereo")
                frame.sample_rate = self.sample_rate
                for pkt in self._av_stream.encode(frame):
                    self._av_container.mux(pkt)
            return

        if self._sf is None:
            raise RuntimeError("Writer is not open")
        self._sf.write(arr)

    def commit(self) -> None:
        if self._av_container is not None and self._av_stream is not None:
            for pkt in self._av_stream.encode(None):
                self._av_container.mux(pkt)
            self._av_container.close()
            self._av_container = None
            self._av_stream = None
        if self._sf is not None:
            self._sf.close()
            self._sf = None
        os.replace(self.tmp_path, self.target_path)
        self._committed = True

    def abort(self) -> None:
        if self._av_container is not None:
            try:
                self._av_container.close()
            except Exception:
                pass
            self._av_container = None
            self._av_stream = None
        if self._sf is not None:
            try:
                self._sf.close()
            except Exception:
                pass
            self._sf = None
        if self.tmp_path.exists():
            try:
                self.tmp_path.unlink()
            except Exception:
                pass

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None or not self._committed:
            self.abort()


def _extract_source_tags_and_covers(src_path: Path) -> tuple[dict[str, list[str]], list[tuple[bytes, str, int, str]]]:
    """Extract normalized tags and embedded cover images from any mutagen-readable file."""
    import mutagen
    from mutagen.flac import FLAC
    from mutagen.id3 import ID3
    from mutagen.mp4 import MP4

    tags: dict[str, list[str]] = {}
    covers: list[tuple[bytes, str, int, str]] = []  # (data, mime, pic_type, desc)

    # 1. Normalized text tags via easy=True
    easy = mutagen.File(str(src_path), easy=True)
    if easy is not None and easy.tags is not None:
        for k, v in easy.tags.items():
            key = str(k).lower()
            if key.startswith("replaygain_"):
                continue  # Don't carry stale ReplayGain from pre-DSEE master
            vals = [str(item) for item in (v if isinstance(v, list) else [v]) if str(item).strip()]
            if vals:
                tags[key] = vals

    # 2. Raw file for lyrics + cover art
    raw = mutagen.File(str(src_path), easy=False)
    if raw is None:
        return tags, covers

    if isinstance(raw, FLAC):
        if "lyrics" in raw and "lyrics" not in tags:
            tags["lyrics"] = [str(x) for x in raw["lyrics"]]
        elif "unsyncedlyrics" in raw and "lyrics" not in tags:
            tags["lyrics"] = [str(x) for x in raw["unsyncedlyrics"]]
        for pic in raw.pictures:
            covers.append((bytes(pic.data), pic.mime or "image/jpeg", int(pic.type or 3), pic.desc or ""))
    elif isinstance(raw, MP4):
        if "\xa9lyr" in raw and "lyrics" not in tags:
            tags["lyrics"] = [str(x) for x in raw["\xa9lyr"]]
        for cov in raw.get("covr", []):
            mime = "image/png" if getattr(cov, "imageformat", 13) == 14 else "image/jpeg"
            covers.append((bytes(cov), mime, 3, "Cover"))
    elif raw.tags is not None:
        # ID3-based (MP3, WAV, AIFF)
        id3_tags = raw.tags if isinstance(raw.tags, ID3) else None
        if id3_tags is not None:
            for frame in id3_tags.getall("USLT"):
                if frame.text and "lyrics" not in tags:
                    tags["lyrics"] = [str(frame.text)]
            for apic in id3_tags.getall("APIC"):
                covers.append((bytes(apic.data), apic.mime or "image/jpeg", int(apic.type or 3), apic.desc or ""))
        else:
            # OGG / Opus Vorbis comments with METADATA_BLOCK_PICTURE
            import base64
            from mutagen.flac import Picture

            for b64 in raw.tags.get("metadata_block_picture", []):
                try:
                    pic = Picture(base64.b64decode(b64))
                    covers.append((bytes(pic.data), pic.mime or "image/jpeg", int(pic.type or 3), pic.desc or ""))
                except Exception:
                    pass

    return tags, covers


def copy_audio_metadata(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    output_rate: int,
    add_encoder_tag: bool = True,
) -> bool:
    """Copy tags and embedded album art from `src_path` to `dst_path` (FLAC or WAV)."""
    src = Path(src_path)
    dst = Path(dst_path)
    try:
        tags, covers = _extract_source_tags_and_covers(src)
        if add_encoder_tag:
            tags["encoder"] = [f"DSEE Ultimate Clean-Room ({output_rate // 1000} kHz)"]

        ext = dst.suffix.lower()
        if ext == ".flac":
            from mutagen.flac import FLAC, Picture

            audio = FLAC(str(dst))
            for k, vals in tags.items():
                try:
                    audio[k] = vals
                except Exception:
                    pass
            audio.clear_pictures()
            for data, mime, ptype, desc in covers:
                pic = Picture()
                pic.data = data
                pic.mime = mime
                pic.type = ptype
                pic.desc = desc
                audio.add_picture(pic)
            audio.save()
            return True

        if ext == ".wav":
            from mutagen.id3 import APIC, COMM, TALB, TCON, TDRC, TIT2, TPE1, TPE2, TPOS, TRCK, TSSE, USLT
            from mutagen.wave import WAVE

            audio = WAVE(str(dst))
            try:
                audio.add_tags()
            except Exception:
                pass
            if audio.tags is None:
                return False

            frame_map = {
                "title": TIT2,
                "artist": TPE1,
                "album": TALB,
                "albumartist": TPE2,
                "date": TDRC,
                "genre": TCON,
                "tracknumber": TRCK,
                "discnumber": TPOS,
                "encoder": TSSE,
            }
            for k, cls in frame_map.items():
                if k in tags:
                    audio.tags.add(cls(encoding=3, text=tags[k]))
            if "comment" in tags:
                audio.tags.add(COMM(encoding=3, lang="eng", desc="", text=tags["comment"]))
            if "lyrics" in tags:
                audio.tags.add(USLT(encoding=3, lang="eng", desc="", text="\n".join(tags["lyrics"])))
            for data, mime, ptype, desc in covers:
                audio.tags.add(APIC(encoding=3, mime=mime, type=ptype, desc=desc, data=data))
            audio.save()
            return True
    except Exception as exc:
        log.warning("Metadata copy failed (%s -> %s): %s", src, dst, exc)
    return False


def copy_sidecar_files(src_dir: Path, dst_dir: Path) -> int:
    """Copy album artwork / lyrics sidecar files from `src_dir` to `dst_dir` if not already present."""
    copied = 0
    if not src_dir.is_dir():
        return 0
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.is_file() and item.suffix.lower() in SIDECAR_EXTS:
            target = dst_dir / item.name
            if not target.exists():
                try:
                    shutil.copy2(item, target)
                    copied += 1
                except Exception:
                    pass
    return copied
