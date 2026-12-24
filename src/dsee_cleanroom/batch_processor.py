"""Batch processing engine, streaming chunked processor, presets, and spectrogram comparison."""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio_io import (
    OUTPUT_FORMATS,
    SUPPORTED_AUDIO_EXTS,
    AudioInfo,
    AtomicAudioWriter,
    UnsupportedChannelLayoutError,
    apply_streaming_soft_knee_limiter,
    apply_uniform_peak_guard,
    copy_audio_metadata,
    copy_sidecar_files,
    iter_audio_chunks_48k,
    probe_audio_file,
    read_audio_segment_f32,
    read_audio_stereo_48k,
)
from .backends import select_backend
from .dsx_v2 import DseeConfig, DseeUltimatePipeline
from .weight_selector import ALL_DRANGEPARA_FILES, resolve_weights, select_cutoff_band, select_drangepara_filename


@dataclass(frozen=True)
class PresetProfile:
    key: str
    name_zh: str
    name_en: str
    desc_zh: str
    desc_en: str
    output_rate: int
    output_format: str
    enable_drx: bool = True
    enable_dsx: bool = True
    drx_strength: float = 1.0
    dsx_mix: float = 1.0
    peak_guard: str = "auto"
    override_cutoff_band: int | None = None
    filename_suffix: str = "_DSEE_192k"


PRESETS: dict[str, PresetProfile] = {
    "hires_192_flac": PresetProfile(
        key="hires_192_flac",
        name_zh="Hi-Res 192 kHz FLAC（推薦）",
        name_en="Hi-Res 192 kHz FLAC (Recommended)",
        desc_zh="24-bit FLAC 無損輸出、逐首自動權重、自動防削波",
        desc_en="24-bit FLAC output, per-track auto weights, auto peak guard",
        output_rate=192_000,
        output_format="flac_24",
        filename_suffix="_DSEE_192k",
    ),
    "balanced_96_flac": PresetProfile(
        key="balanced_96_flac",
        name_zh="平衡 96 kHz FLAC（體積減半）",
        name_en="Balanced 96 kHz FLAC (Compact)",
        desc_zh="96 kHz 24-bit FLAC，保留 24–48 kHz 高頻延伸同時節省空間",
        desc_en="96 kHz 24-bit FLAC, full 24-48 kHz extension with smaller size",
        output_rate=96_000,
        output_format="flac_24",
        filename_suffix="_DSEE_96k",
    ),
    "lossy_rescue_192": PresetProfile(
        key="lossy_rescue_192",
        name_zh="串流 / MP3 / AAC 高頻搶救（192 kHz）",
        name_en="Lossy MP3/AAC Rescue (192 kHz)",
        desc_zh="針對 128–256 kbps 串流與有損檔全面啟用 DRX + DSX v2",
        desc_en="Full DRX + DSX v2 restoration tailored for lossy MP3/AAC/Opus",
        output_rate=192_000,
        output_format="flac_24",
        drx_strength=1.0,
        dsx_mix=1.0,
        filename_suffix="_DSEE_192k",
    ),
    "master_192_wav32": PresetProfile(
        key="master_192_wav32",
        name_zh="母帶級 192 kHz 32-bit WAV",
        name_en="Master 192 kHz 32-bit WAV",
        desc_zh="無壓縮 32-bit PCM WAV（對應 Sony 原廠輸出精度）",
        desc_en="Uncompressed 32-bit PCM WAV matching Sony native bit depth",
        output_rate=192_000,
        output_format="wav_32",
        filename_suffix="_DSEE_192k",
    ),
}


@dataclass
class BatchSettings:
    weights_dir: Path
    backend: str = "auto"
    output_rate: int = 192_000
    output_format: str = "flac_24"  # flac_24 | wav_32 | wav_24
    output_mode: str = "mirror_dir"  # mirror_dir | alongside
    output_dir: Path | None = None
    filename_suffix: str = "_DSEE_192k"
    copy_sidecars: bool = True
    conflict_policy: str = "skip"  # skip | overwrite | rename
    skip_hires: bool = True
    allow_mono_upmix: bool = True
    preserve_metadata: bool = True
    add_encoder_tag: bool = True
    peak_guard: str = "auto"  # auto | headroom_1db | hard_clip
    enable_drx: bool = True
    enable_dsx: bool = True
    emulate_xperia_bug: bool = False
    drx_strength: float = 1.0
    dsx_mix: float = 1.0
    override_drangepara: str | None = None  # None = auto per track
    override_cutoff_band: int | None = None  # None = auto per track
    workers: int = 0  # 0 = smart auto (1 on GPU, multi on CPU)
    stream_threshold_sec: float = 900.0  # >15 min uses chunked streaming
    chunk_sec: float = 30.0


@dataclass
class TrackItem:
    track_id: int
    input_path: Path
    root_dir: Path | None = None
    audio_info: AudioInfo | None = None
    detected_weight: str = ""
    detected_cutoff: int = 9
    output_path: Path | None = None
    status: str = "pending"  # pending | processing | done | skipped | error | cancelled
    progress_pct: float = 0.0
    speed_rt: float = 0.0
    elapsed_sec: float = 0.0
    peak_gain_db: float = 0.0
    message: str = ""


class PipelineCache:
    """Thread-safe LRU cache of DseeUltimatePipeline instances to avoid reloading GPU weights."""

    def __init__(self, max_entries: int = 4) -> None:
        self._max = max_entries
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple, DseeUltimatePipeline] = OrderedDict()

    def get(
        self,
        dsx_path: Path,
        dr_path: Path | None,
        cfg: DseeConfig,
    ) -> DseeUltimatePipeline:
        key = (
            str(dsx_path.resolve()),
            str(dr_path.resolve()) if dr_path is not None else None,
            cfg.input_rate,
            cfg.output_rate,
            cfg.cutoff_band,
            cfg.enable_drx,
            cfg.enable_dsx,
            cfg.emulate_xperia10iv_fread_bug,
            round(cfg.drx_strength, 4),
            round(cfg.dsx_mix, 4),
            cfg.backend,
            cfg.clip_output,
        )
        with self._lock:
            pipe = self._cache.get(key)
            if pipe is not None:
                self._cache.move_to_end(key)
                return pipe

        pipe = DseeUltimatePipeline(dsx_path, dr_path, cfg)
        with self._lock:
            self._cache[key] = pipe
            self._cache.move_to_end(key)
            while len(self._cache) > self._max:
                self._cache.popitem(last=False)
        return pipe

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


def discover_audio_files(paths: list[Path]) -> list[tuple[Path, Path | None]]:
    """Expand files & recursive directories into (file_path, root_dir_or_None) tuples."""
    found: list[tuple[Path, Path | None]] = []
    seen: set[Path] = set()
    for p in paths:
        rp = Path(p)
        if rp.is_file():
            if rp.suffix.lower() in SUPPORTED_AUDIO_EXTS:
                res = rp.resolve()
                if res not in seen:
                    seen.add(res)
                    found.append((rp, None))
        elif rp.is_dir():
            for root, dirs, files in os.walk(rp):
                dirs.sort()
                for fname in sorted(files):
                    fp = Path(root) / fname
                    if fp.suffix.lower() in SUPPORTED_AUDIO_EXTS:
                        res = fp.resolve()
                        if res not in seen:
                            seen.add(res)
                            found.append((fp, rp))
    return found


def resolve_output_path(track: TrackItem, settings: BatchSettings) -> Path:
    ext = OUTPUT_FORMATS[settings.output_format][0]
    if settings.output_mode == "alongside" or settings.output_dir is None:
        suffix = settings.filename_suffix or f"_DSEE_{settings.output_rate // 1000}k"
        base = track.input_path.with_name(f"{track.input_path.stem}{suffix}{ext}")
    else:
        out_root = Path(settings.output_dir)
        if track.root_dir is not None:
            try:
                rel = track.input_path.resolve().relative_to(track.root_dir.resolve())
                rel_out = rel.with_suffix(ext)
                # Include root folder name when mirroring a dropped folder so multiple albums stay grouped
                base = out_root / track.root_dir.name / rel_out
            except Exception:
                base = out_root / f"{track.input_path.stem}{ext}"
        else:
            base = out_root / f"{track.input_path.stem}{ext}"
    return base


def _apply_conflict_policy(target: Path, policy: str) -> tuple[Path | None, str]:
    if not target.exists():
        return target, ""
    if policy == "skip":
        return None, "exists_skipped"
    if policy == "overwrite":
        return target, ""
    # rename
    stem = target.stem
    ext = target.suffix
    idx = 1
    while True:
        cand = target.with_name(f"{stem} ({idx}){ext}")
        if not cand.exists():
            return cand, ""
        idx += 1


def inspect_track_preview(track: TrackItem, settings: BatchSettings | None = None) -> TrackItem:
    """Populate audio_info, auto-detected Drangepara weight, and cutoff_band."""
    info = probe_audio_file(track.input_path)
    track.audio_info = info
    if settings is not None and settings.override_drangepara:
        track.detected_weight = settings.override_drangepara
    else:
        track.detected_weight = select_drangepara_filename(info.codec, info.bitrate_bps, info.sample_rate)
    if settings is not None and settings.override_cutoff_band is not None:
        track.detected_cutoff = int(settings.override_cutoff_band)
    else:
        track.detected_cutoff = select_cutoff_band(info.codec, info.bitrate_bps)
    if settings is not None:
        track.output_path = resolve_output_path(track, settings)
    return track


def resolve_effective_workers(settings: BatchSettings) -> int:
    if settings.workers > 0:
        return int(settings.workers)
    accel = select_backend(settings.backend)
    if accel.name in ("cuda", "rocm", "mps", "xpu", "mlx", "directml", "coreml", "tensorrt", "ort-cuda", "openvino"):
        return 1  # GPU saturates on 1 track (~84x RT); avoids VRAM contention
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def _wait_if_paused(pause_event: threading.Event | None, cancel_event: threading.Event | None) -> bool:
    """Block while paused. Returns True if cancelled."""
    while pause_event is not None and pause_event.is_set():
        if cancel_event is not None and cancel_event.is_set():
            return True
        time.sleep(0.08)
    return cancel_event is not None and cancel_event.is_set()


def _process_long_streaming(
    track: TrackItem,
    pipe: DseeUltimatePipeline,
    writer: AtomicAudioWriter,
    settings: BatchSettings,
    info: AudioInfo,
    progress_cb: Callable[[float], None] | None,
    cancel_event: threading.Event | None,
    pause_event: threading.Event | None,
) -> float:
    """Constant-RAM 30s chunked streaming with overlap-discard pre-roll and cos^2 crossfade."""
    sr_in = 48_000
    ratio = settings.output_rate // sr_in
    chunk_frames = max(sr_in * 5, int(round(settings.chunk_sec * sr_in)))
    # Pre-roll (96 DSX blocks = 12,288 samples) settles STFT + CMFB + 12-block libnn delay
    pre_roll = 12_288
    xfade = 4_096
    post_roll = 4_096
    xfade_out = xfade * ratio

    t_fade = np.linspace(0.0, np.pi * 0.5, xfade_out, endpoint=False, dtype=np.float32)
    fade_in = (np.sin(t_fade) ** 2)[:, None]
    fade_out = (np.cos(t_fade) ** 2)[:, None]

    est_total_48k = max(1, int(round(info.duration_sec * sr_in))) if info.duration_sec > 0 else 1
    processed_48k = 0
    min_gain_db = 0.0

    # Buffer incoming 48k chunks so we always have context before and after each core window
    chunk_iter = iter_audio_chunks_48k(
        track.input_path,
        chunk_frames=chunk_frames,
        target_rate=sr_in,
        allow_mono_upmix=settings.allow_mono_upmix,
    )

    try:
        cur_core = next(chunk_iter)
    except StopIteration:
        return 0.0

    prev_context = np.zeros((0, 2), dtype=np.float32)
    pending_tail: np.ndarray | None = None
    chunk_idx = 0

    while True:
        if _wait_if_paused(pause_event, cancel_event):
            raise InterruptedError("cancelled")

        try:
            nxt_core = next(chunk_iter)
        except StopIteration:
            nxt_core = None

        left_pad = prev_context[-(pre_roll + xfade) :] if prev_context.shape[0] > 0 else np.zeros((0, 2), dtype=np.float32)
        right_pad = nxt_core[:post_roll] if nxt_core is not None else np.zeros((0, 2), dtype=np.float32)

        n_left = left_pad.shape[0]
        n_core = cur_core.shape[0]
        n_right = right_pad.shape[0]

        window_in = np.concatenate([left_pad, cur_core, right_pad], axis=0)
        window_out, _ = pipe.process(window_in)
        window_out, g_db = apply_streaming_soft_knee_limiter(window_out, mode=settings.peak_guard)
        min_gain_db = min(min_gain_db, g_db)

        # Slice out [core_with_xfade_head] ignoring pre_roll & post_roll
        if chunk_idx == 0:
            body = window_out[: n_core * ratio]
            if nxt_core is not None and body.shape[0] > xfade_out:
                writer.write(body[:-xfade_out])
                pending_tail = body[-xfade_out:].copy()
            else:
                writer.write(body)
                pending_tail = None
        else:
            # Left part of left_pad is pre_roll; the final xfade samples of left_pad overlap prev tail
            actual_xfade_in = min(xfade, n_left)
            pre_trim = (n_left - actual_xfade_in) * ratio
            end_idx = (n_left + n_core) * ratio
            seg = window_out[pre_trim:end_idx]

            if pending_tail is not None and actual_xfade_in == xfade and seg.shape[0] >= xfade_out:
                blended = pending_tail * fade_out + seg[:xfade_out] * fade_in
                writer.write(blended)
                rest = seg[xfade_out:]
            else:
                if pending_tail is not None:
                    writer.write(pending_tail)
                rest = seg

            if nxt_core is not None and rest.shape[0] > xfade_out:
                writer.write(rest[:-xfade_out])
                pending_tail = rest[-xfade_out:].copy()
            else:
                writer.write(rest)
                pending_tail = None

        processed_48k += n_core
        if progress_cb is not None:
            pct = min(98.0, 5.0 + 90.0 * (processed_48k / float(est_total_48k)))
            progress_cb(pct)

        if nxt_core is None:
            if pending_tail is not None:
                writer.write(pending_tail)
            break

        # Keep last (pre_roll + xfade) samples of current window as context for the next chunk
        tail_keep = pre_roll + xfade
        if n_core >= tail_keep:
            prev_context = cur_core[-tail_keep:]
        else:
            prev_context = np.concatenate([prev_context, cur_core], axis=0)[-tail_keep:]
        cur_core = nxt_core
        chunk_idx += 1

    return min_gain_db


def process_single_track(
    track: TrackItem,
    settings: BatchSettings,
    cache: PipelineCache,
    *,
    progress_cb: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
) -> TrackItem:
    """Process one track end-to-end with metadata, sidecars, peak guard, and streaming fallback."""
    t0 = time.perf_counter()
    track.status = "processing"
    track.progress_pct = 1.0
    track.message = ""

    def set_prog(pct: float) -> None:
        track.progress_pct = pct
        if progress_cb is not None:
            progress_cb(pct)

    try:
        if _wait_if_paused(pause_event, cancel_event):
            track.status = "cancelled"
            return track

        info = track.audio_info or probe_audio_file(track.input_path)
        track.audio_info = info

        if info.channels > 2:
            raise UnsupportedChannelLayoutError(f"{info.channels}ch surround skipped (Sony DSEE supports 2ch stereo)")
        if info.channels == 1 and not settings.allow_mono_upmix:
            raise UnsupportedChannelLayoutError("1ch mono skipped by settings")

        if settings.skip_hires and info.sample_rate >= 96_000:
            track.status = "skipped"
            track.progress_pct = 100.0
            track.message = f"Hi-Res ({info.sample_rate // 1000} kHz) skipped"
            return track

        raw_target = resolve_output_path(track, settings)
        final_target, reason = _apply_conflict_policy(raw_target, settings.conflict_policy)
        if final_target is None:
            track.output_path = raw_target
            track.status = "skipped"
            track.progress_pct = 100.0
            track.message = "Output exists (skipped)"
            return track
        track.output_path = final_target

        # Resolve Sony weights
        sel = resolve_weights(
            settings.weights_dir,
            input_path=track.input_path,
            codec=info.codec,
            bitrate_bps=info.bitrate_bps,
            sample_rate=info.sample_rate,
            cutoff_band=settings.override_cutoff_band,
        )
        dr_path = sel.drangepara_path
        if settings.override_drangepara:
            cand = Path(settings.weights_dir) / settings.override_drangepara
            if not cand.is_file():
                raise FileNotFoundError(f"Override weight not found: {cand}")
            dr_path = cand

        track.detected_weight = dr_path.name
        track.detected_cutoff = sel.cutoff_band

        cfg = DseeConfig(
            input_rate=48_000,
            output_rate=settings.output_rate,
            cutoff_band=sel.cutoff_band,
            enable_drx=settings.enable_drx,
            enable_dsx=settings.enable_dsx,
            emulate_xperia10iv_fread_bug=settings.emulate_xperia_bug,
            drx_strength=settings.drx_strength,
            dsx_mix=settings.dsx_mix,
            backend=settings.backend,
            clip_output=(settings.peak_guard == "hard_clip"),
        )
        pipe = cache.get(sel.dsx_param_path, dr_path if settings.enable_drx else None, cfg)
        set_prog(8.0)

        if _wait_if_paused(pause_event, cancel_event):
            track.status = "cancelled"
            return track

        use_streaming = info.duration_sec > settings.stream_threshold_sec

        with AtomicAudioWriter(final_target, settings.output_rate, settings.output_format) as writer:
            if use_streaming:
                gain_db = _process_long_streaming(
                    track, pipe, writer, settings, info, set_prog, cancel_event, pause_event
                )
            else:
                pcm48, _ = read_audio_stereo_48k(
                    track.input_path,
                    target_rate=48_000,
                    allow_mono_upmix=settings.allow_mono_upmix,
                )
                set_prog(22.0)
                if _wait_if_paused(pause_event, cancel_event):
                    track.status = "cancelled"
                    return track
                pcm_out, _ = pipe.process(pcm48)
                set_prog(82.0)
                pcm_out, gain_db = apply_uniform_peak_guard(pcm_out, mode=settings.peak_guard)
                writer.write(pcm_out)
            writer.commit()

        track.peak_gain_db = gain_db
        set_prog(96.0)

        if settings.preserve_metadata:
            copy_audio_metadata(
                track.input_path,
                final_target,
                output_rate=settings.output_rate,
                add_encoder_tag=settings.add_encoder_tag,
            )

        if settings.copy_sidecars and settings.output_mode == "mirror_dir":
            copy_sidecar_files(track.input_path.parent, final_target.parent)

        elapsed = max(1e-4, time.perf_counter() - t0)
        track.elapsed_sec = elapsed
        track.speed_rt = (info.duration_sec / elapsed) if info.duration_sec > 0 else 0.0
        track.status = "done"
        track.progress_pct = 100.0
        mode_tag = "stream" if use_streaming else "direct"
        gain_note = f", peak {gain_db:+.2f} dB" if abs(gain_db) >= 0.05 else ""
        track.message = f"{pipe.accelerator.name} ({mode_tag}{gain_note})"
        return track

    except InterruptedError:
        track.status = "cancelled"
        track.message = "Cancelled"
        return track
    except UnsupportedChannelLayoutError as exc:
        track.status = "skipped"
        track.progress_pct = 100.0
        track.message = str(exc)
        return track
    except Exception as exc:
        track.status = "error"
        track.message = str(exc)
        return track


@dataclass
class SpectrogramComparison:
    in_sr: int
    out_sr: int
    in_times: np.ndarray
    in_freqs_khz: np.ndarray
    in_spec_db: np.ndarray  # (F, T)
    out_times: np.ndarray
    out_freqs_khz: np.ndarray
    out_spec_db: np.ndarray  # (F, T)
    in_psd_freqs_khz: np.ndarray
    in_psd_db: np.ndarray
    out_psd_freqs_khz: np.ndarray
    out_psd_db: np.ndarray
    band_stats: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)


def _compute_stft_db_and_psd(
    pcm: np.ndarray,
    sr: int,
    *,
    max_freq_hz: float = 48_000.0,
    max_frames: int = 360,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy Hann STFT spectrogram (dB) + averaged PSD with matched ~23.4 Hz bin width."""
    mono = np.mean(pcm, axis=1).astype(np.float32)
    # Match frequency bin resolution across 44.1/48/96/192 kHz (~23.4 Hz per bin)
    n_fft = 2048 if sr <= 50_000 else (4096 if sr <= 100_000 else 8192)
    if len(mono) < n_fft:
        mono = np.pad(mono, (0, n_fft - len(mono)))

    hop = max(n_fft // 4, (len(mono) - n_fft) // max(1, max_frames - 1))
    n_frames = 1 + (len(mono) - n_fft) // hop
    win = np.hanning(n_fft).astype(np.float32)
    win_norm = float(np.sum(win ** 2))

    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = mono[idx] * win[None, :]
    spec = np.fft.rfft(frames, axis=1)
    # Power spectral density normalized by window energy & sample rate (dBFS/bin comparable across SR!)
    power = (np.abs(spec) ** 2) / (win_norm * n_fft + 1e-12) * 2.0

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    f_mask = freqs <= min(max_freq_hz, sr * 0.5)
    freqs_khz = (freqs[f_mask] / 1000.0).astype(np.float32)
    power_sel = power[:, f_mask]

    spec_db = (10.0 * np.log10(power_sel.T + 1e-15)).astype(np.float32)
    psd_db = (10.0 * np.log10(np.mean(power_sel, axis=0) + 1e-15)).astype(np.float32)
    times = ((np.arange(n_frames) * hop + n_fft * 0.5) / float(sr)).astype(np.float32)
    return times, freqs_khz, spec_db, psd_db


def _band_mean_db(freqs_khz: np.ndarray, psd_db: np.ndarray, lo: float, hi: float) -> float | None:
    mask = (freqs_khz >= lo) & (freqs_khz < hi)
    if not np.any(mask):
        return None
    lin = np.power(10.0, psd_db[mask] / 10.0)
    return float(10.0 * np.log10(np.mean(lin) + 1e-15))


def compute_spectrogram_comparison(
    input_path: str | Path,
    output_path: str | Path,
    *,
    max_sec: float = 25.0,
) -> SpectrogramComparison:
    """Compute aligned Before/After 0-48 kHz spectrograms & PSD curves for a representative segment."""
    in_info = probe_audio_file(input_path)
    start_sec = max(0.0, min(in_info.duration_sec * 0.25, max(0.0, in_info.duration_sec - max_sec)))

    in_pcm, in_sr = read_audio_segment_f32(input_path, start_sec=start_sec, max_sec=max_sec)
    out_pcm, out_sr = read_audio_segment_f32(output_path, start_sec=start_sec, max_sec=max_sec)

    in_t, in_f, in_spec, in_psd = _compute_stft_db_and_psd(in_pcm, in_sr, max_freq_hz=48_000.0)
    out_t, out_f, out_spec, out_psd = _compute_stft_db_and_psd(out_pcm, out_sr, max_freq_hz=48_000.0)

    bands = [
        ("0–14 kHz", 0.0, 14.0),
        ("14–20 kHz", 14.0, 20.0),
        ("20–24 kHz", 20.0, 24.0),
        ("24–30 kHz", 24.0, 30.0),
        ("30–48 kHz", 30.0, 48.0),
    ]
    stats = {
        label: (_band_mean_db(in_f, in_psd, lo, hi), _band_mean_db(out_f, out_psd, lo, hi))
        for label, lo, hi in bands
    }
    return SpectrogramComparison(
        in_sr=in_sr,
        out_sr=out_sr,
        in_times=in_t + start_sec,
        in_freqs_khz=in_f,
        in_spec_db=in_spec,
        out_times=out_t + start_sec,
        out_freqs_khz=out_f,
        out_spec_db=out_spec,
        in_psd_freqs_khz=in_f,
        in_psd_db=in_psd,
        out_psd_freqs_khz=out_f,
        out_psd_db=out_psd,
        band_stats=stats,
    )
