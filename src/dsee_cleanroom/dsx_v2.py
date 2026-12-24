"""Clean-room DSX v2 high-frequency bandwidth extension & Hi-Res upsampling pipeline."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .backends import AcceleratorInfo, select_backend
from .drx_srdn import DrxSrdnEngine, load_drangepara_file, overlap_add_50pct_np
from .libnn import DsxParamContainer, SequentialModel, load_dsx_param_file


@dataclass
class DseeConfig:
    input_rate: int = 48_000
    output_rate: int = 192_000  # 48000, 96000, or 192000
    cutoff_band: int = 9  # 8..15 -> selects Envelope Model [cutoff_band - 8]
    enable_drx: bool = True
    enable_dsx: bool = True
    emulate_xperia10iv_fread_bug: bool = False
    drx_strength: float = 1.0
    dsx_mix: float = 1.0
    backend: str = "auto"  # 'auto', 'cuda', 'mps', 'xpu', 'mlx', 'directml', 'coreml', 'rocm', 'numpy', ...


def _wrap_libnn_model(model: SequentialModel, accel: AcceleratorInfo):
    if accel.runtime == "torch":
        from .torch_backend import TorchSequentialModel

        return TorchSequentialModel(model, device=accel.device)
    if accel.runtime == "mlx":
        from .mlx_backend import MlxSequentialModel

        return MlxSequentialModel(model)
    if accel.runtime == "onnxruntime":
        from .ort_backend import OrtSequentialModel

        return OrtSequentialModel(model, provider=accel.device)
    return model


class DseeUltimatePipeline:
    """End-to-end Clean-Room DSEE Ultimate pipeline (DRX/SRDN -> DSX v2/libnn)."""

    def __init__(
        self,
        dsx_param_path: str | Path,
        drangepara_path: str | Path | None = None,
        config: DseeConfig | None = None,
    ) -> None:
        self.config = config or DseeConfig()
        if self.config.input_rate != 48_000:
            raise ValueError("Clean-room pipeline expects 48,000 Hz input (resample beforehand)")
        if self.config.output_rate not in (48_000, 96_000, 192_000):
            raise ValueError(f"Unsupported output_rate: {self.config.output_rate}")
        if not (8 <= self.config.cutoff_band <= 15):
            raise ValueError(f"cutoff_band must be in [8, 15], got {self.config.cutoff_band}")

        self.accelerator: AcceleratorInfo = select_backend(self.config.backend)
        self.dsx: DsxParamContainer = load_dsx_param_file(dsx_param_path)
        self._env_runner = _wrap_libnn_model(
            self.dsx.env_models[self.config.cutoff_band - 8], self.accelerator
        )
        self._hp_runner = (
            _wrap_libnn_model(self.dsx.high_pow_model, self.accelerator)
            if self.dsx.high_pow_model is not None
            else None
        )

        self._torch_dsx = None
        if self.accelerator.runtime == "torch":
            from .torch_backend import TorchDsxV2Engine

            self._torch_dsx = TorchDsxV2Engine(
                self.dsx,
                self._env_runner,
                self._hp_runner,
                device=self.accelerator.device,
                ratio=self.config.output_rate // self.config.input_rate,
                cutoff_band=self.config.cutoff_band,
                dsx_mix=self.config.dsx_mix,
            )

        self.drx = None
        if self.config.enable_drx and drangepara_path is not None:
            weights = load_drangepara_file(
                drangepara_path,
                emulate_xperia10iv_fread_bug=self.config.emulate_xperia10iv_fread_bug,
            )
            if self.accelerator.runtime == "torch":
                from .torch_backend import TorchDrxSrdnEngine

                self.drx = TorchDrxSrdnEngine(
                    weights, device=self.accelerator.device, strength=self.config.drx_strength
                )
            else:
                self.drx = DrxSrdnEngine(weights, strength=self.config.drx_strength)

    def _run_dsx_v2(self, pcm48: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Vectorized DSX v2 STFT, libnn AI envelope inference, and upsampled ISTFT."""
        if self._torch_dsx is not None:
            return self._torch_dsx.process(pcm48)

        ratio = self.config.output_rate // self.config.input_rate  # 1, 2, or 4
        n_fft_in = 512
        hop_in = 256
        n_fft_out = n_fft_in * ratio
        hop_out = hop_in * ratio
        n_bands_48k = 16
        bins_per_band = 16

        n_samples = pcm48.shape[0]
        pad_tail = (hop_in - (n_samples % hop_in)) % hop_in + n_fft_in
        x_pad = np.pad(pcm48, ((hop_in, pad_tail), (0, 0)), mode="constant")
        win_in = np.hanning(n_fft_in).astype(np.float32)
        win_out = np.hanning(n_fft_out).astype(np.float32)
        win_out_sq = win_out * win_out

        # 1. Zero-copy strided framing + batched RFFT across (2, n_frames, 512)
        frames = np.lib.stride_tricks.sliding_window_view(x_pad, n_fft_in, axis=0)[::hop_in]
        frames = np.transpose(frames, (1, 0, 2))
        n_frames = frames.shape[1]

        specs = np.fft.rfft(frames * win_in, axis=-1).astype(np.complex64)
        floor_db = float(self.dsx.env_params[2])
        # Window-normalized subband total power so full-scale tone = 0 dB (matches StandardizingLayer mean)
        win_pow_norm = float(0.5 * n_fft_in * np.sum(win_in * win_in))
        sp_all16 = specs[:, :, : n_bands_48k * bins_per_band]
        band_pow16 = (
            (sp_all16.real * sp_all16.real + sp_all16.imag * sp_all16.imag)
            .reshape(2, n_frames, n_bands_48k, bins_per_band)
            .sum(axis=-1)
            / win_pow_norm
        )
        band_db16 = np.maximum(10.0 * np.log10(band_pow16 + 1e-12), floor_db).astype(np.float32)
        feats_db = band_db16[:, :, :8]

        # 2. Run Sony libnn Envelope Model (Models 0..7)
        model_idx = self.config.cutoff_band - 8
        self._env_runner.reset()
        pred_env_db = self._env_runner.process(feats_db)
        if self.dsx.env_delay > 0 and n_frames > self.dsx.env_delay:
            d = self.dsx.env_delay
            pred_env_db = np.concatenate(
                [pred_env_db[:, d:, :], np.repeat(pred_env_db[:, -1:, :], d, axis=1)],
                axis=1,
            )

        # 3. Run High-Pow Model (Model 8) when upsampling above 48 kHz
        pred_hp_db: np.ndarray | None = None
        if ratio > 1 and self._hp_runner is not None:
            self._hp_runner.reset()
            pred_hp_db = self._hp_runner.process(feats_db)

        # 4. Calibrated spectral excitation & envelope shaping across ALL frames
        sp_out = np.zeros((2, n_frames, n_fft_out // 2 + 1), dtype=np.complex64)
        sp_out[:, :, : n_fft_in // 2 + 1] = specs * float(ratio)

        # Exact inverse of band_pow16 -> per-bin RMS in upsampled FFT domain
        bin_rms_scale = float(np.sqrt(win_pow_norm / float(bins_per_band)) * ratio * self.config.dsx_mix)
        ref_band_db = band_db16[:, :, self.config.cutoff_band - 1 : self.config.cutoff_band]  # (2, T, 1)
        top_band_db = ref_band_db.copy()

        n_pred = pred_env_db.shape[2]
        for k in range(n_pred):
            target_band = self.config.cutoff_band + k
            if target_band >= n_bands_48k:
                break
            t_lo = target_band * bins_per_band
            t_hi = t_lo + bins_per_band
            src_band = max(2, self.config.cutoff_band - 1 - (k % max(1, self.config.cutoff_band - 3)))
            s_lo = src_band * bins_per_band
            s_hi = s_lo + bins_per_band
            exc = specs[:, :, s_lo:s_hi]
            exc_rms = np.sqrt(np.mean(exc.real * exc.real + exc.imag * exc.imag, axis=-1, keepdims=True) + 1e-12)

            # Cap smoothly below the actual cutoff boundary so no unnatural upward step occurs
            max_allowed_db = np.minimum(0.0, ref_band_db - 1.5 * float(k + 1))
            target_db = np.clip(pred_env_db[:, :, k : k + 1], floor_db, max_allowed_db)
            top_band_db = target_db
            target_rms = np.power(10.0, target_db / 20.0) * bin_rms_scale

            # Only fill missing energy where synthesized envelope exceeds existing baseband content
            cur_band = sp_out[:, :, t_lo:t_hi]
            cur_rms = np.sqrt(np.mean(cur_band.real * cur_band.real + cur_band.imag * cur_band.imag, axis=-1, keepdims=True) + 1e-12)
            need = np.maximum(0.0, target_rms - cur_rms)
            sp_out[:, :, t_lo:t_hi] = cur_band + exc * (need / exc_rms)

        if pred_hp_db is not None and ratio > 1:
            hp_offset = float(self.dsx.high_pow_params[0]) if self.dsx.high_pow_params else -9.0
            hp_floor = float(self.dsx.high_pow_params[2]) if self.dsx.high_pow_params else -120.0
            # Sony dsx_v2_maximally_decimated_filtering_hr splits 24-48 kHz into 4x 6.0 kHz bands
            # (64 FFT bins per 6 kHz band at n_fft_in=512). Map High-Pow Model 8 to 24-30, 30-36,
            # 36-42 kHz plus a smooth cosine-tapered 42-48 kHz roll-off to eliminate brick-wall cliffs.
            hr_bins_per_band = bins_per_band * 4  # 64 bins = 6.0 kHz
            hr_rms_scale = float(np.sqrt(win_pow_norm / float(hr_bins_per_band)) * ratio * self.config.dsx_mix)
            # Source 6 kHz excitation slice from upper baseband (e.g. 12-18 kHz or 15-21 kHz)
            src_hi_end = min(n_bands_48k, self.config.cutoff_band) * bins_per_band
            src_hi_lo = max(2 * bins_per_band, src_hi_end - hr_bins_per_band)
            src_exc = specs[:, :, src_hi_lo : src_hi_lo + hr_bins_per_band]
            src_rms = np.sqrt(np.mean(src_exc.real * src_exc.real + src_exc.imag * src_exc.imag, axis=-1, keepdims=True) + 1e-12)

            uhf_preds = [
                pred_hp_db[:, :, 1:2],        # 24 - 30 kHz
                pred_hp_db[:, :, 2:3],        # 30 - 36 kHz
                pred_hp_db[:, :, 2:3] - 6.0,  # 36 - 42 kHz
                pred_hp_db[:, :, 2:3] - 14.0, # 42 - 48 kHz (tapered roll-off)
            ]
            base_bin = n_bands_48k * bins_per_band  # 24.0 kHz
            for k, uhf_db in enumerate(uhf_preds):
                t_lo = base_bin + k * hr_bins_per_band
                t_hi = t_lo + hr_bins_per_band
                if t_hi > sp_out.shape[2]:
                    break
                # Smooth intra-band spectral tilt so PSD slopes continuously without steps
                tilt_db = np.linspace(0.0, -4.5 if k < 3 else -18.0, hr_bins_per_band, dtype=np.float32)
                tilt_lin = np.power(10.0, tilt_db / 20.0)[None, None, :]
                max_uhf_db = np.minimum(-24.0, top_band_db - 4.5 * float(k + 1) + 6.0)
                target_db = np.clip(uhf_db + hp_offset, hp_floor, max_uhf_db)
                target_rms = np.power(10.0, target_db / 20.0) * hr_rms_scale
                sp_out[:, :, t_lo:t_hi] = src_exc * (target_rms / src_rms) * tilt_lin

        # 5. Batched IRFFT + zero-loop even/odd overlap-add
        recon = np.fft.irfft(sp_out, n=n_fft_out, axis=-1).astype(np.float32) * win_out
        out_len = (n_frames - 1) * hop_out + n_fft_out
        y_out = overlap_add_50pct_np(recon, win_out_sq, hop_out, out_len)
        out_samples = n_samples * ratio
        result = np.clip(y_out[hop_out : hop_out + out_samples], -1.0, 1.0)
        stats = {
            "env_model_idx": float(model_idx),
            "env_pred_mean_db": float(np.mean(pred_env_db)),
            "env_pred_max_db": float(np.max(pred_env_db)),
            "hp_pred_mean_db": float(np.mean(pred_hp_db)) if pred_hp_db is not None else float("nan"),
        }
        return result, stats

    def process(self, pcm48_f32: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Run full DRX -> DSX pipeline on (N, 2) 48 kHz float32 stereo audio."""
        metrics: dict[str, float] = {}
        if self.accelerator.runtime == "torch":
            import torch

            cur_t = torch.from_numpy(np.asarray(pcm48_f32, dtype=np.float32)).to(self.accelerator.device)
            if self.drx is not None and self.config.enable_drx:
                cur_t, drx_stats = self.drx.process_tensor(cur_t)
                metrics.update({f"drx_{k}": v for k, v in drx_stats.items()})
            if self.config.enable_dsx and self._torch_dsx is not None:
                cur_t, dsx_stats = self._torch_dsx.process_tensor(cur_t)
                metrics.update({f"dsx_{k}": v for k, v in dsx_stats.items()})
            return cur_t.detach().cpu().numpy(), metrics

        cur = np.asarray(pcm48_f32, dtype=np.float32)
        if self.drx is not None and self.config.enable_drx:
            cur, drx_stats = self.drx.process(cur)
            metrics.update({f"drx_{k}": v for k, v in drx_stats.items()})
        if self.config.enable_dsx:
            cur, dsx_stats = self._run_dsx_v2(cur)
            metrics.update({f"dsx_{k}": v for k, v in dsx_stats.items()})
        return cur, metrics


def read_wav_stereo_f32(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sw} bytes")
    data = data.reshape(-1, ch)
    if ch == 1:
        data = np.repeat(data, 2, axis=1)
    return data[:, :2], sr


def write_wav_pcm32(path: str | Path, pcm_f32: np.ndarray, sample_rate: int) -> None:
    clipped = np.clip(pcm_f32, -1.0, 1.0)
    pcm32 = (clipped * 2147483647.0).astype("<i4")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(4)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm32.tobytes())
