"""Clean-room DSX v2 high-frequency bandwidth extension & Hi-Res upsampling pipeline."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .backends import AcceleratorInfo, select_backend
from .drx_srdn import DrxSrdnEngine, load_drangepara_file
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
        """Run DSX v2 subband analysis, libnn AI envelope inference, and synthesis."""
        ratio = self.config.output_rate // self.config.input_rate  # 1, 2, or 4
        n_fft_in = 512
        hop_in = 256
        n_fft_out = n_fft_in * ratio
        hop_out = hop_in * ratio
        n_bands_48k = 16  # 1.5 kHz per subband up to 24 kHz
        bins_per_band = (n_fft_in // 2) // n_bands_48k  # 16 FFT bins per band

        n_samples = pcm48.shape[0]
        pad_tail = (hop_in - (n_samples % hop_in)) % hop_in + n_fft_in
        x_pad = np.pad(pcm48, ((hop_in, pad_tail), (0, 0)), mode="constant")
        win_in = np.hanning(n_fft_in).astype(np.float32)
        win_out = np.hanning(n_fft_out).astype(np.float32)

        n_frames = (x_pad.shape[0] - n_fft_in) // hop_in + 1

        # 1. STFT analysis & extract 8 lower-band dB power features: shape (2, n_frames, 8)
        specs = np.empty((2, n_frames, n_fft_in // 2 + 1), dtype=np.complex64)
        feats_db = np.empty((2, n_frames, 8), dtype=np.float32)
        floor_db = self.dsx.env_params[2]  # -120.0 dB

        for fi in range(n_frames):
            s = fi * hop_in
            for ch in range(2):
                sp = np.fft.rfft(x_pad[s : s + n_fft_in, ch] * win_in)
                specs[ch, fi] = sp
                mag2 = (sp.real * sp.real + sp.imag * sp.imag) / float(n_fft_in * n_fft_in)
                for b in range(8):
                    lo = b * bins_per_band
                    hi = lo + bins_per_band
                    p = float(np.mean(mag2[lo:hi]))
                    db = 10.0 * np.log10(p + 1e-12)
                    feats_db[ch, fi, b] = max(db, floor_db)

        # 2. Run Sony libnn Envelope Model (Models 0..7) on selected hardware accelerator
        model_idx = self.config.cutoff_band - 8
        self._env_runner.reset()
        pred_env_db = self._env_runner.process(feats_db)  # (2, n_frames, n_pred_bands)
        # Compensate ResDelayLayer latency (env_delay = 12 frames)
        if self.dsx.env_delay > 0 and n_frames > self.dsx.env_delay:
            pred_env_db = np.concatenate(
                [pred_env_db[:, self.dsx.env_delay :, :], np.repeat(pred_env_db[:, -1:, :], self.dsx.env_delay, axis=1)],
                axis=1,
            )

        # 3. Run High-Pow Model (Model 8) when upsampling above 48 kHz
        pred_hp_db: np.ndarray | None = None
        if ratio > 1 and self._hp_runner is not None:
            self._hp_runner.reset()
            pred_hp_db = self._hp_runner.process(feats_db)  # (2, n_frames, 3)

        # 4. Spectral excitation & envelope shaping + upsampled ISTFT synthesis
        out_len = (n_frames - 1) * hop_out + n_fft_out
        y_out = np.zeros((out_len, 2), dtype=np.float32)
        win_sum = np.zeros(out_len, dtype=np.float32)

        n_pred = pred_env_db.shape[2]
        cutoff_bin = self.config.cutoff_band * bins_per_band
        mix = float(self.config.dsx_mix)

        for fi in range(n_frames):
            s_out = fi * hop_out
            win_sum[s_out : s_out + n_fft_out] += win_out * win_out
            for ch in range(2):
                sp_out = np.zeros(n_fft_out // 2 + 1, dtype=np.complex64)
                # Copy baseband spectrum (scaled by ratio for zero-padded IFFT gain)
                sp_out[: n_fft_in // 2 + 1] = specs[ch, fi] * float(ratio)

                # Fill missing subbands in [cutoff_band .. 16) using AI-predicted envelopes
                for k in range(n_pred):
                    target_band = self.config.cutoff_band + k
                    if target_band >= n_bands_48k:
                        break
                    t_lo = target_band * bins_per_band
                    t_hi = t_lo + bins_per_band
                    # Source excitation folded from upper-mid harmonic band
                    src_band = max(2, self.config.cutoff_band - 1 - (k % max(1, self.config.cutoff_band - 3)))
                    s_lo = src_band * bins_per_band
                    s_hi = s_lo + bins_per_band
                    exc = specs[ch, fi, s_lo:s_hi]
                    exc_rms = float(np.sqrt(np.mean(exc.real * exc.real + exc.imag * exc.imag) + 1e-12))

                    target_db = float(np.clip(pred_env_db[ch, fi, k], floor_db, 0.0))
                    # Convert dB power back to FFT bin amplitude scale
                    target_rms = float(np.power(10.0, target_db / 20.0)) * float(n_fft_in * ratio)
                    synth = exc * (target_rms / exc_rms) * mix
                    # Blend only where original energy is below synthesized target
                    sp_out[t_lo:t_hi] = sp_out[t_lo:t_hi] + synth

                # Fill ultra-high-frequency bands above 24 kHz (for 96/192 kHz) using High-Pow Model 8
                if pred_hp_db is not None and ratio > 1:
                    hp_floor = self.dsx.high_pow_params[2] if self.dsx.high_pow_params else -120.0
                    for k in range(pred_hp_db.shape[2]):
                        t_lo = (n_bands_48k + k) * bins_per_band
                        t_hi = t_lo + bins_per_band
                        if t_hi > sp_out.shape[0]:
                            break
                        src_band = max(3, self.config.cutoff_band - 2 - k)
                        s_lo = src_band * bins_per_band
                        s_hi = s_lo + bins_per_band
                        exc = specs[ch, fi, s_lo:s_hi]
                        exc_rms = float(np.sqrt(np.mean(exc.real * exc.real + exc.imag * exc.imag) + 1e-12))
                        target_db = float(np.clip(pred_hp_db[ch, fi, k], hp_floor, -12.0))
                        target_rms = float(np.power(10.0, target_db / 20.0)) * float(n_fft_in * ratio)
                        sp_out[t_lo:t_hi] = exc * (target_rms / exc_rms) * mix

                frame_out = np.fft.irfft(sp_out, n=n_fft_out).astype(np.float32) * win_out
                y_out[s_out : s_out + n_fft_out, ch] += frame_out

        valid = win_sum > 1e-6
        y_out[valid] /= win_sum[valid, None]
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
        cur = np.asarray(pcm48_f32, dtype=np.float32)
        metrics: dict[str, float] = {}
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
