"""Clean-room DSX v2 high-frequency bandwidth extension & Hi-Res upsampling pipeline."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .backends import AcceleratorInfo, select_backend
from .drx_srdn import DrxSrdnEngine, load_drangepara_file
from .dsx_filters import (
    build_16band_cmfb_filters,
    build_hr_decim4_whitening_bank,
    build_hr_upcon_4band_bank,
    build_polyphase_interp_fir,
    np_conv1d_same,
    np_polyphase_upcon,
    sony_lcg_noise,
)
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
    clip_output: bool = True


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
                clip_output=self.config.clip_output,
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
        """1:1 Time-domain Sony DSX v2 pipeline (CMFB + libnn + polyphase FIR + 4x whitened HR upcon)."""
        if self._torch_dsx is not None:
            return self._torch_dsx.process(pcm48)

        ratio = self.config.output_rate // self.config.input_rate  # 1, 2, or 4
        block_size = 128  # Sony dsx_execute_func 0x80-sample block
        n_samples = pcm48.shape[0]
        pad_tail = (block_size - (n_samples % block_size)) % block_size
        x = np.pad(pcm48.T.astype(np.float32, copy=False), ((0, 0), (0, pad_tail)), mode="constant")  # (2, N_pad)
        n_pad = x.shape[1]
        n_blocks = n_pad // block_size

        # 1. 16-band time-domain cosine-modulated filterbank (41-tap, dsx_v2_lpf_to_bpf)
        cmfb_16 = build_16band_cmfb_filters(41)  # (16, 41)
        subbands = np_conv1d_same(x, cmfb_16)  # (2, 16, N_pad)

        floor_db = float(self.dsx.env_params[2])
        # Full-scale sine inside band -> mean(y^2) = 0.5 -> 2*mean(y^2) = 1.0 (0 dB)
        band_pow16 = 2.0 * np.mean(subbands.reshape(2, 16, n_blocks, block_size) ** 2, axis=-1)
        band_pow16 = np.transpose(band_pow16, (0, 2, 1))  # (2, n_blocks, 16)
        band_db16 = np.maximum(10.0 * np.log10(band_pow16 + 1e-12), floor_db).astype(np.float32)
        feats_db = band_db16[:, :, :8]  # lower 8 bands (0-12 kHz)

        # 2. Sony libnn Envelope Model (Models 0..7) & High-Pow Model (Model 8)
        model_idx = self.config.cutoff_band - 8
        self._env_runner.reset()
        pred_env_db = self._env_runner.process(feats_db)  # (2, n_blocks, n_pred)
        if self.dsx.env_delay > 0 and n_blocks > self.dsx.env_delay:
            d = self.dsx.env_delay
            pred_env_db = np.concatenate(
                [pred_env_db[:, d:, :], np.repeat(pred_env_db[:, -1:, :], d, axis=1)],
                axis=1,
            )

        pred_hp_db: np.ndarray | None = None
        if ratio > 1 and self._hp_runner is not None:
            self._hp_runner.reset()
            pred_hp_db = self._hp_runner.process(feats_db)  # (2, n_blocks, 3)

        # 3. Time-domain baseband high-frequency restoration (cutoff_band..15, up to 24 kHz)
        x_restored = x.copy()
        ref_band_db = band_db16[:, :, self.config.cutoff_band - 1 : self.config.cutoff_band]  # (2, n_blocks, 1)
        top_band_db = ref_band_db.copy()
        t_idx = np.arange(n_pad, dtype=np.float32)
        block_centers = (np.arange(n_blocks, dtype=np.float32) + 0.5) * block_size
        mix = float(self.config.dsx_mix)

        n_pred = pred_env_db.shape[2]
        for k in range(n_pred):
            target_b = self.config.cutoff_band + k
            if target_b >= 16:
                break
            src_b = max(2, self.config.cutoff_band - 1 - (k % max(1, self.config.cutoff_band - 3)))
            df_hz = float(target_b - src_b) * 1500.0
            # Time-domain cosine frequency translation + target CMFB bandpass isolation
            carrier = (2.0 * np.cos(2.0 * np.pi * df_hz * t_idx / 48_000.0)).astype(np.float32)
            exc_b = np_conv1d_same(subbands[:, src_b, :] * carrier[None, :], cmfb_16[target_b : target_b + 1])[:, 0, :]

            exc_rms = np.sqrt(np.mean(exc_b.reshape(2, n_blocks, block_size) ** 2, axis=-1) + 1e-12)
            cur_rms = np.sqrt(np.mean(subbands[:, target_b, :].reshape(2, n_blocks, block_size) ** 2, axis=-1) + 1e-12)

            max_allowed_db = np.minimum(0.0, ref_band_db[:, :, 0] - 2.0 * float(k + 1))
            target_db = np.clip(pred_env_db[:, :, k], floor_db, max_allowed_db)
            top_band_db = target_db[:, :, None]
            # RMS corresponding to target_db where 2*rms^2 = 10^(db/10) -> rms = sqrt(0.5) * 10^(db/20)
            target_rms = np.sqrt(0.5) * np.power(10.0, target_db / 20.0) * mix
            gain_blk = np.maximum(0.0, target_rms - cur_rms) / (exc_rms + 1e-7)

            # Smooth linear gain interpolation across samples (zero block-edge zipper artifacts)
            for ch in range(2):
                g_smp = np.interp(t_idx, block_centers, gain_blk[ch]).astype(np.float32)
                x_restored[ch] += exc_b[ch] * g_smp

        # 4. Symmetric polyphase FIR baseband upsampling (dsx_v2_FIR_filtering_upcon)
        interp_fir = build_polyphase_interp_fir(ratio)
        y_out = np_polyphase_upcon(x_restored, interp_fir, ratio)  # (2, N_pad * ratio)

        # 5. Time-domain Hi-Res ultrasonic synthesis (24-48 kHz) via 4x whitened decimation + LCG + 4-band upcon
        if pred_hp_db is not None and ratio > 1:
            white_bank = build_hr_decim4_whitening_bank(33)  # (4, 33)
            w_sub = np_conv1d_same(x_restored, white_bank)  # (2, 4, N_pad)
            # Spectrally flatten (whiten) all 4 bands to unit RMS per block -> ZERO 30 kHz sawtooth!
            w_rms = np.sqrt(np.mean(w_sub.reshape(2, 4, n_blocks, block_size) ** 2, axis=-1, keepdims=True) + 1e-10)
            w_flat = (w_sub.reshape(2, 4, n_blocks, block_size) / w_rms).reshape(2, 4, n_pad)
            harm_12k = np.mean(w_flat, axis=1)[:, ::4]  # 4x decimation -> 12 kHz (32 samples/block)

            n_12k = harm_12k.shape[1]
            blk_12k = block_size // 4  # 32
            # Sony sub_5b6a0 LCG stochastic air component gated at -86 dB
            lcg_12k = sony_lcg_noise(n_12k, seed=1)
            base_energy_db = np.max(band_db16[:, :, :8], axis=-1)  # (2, n_blocks)
            gate = (base_energy_db > -86.0).astype(np.float32)[:, :, None]
            exc_12k = (0.85 * harm_12k.reshape(2, n_blocks, blk_12k) + 0.15 * lcg_12k.reshape(2, n_blocks, blk_12k)) * gate
            exc_12k_rms = np.sqrt(np.mean(exc_12k ** 2, axis=-1, keepdims=True) + 1e-10)
            exc_12k = (exc_12k / exc_12k_rms).reshape(2, n_12k)  # unit-RMS spectrally flat 12 kHz excitation

            hr_bank_4 = build_hr_upcon_4band_bank(ratio)  # (4, 83 or 163)
            up = 4 * ratio  # 8 (96 kHz) or 16 (192 kHz)
            hp_offset = float(self.dsx.high_pow_params[0]) if self.dsx.high_pow_params else -9.0
            hp_floor = float(self.dsx.high_pow_params[2]) if self.dsx.high_pow_params else -120.0
            t_12k = np.arange(n_12k, dtype=np.float32)
            blk_12k_centers = (np.arange(n_blocks, dtype=np.float32) + 0.5) * blk_12k

            # 4 contiguous 6 kHz ultrasonic bands: 24-30, 30-36, 36-42, 42-48 kHz
            uhf_preds = [
                pred_hp_db[:, :, 1],          # 24-30 kHz
                pred_hp_db[:, :, 2],          # 30-36 kHz
                pred_hp_db[:, :, 2] - 7.0,    # 36-42 kHz
                pred_hp_db[:, :, 2] - 16.0,   # 42-48 kHz
            ]
            # Per-6kHz-band total power is ~4x (+6 dB) of a 1.5 kHz band at equal PSD density;
            # cap smoothly below top_band_db with natural -6 dB per 6 kHz ultrasonic roll-off
            for k, uhf_db in enumerate(uhf_preds):
                max_uhf_db = np.minimum(-18.0, top_band_db[:, :, 0] - 5.5 * float(k + 1) + 4.0)
                target_db = np.clip(uhf_db + hp_offset, hp_floor, max_uhf_db)
                target_rms = np.sqrt(0.5) * np.power(10.0, target_db / 20.0) * mix
                band_in = np.empty((2, n_12k), dtype=np.float32)
                for ch in range(2):
                    g_12k = np.interp(t_12k, blk_12k_centers, target_rms[ch]).astype(np.float32)
                    band_in[ch] = exc_12k[ch] * g_12k
                y_out += np_polyphase_upcon(band_in, hr_bank_4[k], up)

        out_samples = n_samples * ratio
        out_t = y_out[:, :out_samples].T
        result = np.clip(out_t, -1.0, 1.0) if self.config.clip_output else out_t.copy()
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
