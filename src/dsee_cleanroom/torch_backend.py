"""PyTorch accelerated backend for NVIDIA CUDA, AMD ROCm, Apple Silicon MPS, Intel XPU, and CPU."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .drx_srdn import SrdnWeights, build_band_matrices
from .libnn import (
    CReLULayer,
    ConvolutionLayer,
    DeltaLayer,
    DsxParamContainer,
    EltWiseLayer,
    LinearRegressionLayer,
    ResDelayLayer,
    SequentialModel,
    StandardizingLayer,
)


def _overlap_add_50pct_torch(frames: torch.Tensor, win_sq: torch.Tensor, hop: int, out_len: int) -> torch.Tensor:
    """Zero-loop vectorized 50%-overlap ISTFT overlap-add on GPU/CPU."""
    n_fft = frames.shape[2]
    even = frames[:, 0::2, :]
    odd = frames[:, 1::2, :]

    out = torch.zeros((2, out_len), dtype=torch.float32, device=frames.device)
    win_sum = torch.zeros(out_len, dtype=torch.float32, device=frames.device)

    n_even = even.shape[1]
    if n_even > 0:
        out[:, : n_even * n_fft] += even.reshape(2, n_even * n_fft)
        win_sum[: n_even * n_fft] += win_sq.repeat(n_even)

    n_odd = odd.shape[1]
    if n_odd > 0:
        out[:, hop : hop + n_odd * n_fft] += odd.reshape(2, n_odd * n_fft)
        win_sum[hop : hop + n_odd * n_fft] += win_sq.repeat(n_odd)

    out = out / torch.clamp(win_sum, min=1e-6).unsqueeze(0)
    return out.transpose(0, 1)


class TorchSequentialModel:
    """Hardware-accelerated mirror of Sony libnn SequentialModel on CUDA / MPS / XPU / CPU."""

    def __init__(self, model: SequentialModel, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        self.src_model = model
        self._ops: list[dict] = []
        for lyr in model.layers:
            if isinstance(lyr, DeltaLayer):
                self._ops.append({"kind": "delta", "tag": lyr.tag, "hist": None})
            elif isinstance(lyr, StandardizingLayer):
                self._ops.append(
                    {
                        "kind": "std",
                        "tag": lyr.tag,
                        "mean": torch.from_numpy(lyr.mean).to(self.device),
                        "scale": torch.from_numpy(lyr.scale).to(self.device),
                    }
                )
            elif isinstance(lyr, ConvolutionLayer):
                # PyTorch conv1d expects (out_ch, in_ch, k_t); libnn stores (out_ch, k_t, in_ch)
                w_pt = np.transpose(lyr.weights, (0, 2, 1)).copy()
                self._ops.append(
                    {
                        "kind": "conv",
                        "tag": lyr.tag,
                        "weight": torch.from_numpy(w_pt).to(self.device),
                        "bias": torch.from_numpy(lyr.bias).to(self.device),
                        "k_t": lyr.k_t,
                        "stride": lyr.stride,
                        "hist_len": lyr.hist_len,
                        "hist": None,
                    }
                )
            elif isinstance(lyr, CReLULayer):
                self._ops.append({"kind": "crelu", "tag": lyr.tag})
            elif isinstance(lyr, ResDelayLayer):
                self._ops.append(
                    {
                        "kind": "resdelay",
                        "tag": lyr.tag,
                        "source_tag": lyr.source_tag,
                        "delay": lyr.delay,
                        "fifo": None,
                    }
                )
            elif isinstance(lyr, LinearRegressionLayer):
                w2d = lyr.weights[:, 0, :].copy()
                self._ops.append(
                    {
                        "kind": "linreg",
                        "tag": lyr.tag,
                        "tag_a": lyr.tag_a,
                        "tag_b": lyr.tag_b,
                        "weight": torch.from_numpy(w2d).to(self.device),
                        "bias": torch.from_numpy(lyr.bias).to(self.device),
                    }
                )
            elif isinstance(lyr, EltWiseLayer):
                self._ops.append({"kind": "eltwise", "tag": lyr.tag})
            else:
                raise TypeError(f"Unsupported layer type: {type(lyr)}")

    def reset(self) -> None:
        for op in self._ops:
            if "hist" in op:
                op["hist"] = None
            if "fifo" in op:
                op["fifo"] = None

    @torch.inference_mode()
    def process_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """Device-resident forward pass on (C, T, F) float32 tensor."""
        cur: torch.Tensor | tuple[torch.Tensor, torch.Tensor] = x
        tagged: dict[int, torch.Tensor] = {}

        for op in self._ops:
            kind = op["kind"]
            if kind == "delta":
                assert isinstance(cur, torch.Tensor)
                c, t, f = cur.shape
                if op["hist"] is None or op["hist"].shape != (c, 2, f):
                    op["hist"] = torch.zeros((c, 2, f), dtype=torch.float32, device=self.device)
                buf = torch.cat([op["hist"], cur], dim=1)
                x0 = buf[:, 2 : 2 + t, :]
                x1 = buf[:, 1 : 1 + t, :]
                x2 = buf[:, 0:t, :]
                op["hist"] = buf[:, -2:, :].clone()
                cur = torch.cat([x0, x0 - x1, x0 - 2.0 * x1 + x2], dim=2)

            elif kind == "std":
                assert isinstance(cur, torch.Tensor)
                cur = (cur - op["mean"]) * op["scale"]

            elif kind == "conv":
                assert isinstance(cur, torch.Tensor)
                c, t, f = cur.shape
                hl = op["hist_len"]
                if hl > 0:
                    if op["hist"] is None or op["hist"].shape != (c, hl, f):
                        op["hist"] = torch.zeros((c, hl, f), dtype=torch.float32, device=self.device)
                    buf = torch.cat([op["hist"], cur], dim=1)
                    op["hist"] = buf[:, -hl:, :].clone()
                else:
                    buf = cur
                y = F.conv1d(buf.transpose(1, 2), op["weight"], op["bias"], stride=op["stride"])
                cur = y.transpose(1, 2)

            elif kind == "crelu":
                assert isinstance(cur, torch.Tensor)
                cur = torch.cat([F.relu(cur), F.relu(-cur)], dim=2)

            elif kind == "resdelay":
                src = tagged[op["source_tag"]]
                d = op["delay"]
                if d <= 0:
                    cur = src
                else:
                    c, t, f = src.shape
                    if op["fifo"] is None or op["fifo"].shape != (c, d, f):
                        op["fifo"] = torch.zeros((c, d, f), dtype=torch.float32, device=self.device)
                    buf = torch.cat([op["fifo"], src], dim=1)
                    cur = buf[:, :t, :]
                    op["fifo"] = buf[:, -d:, :].clone()

            elif kind == "linreg":
                x_a = tagged[op["tag_a"]]
                x_b = tagged[op["tag_b"]]
                proj = F.linear(x_b, op["weight"], op["bias"])
                cur = (x_a, proj)

            elif kind == "eltwise":
                assert isinstance(cur, tuple)
                t = min(cur[0].shape[1], cur[1].shape[1])
                cur = cur[0][:, :t, :] + cur[1][:, :t, :]

            if op["tag"] >= 0 and isinstance(cur, torch.Tensor):
                tagged[op["tag"]] = cur

        assert isinstance(cur, torch.Tensor)
        return cur

    @torch.inference_mode()
    def process(self, x: np.ndarray) -> np.ndarray:
        """Run forward pass on (C, T, F) float32 numpy array using GPU/accelerator."""
        t_in = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(self.device)
        return self.process_tensor(t_in).detach().cpu().numpy()


class TorchDrxSrdnEngine:
    """100% device-resident STFT + SRDN DenseNet + ISTFT engine (CUDA / MPS / XPU / CPU)."""

    def __init__(
        self,
        weights: SrdnWeights,
        device: str | torch.device = "cpu",
        fft_size: int = 2048,
        strength: float = 1.0,
    ) -> None:
        self.device = torch.device(device)
        self.fft_size = fft_size
        self.hop = fft_size // 2
        self.strength = float(strength)

        win_np = np.hanning(fft_size).astype(np.float32)
        self.window = torch.from_numpy(win_np).to(self.device)
        self.win_sq = self.window * self.window

        _, pool_mat, expand_mat = build_band_matrices(fft_size)
        self.pool_mat_t = torch.from_numpy(pool_mat.T.copy()).to(self.device)
        self.expand_mat = torch.from_numpy(expand_mat).to(self.device)
        uncov = (np.sum(expand_mat, axis=0) == 0.0).astype(np.float32)
        self.uncovered = torch.from_numpy(uncov).to(self.device)

        self.w1 = torch.from_numpy(weights.srdn1st_w[:, None, :]).to(self.device)
        self.b1 = torch.from_numpy(weights.srdn1st_b).to(self.device)
        self.blocks: list[list[tuple[torch.Tensor, torch.Tensor]]] = [
            [(torch.from_numpy(w).to(self.device), torch.from_numpy(b).to(self.device)) for w, b in zip(blk.weights, blk.biases)]
            for blk in weights.dense_blocks
        ]
        self.w_out = torch.from_numpy(weights.srdnout_w).to(self.device)
        self.b_out = torch.from_numpy(weights.srdnout_b).to(self.device)

    @torch.inference_mode()
    def _infer_gains_tensor(self, x: torch.Tensor) -> torch.Tensor:
        x_pad = F.pad(x.unsqueeze(1), (2, 3), mode="replicate")
        h0 = F.conv1d(x_pad, self.w1, self.b1)
        feat_init = torch.cat([F.relu(h0), F.relu(-h0)], dim=1)

        all_feats = [feat_init]
        cur = feat_init
        for blk_idx, blk in enumerate(self.blocks):
            acc = cur if blk_idx == 0 else cur[:, -16:, :]
            blk_outs: list[torch.Tensor] = []
            for w, b in blk:
                acc_pad = F.pad(acc, (2, 3), mode="replicate")
                y = F.conv1d(acc_pad, w, b)
                y_c = torch.cat([F.relu(y), F.relu(-y)], dim=1)
                blk_outs.append(y_c)
                acc = torch.cat([acc, y_c], dim=1)
            blk_cat = torch.cat(blk_outs, dim=1)
            all_feats.append(blk_cat)
            cur = blk_cat

        concat_288 = torch.cat(all_feats, dim=1)
        c_pad = F.pad(concat_288, (3, 3), mode="replicate")
        windows = c_pad.unfold(dimension=2, size=7, step=1)[:, :, :36, :]
        return torch.einsum("ncbk,bck->nb", windows, self.w_out) + self.b_out

    @torch.inference_mode()
    def infer_band_gains_batch(self, bands_b37: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.asarray(bands_b37, dtype=np.float32)).to(self.device)
        return self._infer_gains_tensor(x).detach().cpu().numpy()

    @torch.inference_mode()
    def process_tensor(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        n_samples = x.shape[0]
        pad_tail = (self.hop - (n_samples % self.hop)) % self.hop + self.fft_size
        x_pad = F.pad(x.transpose(0, 1), (self.hop, pad_tail))

        frames = x_pad.unfold(dimension=1, size=self.fft_size, step=self.hop)
        n_frames = frames.shape[1]

        specs = torch.fft.rfft(frames * self.window, dim=-1)
        mag = specs.abs()

        bands_all = torch.log10(torch.matmul(mag.reshape(2 * n_frames, -1), self.pool_mat_t) + 1e-7)
        raw_gains = self._infer_gains_tensor(bands_all)
        db_deltas = torch.tanh(raw_gains * 0.25) * (3.0 * self.strength)
        lin_gains = torch.pow(10.0, db_deltas / 20.0)

        gain_curves = (torch.matmul(lin_gains, self.expand_mat) + self.uncovered).reshape(2, n_frames, -1)
        recon = torch.fft.irfft(specs * gain_curves, n=self.fft_size, dim=-1) * self.window

        out_full = _overlap_add_50pct_torch(recon, self.win_sq, self.hop, x_pad.shape[1])
        result = torch.clamp(out_full[self.hop : self.hop + n_samples], -1.0, 1.0)
        return result, {
            "frames": float(n_frames),
            "mean_abs_db_delta": float(db_deltas.abs().mean().item()),
        }

    @torch.inference_mode()
    def process(self, pcm_f32: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        x = torch.from_numpy(np.asarray(pcm_f32, dtype=np.float32)).to(self.device)
        res, stats = self.process_tensor(x)
        return res.detach().cpu().numpy(), stats


class TorchDsxV2Engine:
    """100% device-resident DSX v2 STFT + libnn AI + spectral excitation + ISTFT engine."""

    def __init__(
        self,
        dsx: DsxParamContainer,
        env_runner: TorchSequentialModel,
        hp_runner: TorchSequentialModel | None,
        *,
        device: str | torch.device,
        ratio: int,
        cutoff_band: int,
        dsx_mix: float,
    ) -> None:
        self.dsx = dsx
        self.env_runner = env_runner
        self.hp_runner = hp_runner
        self.device = torch.device(device)
        self.ratio = ratio
        self.cutoff_band = cutoff_band
        self.dsx_mix = float(dsx_mix)

        self.n_fft_in = 512
        self.hop_in = 256
        self.n_fft_out = self.n_fft_in * ratio
        self.hop_out = self.hop_in * ratio
        self.win_in = torch.from_numpy(np.hanning(self.n_fft_in).astype(np.float32)).to(self.device)
        self.win_out = torch.from_numpy(np.hanning(self.n_fft_out).astype(np.float32)).to(self.device)
        self.win_out_sq = self.win_out * self.win_out

    @torch.inference_mode()
    def process_tensor(self, pcm48: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        n_samples = pcm48.shape[0]
        bins_per_band = 16
        n_bands_48k = 16
        pad_tail = (self.hop_in - (n_samples % self.hop_in)) % self.hop_in + self.n_fft_in
        x_pad = F.pad(pcm48.transpose(0, 1), (self.hop_in, pad_tail))

        frames = x_pad.unfold(dimension=1, size=self.n_fft_in, step=self.hop_in)
        n_frames = frames.shape[1]

        specs = torch.fft.rfft(frames * self.win_in, dim=-1)
        floor_db = float(self.dsx.env_params[2])
        win_pow_norm = float(0.5 * self.n_fft_in * torch.sum(self.win_in * self.win_in).item())
        sp_all16 = specs[:, :, : n_bands_48k * bins_per_band]
        band_pow16 = (
            (sp_all16.real.square() + sp_all16.imag.square())
            .reshape(2, n_frames, n_bands_48k, bins_per_band)
            .sum(dim=-1)
            / win_pow_norm
        )
        band_db16 = torch.clamp(10.0 * torch.log10(band_pow16 + 1e-12), min=floor_db)
        feats_db = band_db16[:, :, :8]

        self.env_runner.reset()
        pred_env_db = self.env_runner.process_tensor(feats_db)
        if self.dsx.env_delay > 0 and n_frames > self.dsx.env_delay:
            d = self.dsx.env_delay
            pred_env_db = torch.cat([pred_env_db[:, d:, :], pred_env_db[:, -1:, :].expand(-1, d, -1)], dim=1)

        pred_hp_db: torch.Tensor | None = None
        if self.ratio > 1 and self.hp_runner is not None:
            self.hp_runner.reset()
            pred_hp_db = self.hp_runner.process_tensor(feats_db)

        sp_out = torch.zeros((2, n_frames, self.n_fft_out // 2 + 1), dtype=specs.dtype, device=self.device)
        sp_out[:, :, : self.n_fft_in // 2 + 1] = specs * float(self.ratio)

        bin_rms_scale = float(np.sqrt(win_pow_norm / float(bins_per_band)) * self.ratio * self.dsx_mix)
        ref_band_db = band_db16[:, :, self.cutoff_band - 1 : self.cutoff_band]
        top_band_db = ref_band_db

        n_pred = pred_env_db.shape[2]
        for k in range(n_pred):
            target_band = self.cutoff_band + k
            if target_band >= n_bands_48k:
                break
            t_lo = target_band * bins_per_band
            t_hi = t_lo + bins_per_band
            src_band = max(2, self.cutoff_band - 1 - (k % max(1, self.cutoff_band - 3)))
            s_lo = src_band * bins_per_band
            s_hi = s_lo + bins_per_band
            exc = specs[:, :, s_lo:s_hi]
            exc_rms = torch.sqrt((exc.real.square() + exc.imag.square()).mean(dim=-1, keepdim=True) + 1e-12)

            max_allowed_db = torch.clamp(ref_band_db - 1.5 * float(k + 1), max=0.0)
            target_db = torch.clamp(pred_env_db[:, :, k : k + 1], min=floor_db)
            target_db = torch.minimum(target_db, max_allowed_db)
            top_band_db = target_db
            target_rms = torch.pow(10.0, target_db / 20.0) * bin_rms_scale

            cur_band = sp_out[:, :, t_lo:t_hi]
            cur_rms = torch.sqrt((cur_band.real.square() + cur_band.imag.square()).mean(dim=-1, keepdim=True) + 1e-12)
            need = torch.clamp(target_rms - cur_rms, min=0.0)
            sp_out[:, :, t_lo:t_hi] = cur_band + exc * (need / exc_rms)

        if pred_hp_db is not None and self.ratio > 1:
            hp_offset = float(self.dsx.high_pow_params[0]) if self.dsx.high_pow_params else -9.0
            hp_floor = float(self.dsx.high_pow_params[2]) if self.dsx.high_pow_params else -120.0
            # Sony 4-band HR ultrasonic filterbank: 4x 6.0 kHz subbands covering 24-48 kHz
            hr_bins_per_band = bins_per_band * 4  # 64 bins = 6.0 kHz
            hr_rms_scale = float(np.sqrt(win_pow_norm / float(hr_bins_per_band)) * self.ratio * self.dsx_mix)
            src_hi_end = min(n_bands_48k, self.cutoff_band) * bins_per_band
            src_hi_lo = max(2 * bins_per_band, src_hi_end - hr_bins_per_band)
            src_exc = specs[:, :, src_hi_lo : src_hi_lo + hr_bins_per_band]
            src_rms = torch.sqrt((src_exc.real.square() + src_exc.imag.square()).mean(dim=-1, keepdim=True) + 1e-12)

            uhf_preds = [
                pred_hp_db[:, :, 1:2],
                pred_hp_db[:, :, 2:3],
                pred_hp_db[:, :, 2:3] - 6.0,
                pred_hp_db[:, :, 2:3] - 14.0,
            ]
            base_bin = n_bands_48k * bins_per_band
            for k, uhf_db in enumerate(uhf_preds):
                t_lo = base_bin + k * hr_bins_per_band
                t_hi = t_lo + hr_bins_per_band
                if t_hi > sp_out.shape[2]:
                    break
                tilt_db = torch.linspace(0.0, -4.5 if k < 3 else -18.0, hr_bins_per_band, device=self.device)
                tilt_lin = torch.pow(10.0, tilt_db / 20.0).view(1, 1, -1)
                max_uhf_db = torch.clamp(top_band_db - 4.5 * float(k + 1) + 6.0, max=-24.0)
                target_db = torch.clamp(uhf_db + hp_offset, min=hp_floor)
                target_db = torch.minimum(target_db, max_uhf_db)
                target_rms = torch.pow(10.0, target_db / 20.0) * hr_rms_scale
                sp_out[:, :, t_lo:t_hi] = src_exc * (target_rms / src_rms) * tilt_lin

        recon = torch.fft.irfft(sp_out, n=self.n_fft_out, dim=-1) * self.win_out
        out_len = (n_frames - 1) * self.hop_out + self.n_fft_out
        y_out = _overlap_add_50pct_torch(recon, self.win_out_sq, self.hop_out, out_len)
        out_samples = n_samples * self.ratio
        result = torch.clamp(y_out[self.hop_out : self.hop_out + out_samples], -1.0, 1.0)
        stats = {
            "env_model_idx": float(self.cutoff_band - 8),
            "env_pred_mean_db": float(pred_env_db.mean().item()),
            "env_pred_max_db": float(pred_env_db.max().item()),
            "hp_pred_mean_db": float(pred_hp_db.mean().item()) if pred_hp_db is not None else float("nan"),
        }
        return result, stats

    @torch.inference_mode()
    def process(self, pcm48_np: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        t_in = torch.from_numpy(np.asarray(pcm48_np, dtype=np.float32)).to(self.device)
        res, stats = self.process_tensor(t_in)
        return res.detach().cpu().numpy(), stats
