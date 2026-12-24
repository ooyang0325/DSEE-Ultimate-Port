"""PyTorch accelerated backend for NVIDIA CUDA, AMD ROCm, Apple Silicon MPS, Intel XPU, and CPU."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .drx_srdn import SrdnWeights, build_band_matrices
from .dsx_filters import (
    build_16band_cmfb_filters,
    build_hr_decim4_whitening_bank,
    build_hr_upcon_4band_bank,
    build_polyphase_interp_fir,
    polyphase_decompose_1d,
    sony_lcg_noise,
)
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
    """1:1 Time-domain Sony DSX v2 engine on GPU/CPU (CUDA / MPS / XPU / CPU).

    Uses native F.conv1d (16-band CMFB + 4-band whitening) and F.conv_transpose1d
    (polyphase interpolation + 4-band cosine-modulated Hi-Res up-conversion) with zero STFT.
    """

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
        clip_output: bool = True,
    ) -> None:
        self.dsx = dsx
        self.env_runner = env_runner
        self.hp_runner = hp_runner
        self.device = torch.device(device)
        self.ratio = ratio
        self.cutoff_band = cutoff_band
        self.dsx_mix = float(dsx_mix)
        self.clip_output = bool(clip_output)
        self.block_size = 128

        # Pre-upload aligned clean-room Sony-spec time-domain FIR banks (polyphase F.conv1d -> zero wasted zero-mults)
        cmfb_16 = build_16band_cmfb_filters(41)  # (16, 41)
        self.cmfb_16 = torch.from_numpy(cmfb_16).unsqueeze(1).to(self.device).contiguous()
        self.cmfb_16_each = [
            torch.from_numpy(cmfb_16[i : i + 1].copy()).unsqueeze(1).to(self.device).contiguous()
            for i in range(16)
        ]

        if ratio > 1:
            interp_fir = build_polyphase_interp_fir(ratio)
            sub_h, c_in = polyphase_decompose_1d(interp_fir, ratio)
            # F.conv1d computes cross-correlation; flip along tap axis for exact convolution
            self.interp_poly_w = torch.from_numpy(sub_h[:, ::-1].copy()).unsqueeze(1).to(self.device).contiguous()
            self.interp_pad_l = c_in
            self.interp_pad_r = sub_h.shape[1] - 1 - c_in

            wb = build_hr_decim4_whitening_bank(33)
            self.white_bank = torch.from_numpy(wb).unsqueeze(1).to(self.device).contiguous()

            hr4 = build_hr_upcon_4band_bank(ratio)  # (4, T_hr)
            up = 4 * ratio
            # Polyphase bank (out_ch=up, in_ch=4, sub_len) sums all 4 HR bands in ONE conv1d!
            hr_subs = []
            hr_c_in = 0
            for k in range(4):
                sh, hr_c_in = polyphase_decompose_1d(hr4[k], up)
                hr_subs.append(sh[:, ::-1].copy())  # (up, sub_len)
            # Stack to (up, 4, sub_len)
            hr_poly = np.stack(hr_subs, axis=1)
            self.hr_poly_w = torch.from_numpy(hr_poly).to(self.device).contiguous()
            self.hr_pad_l = hr_c_in
            self.hr_pad_r = hr_poly.shape[2] - 1 - hr_c_in
        else:
            self.interp_poly_w = None
            self.white_bank = None
            self.hr_poly_w = None

    @torch.inference_mode()
    def process_tensor(self, pcm48: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        n_samples = pcm48.shape[0]
        bs = self.block_size
        pad_tail = (bs - (n_samples % bs)) % bs
        x = F.pad(pcm48.transpose(0, 1), (0, pad_tail))  # (2, N_pad)
        n_pad = x.shape[1]
        n_blocks = n_pad // bs

        # 1. 16-band time-domain CMFB analysis in ONE GPU conv1d call
        subbands = F.conv1d(x.unsqueeze(1), self.cmfb_16, padding=20)  # (2, 16, N_pad)

        floor_db = float(self.dsx.env_params[2])
        band_pow16 = 2.0 * subbands.reshape(2, 16, n_blocks, bs).square().mean(dim=-1)  # (2, 16, n_blocks)
        band_pow16 = band_pow16.transpose(1, 2)  # (2, n_blocks, 16)
        band_db16 = torch.clamp(10.0 * torch.log10(band_pow16 + 1e-12), min=floor_db)
        feats_db = band_db16[:, :, :8]

        # 2. libnn Envelope Model & High-Pow Model on GPU
        self.env_runner.reset()
        pred_env_db = self.env_runner.process_tensor(feats_db)
        if self.dsx.env_delay > 0 and n_blocks > self.dsx.env_delay:
            d = self.dsx.env_delay
            pred_env_db = torch.cat([pred_env_db[:, d:, :], pred_env_db[:, -1:, :].expand(-1, d, -1)], dim=1)

        pred_hp_db: torch.Tensor | None = None
        if self.ratio > 1 and self.hp_runner is not None:
            self.hp_runner.reset()
            pred_hp_db = self.hp_runner.process_tensor(feats_db)

        # 3. Time-domain baseband high-frequency restoration (cutoff_band..15)
        x_restored = x.clone()
        ref_band_db = band_db16[:, :, self.cutoff_band - 1]  # (2, n_blocks)
        top_band_db = ref_band_db
        t_idx = torch.arange(n_pad, dtype=torch.float32, device=self.device)
        sqrt_half = float(np.sqrt(0.5))

        n_pred = pred_env_db.shape[2]
        for k in range(n_pred):
            target_b = self.cutoff_band + k
            if target_b >= 16:
                break
            src_b = max(2, self.cutoff_band - 1 - (k % max(1, self.cutoff_band - 3)))
            df_hz = float(target_b - src_b) * 1500.0
            carrier = 2.0 * torch.cos(t_idx * (2.0 * float(np.pi) * df_hz / 48_000.0))
            mod_in = (subbands[:, src_b, :] * carrier.unsqueeze(0)).unsqueeze(1)  # (2, 1, N_pad)
            exc_b = F.conv1d(mod_in, self.cmfb_16_each[target_b], padding=20).squeeze(1)

            exc_rms = torch.sqrt(exc_b.reshape(2, n_blocks, bs).square().mean(dim=-1) + 1e-12)
            cur_rms = torch.sqrt(subbands[:, target_b, :].reshape(2, n_blocks, bs).square().mean(dim=-1) + 1e-12)

            max_allowed_db = torch.clamp(ref_band_db - 2.0 * float(k + 1), max=0.0)
            target_db = torch.minimum(torch.clamp(pred_env_db[:, :, k], min=floor_db), max_allowed_db)
            top_band_db = target_db
            target_rms = (sqrt_half * self.dsx_mix) * torch.pow(10.0, target_db / 20.0)
            gain_blk = torch.clamp(target_rms - cur_rms, min=0.0) / (exc_rms + 1e-7)  # (2, n_blocks)
            g_smp = F.interpolate(gain_blk.unsqueeze(1), size=n_pad, mode="linear", align_corners=False).squeeze(1)
            x_restored = x_restored + exc_b * g_smp

        # 4. Polyphase FIR baseband upsampling via zero-waste polyphase F.conv1d (4x fewer FLOPs!)
        if self.ratio > 1 and self.interp_poly_w is not None:
            x_ip = F.pad(x_restored.unsqueeze(1), (self.interp_pad_l, self.interp_pad_r))
            phases = F.conv1d(x_ip, self.interp_poly_w)  # (2, ratio, N_pad)
            y_out = phases.transpose(1, 2).reshape(2, n_pad * self.ratio).contiguous()
        else:
            y_out = x_restored

        # 5. Time-domain Hi-Res ultrasonic synthesis (24-48 kHz) via single polyphase F.conv1d (16x fewer FLOPs!)
        if pred_hp_db is not None and self.ratio > 1 and self.white_bank is not None and self.hr_poly_w is not None:
            w_sub = F.conv1d(x_restored.unsqueeze(1), self.white_bank, padding=16)  # (2, 4, N_pad)
            w_rms = torch.sqrt(w_sub.reshape(2, 4, n_blocks, bs).square().mean(dim=-1, keepdim=True) + 1e-10)
            w_flat = (w_sub.reshape(2, 4, n_blocks, bs) / w_rms).reshape(2, 4, n_pad)
            harm_12k = w_flat.mean(dim=1)[:, ::4]  # (2, n_12k)

            n_12k = harm_12k.shape[1]
            blk_12k = bs // 4  # 32
            lcg_12k = torch.from_numpy(sony_lcg_noise(n_12k, seed=1)).to(self.device)
            gate = (band_db16[:, :, :8].amax(dim=-1) > -86.0).to(torch.float32).unsqueeze(-1)
            exc_12k = (0.85 * harm_12k.reshape(2, n_blocks, blk_12k) + 0.15 * lcg_12k.reshape(2, n_blocks, blk_12k)) * gate
            exc_12k = (exc_12k / torch.sqrt(exc_12k.square().mean(dim=-1, keepdim=True) + 1e-10)).reshape(2, n_12k)

            hp_offset = float(self.dsx.high_pow_params[0]) if self.dsx.high_pow_params else -9.0
            hp_floor = float(self.dsx.high_pow_params[2]) if self.dsx.high_pow_params else -120.0
            uhf_preds = [
                pred_hp_db[:, :, 1],
                pred_hp_db[:, :, 2],
                pred_hp_db[:, :, 2] - 7.0,
                pred_hp_db[:, :, 2] - 16.0,
            ]
            gains_4 = []
            for k, uhf_db in enumerate(uhf_preds):
                max_uhf_db = torch.clamp(top_band_db - 5.5 * float(k + 1) + 4.0, max=-18.0)
                target_db = torch.minimum(torch.clamp(uhf_db + hp_offset, min=hp_floor), max_uhf_db)
                gains_4.append((sqrt_half * self.dsx_mix) * torch.pow(10.0, target_db / 20.0))
            g4_blk = torch.stack(gains_4, dim=1)  # (2, 4, n_blocks)
            g4_12k = F.interpolate(g4_blk, size=n_12k, mode="linear", align_corners=False)  # (2, 4, n_12k)
            exc_4band = exc_12k.unsqueeze(1) * g4_12k  # (2, 4, n_12k)

            hr_in = F.pad(exc_4band, (self.hr_pad_l, self.hr_pad_r))
            uhf_phases = F.conv1d(hr_in, self.hr_poly_w)  # (2, up, n_12k)
            y_out = y_out + uhf_phases.transpose(1, 2).reshape(2, n_pad * self.ratio)

        out_samples = n_samples * self.ratio
        out_t = y_out[:, :out_samples].transpose(0, 1)
        result = torch.clamp(out_t, -1.0, 1.0) if self.clip_output else out_t.contiguous()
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
