"""PyTorch accelerated backend for NVIDIA CUDA, AMD ROCm, Apple Silicon MPS, Intel XPU, and CPU."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .drx_srdn import SrdnWeights
from .libnn import (
    CReLULayer,
    ConvolutionLayer,
    DeltaLayer,
    EltWiseLayer,
    LinearRegressionLayer,
    ResDelayLayer,
    SequentialModel,
    StandardizingLayer,
)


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
    def process(self, x: np.ndarray) -> np.ndarray:
        """Run forward pass on (C, T, F) float32 numpy array using GPU/accelerator."""
        cur: torch.Tensor | tuple[torch.Tensor, torch.Tensor] = torch.from_numpy(
            np.asarray(x, dtype=np.float32)
        ).to(self.device)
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
                # (C, T_buf, F) -> (C, F, T_buf) for F.conv1d -> (C, out_ch, T_out) -> (C, T_out, out_ch)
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
        return cur.detach().cpu().numpy()


class TorchDrxSrdnEngine:
    """Batched GPU/Accelerator SRDN DenseNet engine (CUDA / MPS / XPU / CPU)."""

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
        self.window = np.hanning(fft_size).astype(np.float32)

        edges = np.unique(np.round(np.geomspace(1, fft_size // 2 + 1, 38)).astype(np.int32))
        if len(edges) < 38:
            edges = np.linspace(0, fft_size // 2 + 1, 38, dtype=np.int32)
        self.band_edges = edges

        # Upload weights to accelerator once
        self.w1 = torch.from_numpy(weights.srdn1st_w[:, None, :]).to(self.device)  # (16, 1, 6)
        self.b1 = torch.from_numpy(weights.srdn1st_b).to(self.device)  # (16,)
        self.blocks: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
        for blk in weights.dense_blocks:
            self.blocks.append(
                [
                    (torch.from_numpy(w).to(self.device), torch.from_numpy(b).to(self.device))
                    for w, b in zip(blk.weights, blk.biases)
                ]
            )
        self.w_out = torch.from_numpy(weights.srdnout_w).to(self.device)  # (36, 288, 7)
        self.b_out = torch.from_numpy(weights.srdnout_b).to(self.device)  # (36,)

    @torch.inference_mode()
    def infer_band_gains_batch(self, bands_b37: np.ndarray) -> np.ndarray:
        """Batched SRDN DenseNet inference on (N, 37) float32 -> (N, 36) float32."""
        x = torch.from_numpy(np.asarray(bands_b37, dtype=np.float32)).to(self.device)  # (N, 37)
        x_pad = F.pad(x.unsqueeze(1), (2, 3), mode="replicate")  # (N, 1, 42)
        h0 = F.conv1d(x_pad, self.w1, self.b1)  # (N, 16, 37)
        feat_init = torch.cat([F.relu(h0), F.relu(-h0)], dim=1)  # (N, 32, 37)

        all_feats = [feat_init]
        cur = feat_init
        for blk_idx, blk in enumerate(self.blocks):
            acc = cur if blk_idx == 0 else cur[:, -16:, :]
            blk_outs: list[torch.Tensor] = []
            for w, b in blk:
                acc_pad = F.pad(acc, (2, 3), mode="replicate")
                y = F.conv1d(acc_pad, w, b)  # (N, 8, 37)
                y_c = torch.cat([F.relu(y), F.relu(-y)], dim=1)  # (N, 16, 37)
                blk_outs.append(y_c)
                acc = torch.cat([acc, y_c], dim=1)
            blk_cat = torch.cat(blk_outs, dim=1)  # (N, 64, 37)
            all_feats.append(blk_cat)
            cur = blk_cat

        concat_288 = torch.cat(all_feats, dim=1)  # (N, 288, 37)
        c_pad = F.pad(concat_288, (3, 3), mode="replicate")  # (N, 288, 43)
        # Unfold 7-tap windows for bins 0..35: (N, 288, 36, 7)
        windows = c_pad.unfold(dimension=2, size=7, step=1)[:, :, :36, :]
        # Contract over (288, 7) per output bin: (N, 36)
        out = torch.einsum("ncbk,bck->nb", windows, self.w_out) + self.b_out
        return out.detach().cpu().numpy()

    def process(self, pcm_f32: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        x = np.asarray(pcm_f32, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError(f"Expected (N, 2) stereo float32, got {x.shape}")

        n_samples = x.shape[0]
        pad_tail = (self.hop - (n_samples % self.hop)) % self.hop + self.fft_size
        x_pad = np.pad(x, ((self.hop, pad_tail), (0, 0)), mode="constant")
        n_frames = (x_pad.shape[0] - self.fft_size) // self.hop + 1

        # Build all STFT frames for both channels at once
        specs = np.empty((2, n_frames, self.fft_size // 2 + 1), dtype=np.complex64)
        bands_all = np.empty((2 * n_frames, 37), dtype=np.float32)
        for fi in range(n_frames):
            s = fi * self.hop
            for ch in range(2):
                sp = np.fft.rfft(x_pad[s : s + self.fft_size, ch] * self.window)
                specs[ch, fi] = sp
                mag = np.abs(sp)
                row = ch * n_frames + fi
                for b in range(37):
                    lo, hi = int(self.band_edges[b]), int(self.band_edges[b + 1])
                    hi = max(hi, lo + 1)
                    bands_all[row, b] = np.log10(float(np.mean(mag[lo:hi])) + 1e-7)

        # Single batched GPU call across all (2 * n_frames) frames!
        raw_gains_all = self.infer_band_gains_batch(bands_all)  # (2*n_frames, 36)
        db_deltas = np.tanh(raw_gains_all * 0.25) * 3.0 * self.strength
        lin_gains = np.power(10.0, db_deltas / 20.0).astype(np.float32)

        out = np.zeros_like(x_pad)
        win_sum = np.zeros(x_pad.shape[0], dtype=np.float32)
        for fi in range(n_frames):
            s = fi * self.hop
            e = s + self.fft_size
            win_sum[s:e] += self.window * self.window
            for ch in range(2):
                row = ch * n_frames + fi
                gain_curve = np.ones(self.fft_size // 2 + 1, dtype=np.float32)
                for b in range(36):
                    lo, hi = int(self.band_edges[b]), int(self.band_edges[b + 1])
                    gain_curve[lo:hi] = lin_gains[row, b]
                recon = np.fft.irfft(specs[ch, fi] * gain_curve, n=self.fft_size).astype(np.float32) * self.window
                out[s:e, ch] += recon

        valid = win_sum > 1e-6
        out[valid] /= win_sum[valid, None]
        result = np.clip(out[self.hop : self.hop + n_samples], -1.0, 1.0)
        return result, {
            "frames": float(n_frames),
            "mean_abs_db_delta": float(np.mean(np.abs(db_deltas))),
        }
