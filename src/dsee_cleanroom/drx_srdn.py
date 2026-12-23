"""Clean-room implementation of Sony DRX / SRDN DenseNet dynamic-range restoration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DRANGEPARA_BYTES = 0x68250  # 426,576 bytes = 106,644 float32
XPERIA10IV_TRUNCATED_BYTES = 0x1A094  # 106,644 bytes (stock wrapper fread bug)


@dataclass
class DenseBlockWeights:
    """4 densely-connected sub-layers with growth rate 8 (+ CReLU -> +16 ch)."""

    weights: list[np.ndarray]  # each (8, in_ch, 6)
    biases: list[np.ndarray]  # each (8,)


@dataclass
class SrdnWeights:
    srdn1st_w: np.ndarray  # (16, 6)
    srdn1st_b: np.ndarray  # (16,)
    srdnout_w: np.ndarray  # (36, 288, 7)
    srdnout_b: np.ndarray  # (36,)
    dense_blocks: list[DenseBlockWeights]  # 4 blocks


def _read_f32(buf: bytes, offset: int, count: int) -> tuple[np.ndarray, int]:
    arr = np.frombuffer(buf, dtype="<f4", count=count, offset=offset).copy()
    return arr, offset + count * 4


def _read_dense_block(buf: bytes, offset: int, in_channels: list[int]) -> tuple[DenseBlockWeights, int]:
    ws: list[np.ndarray] = []
    bs: list[np.ndarray] = []
    for inc in in_channels:
        w, offset = _read_f32(buf, offset, 8 * inc * 6)
        b, offset = _read_f32(buf, offset, 8)
        ws.append(w.reshape(8, inc, 6))
        bs.append(b)
    return DenseBlockWeights(weights=ws, biases=bs), offset


def load_drangepara_file(
    path: str | Path,
    *,
    emulate_xperia10iv_fread_bug: bool = False,
) -> SrdnWeights:
    """Load Sony Drangepara*.bin (426,576 bytes) according to verified byte layout."""
    raw = bytearray(Path(path).read_bytes())
    if len(raw) != DRANGEPARA_BYTES:
        raise ValueError(f"Expected {DRANGEPARA_BYTES} bytes, got {len(raw)}")
    if emulate_xperia10iv_fread_bug:
        raw[XPERIA10IV_TRUNCATED_BYTES:] = b"\x00" * (DRANGEPARA_BYTES - XPERIA10IV_TRUNCATED_BYTES)
    buf = bytes(raw)

    off = 0
    srdn1st_w, off = _read_f32(buf, off, 16 * 6)
    srdn1st_b, off = _read_f32(buf, off, 16)
    assert off == 0x1C0

    srdnout_w, off = _read_f32(buf, off, 36 * 288 * 7)
    srdnout_b, off = _read_f32(buf, off, 36)
    assert off == 0x47050

    b0, off = _read_dense_block(buf, off, [32, 48, 64, 80])
    assert off == 0x518D0
    b1, off = _read_dense_block(buf, off, [16, 32, 48, 64])
    assert off == 0x59150
    b2, off = _read_dense_block(buf, off, [16, 32, 48, 64])
    assert off == 0x609D0
    b3, off = _read_dense_block(buf, off, [16, 32, 48, 64])
    assert off == DRANGEPARA_BYTES

    return SrdnWeights(
        srdn1st_w=srdn1st_w.reshape(16, 6),
        srdn1st_b=srdn1st_b,
        srdnout_w=srdnout_w.reshape(36, 288, 7),
        srdnout_b=srdnout_b,
        dense_blocks=[b0, b1, b2, b3],
    )


def _crelu(x: np.ndarray) -> np.ndarray:
    return np.concatenate([np.maximum(x, 0.0), np.maximum(-x, 0.0)], axis=0)


class DrxSrdnEngine:
    """Clean-room STFT-domain SRDN DenseNet dynamic-range restoration engine (48 kHz)."""

    def __init__(self, weights: SrdnWeights, fft_size: int = 2048, strength: float = 1.0) -> None:
        self.weights = weights
        self.fft_size = fft_size
        self.hop = fft_size // 2
        self.strength = float(strength)
        self.window = np.hanning(fft_size).astype(np.float32)
        # 37 log-spaced / Bark-like subband edges across [0..fft_size//2]
        self.band_edges = np.unique(
            np.round(np.geomspace(1, fft_size // 2 + 1, 38)).astype(np.int32)
        )
        if len(self.band_edges) < 38:
            self.band_edges = np.linspace(0, fft_size // 2 + 1, 38, dtype=np.int32)

    def infer_band_gains(self, band_log_mag: np.ndarray) -> np.ndarray:
        """Run SRDN DenseNet on 37-band log-magnitude feature vector -> 36 band gains."""
        # Pad 37 bands to 42 for 6-tap 1D conv across frequency
        x_pad = np.pad(band_log_mag.astype(np.float32), (2, 3), mode="edge")
        # srdn1st_conv_sub: (16, 6) over 37 bands -> (16, 37) -> CReLU -> (32, 37)
        patches = np.lib.stride_tricks.sliding_window_view(x_pad, 6)  # (37, 6)
        h0 = self.weights.srdn1st_w @ patches.T + self.weights.srdn1st_b[:, None]
        feat_init = _crelu(h0)  # (32, 37)

        all_feats = [feat_init]  # will hold 32 + 4*64 = 288 channels
        cur = feat_init
        for blk_idx, blk in enumerate(self.weights.dense_blocks):
            if blk_idx == 0:
                acc = cur  # (32, 37)
            else:
                # Transition to 16-ch input for subsequent dense blocks
                acc = cur[-16:, :]
            blk_outputs: list[np.ndarray] = []
            for w, b in zip(blk.weights, blk.biases):
                # w: (8, in_ch, 6), acc: (in_ch, 37)
                acc_pad = np.pad(acc, ((0, 0), (2, 3)), mode="edge")
                win = np.lib.stride_tricks.sliding_window_view(acc_pad, 6, axis=1)  # (in_ch, 37, 6)
                y = np.einsum("oik,ibk->ob", w, win, optimize=True) + b[:, None]
                y_crelu = _crelu(y)  # (16, 37)
                blk_outputs.append(y_crelu)
                acc = np.concatenate([acc, y_crelu], axis=0)
            block_cat = np.concatenate(blk_outputs, axis=0)  # (64, 37)
            all_feats.append(block_cat)
            cur = block_cat

        concat_288 = np.concatenate(all_feats, axis=0)  # (288, 37)
        # srdnout_conv_sub: (36, 288, 7) over 7-tap center window -> 36 output gains
        # Use center 7-tap neighborhood per output band (36 bands)
        c_pad = np.pad(concat_288, ((0, 0), (3, 3)), mode="edge")
        out = np.empty(36, dtype=np.float32)
        for bi in range(36):
            # Gather 7-tap neighborhood around band bi
            seg = c_pad[:, bi : bi + 7]  # (288, 7)
            out[bi] = float(np.sum(self.weights.srdnout_w[bi] * seg) + self.weights.srdnout_b[bi])
        return out

    def process(self, pcm_f32: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Process stereo (N, 2) float32 PCM at 48 kHz; returns (out_f32, stats)."""
        x = np.asarray(pcm_f32, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError(f"Expected (N, 2) stereo float32, got {x.shape}")

        n_samples = x.shape[0]
        pad_tail = (self.hop - (n_samples % self.hop)) % self.hop + self.fft_size
        x_pad = np.pad(x, ((self.hop, pad_tail), (0, 0)), mode="constant")
        out = np.zeros_like(x_pad)
        win_sum = np.zeros(x_pad.shape[0], dtype=np.float32)

        n_frames = (x_pad.shape[0] - self.fft_size) // self.hop + 1
        gain_deltas: list[float] = []

        for fi in range(n_frames):
            start = fi * self.hop
            end = start + self.fft_size
            win_sum[start:end] += self.window * self.window
            for ch in range(2):
                frame = x_pad[start:end, ch] * self.window
                spec = np.fft.rfft(frame)
                mag = np.abs(spec)

                # Extract 37 band log-magnitudes
                bands = np.empty(37, dtype=np.float32)
                for b in range(37):
                    lo, hi = int(self.band_edges[b]), int(self.band_edges[b + 1])
                    hi = max(hi, lo + 1)
                    bands[b] = np.log10(float(np.mean(mag[lo:hi])) + 1e-7)

                raw_gains = self.infer_band_gains(bands)
                # Bound SRDN gain to gentle musical dynamic-range restoration (+/- 3 dB)
                db_delta = np.tanh(raw_gains * 0.25) * 3.0 * self.strength
                gain_deltas.append(float(np.mean(np.abs(db_delta))))
                lin_gains = np.power(10.0, db_delta / 20.0).astype(np.float32)

                gain_curve = np.ones_like(mag)
                for b in range(36):
                    lo, hi = int(self.band_edges[b]), int(self.band_edges[b + 1])
                    gain_curve[lo:hi] = lin_gains[b]

                spec_out = spec * gain_curve
                recon = np.fft.irfft(spec_out, n=self.fft_size).astype(np.float32) * self.window
                out[start:end, ch] += recon

        valid = win_sum > 1e-6
        out[valid] /= win_sum[valid, None]
        result = np.clip(out[self.hop : self.hop + n_samples], -1.0, 1.0)
        stats = {
            "frames": float(n_frames),
            "mean_abs_db_delta": float(np.mean(gain_deltas)) if gain_deltas else 0.0,
        }
        return result, stats
