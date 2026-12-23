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


def build_band_matrices(fft_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute band edges, (37, n_bins) mean-pooling matrix, and (36, n_bins) expansion matrix."""
    n_bins = fft_size // 2 + 1
    edges = np.unique(np.round(np.geomspace(1, n_bins, 38)).astype(np.int32))
    if len(edges) < 38:
        edges = np.linspace(0, n_bins, 38, dtype=np.int32)

    pool_mat = np.zeros((37, n_bins), dtype=np.float32)
    for b in range(37):
        lo, hi = int(edges[b]), max(int(edges[b + 1]), int(edges[b]) + 1)
        pool_mat[b, lo:hi] = 1.0 / float(hi - lo)

    expand_mat = np.zeros((36, n_bins), dtype=np.float32)
    for b in range(36):
        lo, hi = int(edges[b]), int(edges[b + 1])
        expand_mat[b, lo:hi] = 1.0
    return edges, pool_mat, expand_mat


def overlap_add_50pct_np(frames: np.ndarray, win_sq: np.ndarray, hop: int, out_len: int) -> np.ndarray:
    """Zero-loop vectorized 50%-overlap ISTFT overlap-add.

    frames: (2, n_frames, n_fft) already multiplied by synthesis window.
    Returns: (out_len, 2) float32.
    """
    n_fft = frames.shape[2]
    even = frames[:, 0::2, :]
    odd = frames[:, 1::2, :]

    out = np.zeros((2, out_len), dtype=np.float32)
    win_sum = np.zeros(out_len, dtype=np.float32)

    n_even = even.shape[1]
    if n_even > 0:
        out[:, : n_even * n_fft] += even.reshape(2, n_even * n_fft)
        win_sum[: n_even * n_fft] += np.tile(win_sq, n_even)

    n_odd = odd.shape[1]
    if n_odd > 0:
        out[:, hop : hop + n_odd * n_fft] += odd.reshape(2, n_odd * n_fft)
        win_sum[hop : hop + n_odd * n_fft] += np.tile(win_sq, n_odd)

    valid = win_sum > 1e-6
    out[:, valid] /= win_sum[valid]
    return out.T


class DrxSrdnEngine:
    """Vectorized NumPy STFT-domain SRDN DenseNet dynamic-range restoration engine (48 kHz)."""

    def __init__(self, weights: SrdnWeights, fft_size: int = 2048, strength: float = 1.0) -> None:
        self.weights = weights
        self.fft_size = fft_size
        self.hop = fft_size // 2
        self.strength = float(strength)
        self.window = np.hanning(fft_size).astype(np.float32)
        self.win_sq = self.window * self.window
        self.band_edges, self.pool_mat, self.expand_mat = build_band_matrices(fft_size)
        self._uncovered_bins = (np.sum(self.expand_mat, axis=0) == 0.0).astype(np.float32)

        self._w1_t = self.weights.srdn1st_w.T.copy()  # (6, 16)
        self._dense_w_t: list[list[tuple[np.ndarray, np.ndarray]]] = [
            [(w.reshape(8, -1).T.copy(), b) for w, b in zip(blk.weights, blk.biases)]
            for blk in self.weights.dense_blocks
        ]
        self._wout_flat = self.weights.srdnout_w.reshape(36, 288 * 7).copy()

    def infer_band_gains_batch(self, bands_b37: np.ndarray) -> np.ndarray:
        """Batched SRDN DenseNet inference on (N, 37) float32 -> (N, 36) float32."""
        x = np.asarray(bands_b37, dtype=np.float32)
        n = x.shape[0]
        x_pad = np.pad(x, ((0, 0), (2, 3)), mode="edge")
        patches = np.lib.stride_tricks.sliding_window_view(x_pad, 6, axis=1)  # (N, 37, 6)
        h0 = patches @ self._w1_t + self.weights.srdn1st_b  # (N, 37, 16)
        h0_t = np.transpose(h0, (0, 2, 1))
        feat_init = np.concatenate([np.maximum(h0_t, 0.0), np.maximum(-h0_t, 0.0)], axis=1)  # (N, 32, 37)

        all_feats = [feat_init]
        cur = feat_init
        for blk_idx, blk_wt in enumerate(self._dense_w_t):
            acc = cur if blk_idx == 0 else cur[:, -16:, :]
            blk_outputs: list[np.ndarray] = []
            for w_t, b in blk_wt:
                acc_pad = np.pad(acc, ((0, 0), (0, 0), (2, 3)), mode="edge")
                win = np.lib.stride_tricks.sliding_window_view(acc_pad, 6, axis=2)  # (N, in_ch, 37, 6)
                win_2d = np.transpose(win, (0, 2, 1, 3)).reshape(n * 37, -1)
                y = (win_2d @ w_t + b).reshape(n, 37, 8)
                y_t = np.transpose(y, (0, 2, 1))
                y_crelu = np.concatenate([np.maximum(y_t, 0.0), np.maximum(-y_t, 0.0)], axis=1)
                blk_outputs.append(y_crelu)
                acc = np.concatenate([acc, y_crelu], axis=1)
            block_cat = np.concatenate(blk_outputs, axis=1)
            all_feats.append(block_cat)
            cur = block_cat

        concat_288 = np.concatenate(all_feats, axis=1)  # (N, 288, 37)
        c_pad = np.pad(concat_288, ((0, 0), (0, 0), (3, 3)), mode="edge")
        win_out = np.lib.stride_tricks.sliding_window_view(c_pad, 7, axis=2)[:, :, :36, :]
        win_flat = np.transpose(win_out, (0, 2, 1, 3)).reshape(n, 36, 288 * 7)
        return np.sum(win_flat * self._wout_flat[None, :, :], axis=2) + self.weights.srdnout_b[None, :]

    def infer_band_gains(self, band_log_mag: np.ndarray) -> np.ndarray:
        """Single-frame helper: (37,) -> (36,)."""
        return self.infer_band_gains_batch(band_log_mag[None, :])[0]

    def process(self, pcm_f32: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Process stereo (N, 2) float32 PCM at 48 kHz; fully vectorized across all frames."""
        x = np.asarray(pcm_f32, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError(f"Expected (N, 2) stereo float32, got {x.shape}")

        n_samples = x.shape[0]
        pad_tail = (self.hop - (n_samples % self.hop)) % self.hop + self.fft_size
        x_pad = np.pad(x, ((self.hop, pad_tail), (0, 0)), mode="constant")

        frames = np.lib.stride_tricks.sliding_window_view(x_pad, self.fft_size, axis=0)[:: self.hop]
        frames = np.transpose(frames, (1, 0, 2))  # (2, n_frames, fft_size)
        n_frames = frames.shape[1]

        specs = np.fft.rfft(frames * self.window, axis=-1)
        mag = np.abs(specs).astype(np.float32)

        bands_all = np.log10((mag.reshape(2 * n_frames, -1) @ self.pool_mat.T) + 1e-7)
        raw_gains_all = self.infer_band_gains_batch(bands_all)
        db_deltas = np.tanh(raw_gains_all * 0.25) * 3.0 * self.strength
        lin_gains = np.power(10.0, db_deltas / 20.0).astype(np.float32)

        gain_curves = (lin_gains @ self.expand_mat + self._uncovered_bins).reshape(2, n_frames, -1)
        recon = np.fft.irfft(specs * gain_curves, n=self.fft_size, axis=-1).astype(np.float32) * self.window

        out_full = overlap_add_50pct_np(recon, self.win_sq, self.hop, x_pad.shape[0])
        result = np.clip(out_full[self.hop : self.hop + n_samples], -1.0, 1.0)
        return result, {
            "frames": float(n_frames),
            "mean_abs_db_delta": float(np.mean(np.abs(db_deltas))),
        }
