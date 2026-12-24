"""Clean-room time-domain filterbank & excitation primitives matching Sony DSX v2 architecture.

All filter coefficients are synthesized from standard DSP mathematical formulas
(Kaiser-windowed sinc + cosine modulation) matching the exact tap counts, band centers,
and modulation equations reverse-engineered from libsonydseehxwrapper.so:
  - 16-band cosine-modulated QMF bank (41-tap symmetric, cos(pi*(2*b+1)*(n-20)/32))
  - Symmetric polyphase interpolation FIR (2x for 96 kHz, 4x for 192 kHz)
  - 4x decimated whitened harmonic excitation + Sony LCG PRNG stochastic air component
  - 4-band cosine-modulated Hi-Res up-conversion FIR bank (24-30, 30-36, 36-42, 42-48 kHz)
"""

from __future__ import annotations

import numpy as np


def _kaiser_sinc_lpf(num_taps: int, cutoff_norm: float, beta: float = 8.0) -> np.ndarray:
    """Zero-phase symmetric Kaiser-windowed sinc low-pass filter (cutoff_norm in (0, 0.5))."""
    m = (num_taps - 1) / 2.0
    n = np.arange(num_taps, dtype=np.float64) - m
    h = 2.0 * cutoff_norm * np.sinc(2.0 * cutoff_norm * n)
    w = np.kaiser(num_taps, beta)
    h *= w
    h /= np.sum(h)
    return h.astype(np.float32)


def build_16band_cmfb_filters(num_taps: int = 41) -> np.ndarray:
    """16-band cosine-modulated filterbank matching dsx_v2_lpf_to_bpf (0x060b30).

    Band b (0..15) spans [b*1.5, (b+1)*1.5] kHz at fs=48 kHz.
    Modulation: h_b[n] = 2 * h_proto[n] * cos(pi * (2*b + 1) * (n - M) / 32).
    Returns float32 array of shape (16, num_taps).
    """
    m = (num_taps - 1) / 2.0
    # Prototype LPF half-bandwidth = 1 / 32 of fs (0.75 kHz -> 1.5 kHz BPF after modulation)
    proto = _kaiser_sinc_lpf(num_taps, cutoff_norm=1.0 / 32.0, beta=7.5).astype(np.float64)
    n = np.arange(num_taps, dtype=np.float64) - m
    b = np.arange(16, dtype=np.float64)[:, None]
    mod = 2.0 * np.cos(np.pi * (2.0 * b + 1.0) * n[None, :] / 32.0)
    bank = proto[None, :] * mod
    # Normalize each band to exact unit passband gain at its center frequency
    center_w = np.pi * (2.0 * b + 1.0) / 32.0
    resp = np.abs(np.sum(bank * np.exp(-1j * center_w * n[None, :]), axis=1))
    bank /= np.maximum(resp[:, None], 1e-6)
    return bank.astype(np.float32)


def build_polyphase_interp_fir(ratio: int) -> np.ndarray:
    """Symmetric polyphase zero-stuffing interpolation FIR matching dsx_v2_FIR_filtering_upcon.

    ratio=1: identity [1.0]
    ratio=2 (48->96 kHz): 63-tap symmetric LPF, gain=2.0
    ratio=4 (48->192 kHz): 95-tap symmetric LPF, gain=4.0
    """
    if ratio == 1:
        return np.array([1.0], dtype=np.float32)
    taps = 63 if ratio == 2 else 95
    # Passband up to 0.48 * fs_in = 23.04 kHz, stopband > 0.5 * fs_in = 24 kHz
    h = _kaiser_sinc_lpf(taps, cutoff_norm=0.485 / float(ratio), beta=8.5)
    return (h * float(ratio)).astype(np.float32)


def build_hr_decim4_whitening_bank(num_taps: int = 33) -> np.ndarray:
    """4-band analysis bank over 12-24 kHz (each 3 kHz wide) for spectral flattening before 4x decimation."""
    m = (num_taps - 1) / 2.0
    proto = _kaiser_sinc_lpf(num_taps, cutoff_norm=1.0 / 16.0, beta=6.5).astype(np.float64)
    n = np.arange(num_taps, dtype=np.float64) - m
    # 4 subbands covering 12-15, 15-18, 18-21, 21-24 kHz (centers at 13.5, 16.5, 19.5, 22.5 kHz)
    centers = np.array([13.5, 16.5, 19.5, 22.5], dtype=np.float64)[:, None] / 48.0
    mod = 2.0 * np.cos(2.0 * np.pi * centers * n[None, :])
    bank = proto[None, :] * mod
    resp = np.abs(np.sum(bank * np.exp(-1j * 2.0 * np.pi * centers * n[None, :]), axis=1))
    bank /= np.maximum(resp[:, None], 1e-6)
    return bank.astype(np.float32)


def build_hr_upcon_4band_bank(ratio: int) -> np.ndarray:
    """4-band cosine-modulated time-domain Hi-Res up-conversion FIR bank (24-48 kHz).

    Matches Sony dsx_v2_generate_up_conversion_filter_2ch + dsx_v2_FIR_filtering_upcon:
    Up-converts 12 kHz whitened excitation by factor `up = 4 * ratio` (8x for 96 kHz, 16x for 192 kHz)
    into 4 contiguous 6.0 kHz ultrasonic bands centered at 27, 33, 39, 45 kHz.
    Returns float32 array of shape (4, num_taps).
    """
    fs_out = 48_000.0 * float(ratio)
    up = 4 * ratio  # 8 (96 kHz) or 16 (192 kHz)
    # Odd tap count matching Sony's symmetric FIR lengths (83 taps @ 96 kHz, 163 taps @ 192 kHz)
    num_taps = 83 if ratio == 2 else 163
    m = (num_taps - 1) / 2.0
    # Prototype half-bandwidth = 3.0 kHz (so modulated BPF is 6.0 kHz wide)
    proto = _kaiser_sinc_lpf(num_taps, cutoff_norm=3_000.0 / fs_out, beta=7.5).astype(np.float64)
    n = np.arange(num_taps, dtype=np.float64) - m
    # Centers at 27, 33, 39, 45 kHz -> 24-30, 30-36, 36-42, 42-48 kHz
    centers = np.array([27_000.0, 33_000.0, 39_000.0, 45_000.0], dtype=np.float64)[:, None] / fs_out
    mod = 2.0 * np.cos(2.0 * np.pi * centers * n[None, :])
    bank = proto[None, :] * mod
    # Normalize so unit-RMS 12 kHz white input -> unit-RMS 6 kHz band output after zero-stuffing by `up`
    # For zero-stuffing by `up`, passband gain needs factor sqrt(up) for RMS preservation
    resp = np.abs(np.sum(bank * np.exp(-1j * 2.0 * np.pi * centers * n[None, :]), axis=1))
    bank = (bank / np.maximum(resp[:, None], 1e-6)) * np.sqrt(float(up))
    return bank.astype(np.float32)


def sony_lcg_noise(num_samples: int, seed: int = 1) -> np.ndarray:
    """Vectorized Sony sub_5b6a0 (0x05b988) LCG PRNG generating stereo float32 noise in [-1, 1].

    Uses exact multiplier 1103515245 (0x41c64e6d) and increment 12345 (0x3039) mod 2^31,
    computed bit-identically via leapfrog block jumping for high throughput.
    """
    total = 2 * num_samples
    if total == 0:
        return np.zeros((2, 0), dtype=np.float32)

    a = 1103515245
    c = 12345
    mask = 0x7FFFFFFF

    # Choose parallel lane count L = 512 for vectorized leapfrog stepping
    lanes = min(512, total)
    init = np.empty(lanes, dtype=np.int64)
    s = int(seed)
    for i in range(lanes):
        s = (s * a + c) & mask
        init[i] = s

    # Compute jump multiplier (a^lanes mod 2^31) and increment for jumping `lanes` steps at once
    a_jump = 1
    c_jump = 0
    for _ in range(lanes):
        a_jump = (a_jump * a) & mask
        c_jump = (c_jump * a + c) & mask

    n_rows = (total + lanes - 1) // lanes
    grid = np.empty((n_rows, lanes), dtype=np.int64)
    grid[0] = init
    for r in range(1, n_rows):
        grid[r] = (grid[r - 1] * a_jump + c_jump) & mask

    vals = ((grid.reshape(-1)[:total] >> 16) & 0x7FFF).astype(np.float32)
    f = (vals * 2.0 - 32768.0) / 32768.0
    out = np.empty((2, num_samples), dtype=np.float32)
    out[0] = f[0::2]
    out[1] = f[1::2]
    return out


def np_conv1d_same(x: np.ndarray, kernels: np.ndarray) -> np.ndarray:
    """Fast vectorized 1D linear convolution (same length) for x: (C, N) and kernels: (K, T_k).

    Uses overlap-save FFT convolution for long signals; exact match to time-domain FIR.
    Returns shape (C, K, N) float32.
    """
    c, n = x.shape
    k_cnt, t_k = kernels.shape
    pad = t_k // 2
    x_pad = np.pad(x, ((0, 0), (pad, pad)), mode="constant")
    # Overlap-save in 16384-sample FFT blocks for cache efficiency and O(N log N) speed
    n_fft = 16384
    step = n_fft - t_k + 1
    h_f = np.fft.rfft(kernels, n=n_fft, axis=-1).astype(np.complex64)  # (K, n_bins)

    out = np.empty((c, k_cnt, n), dtype=np.float32)
    pos = 0
    while pos < n:
        take = min(step, n - pos)
        seg = x_pad[:, pos : pos + take + t_k - 1]
        if seg.shape[1] < n_fft:
            seg = np.pad(seg, ((0, 0), (0, n_fft - seg.shape[1])), mode="constant")
        x_f = np.fft.rfft(seg, n=n_fft, axis=-1).astype(np.complex64)  # (C, n_bins)
        y_f = x_f[:, None, :] * h_f[None, :, :]  # (C, K, n_bins)
        y = np.fft.irfft(y_f, n=n_fft, axis=-1).astype(np.float32)
        out[:, :, pos : pos + take] = y[:, :, t_k - 1 : t_k - 1 + take]
        pos += take
    return out


def polyphase_decompose_1d(kernel: np.ndarray, stride: int) -> tuple[np.ndarray, int]:
    """Decompose symmetric odd-length interpolation FIR into `stride` polyphase sub-filters.

    Returns (sub_filters of shape (stride, sub_len), pad_left_in_samples) such that
    convolving input x[n] with each branch p and interleaving phases reproduces exact
    zero-stuffed linear convolution with `kernel` centered at the input samples.
    """
    t_k = len(kernel)
    half = t_k // 2
    pad_l = (stride - (half % stride)) % stride
    pad_r = (stride - ((t_k + pad_l) % stride)) % stride
    h_pad = np.pad(kernel, (pad_l, pad_r), mode="constant")
    sub_len = len(h_pad) // stride
    # sub_h[p, j] = h_pad[j * stride + p]; for correlation-style F.conv1d we flip along j
    sub_h = h_pad.reshape(sub_len, stride).T.copy()  # (stride, sub_len)
    center_in = (half + pad_l) // stride
    return sub_h.astype(np.float32), center_in


def np_polyphase_upcon(x: np.ndarray, kernel: np.ndarray, stride: int) -> np.ndarray:
    """Fast polyphase zero-stuffing interpolation (exact match to conv_transpose1d).

    x: (C, N_in), kernel: (T_k,) symmetric odd-length FIR, stride: upsampling factor.
    Returns (C, N_in * stride) float32.
    """
    if stride == 1:
        return x.astype(np.float32, copy=True)
    c, n_in = x.shape
    n_out = n_in * stride
    sub_h, center_in = polyphase_decompose_1d(kernel, stride)
    sub_len = sub_h.shape[1]

    x_pad = np.pad(x, ((0, 0), (center_in, sub_len - 1 - center_in + 1)), mode="constant")
    n_fft = 16384
    step = n_fft - sub_len + 1
    h_f = np.fft.rfft(sub_h, n=n_fft, axis=-1).astype(np.complex64)
    phases = np.empty((c, stride, n_in), dtype=np.float32)
    pos = 0
    while pos < n_in:
        take = min(step, n_in - pos)
        seg = x_pad[:, pos : pos + take + sub_len - 1]
        if seg.shape[1] < n_fft:
            seg = np.pad(seg, ((0, 0), (0, n_fft - seg.shape[1])), mode="constant")
        x_f = np.fft.rfft(seg, n=n_fft, axis=-1).astype(np.complex64)
        y = np.fft.irfft(x_f[:, None, :] * h_f[None, :, :], n=n_fft, axis=-1).astype(np.float32)
        phases[:, :, pos : pos + take] = y[:, :, sub_len - 1 : sub_len - 1 + take]
        pos += take
    return np.transpose(phases, (0, 2, 1)).reshape(c, n_out)
