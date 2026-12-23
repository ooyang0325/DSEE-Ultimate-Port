#!/usr/bin/env python3
"""CLI for Clean-Room DSEE Ultimate offline WAV processing & spectral verification."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .dsx_v2 import DseeConfig, DseeUltimatePipeline, read_wav_stereo_f32, write_wav_pcm32


def band_energy_db(pcm: np.ndarray, sr: int, f_lo: float, f_hi: float) -> float:
    mono = np.mean(pcm, axis=1)
    spec = np.fft.rfft(mono * np.hanning(len(mono)))
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    mask = (freqs >= f_lo) & (freqs < f_hi)
    if not np.any(mask):
        return -120.0
    power = float(np.mean(np.abs(spec[mask]) ** 2)) / (len(mono) ** 2)
    return 10.0 * np.log10(power + 1e-18)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean-Room DSEE Ultimate offline processor")
    parser.add_argument("--dsx-param", type=Path, required=True, help="Path to local dsx_param_file.bin")
    parser.add_argument("--drangepara", type=Path, default=None, help="Path to local Drangepara*.bin")
    parser.add_argument("--input", type=Path, required=True, help="Input 48 kHz WAV file")
    parser.add_argument("--output", type=Path, required=True, help="Output 32-bit PCM WAV file")
    parser.add_argument("--output-rate", type=int, choices=[48000, 96000, 192000], default=192000)
    parser.add_argument("--cutoff-band", type=int, default=9, help="Source cutoff band 8..15 (default 9 = 13.5 kHz)")
    parser.add_argument("--emulate-xperia-bug", action="store_true", help="Emulate Xperia 10 IV 1/4 Drangepara fread bug")
    args = parser.parse_args(argv)

    pcm_in, sr = read_wav_stereo_f32(args.input)
    cfg = DseeConfig(
        input_rate=sr,
        output_rate=args.output_rate,
        cutoff_band=args.cutoff_band,
        enable_drx=args.drangepara is not None,
        emulate_xperia10iv_fread_bug=args.emulate_xperia_bug,
    )
    pipe = DseeUltimatePipeline(args.dsx_param, args.drangepara, cfg)
    pcm_out, metrics = pipe.process(pcm_in)
    write_wav_pcm32(args.output, pcm_out, args.output_rate)

    print(f"Processed {args.input} ({sr} Hz, {len(pcm_in)} frames) -> {args.output} ({args.output_rate} Hz, {len(pcm_out)} frames)")
    for k, v in sorted(metrics.items()):
        print(f"  {k}: {v:.4f}")
    print(f"  Input  14-24 kHz energy: {band_energy_db(pcm_in, sr, 14000, 24000):.2f} dB")
    print(f"  Output 14-24 kHz energy: {band_energy_db(pcm_out, args.output_rate, 14000, 24000):.2f} dB")
    if args.output_rate > 48000:
        print(f"  Output 24-30 kHz energy: {band_energy_db(pcm_out, args.output_rate, 24000, 30000):.2f} dB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
