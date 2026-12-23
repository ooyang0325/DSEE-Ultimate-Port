#!/usr/bin/env python3
"""CLI for Clean-Room DSEE Ultimate offline WAV processing & spectral verification."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .backends import detect_accelerators
from .dsx_v2 import DseeConfig, DseeUltimatePipeline, read_wav_stereo_f32, write_wav_pcm32
from .libnn import load_dsx_param_file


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
    parser.add_argument("--list-backends", action="store_true", help="List detected GPU/NPU/CPU backends and exit")
    parser.add_argument(
        "--backend",
        default="auto",
        help="Accelerator: auto, cuda, mps, xpu, mlx, coreml, directml, rocm, openvino, qnn, nnapi, torch-cpu, ort-cpu, numpy",
    )
    parser.add_argument("--dsx-param", type=Path, help="Path to local dsx_param_file.bin")
    parser.add_argument("--drangepara", type=Path, default=None, help="Path to local Drangepara*.bin")
    parser.add_argument("--input", type=Path, help="Input 48 kHz WAV file")
    parser.add_argument("--output", type=Path, help="Output 32-bit PCM WAV file")
    parser.add_argument("--output-rate", type=int, choices=[48000, 96000, 192000], default=192000)
    parser.add_argument("--cutoff-band", type=int, default=9, help="Source cutoff band 8..15 (default 9 = 13.5 kHz)")
    parser.add_argument("--emulate-xperia-bug", action="store_true", help="Emulate Xperia 10 IV 1/4 Drangepara fread bug")
    parser.add_argument("--export-onnx-dir", type=Path, default=None, help="Export all 9 libnn models to ONNX files")
    args = parser.parse_args(argv)

    if args.list_backends:
        for i, acc in enumerate(detect_accelerators()):
            tag = " [default]" if i == 0 else ""
            print(f"  {acc.name:<10s} ({acc.runtime:<11s} -> {acc.device}): {acc.description}{tag}")
        return 0

    if args.export_onnx_dir is not None:
        if args.dsx_param is None:
            parser.error("--export-onnx-dir requires --dsx-param")
        from .ort_backend import export_libnn_to_onnx

        dsx = load_dsx_param_file(args.dsx_param)
        for idx, m in enumerate(dsx.env_models):
            out_f = export_libnn_to_onnx(m, args.export_onnx_dir / f"dsee_env_model_{idx}.onnx", f"dsee_env_{idx}")
            print(f"Exported {out_f}")
        if dsx.high_pow_model is not None:
            out_f = export_libnn_to_onnx(dsx.high_pow_model, args.export_onnx_dir / "dsee_high_pow_model.onnx", "dsee_hp")
            print(f"Exported {out_f}")
        return 0

    if not (args.dsx_param and args.input and args.output):
        parser.error("Processing requires --dsx-param, --input, and --output")

    pcm_in, sr = read_wav_stereo_f32(args.input)
    cfg = DseeConfig(
        input_rate=sr,
        output_rate=args.output_rate,
        cutoff_band=args.cutoff_band,
        enable_drx=args.drangepara is not None,
        emulate_xperia10iv_fread_bug=args.emulate_xperia_bug,
        backend=args.backend,
    )
    pipe = DseeUltimatePipeline(args.dsx_param, args.drangepara, cfg)
    pcm_out, metrics = pipe.process(pcm_in)
    write_wav_pcm32(args.output, pcm_out, args.output_rate)

    print(
        f"Processed {args.input} ({sr} Hz, {len(pcm_in)} frames) -> {args.output} "
        f"({args.output_rate} Hz, {len(pcm_out)} frames) via {pipe.accelerator.name} ({pipe.accelerator.description})"
    )
    for k, v in sorted(metrics.items()):
        print(f"  {k}: {v:.4f}")
    print(f"  Input  14-24 kHz energy: {band_energy_db(pcm_in, sr, 14000, 24000):.2f} dB")
    print(f"  Output 14-24 kHz energy: {band_energy_db(pcm_out, args.output_rate, 14000, 24000):.2f} dB")
    if args.output_rate > 48000:
        print(f"  Output 24-30 kHz energy: {band_energy_db(pcm_out, args.output_rate, 24000, 30000):.2f} dB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
