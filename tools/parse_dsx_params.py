#!/usr/bin/env python3
"""Topology-only parser for Sony DSX v2 dsx_param_file.bin (does NOT dump weights)."""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path


def parse_v2_model(blob: bytes) -> dict:
    pos = 0
    if len(blob) < 6 or blob[0:2] != b"v\x02":
        raise ValueError(f"Invalid model magic: {blob[:4]!r}")
    declared_slots = struct.unpack_from("<I", blob, 2)[0]
    pos = 6

    layers: list[dict] = []
    layer_idx = 0
    while pos < len(blob):
        op = blob[pos]
        pos += 1
        if op == 0:
            break
        elif op == 1:  # ConvolutionLayer
            ws0, ws1, ws2 = struct.unpack_from("<HHH", blob, pos)
            pos += 6
            pad_mode = blob[pos]
            pos += 1
            stride = struct.unpack_from("<H", blob, pos)[0]
            pos += 2
            delay = struct.unpack_from("<i", blob, pos)[0]
            pos += 4
            weight_shift = struct.unpack_from("<b", blob, pos)[0]
            pos += 1
            payload_bytes = struct.unpack_from("<I", blob, pos)[0]
            pos += 4
            q_flag1 = blob[pos]
            pos += 1
            bias_bytes = ws0 * 4
            pos += bias_bytes  # skip float32 biases
            q_flag2 = blob[pos]
            pos += 1
            n_weights = payload_bytes - bias_bytes - 2
            if n_weights != ws0 * ws1 * ws2:
                raise ValueError(
                    f"Conv weight count mismatch: payload gives {n_weights}, shape gives {ws0}*{ws1}*{ws2}"
                )
            pos += n_weights  # skip int8 weights
            layer_idx += 1
            layers.append(
                {
                    "idx": layer_idx,
                    "type": "ConvolutionLayer",
                    "shape": (ws0, ws1, ws2),
                    "pad_mode": pad_mode,
                    "stride": stride,
                    "delay": delay,
                    "weight_shift": weight_shift,
                    "q_flags": (q_flag1, q_flag2),
                }
            )
        elif op == 5:  # StandardizingLayer
            dim = struct.unpack_from("<H", blob, pos)[0]
            pos += 2
            pos += dim * 4 * 2  # skip mean + std float32 vectors
            layer_idx += 1
            layers.append({"idx": layer_idx, "type": "StandardizingLayer", "dim": dim})
        elif op == 7:  # Tag previous layer
            tag_id = struct.unpack_from("<H", blob, pos)[0]
            pos += 2
            if layers:
                layers[-1]["tag"] = tag_id
            else:
                layers.append({"idx": 0, "type": "InputTag", "tag": tag_id})
        elif op == 9:  # DeltaLayer
            param = struct.unpack_from("<f", blob, pos)[0]
            pos += 4
            layer_idx += 1
            layers.append({"idx": layer_idx, "type": "DeltaLayer", "param": param})
        elif op == 11:  # CReLULayer
            layer_idx += 1
            layers.append({"idx": layer_idx, "type": "CReLULayer"})
        elif op == 13:  # LinearRegressionLayer + EltWiseLayer
            tag_a, tag_b = struct.unpack_from("<HH", blob, pos)
            pos += 4
            lr_flag = struct.unpack_from("<i", blob, pos)[0]
            pos += 4
            s0, s1, s2 = struct.unpack_from("<hhh", blob, pos)
            pos += 6
            pos += s0 * 4  # skip float32 biases
            pos += s0 * s1 * s2 * 4  # skip float32 weights
            layer_idx += 1
            layers.append(
                {
                    "idx": layer_idx,
                    "type": "LinearRegressionLayer",
                    "inputs_by_tag": (tag_a, tag_b),
                    "flag": lr_flag,
                    "shape": (s0, s1, s2),
                }
            )
            layer_idx += 1
            layers.append({"idx": layer_idx, "type": "EltWiseLayer(op=2)"})
        elif op == 14:  # ResDelayLayer
            tag_id = struct.unpack_from("<H", blob, pos)[0]
            pos += 2
            delay = struct.unpack_from("<i", blob, pos)[0]
            pos += 4
            layer_idx += 1
            layers.append(
                {
                    "idx": layer_idx,
                    "type": "ResDelayLayer",
                    "source_tag": tag_id,
                    "delay": delay,
                }
            )
        else:
            raise ValueError(f"Unknown opcode {op} at offset 0x{pos - 1:x}")

    return {
        "declared_slots": declared_slots,
        "parsed_layers": layer_idx,
        "bytes_consumed": pos,
        "total_bytes": len(blob),
        "layers": layers,
    }


def parse_dsx_param_file(path: Path) -> None:
    data = path.read_bytes()
    print(f"File: {path.name} ({len(data):,} bytes)")
    if len(data) < 0x202:
        raise ValueError("File too small")

    ai_mode = data[0x200]
    env_flag = data[0x201]
    num_env_models = 8 if env_flag != 0 else 1
    print(f"Header [0x000..0x1ff]: 512 bytes DSP lookup/config table")
    print(f"ai_mode (@0x200) = {ai_mode}, env_model_flag (@0x201) = {env_flag} -> {num_env_models} envelope model(s)")

    pos = 0x202
    for i in range(num_env_models):
        rec_len = struct.unpack_from("<I", data, pos)[0]
        rec_start = pos + 4
        rec_blob = data[rec_start : rec_start + rec_len]
        pos = rec_start + rec_len
        info = parse_v2_model(rec_blob)
        print(
            f"\n[Envelope Model {i}] offset=0x{rec_start:04x}, len={rec_len} bytes, "
            f"declared_slots={info['declared_slots']}, parsed_layers={info['parsed_layers']}, "
            f"consumed={info['bytes_consumed']}/{info['total_bytes']}"
        )
        for lyr in info["layers"]:
            tag_s = f" [tag={lyr['tag']}]" if "tag" in lyr else ""
            extra = {k: v for k, v in lyr.items() if k not in ("idx", "type", "tag")}
            print(f"  L{lyr['idx']:02d}: {lyr['type']:<22s} {extra}{tag_s}")

    env_delay, e1, e2, e3 = struct.unpack_from("<ifff", data, pos)
    print(f"\nEnvelope trailing params (@0x{pos:04x}): delay={env_delay}, f32=({e1:.6g}, {e2:.6g}, {e3:.6g})")
    pos += 16

    hp_len = struct.unpack_from("<I", data, pos)[0]
    hp_start = pos + 4
    hp_blob = data[hp_start : hp_start + hp_len]
    pos = hp_start + hp_len
    hp_info = parse_v2_model(hp_blob)
    print(
        f"\n[High-Pow Model 8] offset=0x{hp_start:04x}, len={hp_len} bytes, "
        f"declared_slots={hp_info['declared_slots']}, parsed_layers={hp_info['parsed_layers']}, "
        f"consumed={hp_info['bytes_consumed']}/{hp_info['total_bytes']}"
    )
    for lyr in hp_info["layers"]:
        tag_s = f" [tag={lyr['tag']}]" if "tag" in lyr else ""
        extra = {k: v for k, v in lyr.items() if k not in ("idx", "type", "tag")}
        print(f"  L{lyr['idx']:02d}: {lyr['type']:<22s} {extra}{tag_s}")

    hp_delay, h1, h2, h3, h4 = struct.unpack_from("<iffff", data, pos)
    print(f"\nHigh-Pow trailing params (@0x{pos:04x}): delay={hp_delay}, f32=({h1:.6g}, {h2:.6g}, {h3:.6g}, {h4:.6g})")
    pos += 20
    print(f"End of structured records: 0x{pos:04x} ({pos:,} / {len(data):,} bytes, trailing_pad={len(data) - pos} bytes)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse dsx_param_file.bin topology (no weights)")
    parser.add_argument("param_file", type=Path)
    args = parser.parse_args()
    parse_dsx_param_file(args.param_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
