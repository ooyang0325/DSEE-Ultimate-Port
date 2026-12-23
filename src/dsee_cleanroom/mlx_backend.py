"""Apple Silicon MLX GPU backend for macOS (unified-memory Metal execution)."""

from __future__ import annotations

import numpy as np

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


class MlxSequentialModel:
    """Clean-room Apple MLX backend for Sony libnn SequentialModel on macOS Apple Silicon."""

    def __init__(self, model: SequentialModel) -> None:
        import mlx.core as mx  # type: ignore[import-not-found]

        self.mx = mx
        self._ops: list[dict] = []
        for lyr in model.layers:
            if isinstance(lyr, DeltaLayer):
                self._ops.append({"kind": "delta", "tag": lyr.tag, "hist": None})
            elif isinstance(lyr, StandardizingLayer):
                self._ops.append(
                    {
                        "kind": "std",
                        "tag": lyr.tag,
                        "mean": mx.array(lyr.mean),
                        "scale": mx.array(lyr.scale),
                    }
                )
            elif isinstance(lyr, ConvolutionLayer):
                # MLX conv1d expects input (N, L, C_in) and weight (C_out, K, C_in) — exact match!
                self._ops.append(
                    {
                        "kind": "conv",
                        "tag": lyr.tag,
                        "weight": mx.array(lyr.weights),
                        "bias": mx.array(lyr.bias),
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
                self._ops.append(
                    {
                        "kind": "linreg",
                        "tag": lyr.tag,
                        "tag_a": lyr.tag_a,
                        "tag_b": lyr.tag_b,
                        "weight_t": mx.array(lyr.weights[:, 0, :].T.copy()),
                        "bias": mx.array(lyr.bias),
                    }
                )
            elif isinstance(lyr, EltWiseLayer):
                self._ops.append({"kind": "eltwise", "tag": lyr.tag})

    def reset(self) -> None:
        for op in self._ops:
            if "hist" in op:
                op["hist"] = None
            if "fifo" in op:
                op["fifo"] = None

    def process(self, x: np.ndarray) -> np.ndarray:
        mx = self.mx
        cur = mx.array(np.asarray(x, dtype=np.float32))
        tagged: dict[int, object] = {}

        for op in self._ops:
            kind = op["kind"]
            if kind == "delta":
                c, t, f = cur.shape
                if op["hist"] is None or op["hist"].shape != (c, 2, f):
                    op["hist"] = mx.zeros((c, 2, f), dtype=mx.float32)
                buf = mx.concatenate([op["hist"], cur], axis=1)
                x0 = buf[:, 2 : 2 + t, :]
                x1 = buf[:, 1 : 1 + t, :]
                x2 = buf[:, 0:t, :]
                op["hist"] = buf[:, -2:, :]
                cur = mx.concatenate([x0, x0 - x1, x0 - 2.0 * x1 + x2], axis=2)
            elif kind == "std":
                cur = (cur - op["mean"]) * op["scale"]
            elif kind == "conv":
                c, t, f = cur.shape
                hl = op["hist_len"]
                if hl > 0:
                    if op["hist"] is None or op["hist"].shape != (c, hl, f):
                        op["hist"] = mx.zeros((c, hl, f), dtype=mx.float32)
                    buf = mx.concatenate([op["hist"], cur], axis=1)
                    op["hist"] = buf[:, -hl:, :]
                else:
                    buf = cur
                cur = mx.conv1d(buf, op["weight"], stride=op["stride"]) + op["bias"]
            elif kind == "crelu":
                cur = mx.concatenate([mx.maximum(cur, 0.0), mx.maximum(-cur, 0.0)], axis=2)
            elif kind == "resdelay":
                src = tagged[op["source_tag"]]
                d = op["delay"]
                if d <= 0:
                    cur = src
                else:
                    c, t, f = src.shape
                    if op["fifo"] is None or op["fifo"].shape != (c, d, f):
                        op["fifo"] = mx.zeros((c, d, f), dtype=mx.float32)
                    buf = mx.concatenate([op["fifo"], src], axis=1)
                    cur = buf[:, :t, :]
                    op["fifo"] = buf[:, -d:, :]
            elif kind == "linreg":
                cur = (tagged[op["tag_a"]], tagged[op["tag_b"]] @ op["weight_t"] + op["bias"])
            elif kind == "eltwise":
                a, b = cur
                t = min(a.shape[1], b.shape[1])
                cur = a[:, :t, :] + b[:, :t, :]

            if op["tag"] >= 0 and not isinstance(cur, tuple):
                tagged[op["tag"]] = cur

        mx.eval(cur)
        return np.asarray(cur, dtype=np.float32)
