"""Clean-room implementation of Sony libnn SequentialModel (v0x02) inference engine."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class Layer:
    def __init__(self, tag: int = -1) -> None:
        self.tag = tag

    def reset(self) -> None:
        pass


class DeltaLayer(Layer):
    """Expands (C, T, F) -> (C, T, 3*F) with [x[t], x[t]-x[t-1], x[t]-2*x[t-1]+x[t-2]]."""

    def __init__(self, param: float = 0.0) -> None:
        super().__init__()
        self.param = float(param)
        self.history: np.ndarray | None = None

    def reset(self) -> None:
        self.history = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        c, t, f = x.shape
        if self.history is None or self.history.shape != (c, 2, f):
            self.history = np.zeros((c, 2, f), dtype=np.float32)
        buf = np.concatenate([self.history, x], axis=1)
        x0 = buf[:, 2 : 2 + t, :]
        x1 = buf[:, 1 : 1 + t, :]
        x2 = buf[:, 0:t, :]
        d1 = x0 - x1
        d2 = x0 - 2.0 * x1 + x2
        self.history = buf[:, -2:, :].copy()
        return np.concatenate([x0, d1, d2], axis=2).astype(np.float32, copy=False)


class StandardizingLayer(Layer):
    """Elementwise standardization: (x - mean) * inv_std."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, is_std: bool = True) -> None:
        super().__init__()
        self.mean = mean.astype(np.float32, copy=True)
        self.scale = (1.0 / std).astype(np.float32) if is_std else std.astype(np.float32, copy=True)

    def forward(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) * self.scale


class ConvolutionLayer(Layer):
    """Causal buffered 1D temporal convolution with int8-dequantized weights."""

    def __init__(
        self,
        weights: np.ndarray,  # (out_ch, k_t, in_ch) float32
        bias: np.ndarray,  # (out_ch,) float32
        pad_mode: int = 1,
        stride: int = 1,
        delay: int = 0,
    ) -> None:
        super().__init__()
        self.weights = weights.astype(np.float32, copy=False)
        self.bias = bias.astype(np.float32, copy=False)
        self.out_ch, self.k_t, self.in_ch = self.weights.shape
        self.pad_mode = pad_mode
        self.stride = stride
        self.delay = delay
        self.hist_len = (self.k_t - self.stride) if pad_mode != 0 else 0
        self.history: np.ndarray | None = None

    def reset(self) -> None:
        self.history = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        c, t, f = x.shape
        if self.hist_len > 0:
            if self.history is None or self.history.shape != (c, self.hist_len, f):
                self.history = np.zeros((c, self.hist_len, f), dtype=np.float32)
            buf = np.concatenate([self.history, x], axis=1)
            self.history = buf[:, -self.hist_len :, :].copy()
        else:
            buf = x

        t_out = (buf.shape[1] - self.k_t) // self.stride + 1
        out = np.empty((c, t_out, self.out_ch), dtype=np.float32)
        w_mat = self.weights.reshape(self.out_ch, self.k_t * self.in_ch)
        for ti in range(t_out):
            start = ti * self.stride
            patch = buf[:, start : start + self.k_t, :].reshape(c, self.k_t * self.in_ch)
            out[:, ti, :] = patch @ w_mat.T + self.bias
        return out


class CReLULayer(Layer):
    """Concatenated ReLU: [max(x, 0), max(-x, 0)] doubling the feature dimension."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        pos = np.maximum(x, 0.0)
        neg = np.maximum(-x, 0.0)
        return np.concatenate([pos, neg], axis=2)


class ResDelayLayer(Layer):
    """FIFO delay line of `delay` frames over a tagged ancestor layer's output."""

    def __init__(self, source_tag: int, delay: int) -> None:
        super().__init__()
        self.source_tag = source_tag
        self.delay = delay
        self.fifo: np.ndarray | None = None

    def reset(self) -> None:
        self.fifo = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        if self.delay <= 0:
            return x.copy()
        c, t, f = x.shape
        if self.fifo is None or self.fifo.shape != (c, self.delay, f):
            self.fifo = np.zeros((c, self.delay, f), dtype=np.float32)
        buf = np.concatenate([self.fifo, x], axis=1)
        out = buf[:, :t, :].copy()
        self.fifo = buf[:, -self.delay :, :].copy()
        return out


class LinearRegressionLayer(Layer):
    """Computes linear projection W @ x_b + b and pairs it with x_a for EltWiseLayer."""

    def __init__(
        self,
        tag_a: int,
        tag_b: int,
        weights: np.ndarray,  # (s0, s1, s2)
        bias: np.ndarray,  # (s0,)
        flag: int = 1,
    ) -> None:
        super().__init__()
        self.tag_a = tag_a
        self.tag_b = tag_b
        self.weights = weights.astype(np.float32, copy=False)
        self.bias = bias.astype(np.float32, copy=False)
        self.flag = flag

    def forward(self, x_a: np.ndarray, x_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w2d = self.weights[:, 0, :]
        proj = x_b @ w2d.T + self.bias
        return x_a, proj.astype(np.float32, copy=False)


class EltWiseLayer(Layer):
    """Elementwise addition (op=2) of two tensors from LinearRegressionLayer."""

    def forward(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        t = min(a.shape[1], b.shape[1])
        return (a[:, :t, :] + b[:, :t, :]).astype(np.float32, copy=False)


class SequentialModel:
    """Clean-room Sony libnn v0x02 SequentialModel."""

    def __init__(self, layers: list[Layer], declared_slots: int) -> None:
        self.layers = layers
        self.declared_slots = declared_slots

    @classmethod
    def from_bytes(cls, blob: bytes) -> "SequentialModel":
        if len(blob) < 6 or blob[0:2] != b"v\x02":
            raise ValueError(f"Invalid v0x02 SequentialModel header: {blob[:4]!r}")
        declared_slots = struct.unpack_from("<I", blob, 2)[0]
        pos = 6
        layers: list[Layer] = []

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
                _q_flag1 = blob[pos]
                pos += 1
                bias_bytes = ws0 * 4
                bias = np.frombuffer(blob, dtype="<f4", count=ws0, offset=pos).copy()
                pos += bias_bytes
                _q_flag2 = blob[pos]
                pos += 1
                n_weights = payload_bytes - bias_bytes - 2
                if n_weights != ws0 * ws1 * ws2:
                    raise ValueError(f"Conv weight count mismatch: {n_weights} != {ws0}*{ws1}*{ws2}")
                raw_i8 = np.frombuffer(blob, dtype=np.int8, count=n_weights, offset=pos)
                pos += n_weights
                scale = float(1 << weight_shift) if weight_shift >= 0 else 1.0 / float(1 << (-weight_shift))
                weights = (raw_i8.astype(np.float32) * scale).reshape(ws0, ws1, ws2)
                layers.append(ConvolutionLayer(weights, bias, pad_mode=pad_mode, stride=stride, delay=delay))
            elif op == 5:  # StandardizingLayer
                dim = struct.unpack_from("<H", blob, pos)[0]
                pos += 2
                mean = np.frombuffer(blob, dtype="<f4", count=dim, offset=pos).copy()
                pos += dim * 4
                std = np.frombuffer(blob, dtype="<f4", count=dim, offset=pos).copy()
                pos += dim * 4
                layers.append(StandardizingLayer(mean, std, is_std=True))
            elif op == 7:  # Tag previous layer
                tag_id = struct.unpack_from("<H", blob, pos)[0]
                pos += 2
                if layers:
                    layers[-1].tag = tag_id
            elif op == 9:  # DeltaLayer
                param = struct.unpack_from("<f", blob, pos)[0]
                pos += 4
                layers.append(DeltaLayer(param=param))
            elif op == 11:  # CReLULayer
                layers.append(CReLULayer())
            elif op == 13:  # LinearRegressionLayer + EltWiseLayer
                tag_a, tag_b = struct.unpack_from("<HH", blob, pos)
                pos += 4
                lr_flag = struct.unpack_from("<i", blob, pos)[0]
                pos += 4
                s0, s1, s2 = struct.unpack_from("<hhh", blob, pos)
                pos += 6
                bias = np.frombuffer(blob, dtype="<f4", count=s0, offset=pos).copy()
                pos += s0 * 4
                weights = np.frombuffer(blob, dtype="<f4", count=s0 * s1 * s2, offset=pos).copy().reshape(s0, s1, s2)
                pos += s0 * s1 * s2 * 4
                layers.append(LinearRegressionLayer(tag_a, tag_b, weights, bias, flag=lr_flag))
                layers.append(EltWiseLayer())
            elif op == 14:  # ResDelayLayer
                tag_id = struct.unpack_from("<H", blob, pos)[0]
                pos += 2
                delay = struct.unpack_from("<i", blob, pos)[0]
                pos += 4
                layers.append(ResDelayLayer(source_tag=tag_id, delay=delay))
            else:
                raise ValueError(f"Unsupported SequentialModel opcode {op} at offset 0x{pos - 1:x}")

        return cls(layers=layers, declared_slots=declared_slots)

    def reset(self) -> None:
        for lyr in self.layers:
            lyr.reset()

    def process(self, x: np.ndarray) -> np.ndarray:
        """Run forward pass on input tensor of shape (C, T, F) float32."""
        cur: np.ndarray | tuple[np.ndarray, np.ndarray] = np.asarray(x, dtype=np.float32)
        tagged: dict[int, np.ndarray] = {}

        for lyr in self.layers:
            if isinstance(lyr, ResDelayLayer):
                cur = lyr.forward(tagged[lyr.source_tag])
            elif isinstance(lyr, LinearRegressionLayer):
                cur = lyr.forward(tagged[lyr.tag_a], tagged[lyr.tag_b])
            elif isinstance(lyr, EltWiseLayer):
                assert isinstance(cur, tuple)
                cur = lyr.forward(cur[0], cur[1])
            else:
                assert isinstance(cur, np.ndarray)
                cur = lyr.forward(cur)

            if lyr.tag >= 0 and isinstance(cur, np.ndarray):
                tagged[lyr.tag] = cur

        assert isinstance(cur, np.ndarray)
        return cur


@dataclass
class DsxParamContainer:
    dsp_header: bytes
    ai_mode: int
    env_models: list[SequentialModel]
    env_delay: int
    env_params: tuple[float, float, float]
    high_pow_model: SequentialModel | None
    high_pow_delay: int
    high_pow_params: tuple[float, float, float, float] | None


def load_dsx_param_file(path: str | Path) -> DsxParamContainer:
    """Load Sony dsx_param_file.bin (60,000 bytes) into DsxParamContainer."""
    data = Path(path).read_bytes()
    if len(data) < 0x202:
        raise ValueError(f"dsx_param_file.bin too small: {len(data)} bytes")

    dsp_header = data[:0x200]
    ai_mode = data[0x200]
    env_flag = data[0x201]
    num_env = 8 if env_flag != 0 else 1

    pos = 0x202
    env_models: list[SequentialModel] = []
    for _ in range(num_env):
        rec_len = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        env_models.append(SequentialModel.from_bytes(data[pos : pos + rec_len]))
        pos += rec_len
    if num_env == 1:
        env_models = env_models * 8

    env_delay, e1, e2, e3 = struct.unpack_from("<ifff", data, pos)
    pos += 16

    high_pow_model: SequentialModel | None = None
    hp_delay = 0
    hp_params: tuple[float, float, float, float] | None = None
    if ai_mode in (2, 3) and pos + 4 <= len(data):
        hp_len = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        high_pow_model = SequentialModel.from_bytes(data[pos : pos + hp_len])
        pos += hp_len
        hp_delay, h1, h2, h3, h4 = struct.unpack_from("<iffff", data, pos)
        hp_params = (h1, h2, h3, h4)

    return DsxParamContainer(
        dsp_header=dsp_header,
        ai_mode=ai_mode,
        env_models=env_models,
        env_delay=env_delay,
        env_params=(e1, e2, e3),
        high_pow_model=high_pow_model,
        high_pow_delay=hp_delay,
        high_pow_params=hp_params,
    )
