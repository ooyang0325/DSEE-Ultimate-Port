"""ONNX opset-17 graph exporter and ONNX Runtime accelerator backend.

Targets:
  - Apple macOS / iOS GPU + Neural Engine: CoreMLExecutionProvider (+ optional coremltools .mlpackage export)
  - Windows DirectML (AMD / Intel / NVIDIA / Qualcomm): DmlExecutionProvider
  - NVIDIA GPU: TensorrtExecutionProvider / CUDAExecutionProvider
  - AMD GPU: ROCMExecutionProvider
  - Intel CPU/GPU/NPU: OpenVINOExecutionProvider
  - Mobile NPU: QNNExecutionProvider / NnapiExecutionProvider
  - Portable CPU: CPUExecutionProvider
"""

from __future__ import annotations

from pathlib import Path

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


def build_libnn_onnx_model(model: SequentialModel, input_features: int = 8, model_name: str = "dsee_libnn"):
    """Build a standard ONNX opset-17 ModelProto from a Sony libnn SequentialModel.

    Uses only universally supported operators (Pad, Slice, Sub, Add, Mul, Transpose, Conv,
    Relu, Neg, Concat, MatMul) so it runs on Apple CoreML, DirectML, CUDA, TensorRT,
    ROCm, OpenVINO, QNN, and NNAPI without custom ops.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = []
    counter = [0]

    def uid(prefix: str) -> str:
        counter[0] += 1
        return f"{prefix}_{counter[0]}"

    def add_const(arr: np.ndarray, prefix: str = "c") -> str:
        name = uid(prefix)
        inits.append(numpy_helper.from_array(arr, name=name))
        return name

    # Input: (C, T, F) float32; dynamic C and T
    x_in = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["C", "T", input_features])

    cur_name: str | tuple[str, str] = "input"
    tagged: dict[int, str] = {}
    out_features = input_features

    # Helper to compute dynamic T = Shape(input)[1]
    shape_name = uid("in_shape")
    nodes.append(helper.make_node("Shape", ["input"], [shape_name]))
    idx_1 = add_const(np.array([1], dtype=np.int64), "idx1")
    t_dim = uid("t_dim")
    nodes.append(helper.make_node("Gather", [shape_name, idx_1], [t_dim], axis=0))
    c_zero = add_const(np.array([0], dtype=np.int64), "z0")
    c_one = add_const(np.array([1], dtype=np.int64), "c1")
    c_two = add_const(np.array([2], dtype=np.int64), "c2")
    axes_t = add_const(np.array([1], dtype=np.int64), "ax1")
    t_plus_1 = uid("t_p1")
    t_plus_2 = uid("t_p2")
    nodes.append(helper.make_node("Add", [t_dim, c_one], [t_plus_1]))
    nodes.append(helper.make_node("Add", [t_dim, c_two], [t_plus_2]))

    for lyr in model.layers:
        if isinstance(lyr, DeltaLayer):
            assert isinstance(cur_name, str)
            pads = add_const(np.array([0, 2, 0, 0, 0, 0], dtype=np.int64), "dpads")
            padded = uid("delta_pad")
            nodes.append(helper.make_node("Pad", [cur_name, pads], [padded], mode="constant"))

            x0 = uid("dx0")
            x1 = uid("dx1")
            x2 = uid("dx2")
            nodes.append(helper.make_node("Slice", [padded, c_two, t_plus_2, axes_t], [x0]))
            nodes.append(helper.make_node("Slice", [padded, c_one, t_plus_1, axes_t], [x1]))
            nodes.append(helper.make_node("Slice", [padded, c_zero, t_dim, axes_t], [x2]))

            d1 = uid("dd1")
            nodes.append(helper.make_node("Sub", [x0, x1], [d1]))
            two_f = add_const(np.array(2.0, dtype=np.float32), "twof")
            two_x1 = uid("two_x1")
            nodes.append(helper.make_node("Mul", [x1, two_f], [two_x1]))
            d2a = uid("dd2a")
            d2 = uid("dd2")
            nodes.append(helper.make_node("Sub", [x0, two_x1], [d2a]))
            nodes.append(helper.make_node("Add", [d2a, x2], [d2]))

            out_name = uid("delta_out")
            nodes.append(helper.make_node("Concat", [x0, d1, d2], [out_name], axis=2))
            cur_name = out_name
            out_features *= 3

        elif isinstance(lyr, StandardizingLayer):
            assert isinstance(cur_name, str)
            m_c = add_const(lyr.mean.astype(np.float32), "std_mean")
            s_c = add_const(lyr.scale.astype(np.float32), "std_scale")
            sub = uid("std_sub")
            out_name = uid("std_out")
            nodes.append(helper.make_node("Sub", [cur_name, m_c], [sub]))
            nodes.append(helper.make_node("Mul", [sub, s_c], [out_name]))
            cur_name = out_name

        elif isinstance(lyr, ConvolutionLayer):
            assert isinstance(cur_name, str)
            # Transpose (C, T, F) -> (C, F, T)
            tr_in = uid("conv_tr_in")
            nodes.append(helper.make_node("Transpose", [cur_name], [tr_in], perm=[0, 2, 1]))

            conv_in = tr_in
            if lyr.hist_len > 0:
                pads = add_const(np.array([0, 0, lyr.hist_len, 0, 0, 0], dtype=np.int64), "cpads")
                conv_in = uid("conv_pad")
                nodes.append(helper.make_node("Pad", [tr_in, pads], [conv_in], mode="constant"))

            w_onnx = np.transpose(lyr.weights, (0, 2, 1)).astype(np.float32, copy=True)
            w_c = add_const(w_onnx, "conv_w")
            b_c = add_const(lyr.bias.astype(np.float32), "conv_b")
            conv_y = uid("conv_y")
            nodes.append(
                helper.make_node(
                    "Conv",
                    [conv_in, w_c, b_c],
                    [conv_y],
                    kernel_shape=[lyr.k_t],
                    strides=[lyr.stride],
                    pads=[0, 0],
                )
            )
            out_name = uid("conv_out")
            nodes.append(helper.make_node("Transpose", [conv_y], [out_name], perm=[0, 2, 1]))
            cur_name = out_name
            out_features = lyr.out_ch

        elif isinstance(lyr, CReLULayer):
            assert isinstance(cur_name, str)
            pos = uid("crelu_pos")
            neg_in = uid("crelu_negin")
            neg = uid("crelu_neg")
            out_name = uid("crelu_out")
            nodes.append(helper.make_node("Relu", [cur_name], [pos]))
            nodes.append(helper.make_node("Neg", [cur_name], [neg_in]))
            nodes.append(helper.make_node("Relu", [neg_in], [neg]))
            nodes.append(helper.make_node("Concat", [pos, neg], [out_name], axis=2))
            cur_name = out_name
            out_features *= 2

        elif isinstance(lyr, ResDelayLayer):
            src = tagged[lyr.source_tag]
            if lyr.delay <= 0:
                cur_name = src
            else:
                pads = add_const(np.array([0, lyr.delay, 0, 0, 0, 0], dtype=np.int64), "rpads")
                padded = uid("rdelay_pad")
                out_name = uid("rdelay_out")
                nodes.append(helper.make_node("Pad", [src, pads], [padded], mode="constant"))
                nodes.append(helper.make_node("Slice", [padded, c_zero, t_dim, axes_t], [out_name]))
                cur_name = out_name

        elif isinstance(lyr, LinearRegressionLayer):
            x_a = tagged[lyr.tag_a]
            x_b = tagged[lyr.tag_b]
            w_t = add_const(lyr.weights[:, 0, :].T.astype(np.float32, copy=True), "lr_wt")
            b_c = add_const(lyr.bias.astype(np.float32), "lr_b")
            mm = uid("lr_mm")
            proj = uid("lr_proj")
            nodes.append(helper.make_node("MatMul", [x_b, w_t], [mm]))
            nodes.append(helper.make_node("Add", [mm, b_c], [proj]))
            cur_name = (x_a, proj)
            out_features = lyr.weights.shape[0]

        elif isinstance(lyr, EltWiseLayer):
            assert isinstance(cur_name, tuple)
            out_name = uid("elt_out")
            nodes.append(helper.make_node("Add", [cur_name[0], cur_name[1]], [out_name]))
            cur_name = out_name

        if lyr.tag >= 0 and isinstance(cur_name, str):
            tagged[lyr.tag] = cur_name

    assert isinstance(cur_name, str)
    y_out = helper.make_tensor_value_info("output", TensorProto.FLOAT, ["C", "T", out_features])
    nodes.append(helper.make_node("Identity", [cur_name], ["output"]))

    graph = helper.make_graph(nodes, model_name, [x_in], [y_out], initializer=inits)
    onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(onnx_model)
    return onnx_model


def export_libnn_to_onnx(model: SequentialModel, out_path: str | Path, model_name: str = "dsee_libnn") -> Path:
    """Serialize a Clean-Room libnn SequentialModel to a portable .onnx file."""
    import onnx

    onnx_model = build_libnn_onnx_model(model, model_name=model_name)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(onnx_model, str(out))
    return out


def export_libnn_to_coreml(model: SequentialModel, out_path: str | Path) -> Path:
    """Export a libnn SequentialModel to Apple CoreML (.mlpackage) for macOS & iOS GPU/ANE.

    Requires `coremltools` and `torch` (typically run on macOS).
    """
    import coremltools as ct  # type: ignore[import-not-found]
    import torch

    from .torch_backend import TorchSequentialModel

    class _StatelessWrapper(torch.nn.Module):
        def __init__(self, m: SequentialModel) -> None:
            super().__init__()
            self.inner = TorchSequentialModel(m, device="cpu")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.inner.reset()
            # Trace through native torch ops
            cur: torch.Tensor | tuple[torch.Tensor, torch.Tensor] = x
            tagged: dict[int, torch.Tensor] = {}
            for op in self.inner._ops:
                kind = op["kind"]
                if kind == "delta":
                    assert isinstance(cur, torch.Tensor)
                    z = torch.zeros((cur.shape[0], 2, cur.shape[2]), dtype=cur.dtype)
                    buf = torch.cat([z, cur], dim=1)
                    t = cur.shape[1]
                    x0, x1, x2 = buf[:, 2 : 2 + t, :], buf[:, 1 : 1 + t, :], buf[:, 0:t, :]
                    cur = torch.cat([x0, x0 - x1, x0 - 2.0 * x1 + x2], dim=2)
                elif kind == "std":
                    assert isinstance(cur, torch.Tensor)
                    cur = (cur - op["mean"]) * op["scale"]
                elif kind == "conv":
                    assert isinstance(cur, torch.Tensor)
                    buf = cur
                    if op["hist_len"] > 0:
                        z = torch.zeros((cur.shape[0], op["hist_len"], cur.shape[2]), dtype=cur.dtype)
                        buf = torch.cat([z, cur], dim=1)
                    cur = torch.nn.functional.conv1d(
                        buf.transpose(1, 2), op["weight"], op["bias"], stride=op["stride"]
                    ).transpose(1, 2)
                elif kind == "crelu":
                    assert isinstance(cur, torch.Tensor)
                    cur = torch.cat([torch.relu(cur), torch.relu(-cur)], dim=2)
                elif kind == "resdelay":
                    src = tagged[op["source_tag"]]
                    d = op["delay"]
                    if d > 0:
                        z = torch.zeros((src.shape[0], d, src.shape[2]), dtype=src.dtype)
                        cur = torch.cat([z, src], dim=1)[:, : src.shape[1], :]
                    else:
                        cur = src
                elif kind == "linreg":
                    cur = (tagged[op["tag_a"]], torch.nn.functional.linear(tagged[op["tag_b"]], op["weight"], op["bias"]))
                elif kind == "eltwise":
                    assert isinstance(cur, tuple)
                    cur = cur[0] + cur[1]
                if op["tag"] >= 0 and isinstance(cur, torch.Tensor):
                    tagged[op["tag"]] = cur
            assert isinstance(cur, torch.Tensor)
            return cur

    wrapper = _StatelessWrapper(model).eval()
    example = torch.zeros((2, 64, 8), dtype=torch.float32)
    traced = torch.jit.trace(wrapper, example)
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="input", shape=(2, ct.RangeDim(1, 4096, 64), 8), dtype=np.float32)],
        minimum_deployment_target=ct.target.iOS16,
        compute_units=ct.ComputeUnit.ALL,  # CPU + Apple GPU + Apple Neural Engine
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(out))
    return out


class OrtSequentialModel:
    """ONNX Runtime accelerated runner for libnn SequentialModel (CoreML / DirectML / CUDA / etc.)."""

    def __init__(self, model: SequentialModel, provider: str = "CPUExecutionProvider") -> None:
        import onnxruntime as ort

        onnx_model = build_libnn_onnx_model(model)
        providers = [provider] if provider == "CPUExecutionProvider" else [provider, "CPUExecutionProvider"]
        self.session = ort.InferenceSession(onnx_model.SerializeToString(), providers=providers)
        self.active_providers = self.session.get_providers()

    def reset(self) -> None:
        # Stateless whole-sequence execution matches reset state
        pass

    def process(self, x: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(x, dtype=np.float32)
        out = self.session.run(["output"], {"input": arr})[0]
        return np.asarray(out, dtype=np.float32)
