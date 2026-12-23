"""Cross-platform hardware accelerator detection and selection registry.

Supports:
  - Apple GPU / ANE (macOS & iOS): PyTorch MPS, Apple MLX, ONNX Runtime CoreML, Metal MSL
  - NVIDIA GPU: PyTorch CUDA, ONNX Runtime TensorRT / CUDA
  - AMD GPU: PyTorch ROCm (HIP via cuda), ONNX Runtime ROCm / DirectML
  - Intel GPU / NPU: PyTorch XPU, ONNX Runtime OpenVINO / DirectML
  - Windows DirectML (AMD / Intel / NVIDIA / Qualcomm): ONNX Runtime DirectML
  - Mobile NPU: ONNX Runtime QNN / NNAPI
  - Portable fallback: PyTorch CPU, ONNX Runtime CPU, NumPy CPU
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class AcceleratorInfo:
    name: str  # canonical selector, e.g. 'cuda', 'mps', 'xpu', 'mlx', 'directml', 'coreml', 'numpy'
    runtime: str  # 'torch' | 'mlx' | 'onnxruntime' | 'numpy'
    device: str  # e.g. 'cuda:0', 'mps', 'xpu:0', 'DmlExecutionProvider', 'cpu'
    description: str


_ORT_PROVIDER_MAP: list[tuple[str, str, str]] = [
    ("tensorrt", "TensorrtExecutionProvider", "NVIDIA TensorRT GPU (ONNX Runtime)"),
    ("ort-cuda", "CUDAExecutionProvider", "NVIDIA CUDA GPU (ONNX Runtime)"),
    ("coreml", "CoreMLExecutionProvider", "Apple CoreML GPU/ANE (macOS / iOS via ONNX Runtime)"),
    ("directml", "DmlExecutionProvider", "Windows DirectML GPU (ONNX Runtime)"),
    ("rocm", "ROCMExecutionProvider", "AMD ROCm GPU (ONNX Runtime)"),
    ("openvino", "OpenVINOExecutionProvider", "Intel OpenVINO CPU/GPU/NPU (ONNX Runtime)"),
    ("qnn", "QNNExecutionProvider", "Qualcomm Hexagon NPU / Adreno GPU (ONNX Runtime)"),
    ("nnapi", "NnapiExecutionProvider", "Android NNAPI Accelerator (ONNX Runtime)"),
    ("ort-cpu", "CPUExecutionProvider", "ONNX Runtime CPU"),
]

_ALIASES: dict[str, str] = {
    "dml": "directml",
    "apple": "mps",
    "metal": "mps",
    "ane": "coreml",
    "ios": "coreml",
    "gpu": "auto",
    "cpu": "numpy",
}


def detect_accelerators() -> list[AcceleratorInfo]:
    """Return all available accelerators on this host in priority order (fastest GPU/NPU first)."""
    found: list[AcceleratorInfo] = []

    # 1. PyTorch accelerators (CUDA / ROCm, Apple MPS, Intel XPU, CPU)
    try:
        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            dev_name = torch.cuda.get_device_name(0)
            is_hip = getattr(torch.version, "hip", None) is not None
            tag = "rocm" if is_hip else "cuda"
            found.append(AcceleratorInfo(tag, "torch", "cuda:0", f"PyTorch {tag.upper()} ({dev_name})"))
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            found.append(AcceleratorInfo("mps", "torch", "mps", "Apple Silicon GPU via PyTorch MPS (macOS)"))
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            dev_name = torch.xpu.get_device_name(0)
            found.append(AcceleratorInfo("xpu", "torch", "xpu:0", f"Intel XPU GPU via PyTorch ({dev_name})"))
    except Exception:
        torch = None

    # 2. Apple MLX (macOS Apple Silicon unified memory GPU)
    try:
        mx = importlib.import_module("mlx.core")
        if hasattr(mx, "default_device"):
            found.append(AcceleratorInfo("mlx", "mlx", str(mx.default_device()), "Apple Silicon GPU via MLX (macOS)"))
    except Exception:
        pass

    # 3. ONNX Runtime Execution Providers (CoreML, DirectML, TensorRT, CUDA, ROCm, OpenVINO, QNN, NNAPI)
    try:
        ort = importlib.import_module("onnxruntime")
        avail = set(ort.get_available_providers())
        for name, prov, desc in _ORT_PROVIDER_MAP:
            if prov in avail and name != "ort-cpu":
                found.append(AcceleratorInfo(name, "onnxruntime", prov, desc))
    except Exception:
        avail = set()

    # 4. CPU runtimes (always after hardware accelerators)
    if torch is not None:
        found.append(AcceleratorInfo("torch-cpu", "torch", "cpu", "PyTorch CPU (SIMD)"))
    if "CPUExecutionProvider" in avail:
        found.append(AcceleratorInfo("ort-cpu", "onnxruntime", "CPUExecutionProvider", "ONNX Runtime CPU"))
    found.append(AcceleratorInfo("numpy", "numpy", "cpu", "NumPy CPU (reference implementation)"))
    return found


def select_backend(preferred: str = "auto") -> AcceleratorInfo:
    """Resolve a user-specified backend selector ('auto', 'mps', 'cuda', 'xpu', 'directml', etc.)."""
    avail = detect_accelerators()
    key = preferred.strip().lower()
    if key == "auto":
        return avail[0]
    key = _ALIASES.get(key, key)
    for info in avail:
        if info.name == key:
            return info
    names = ", ".join(a.name for a in avail)
    raise ValueError(f"Requested accelerator '{preferred}' is not available on this host. Available: {names}")
