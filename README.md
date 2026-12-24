# DSEE Ultimate Port — Reverse Engineering & Specification

Clean-room reverse engineering documentation, binary format parsers (topology/metadata only), and porting tooling for Sony DSEE Ultimate (`libsonydseehxwrapper.so` + `audio.primary.holi.so` from Sony Xperia 10 IV / SO-52C, firmware `65.0.B.0.815`).

> **Legal / Compliance Notice**: This repository does **not** contain any Sony proprietary binaries (`.so`, `.bin`, `.apk`). Users must supply legally extracted vendor files externally and verify them with `tools/verify_vendor_assets.py`.

## Repository Layout

- `docs/` — Phase 1 static reverse-engineering specifications:
  - `01_wrapper_abi_and_pipeline.md` — `libsonydseehxwrapper.so` C ABI, parameter enums, resampling, and DRX→DSX pipeline
  - `02_dsx_and_libnn_spec.md` — DSX v2 DSP pipeline, `libnn` `SequentialModel` layers, and `dsx_param_file.bin` container/topology
  - `03_drx_and_srdn_spec.md` — DRX dynamic-range restoration, SRDN DenseNet architecture, and `Drangepara*.bin` float32 layout
  - `04_audio_hal_lifecycle.md` — `audio.primary.holi.so` DSEE HAL integration, persistence, and error handling
- `src/dsee_cleanroom/` — Route B cross-platform Clean-Room DSP + NN engine:
  - `backends.py` — Unified accelerator detection & auto-selection (`cuda`, `mps`, `xpu`, `mlx`, `coreml`, `directml`, `rocm`, `openvino`, `qnn`, `nnapi`, `torch-cpu`, `ort-cpu`, `numpy`)
  - `libnn.py` — Exact `v\x02` `SequentialModel` loader & stateful streaming reference engine
  - `torch_backend.py` — PyTorch GPU/accelerator backend (**NVIDIA CUDA**, **AMD ROCm**, **Apple Silicon MPS**, **Intel XPU**, CPU)
  - `ort_backend.py` — Standard ONNX opset-17 graph exporter & ONNX Runtime backend (**Apple CoreML GPU/ANE**, **Windows DirectML**, **TensorRT/CUDA**, **ROCm**, **OpenVINO**, **QNN**, **NNAPI**) + macOS/iOS `.mlpackage` CoreML export helper
  - `mlx_backend.py` — Apple Silicon **MLX** unified-memory GPU backend (macOS)
  - `drx_srdn.py` — STFT-domain SRDN DenseNet engine loading all 426,576 bytes of `Drangepara*.bin`
  - `dsx_filters.py` — Clean-room Sony-spec time-domain FIR filterbanks (16-band 41-tap cosine-modulated QMF, polyphase interpolation FIR, 4-band whitening bank, 4-band 24–48 kHz Hi-Res up-conversion FIR, vectorized Sony LCG PRNG)
  - `dsx_v2.py` — 1:1 time-domain DSX v2 pipeline (CMFB analysis, libnn AI inference, cosine-modulated baseband restoration, polyphase upsampling, and 4× whitened Hi-Res synthesis)
  - `weight_selector.py` — Automatic format/codec/bitrate/sample-rate weight selector matching `SonyDseeHx` rules
  - `cli.py` — Offline WAV-to-WAV processor, `--list-backends`, and `--export-onnx-dir`
- `metal/dsee_kernels.metal` — Clean-room Apple Metal Shading Language (MSL) compute shaders for native **iOS / macOS** GPU integration

## Cross-Platform Hardware Acceleration Support

| Platform / Hardware | Backend Selector | Runtime / API |
|---|---|---|
| **Apple macOS (Apple Silicon)** | `mps` / `mlx` / `coreml` | PyTorch Metal MPS, Apple MLX, ONNX Runtime CoreML, or `metal/dsee_kernels.metal` |
| **Apple iOS / iPadOS** | `coreml` / native Metal | Export `.onnx` / `.mlpackage` (`CoreMLExecutionProvider` / Apple GPU + ANE) or compile `metal/dsee_kernels.metal` |
| **NVIDIA GPU (Windows / Linux)** | `cuda` / `tensorrt` / `ort-cuda` | PyTorch CUDA or ONNX Runtime TensorRT/CUDA |
| **AMD GPU (Linux / Windows)** | `rocm` / `directml` | PyTorch ROCm (HIP) or ONNX Runtime ROCm / DirectML |
| **Intel GPU / NPU** | `xpu` / `openvino` / `directml` | PyTorch XPU, OpenVINO, or DirectML |
| **Windows Any-GPU (AMD/Intel/NVIDIA/Qualcomm)** | `directml` | ONNX Runtime `DmlExecutionProvider` |
| **Android / Edge NPU** | `qnn` / `nnapi` | ONNX Runtime QNN (Hexagon/Adreno) or NNAPI |
| **Any CPU (Fallback)** | `torch-cpu` / `ort-cpu` / `numpy` | Portable float32 fallback |
- `tests/test_cleanroom.py` — Unit tests and local Sony-weight 192 kHz verification experiment
- `tools/` — Local analysis & verification scripts:
  - `fetch_weights.py` — Interactive `gh` OAuth downloader that fetches your own `.bin` weights from your private GitHub Release into gitignored `vendor/` and verifies SHA-256 checksums
  - `verify_vendor_assets.py` — Verifies SHA-256 checksums of externally supplied Xperia 10 IV vendor files
  - `arm64_disasm.py` — Capstone + pyelftools AArch64 ELF disassembler with symbol, PLT, string, and float literal resolution
  - `parse_dsx_params.py` — Topology-only parser for `dsx_param_file.bin` (outputs structure and layer shapes without dumping weights)

## Quick Start

```powershell
# (Optional) Fetch weights from your own PRIVATE GitHub Release via interactive `gh` OAuth
python tools\fetch_weights.py --setup-help
python tools\fetch_weights.py --repo ooyang0325/dsee-weights-private --account ooyang0325 --tag v1

# Verify externally supplied local vendor assets
python tools\verify_vendor_assets.py "vendor"

# Inspect dsx_param_file.bin topology (no weights dumped)
python tools\parse_dsx_params.py "C:\path\to\xperia10iv\dsx_param_file.bin"

# Run Clean-Room tests & real-weight 192 kHz experiment
python -m unittest tests\test_cleanroom.py -v

# Process a 48 kHz WAV file to 192 kHz PCM32 WAV (auto-selecting weight by format/codec/bitrate)
$env:PYTHONPATH = "src"
python -m dsee_cleanroom.cli --weights-dir vendor --codec aac --bitrate 128000 --input in_48k.wav --output out_192k.wav --output-rate 192000
```
