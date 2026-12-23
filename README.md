# DSEE Ultimate Port — Reverse Engineering & Specification

Clean-room reverse engineering documentation, binary format parsers (topology/metadata only), and porting tooling for Sony DSEE Ultimate (`libsonydseehxwrapper.so` + `audio.primary.holi.so` from Sony Xperia 10 IV / SO-52C, firmware `65.0.B.0.815`).

> **Legal / Compliance Notice**: This repository does **not** contain any Sony proprietary binaries (`.so`, `.bin`, `.apk`). Users must supply legally extracted vendor files externally and verify them with `tools/verify_vendor_assets.py`.

## Repository Layout

- `docs/` — Phase 1 static reverse-engineering specifications:
  - `01_wrapper_abi_and_pipeline.md` — `libsonydseehxwrapper.so` C ABI, parameter enums, resampling, and DRX→DSX pipeline
  - `02_dsx_and_libnn_spec.md` — DSX v2 DSP pipeline, `libnn` `SequentialModel` layers, and `dsx_param_file.bin` container/topology
  - `03_drx_and_srdn_spec.md` — DRX dynamic-range restoration, SRDN DenseNet architecture, and `Drangepara*.bin` float32 layout
  - `04_audio_hal_lifecycle.md` — `audio.primary.holi.so` DSEE HAL integration, persistence, and error handling
- `tools/` — Local analysis & verification scripts:
  - `verify_vendor_assets.py` — Verifies SHA-256 checksums of externally supplied Xperia 10 IV vendor files
  - `arm64_disasm.py` — Capstone + pyelftools AArch64 ELF disassembler with symbol, PLT, string, and float literal resolution
  - `parse_dsx_params.py` — Topology-only parser for `dsx_param_file.bin` (outputs structure and layer shapes without dumping weights)

## Quick Start

```powershell
python tools\verify_vendor_assets.py "C:\path\to\xperia10iv"
python tools\parse_dsx_params.py "C:\path\to\xperia10iv\dsx_param_file.bin"
```
