# 02 — DSX v2 & `libnn` (`SequentialModel`) Specification

Source binary analyzed: `/vendor/lib64/libsonydseehxwrapper.so` (`dsx_*` at `0x059c3c..0x06354c`, `libnn_*` / `SequentialModel` / `*Layer` at `0x063e74..0x067550`) and `/vendor/etc/dsx_param_file.bin` (60,000 bytes, SHA-256 `dfc87d4b071c8b6a295690daefc2df889e827c393ae0411d54bcd14d5d3956f4`).

## 1. `dsx_param_file.bin` Container Format (60,000 bytes)

Decoded from `get_ai_cfg` (`0x05d4b0`) and verified byte-for-byte with `tools/parse_dsx_params.py`:

| Offset | Size | Type | Meaning |
|---|---|---|---|
| `0x0000` | 512 B | `uint8[512]` | DSP filter/lookup configuration table (`dsx_init` base) |
| `0x0200` | 1 B | `uint8` | `ai_mode` (`3` = both envelope AI and high-pow AI enabled) |
| `0x0201` | 1 B | `uint8` | `env_multi_flag` (`1` → 8 envelope models; `0` → 1 model replicated across all 8 slots) |
| `0x0202` | var | `8 × {u32 len, u8 blob[len]}` | **Envelope Models 0..7** (`v\x02` `SequentialModel`, offsets `0x0206`..`0xa6fd`) |
| `0xbcc2` | 16 B | `{int32 delay, float32[3]}` | Envelope post-processing params: `delay = 12`, `f32 = (21.0799, 10.0, -120.0)` |
| `0xbcd2` | 4 + 5715 B | `{u32 len, u8 blob[len]}` | **High-Pow Model 8** (`v\x02` `SequentialModel`, offset `0xbcd6`, len `5715`) |
| `0xd329` | 20 B | `{int32 delay, float32[4]}` | High-Pow post-processing params: `delay = 0`, `f32 = (-9.0, 10.0, -120.0, 6.0)` |
| `0xd33d` | 5,923 B | `uint8[]` | Zero padding to fixed 60,000-byte file size |

## 2. Model Selection & Purpose (`dsx_init_func` / `dsx_set_config`)

- **Input tensor shape** (from `.rodata @ 0xc368` and `dsx_init_func @ 0x05d7f4`): `(channels = 2, T = 1, F = 8)` — 8 subband log-power features per channel per frame.
- **Envelope Models 0..7** (28 layers each):
  - `dsx_set_config` computes a source cutoff subband index `cutoff_band ∈ [8, 15]` (`16` = no bandwidth extension needed) from `(codec, bitrate, sample_rate)`.
  - `dsx_init_func` (`0x05d81c`) selects `env_models[cutoff_band - 8]`.
  - Model `k` (`k = 0..7`) predicts `8 - k` missing high-frequency subbands (from `cutoff_band` up to band 15):
    - Model 0 (`cutoff_band = 8`): outputs **8** bands
    - Model 1 (`cutoff_band = 9`): outputs **7** bands
    - ...
    - Model 6 (`cutoff_band = 14`): outputs **2** bands
    - Model 7 (`cutoff_band = 15`): outputs **1** band
- **High-Pow Model 8** (27 layers):
  - Enabled when `output_rate > 48000` (96 kHz / 192 kHz Hi-Res upsampling, `high_pow_enable` flag at `work+0x50`).
  - Predicts **3** ultra-high-frequency subbands above the 48 kHz Nyquist limit with `delay = 0` (no `ResDelayLayer`).

## 3. `v\x02` `SequentialModel` Binary Wire Format

Decoded from `SequentialModel::init` (`0x0643a4`) and `SequentialModel::AnalyzeRefCount` (`0x064024`):

```
Header:
  char     magic[2] = {'v', 0x02}
  uint32_t declared_layer_slots   (30 for Models 0..7, 28 for Model 8)

Repeated records until opcode == 0x00:
  uint8_t opcode:
    0x00  END_OF_MODEL (stores actual layer count and returns)

    0x01  ConvolutionLayer:
            uint16_t out_ch (ws0), k_t (ws1), in_ch (ws2)
            uint8_t  pad_mode          (1 = causal/buffered history)
            uint16_t stride            (1)
            int32_t  delay             (0)
            int8_t   weight_shift      (signed power-of-2 scale)
            uint32_t payload_bytes     (= 4*out_ch + 2 + out_ch*k_t*in_ch)
            uint8_t  q_flag1           (8 = int8 quantization)
            float32  bias[out_ch]
            uint8_t  q_flag2           (0)
            int8_t   weights[out_ch * k_t * in_ch]
            Dequantization: w_f32 = float(w_i8) * (weight_shift >= 0 ? 2^weight_shift : 2^(-|weight_shift|))

    0x05  StandardizingLayer (is_std = true):
            uint16_t dim               (24)
            float32  mean[dim]
            float32  std[dim]          (init precomputes inv_std[i] = 1.0f / std[i])

    0x07  TagLayer (metadata only, does not increment layer index):
            uint16_t tag_id            (assigns tag to previous layer)

    0x09  DeltaLayer:
            float32  param             (0.0f)

    0x0b  CReLULayer:                  (0 payload bytes)

    0x0d  LinearRegressionLayer + EltWiseLayer(op=2):
            uint16_t tag_a, tag_b      (e.g., (2100, 1100) or (2100, 100))
            int32_t  flag              (1)
            int16_t  s0, s1, s2        (out_bands, 1, 24)
            float32  bias[s0]
            float32  weights[s0 * s1 * s2]

    0x0e  ResDelayLayer:
            uint16_t source_tag        (100)
            int32_t  delay             (12 frames)
```

## 4. Network Architecture & Layer Semantics

All 8 Envelope Models share the exact same 28-layer residual 1D-CNN topology (differing only in the final `out_bands = 8..1`):

```
Input (2, 1, 8)
  └─► L01: DeltaLayer             → (2, 1, 24)  [x, Δx, Δ²x]
  └─► L02: StandardizingLayer(24) → (2, 1, 24)  (x - mean) * inv_std   [tag=100]
        ├──► L03..L24: 11 × [Conv1D(out=8, k_t=3) → CReLU(8 → 16)]
        │      └─► L25: Conv1D(out=out_bands, k_t=3, in=16)            [tag=2100]
        └──► L26: ResDelayLayer(tag=100, delay=12)                     [tag=1100]
               └─► L27: LinearRegressionLayer(tag=2100, tag=1100, shape=(out_bands, 1, 24))
                     └─► L28: EltWiseLayer(op=2: add Conv residual + LinearRegression skip)
```

- **High-Pow Model 8** omits `L26: ResDelayLayer` and wires `LinearRegressionLayer` directly to `(tag=2100, tag=100)` with `out_bands = 3`.
- **CReLULayer** concatenates `[max(x, 0), max(-x, 0)]`, doubling channel width from 8 to 16.
- **DSX v2 DSP Pipeline** (`dsx_execute_func` / `dsx_process`):
  1. 8-point cosine-modulated QMF (`0xf100`: `2·cos(2πk/8)`) + 4-band analysis (`dsx_v2_4band_filtering`, `ibmap @ 0xc6a0/0xc6b0`) dividing 0–24 kHz into 16 × 1.5 kHz subbands.
  2. Subband power calculation (`dsx_v2_pow_calc`) → feeds `libnn_execute_func` (Envelope Model 0..7 + optional High-Pow Model 8).
  3. Envelope extrapolation (`dsx_v2_envelope_extrapolation`) applies predicted high-frequency envelopes to folded/extrapolated spectral excitation (`cutoff_band..15`, up to 24 kHz).
  4. Hi-Res ultrasonic synthesis (`dsx_v2_set_filt_hr_param` at `0x060e68`, `dsx_v2_maximally_decimated_filtering_hr` at `0x05eca0`): 4-band maximally decimated HR filterbank (`ratio=2` 96 kHz: 16-tap / 84-tap synthesis; `ratio=4` 192 kHz: 12-tap / 164-tap synthesis) spanning 24–48 kHz in 4 × 6.0 kHz ultrasonic subbands (`24–30`, `30–36`, `36–42`, `42–48 kHz`) with `hp_params = (-9.0, 10.0, -120.0, 6.0)`.
