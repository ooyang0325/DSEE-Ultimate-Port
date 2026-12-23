# 03 — DRX, SRDN DenseNet, and `Drangepara*.bin` Specification

Source binary analyzed: `/vendor/lib64/libsonydseehxwrapper.so` (`drx_*`, `srdn*`, `dense*`, `heq_proc` at `0x02dd9c..0x0351f0`) and `/vendor/etc/DrangeparaPCM48.bin` / `DrangeparaAAC128.bin` (426,576 bytes = 106,644 IEEE-754 `float32`).

## 1. DRX Mode Dispatch (`drx_set` / `drx_proc`)

`drx_init(work, param, sample_rate)` (`0x02e94c`) validates `sample_rate ∈ {32000, 44100, 48000, 88200, 96000, 176400, 192000}` and initializes ARM Ne10 (`ne10_init`).

`drx_set(work, param, codec_type, bitrate, bit_depth)` (`0x02ec80`) selects `work->mode` (at `work + 0x43fb0`):

| Condition | `mode` | Processing Path in `drx_proc` (`0x02f06c`) |
|---|---|---|
| `codec_type ∈ {2 (AAC), 3 (MP3)}` and `sample_rate ∈ {44100, 48000}` | `1` | **`drx_convd`** (SRDN DenseNet in STFT domain) |
| `codec_type ∈ {0, 1 (PCM)}` and `sample_rate ∈ {44100, 48000}` and `bit_depth == 16` | `2` | **`drx_convd`** (SRDN DenseNet in STFT domain) |
| All other combinations (e.g., Opus `codec_type=11`, Hi-Res rates) | `0` | **`heq_proc`** (classic DSP harmonic/dynamic-range equalizer using `.data` tables `heq_aac_para`, `heq_mp3_para`, `heq_atrac_para`) |

## 2. SRDN DenseNet Pipeline (`drx_convd`, `0x02f09c`)

1. **STFT Analysis**: 2048-point complex FFT via `ne10_fft_c2c_1d_float32_neon` (allocated with `ne10_fft_alloc_c2c_float32(0x800)` in `drx_set`).
2. **DenseNet Inference** (called sequentially with `(drx_work, mDrxParam)` at `0x02f7dc..0x02f830`):
   - `srdn1st_conv_sub(work, param)`: Initial feature extraction over 37 (`0x25`) frequency bands, 16 output channels with **CReLU** (`[ReLU(x), ReLU(-x)]` → **32** feature maps), kernel size 6.
   - `dense1st_conv_sub(work, param)`: **Dense Block 0** — 4 densely-connected sub-layers, growth rate = 8 (+ CReLU → +16 channels per sub-layer), kernel size 6 (`32 → 48 → 64 → 80 → 96` channels).
   - `dense_conv_sub(work, param, 1)`: **Dense Block 1** — 4 sub-layers, growth rate = 8 (+ CReLU), kernel size 6.
   - `dense_conv_sub(work, param, 2)`: **Dense Block 2** — 4 sub-layers, growth rate = 8 (+ CReLU), kernel size 6.
   - `dense_conv_sub(work, param, 3)`: **Dense Block 3** — 4 sub-layers, growth rate = 8 (+ CReLU), kernel size 6.
   - `srdnout_conv_sub(work, param)`: Output projection producing **36** (`0x24`) stereo band gains from all concatenated feature maps (`32` from `srdn1st` + `16 × 16 = 256` from the 4 dense blocks = `288` channels × `7` taps = `2,016` weights per output bin + bias).
3. **Spectral Gain Application & ISTFT**: Applies reconstructed dynamic-range/bit-depth spectral envelope and runs inverse 2048-point `ne10_fft_c2c_1d_float32_neon` overlap-add back to 48 kHz stereo `float32`.

## 3. Exact `Drangepara*.bin` Byte Layout (426,576 bytes = `0x68250`)

Every single byte from `0x00000` to `0x68250` (106,644 `float32` values) maps directly to the 6 SRDN layers with zero padding or gaps:

| Byte Range | Size (Bytes) | `float32` Count | Layer / Tensor |
|---|---|---|---|
| `0x00000..0x00180` | 384 | 96 | `srdn1st_conv_sub` weights (`16 × 6`) |
| `0x00180..0x001c0` | 64 | 16 | `srdn1st_conv_sub` biases (`16`) |
| `0x001c0..0x46fc0` | 290,304 | 72,576 | `srdnout_conv_sub` weights (`36 × 288 × 7`) |
| `0x46fc0..0x47050` | 144 | 36 | `srdnout_conv_sub` biases (`36`) |
| `0x47050..0x48850` | 6,144 | 1,536 | `dense1st_conv_sub` sub-layer 0 weights (`8 × 32 × 6`) |
| `0x48850..0x48870` | 32 | 8 | `dense1st_conv_sub` sub-layer 0 biases (`8`) |
| `0x48870..0x4ac90` | 9,248 | 2,312 | `dense1st_conv_sub` sub-layer 1 weights (`8 × 48 × 6`) + biases (`8`) |
| `0x4ac90..0x4dcb0` | 12,320 | 3,080 | `dense1st_conv_sub` sub-layer 2 weights (`8 × 64 × 6`) + biases (`8`) |
| `0x4dcb0..0x518d0` | 15,392 | 3,848 | `dense1st_conv_sub` sub-layer 3 weights (`8 × 80 × 6`) + biases (`8`) |
| `0x518d0..0x59150` | 30,848 | 7,712 | `dense_conv_sub(1)` 4 sub-layers (`16, 32, 48, 64` in-ch × `8 × 6` + `4 × 8` biases) |
| `0x59150..0x609d0` | 30,848 | 7,712 | `dense_conv_sub(2)` 4 sub-layers (same layout) |
| `0x609d0..0x68250` | 30,848 | 7,712 | `dense_conv_sub(3)` 4 sub-layers (same layout) |
| **Total** | **426,576** | **106,644** | **100% of `Drangepara*.bin`** |

## 4. Critical Finding in Xperia 10 IV Wrapper (`0x016498..0x0164ac`)

In `SonyDseeHx::SonyDseeHx`:
```asm
ldr   x0, [x19, #0x30]        ; mDrxParam (allocated 0x68250 = 426,576 bytes, zeroed)
mov   w2, #0xa094
mov   w1, #1                  ; size = 1 byte
movk  w2, #1, lsl #16         ; nmemb = 0x1a094 = 106,644
mov   x3, x23                 ; FILE*
bl    fread_unlocked@plt
```
The wrapper passes `size = 1, nmemb = 106,644` instead of `size = 4, nmemb = 106,644` (or `size = 1, nmemb = 426,576`). Consequently, on stock Xperia 10 IV firmware, only the first quarter (`0x00000..0x1a094`) of `Drangepara*.bin` is loaded into memory while bytes `0x1a094..0x68250` (the remaining `srdnout_conv_sub` bins and all 4 DenseNet blocks) remain zero! A clean-room implementation (or patched loader) should read all **426,576 bytes** (`sizeof(float) * 106,644`).
