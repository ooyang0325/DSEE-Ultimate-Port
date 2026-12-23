# 01 — `libsonydseehxwrapper.so` C ABI, Parameter Enums, and Processing Pipeline

Source binary analyzed: `/vendor/lib64/libsonydseehxwrapper.so` (Sony Xperia 10 IV / SO-52C, firmware `65.0.B.0.815`, ELF64 AArch64, SHA-256 `810b3bdfd84c231a379c95de778b662bdd62f88f2d9123215b61a97004cb0f9f`).

## 1. Exported C ABI

```c
void* createSonyDseeHx(
    int32_t  input_rate,      // w0: must be >= 1 (e.g., 44100, 48000)
    int32_t  output_rate,     // w1: 48000, 96000, or 192000
    int32_t  source_codec,    // w2: Android audio_format_t (see §3)
    int32_t  source_bitrate,  // w3: bits per second (or -1 if unknown)
    uint32_t fragment_bytes,  // w4: non-zero input fragment size in bytes
    int32_t  channels,        // w5: must be == 2 (stereo)
    int32_t  pcm_format       // w6: must be == 1 (AUDIO_FORMAT_PCM_16_BIT)
);

bool processSonyDseeHx(
    void*        handle,
    const void*  pcm16_interleaved,
    size_t       input_bytes,
    int32_t**    borrowed_output,   // internal buffer, do NOT free
    size_t*      output_bytes       // bytes of interleaved PCM32 stereo
);

bool drainSonyDseeHx(
    void*        handle,
    int32_t**    borrowed_output,
    size_t*      output_bytes
);

void deleteSonyDseeHx(void* handle);
void dumpSonyDseeHx(void* handle, int fd);
```

### Validation & Error Semantics
- `createSonyDseeHx` (`0x017d0c`) returns `nullptr` if `channels != 2`, `input_rate < 1`, `fragment_bytes == 0`, `pcm_format != 1`, or `createResampler()` returns `false`.
- `processSonyDseeHx` (`0x017dbc`) wraps `SonyDseeHx::resampleAndProcess()` with `atrace` (`"dsee resampleAndProcess"`) and returns `true` iff `resampleAndProcess` returns `0`.
- `drainSonyDseeHx` (`0x017e48`) returns `true` iff `drainResampler()` returns `0`.

## 2. `android::SonyDseeHx` Memory Layout (`sizeof = 0x78`)

| Offset | Type | Description |
|---|---|---|
| `+0x00` | `void*` | vtable (`_ZTVN7android10SonyDseeHxE + 0x10`) |
| `+0x08` | `void*` | `mDsxWork` (`malloc(0x1adb0)` = 110,000 bytes) |
| `+0x10` | `DsxParam*` | `mDsxParam` (`malloc(0xeaa0)` = 60,064 bytes = `0x40` header + 60,000-byte `dsx_param_file.bin`) |
| `+0x18` | `int32_t` | `mInFramesPerChunk` = `1024` (`0x400`) frames at 48 kHz |
| `+0x1c` | `int32_t` | `mOutFramesPerChunk` = `(output_rate * 1024) / 48000` (e.g., 4096 @ 192 kHz) |
| `+0x20` | `int32_t` | `mRemainderSamples` (int16 sample count buffered in `mRemainderBuf`) |
| `+0x28` | `void*` | `mDrxWork` (`malloc(0x44140)` = 278,848 bytes) |
| `+0x30` | `void*` | `mDrxParam` (`malloc(0x68250)` = 426,576 bytes, loaded from `/vendor/etc/Drangepara*.bin`) |
| `+0x38` | `int16_t*` | `mRemainderBuf` (`new int16_t[2 * mInFramesPerChunk]`) |
| `+0x40` | `bool` | `mHasRemainder` |
| `+0x48` | `DseeBufferProvider*` | Input FIFO provider (`malloc(fragment_bytes * 2)`) |
| `+0x50` | `AudioResampler*` | `AudioResampler::create(PCM_16_BIT=1, 2ch, 48000, DEFAULT_QUALITY=0)` |
| `+0x58` | `uint32_t` | `mInputRate` |
| `+0x60` | `int32_t*` | `mResamplerOutBuf` (temp 32-bit stereo accumulator for resampler) |
| `+0x68` | `int16_t*` | `mResampledPcm16Buf` (48 kHz stereo PCM16 after `ditherAndClamp`) |
| `+0x70` | `int32_t*` | `mOutputBuf` (`calloc(1, 0x35fdc)` = 221,148 bytes — returned as `borrowed_output`) |

## 3. Codec & Format Enum Mappings

### `getDseeHxCodecIndex(audio_format_t)` (`0x016644`)
| `source_codec` (`audio_format_t`) | Name | DSX Codec Index |
|---|---|---|
| `0x00000000` / `0x00000001` | `AUDIO_FORMAT_PCM` / `PCM_16_BIT` | `16` (`0x10`) |
| `0x01000000` | `AUDIO_FORMAT_MP3` | `2` |
| `0x04000000` | `AUDIO_FORMAT_AAC` | `3` |
| `0x06000000` | `AUDIO_FORMAT_VORBIS` | `5` |
| `0x07000000` | `AUDIO_FORMAT_OPUS` | `11` (`0x0b`) |
| `0x0b000000` | `AUDIO_FORMAT_WMA` | `12` (`0x0c`) |
| `0x15000000` | `AUDIO_FORMAT_MP2` | `4` |
| `0x16000000` | `AUDIO_FORMAT_EVRC` / vendor | `6` |
| `0x18000000` | `AUDIO_FORMAT_QCELP` / vendor | `7` |
| Other | Unknown | `-1` |

### `getDrxCodecType(audio_format_t)` (`0x016014`)
| `source_codec` | DRX Codec Type |
|---|---|
| `0x01000000` (MP3), `0x15000000` (MP2) | `3` |
| `0x04000000` (AAC) | `2` |
| `0x07000000` (OPUS) | `11` (`0x0b`) |
| All others (PCM, etc.) | `0` |

### `DsxParam` Header (`+0x10`, first `0x40` bytes)
| Offset | Field | Value |
|---|---|---|
| `+0x00` | `dsee_mode` | `0` if `codec==16 && out==48000`; `1` if `codec!=16 && out==48000`; `2` if `codec==16 && out!=48000`; `3` if `codec!=16 && out!=48000` |
| `+0x04` | `internal_in_rate` | `48000` |
| `+0x08` | `output_rate` | `output_rate` |
| `+0x0c` | `codec_index` | `getDseeHxCodecIndex(source_codec)` |
| `+0x10` | `original_sample_rate` | `input_rate >= 1 ? input_rate : -1` |
| `+0x14` | `reserved` | `-1` |
| `+0x18` | `average_bitrate_kbps` | `source_bitrate == -1 ? -1 : min(source_bitrate / 1000, 1020)` |
| `+0x2c` | `enable_flag` | `1` |
| `+0x40` | `dsx_param_file[60000]` | Raw bytes of `/vendor/etc/dsx_param_file.bin` |

### `Drangepara*.bin` Selection (`0x01631c..0x016468`)
- **AAC (`0x04000000`)**: `bitrate < 0` → `DrangeparaAAC256.bin` (sets `bitrate = 256000`); `< 64001` → `DrangeparaAAC64.bin`; `< 128001` → `DrangeparaAAC128.bin`; else `DrangeparaAAC256.bin`.
- **OPUS (`0x07000000`)**: `DrangeparaAAC128.bin`.
- **MP3 / MP2 (`0x01000000`, `0x15000000`)**: `bitrate < 0` → `DrangeparaMP3_192.bin` (sets `bitrate = 192000`); `< 128001` → `DrangeparaMP3_128.bin`; `< 160001` → `DrangeparaMP3_160.bin`; else `DrangeparaMP3_192.bin`.
- **Default (PCM / others)**: `DrangeparaPCM48.bin`.

## 4. End-to-End Execution Pipeline

```
PCM16 stereo @ input_rate
  │
  ├─► [DseeBufferProvider] accumulate input frames
  │     available_48k_frames = floor((in_frames * 48000 / input_rate) / 1024) * 1024
  │     (if 0, return output_bytes = 0)
  │
  ├─► [AudioResampler] (bypassed via memcpy if input_rate == 48000)
  │     resample(input_rate → 48000) → ditherAndClamp() → PCM16 stereo @ 48 kHz
  │
  └─► [SonyDseeHx::process] per 1024-frame (2048-sample) chunk:
        1. memcpy_by_audio_format: PCM_16_BIT (1) → PCM_FLOAT (5)  [8,192 bytes]
        2. drx_proc(mDrxWork, mDrxParam, in_f32, out_f32)          [48 kHz float32]
        3. If dsee_mode == 0:
             memcpy_by_audio_format: PCM_FLOAT (5) → PCM_32_BIT (3) → mOutputBuf
           Else:
             memcpy_by_audio_format (in-place): PCM_FLOAT (5) → PCM_32_BIT (3)
             ratio = output_rate / 48000   (1, 2, or 4)
             Loop i = 0 .. (2 * ratio - 1):
               in_step  = 512 / ratio frames (e.g. 128 frames @ 192 kHz)
               out_step = 512 frames         (1024 int32 samples)
               dsx_execute_func(mDsxWork, drx_out_i32 + i*2*in_step, dsx_out + i*1024)
             memcpy(mOutputBuf, dsx_out, out_bytes)
```

> **Note on real-time safety**: `SonyDseeHx::process` (`0x016880`) calls `malloc`/`operator new[]`/`delete[]` on every invocation for temporary chunk buffers. Callers in hard real-time audio threads must isolate `processSonyDseeHx` in a worker thread/process behind an SPSC ring buffer.
