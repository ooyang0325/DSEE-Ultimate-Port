# 04 — `audio.primary.holi.so` Audio HAL DSEE Lifecycle

Source binary analyzed: `/vendor/lib64/hw/audio.primary.holi.so` (Sony Xperia 10 IV / SO-52C, firmware `65.0.B.0.815`, SHA-256 `6ab2bbf30697a25982732050e85883ebe4f86a936c5e892178acc95530bf1b24`).

## 1. Control Plane & Persistence

- **Parameter key**: `AudioManager.setParameters("dsee_hx_state=1")` / `"dsee_hx_state=0"` handled by `sony_dsee_set_parameters` (`0x056cfc`) and queried by `sony_dsee_get_parameters` (`0x056be0`).
- **Persistence**: Per-user setting stored at `/data/vendor/misc/audio/dsee_params_%d` (and legacy `/data/vendor/audio/dsee_params_%d`).
- **Debug properties**:
  - `vendor.dsee.supported_device` — overrides supported output device mask.
  - `vendor.dsee.prioritized_for_debug` — forces app prioritization.
  - `debug.dsee.force_recreate` — forces `SonyDseeHx` recreation.

## 2. Output Sample Rate Selection (`dsee_out_sample_rate`, `0x057b28`)

| Active Output Device | Output Sample Rate |
|---|---|
| Wired Headset / Headphones (`devices & 0x0c`) | **192,000 Hz** (`0x2ee00`) |
| Bluetooth A2DP (`devices & 0x380`) with `audio_extn_a2dp_get_enc_sample_rate() > 48000` (e.g., LDAC 96 kHz) | **96,000 Hz** (`0x17700`) |
| All other devices (A2DP ≤ 48 kHz, speaker, etc.) | **48,000 Hz** (`0xbb80`) |

- `dsee_is_supported_device` (`0x057f78`) rejects 16-bit-only output devices (`"dsee is not supported for 16bit device"`).

## 3. Instance Creation & App Codec Table (`dsee_create`, `0x0576c4`)

1. Determines `out_sample_rate = dsee_out_sample_rate(&out->device_list)`.
2. Queries `dsee_codec_info_for_client(uid, &codec, &bitrate)` from dynamic `codec_client_list` (updated via `dsee_update_codec_client_info`).
3. If the client is missing or has `bitrate == -1`, scans a **32-entry static package table** at `0x0394cc` (stride `0x88` bytes: `char pkg[128]`, `uint32_t codec`, `int32_t bitrate`, starting with `"com.spotify.music"`) to supply default codec & bitrate hints for streaming apps.
4. Normalizes all `AUDIO_FORMAT_AAC*` subformats (`(codec >> 24) == 4`) to `0x04000000` (`AUDIO_FORMAT_AAC`). If `codec <= 1` (PCM), forces `bitrate = -1`.
5. Preconditions before calling `createSonyDseeHx`:
   - `dsee_stream_out->handle == nullptr`
   - `pcm_format == 1` (`AUDIO_FORMAT_PCM_16_BIT`)
   - `input_rate <= 48000`
6. Calls:
   ```c
   handle = createSonyDseeHx(
       input_rate, out_sample_rate, codec, bitrate,
       fragment_size, channels, pcm_format
   );
   ```
   Logs `"SonyDseeHx fail init"` if `nullptr` is returned.

## 4. Stream Data Path & Error Handling

### PCM / Deep-Buffer Write (`dsee_out_write`, `0x058800`)
- On first write or when `dsee_hx_state` toggles, locks `adev->lock`, checks `dsee_is_supported_device()`, and toggles `out_dsee_enable` on the stream.
- For A2DP streams whose encoder config isn't ready yet (`out->a2dp_pending`), defers `device_checked` until the next write.

### Compress-Offload Interception (`dsee_compress_*`)
- `dsee_compress_need_teardown` (`0x058e1c`): Returns `1` when `dsee_hx_state != 0` and stream flags have bit 4 set (`AUDIO_OUTPUT_FLAG_COMPRESS_OFFLOAD`), triggering `STREAM_CBK_EVENT_ERR` so AudioFlinger tears down hardware offload and routes through DSEE-capable playback.
- `dsee_compress_write` (`0x058c80`):
  1. Calls `processSonyDseeHx(handle, *buf, *size, &out_buf, &out_bytes)`.
  2. If `processSonyDseeHx` returns `false` or `out_bytes == 0`, logs `"Error failed to process DSEE"` and returns `-EINVAL` (`-22`).
  3. Converts `out_buf` **in-place** from `AUDIO_FORMAT_PCM_32_BIT` (`3`) to `AUDIO_FORMAT_PCM_24_BIT_PACKED` (`6`) via `memcpy_by_audio_format()`, updates `*buf` and `*size`, and returns `0`.
- `dsee_compress_stop` (`0x058d84`): Calls `drainSonyDseeHx(handle, &out_buf, &out_bytes)` to flush buffered tail frames.
