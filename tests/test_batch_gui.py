"""Focused tests for universal audio I/O, metadata/cover copy, streaming batch engine, and PySide6 GUI."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dsee_cleanroom.audio_io import (
    AtomicAudioWriter,
    UnsupportedChannelLayoutError,
    apply_streaming_soft_knee_limiter,
    apply_uniform_peak_guard,
    copy_audio_metadata,
    probe_audio_file,
    read_audio_stereo_48k,
)
from dsee_cleanroom.batch_processor import (
    BatchSettings,
    PipelineCache,
    TrackItem,
    compute_spectrogram_comparison,
    discover_audio_files,
    process_single_track,
)

VENDOR_DIR = Path(
    r"C:\Users\a-diegoyang\.copilot\session-state\a58aae44-c261-4ebb-81c6-e68d05956422\files\xperia10iv"
)


def _make_sine(sr: int, sec: float, freq: float = 1000.0, amp: float = 0.5, ch: int = 2) -> np.ndarray:
    t = np.arange(int(sr * sec), dtype=np.float32) / float(sr)
    sig = amp * np.sin(2.0 * np.pi * freq * t)
    return np.tile(sig[:, None], (1, ch)).astype(np.float32)


class TestAudioIoAndMetadata(unittest.TestCase):
    def test_44100_resample_to_48k_and_mono_and_surround_guard(self) -> None:
        import soundfile as sf

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # 44.1 kHz mono FLAC -> should resample to 48 kHz stereo
            mono44 = _make_sine(44_100, 0.5, 1000.0, 0.4, ch=1)
            f_mono = tdp / "mono44.flac"
            sf.write(str(f_mono), mono44, 44_100, subtype="PCM_16")

            pcm48, info = read_audio_stereo_48k(f_mono, allow_mono_upmix=True)
            self.assertEqual(info.sample_rate, 44_100)
            self.assertEqual(info.channels, 1)
            self.assertEqual(pcm48.shape[1], 2)
            self.assertAlmostEqual(pcm48.shape[0], 24_000, delta=64)
            np.testing.assert_allclose(pcm48[:, 0], pcm48[:, 1], atol=1e-5)

            # 6-channel surround WAV -> must reject cleanly
            surr = _make_sine(48_000, 0.1, 440.0, 0.2, ch=6)
            f_surr = tdp / "surround51.wav"
            sf.write(str(f_surr), surr, 48_000, subtype="PCM_16")
            with self.assertRaises(UnsupportedChannelLayoutError):
                read_audio_stereo_48k(f_surr)

    def test_peak_guard_uniform_and_streaming_soft_knee(self) -> None:
        hot = np.array([[0.2, -0.2], [1.35, -1.2], [0.5, 0.5]], dtype=np.float32)
        ceiling = 10.0 ** (-0.3 / 20.0)

        out_u, gain_u = apply_uniform_peak_guard(hot, mode="auto")
        self.assertLess(gain_u, -2.0)
        self.assertAlmostEqual(float(np.max(np.abs(out_u))), ceiling, places=4)

        out_s, _ = apply_streaming_soft_knee_limiter(hot, mode="auto")
        self.assertLessEqual(float(np.max(np.abs(out_s))), ceiling + 1e-5)
        # Quiet sample below knee threshold stays untouched (transparent)
        np.testing.assert_allclose(out_s[0], hot[0], atol=1e-6)

        out_h, gain_h = apply_uniform_peak_guard(hot, mode="hard_clip")
        self.assertEqual(gain_h, 0.0)
        self.assertAlmostEqual(float(np.max(np.abs(out_h))), 1.0, places=6)

    def test_metadata_and_cover_art_preservation_flac_and_wav(self) -> None:
        import soundfile as sf
        from mutagen.flac import FLAC, Picture
        from mutagen.wave import WAVE

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = tdp / "src.flac"
            sf.write(str(src), _make_sine(48_000, 0.2), 48_000, subtype="PCM_16")

            f_src = FLAC(str(src))
            f_src["title"] = ["Midnight Test"]
            f_src["artist"] = ["Sony Study"]
            f_src["album"] = ["Hi-Res Verification"]
            pic = Picture()
            pic.type = 3
            pic.mime = "image/png"
            pic.data = b"\x89PNG\r\n\x1a\nFAKE_COVER_BYTES"
            f_src.add_picture(pic)
            f_src.save()

            dst_flac = tdp / "dst.flac"
            with AtomicAudioWriter(dst_flac, 192_000, "flac_24") as w:
                w.write(_make_sine(192_000, 0.2))
                w.commit()
            self.assertTrue(copy_audio_metadata(src, dst_flac, output_rate=192_000))

            f_dst = FLAC(str(dst_flac))
            self.assertEqual(f_dst["title"], ["Midnight Test"])
            self.assertEqual(f_dst["artist"], ["Sony Study"])
            self.assertEqual(len(f_dst.pictures), 1)
            self.assertEqual(f_dst.pictures[0].data, b"\x89PNG\r\n\x1a\nFAKE_COVER_BYTES")
            self.assertIn("DSEE Ultimate", f_dst["encoder"][0])

            dst_flac32 = tdp / "dst32.flac"
            with AtomicAudioWriter(dst_flac32, 192_000, "flac_32") as w:
                w.write(_make_sine(192_000, 0.2))
                w.commit()
            self.assertTrue(copy_audio_metadata(src, dst_flac32, output_rate=192_000))
            f32 = FLAC(str(dst_flac32))
            self.assertEqual(f32.info.bits_per_sample, 32)
            self.assertEqual(f32.info.sample_rate, 192_000)
            self.assertEqual(f32["title"], ["Midnight Test"])
            self.assertEqual(len(f32.pictures), 1)

            dst_wav = tdp / "dst.wav"
            with AtomicAudioWriter(dst_wav, 192_000, "wav_32") as w:
                w.write(_make_sine(192_000, 0.2))
                w.commit()
            self.assertTrue(copy_audio_metadata(src, dst_wav, output_rate=192_000))
            w_dst = WAVE(str(dst_wav))
            self.assertEqual(str(w_dst.tags["TIT2"]), "Midnight Test")
            self.assertEqual(len(w_dst.tags.getall("APIC")), 1)


class TestBatchProcessorAndStreaming(unittest.TestCase):
    @unittest.skipUnless((VENDOR_DIR / "dsx_param_file.bin").is_file(), "Local Sony weights not present")
    def test_direct_and_chunked_streaming_batch_with_sidecars_and_spectrogram(self) -> None:
        import soundfile as sf

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            album_dir = tdp / "MyAlbum"
            album_dir.mkdir()
            in_flac = album_dir / "01_test.flac"
            sf.write(str(in_flac), _make_sine(44_100, 1.5, freq=8000.0, amp=0.35), 44_100, subtype="PCM_16")
            (album_dir / "cover.jpg").write_bytes(b"FAKEJPEG")
            (album_dir / "01_test.lrc").write_text("[00:00.00]Hello", encoding="utf-8")

            # Also add a 96 kHz Hi-Res file that should be auto-skipped
            hi_flac = album_dir / "02_hires.flac"
            sf.write(str(hi_flac), _make_sine(96_000, 0.3, freq=4000.0, amp=0.3), 96_000, subtype="PCM_24")

            out_root = tdp / "OutRoot"
            discovered = discover_audio_files([album_dir])
            self.assertEqual(len(discovered), 2)

            cache = PipelineCache()
            # 1. Direct processing + mirror dir + sidecars + Hi-Res skip
            settings = BatchSettings(
                weights_dir=VENDOR_DIR,
                backend="auto",
                output_rate=96_000,
                output_format="flac_24",
                output_mode="mirror_dir",
                output_dir=out_root,
                copy_sidecars=True,
                skip_hires=True,
                conflict_policy="skip",
            )
            tr1 = TrackItem(track_id=1, input_path=in_flac, root_dir=album_dir)
            tr2 = TrackItem(track_id=2, input_path=hi_flac, root_dir=album_dir)

            res1 = process_single_track(tr1, settings, cache)
            self.assertEqual(res1.status, "done", res1.message)
            self.assertIsNotNone(res1.output_path)
            self.assertTrue(res1.output_path.is_file())
            self.assertTrue((res1.output_path.parent / "cover.jpg").is_file())
            self.assertTrue((res1.output_path.parent / "01_test.lrc").is_file())
            out_info = probe_audio_file(res1.output_path)
            self.assertEqual(out_info.sample_rate, 96_000)

            res2 = process_single_track(tr2, settings, cache)
            self.assertEqual(res2.status, "skipped")

            # 2. Conflict policy = skip on second run
            tr1_again = TrackItem(track_id=3, input_path=in_flac, root_dir=album_dir)
            res1_skip = process_single_track(tr1_again, settings, cache)
            self.assertEqual(res1_skip.status, "skipped")

            # 3. Force chunked streaming path (stream_threshold_sec=0.2, chunk_sec=0.6)
            stream_settings = BatchSettings(
                weights_dir=VENDOR_DIR,
                backend="auto",
                output_rate=96_000,
                output_format="wav_32",
                output_mode="alongside",
                filename_suffix="_STREAM",
                conflict_policy="overwrite",
                stream_threshold_sec=0.2,
                chunk_sec=0.6,
            )
            tr_stream = TrackItem(track_id=4, input_path=in_flac, root_dir=None)
            res_stream = process_single_track(tr_stream, stream_settings, cache)
            self.assertEqual(res_stream.status, "done", res_stream.message)
            self.assertIn("stream", res_stream.message)
            self.assertTrue(res_stream.output_path.is_file())
            s_info = probe_audio_file(res_stream.output_path)
            self.assertEqual(s_info.sample_rate, 96_000)
            self.assertAlmostEqual(s_info.duration_sec, 1.5, delta=0.05)

            # 4. Before/After spectrogram & PSD comparison
            comp = compute_spectrogram_comparison(in_flac, res1.output_path, max_sec=1.5)
            self.assertEqual(comp.out_sr, 96_000)
            self.assertGreater(float(np.max(comp.out_psd_freqs_khz)), 47.0)
            self.assertIn("24–30 kHz", comp.band_stats)


class TestHeadlessPySide6Gui(unittest.TestCase):
    def test_main_window_and_dialogs_smoke(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        from dsee_cleanroom.gui.main_window import DseeMainWindow
        from dsee_cleanroom.gui.weights_dialog import WeightsSyncDialog

        app = QApplication.instance() or QApplication([])
        win = DseeMainWindow()
        self.assertIn("DSEE Ultimate", win.windowTitle())

        # Language & theme toggles
        self.assertNotIn("工作室", win.windowTitle())
        win._toggle_lang()  # EN
        self.assertEqual(win.lang, "en")
        win._toggle_theme()
        win._toggle_lang()  # zh_TW
        self.assertEqual(win.lang, "zh_TW")

        # Preset switching
        win.preset_seg.set_current_data("balanced_96_flac")
        win._on_preset_selected("balanced_96_flac")
        self.assertEqual(win.current_settings().output_rate, 96_000)

        # Sync dialog instantiation
        dlg = WeightsSyncDialog(win.tr_i18n, default_dest=Path("vendor"), parent=win)
        self.assertTrue(dlg.ignore_env_switch.isChecked())
        dlg.mode_seg.set_current_data("pat")
        dlg._on_mode_changed()
        self.assertFalse(dlg.ignore_row_widget.isVisible())
        dlg.close()
        win.close()
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
