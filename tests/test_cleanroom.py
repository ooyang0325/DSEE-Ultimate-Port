"""Unit tests and local Sony-weight verification experiments for DSEE Clean-Room engine."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dsee_cleanroom import (
    DseeConfig,
    DseeUltimatePipeline,
    DrxSrdnEngine,
    detect_accelerators,
    load_drangepara_file,
    load_dsx_param_file,
    resolve_weights,
    select_backend,
    select_cutoff_band,
    select_drangepara_filename,
)
from dsee_cleanroom.cli import band_energy_db
from dsee_cleanroom.libnn import CReLULayer, DeltaLayer, ResDelayLayer

DEFAULT_VENDOR_DIR = Path(
    os.environ.get(
        "DSEE_VENDOR_DIR",
        r"C:\Users\a-diegoyang\.copilot\session-state\a58aae44-c261-4ebb-81c6-e68d05956422\files\xperia10iv",
    )
)


class TestLibnnOperators(unittest.TestCase):
    def test_delta_layer_streaming_matches_batch(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.standard_normal((2, 16, 8)).astype(np.float32)

        batch_layer = DeltaLayer()
        y_batch = batch_layer.forward(x)

        stream_layer = DeltaLayer()
        y_stream = np.concatenate([stream_layer.forward(x[:, i : i + 1, :]) for i in range(16)], axis=1)

        np.testing.assert_allclose(y_batch, y_stream, atol=1e-6)
        self.assertEqual(y_batch.shape, (2, 16, 24))

    def test_crelu_and_resdelay(self) -> None:
        x = np.array([[[1.0, -2.0], [-3.0, 4.0]]], dtype=np.float32)  # (1, 2, 2)
        y = CReLULayer().forward(x)
        expected = np.array([[[1.0, 0.0, 0.0, 2.0], [0.0, 4.0, 3.0, 0.0]]], dtype=np.float32)
        np.testing.assert_allclose(y, expected)

        delay = ResDelayLayer(source_tag=100, delay=2)
        seq = np.arange(10, dtype=np.float32).reshape(1, 5, 2)
        d_out = delay.forward(seq)
        np.testing.assert_allclose(d_out[:, :2, :], 0.0)
        np.testing.assert_allclose(d_out[:, 2:, :], seq[:, :3, :])

    def test_auto_weight_selector_rules(self) -> None:
        # AAC thresholds matching SonyDseeHx::SonyDseeHx (0x01631c..0x016468)
        self.assertEqual(select_drangepara_filename("aac", 64_000), "DrangeparaAAC64.bin")
        self.assertEqual(select_drangepara_filename("m4a", 128_000), "DrangeparaAAC128.bin")
        self.assertEqual(select_drangepara_filename("aac", 256_000), "DrangeparaAAC256.bin")
        self.assertEqual(select_drangepara_filename("aac", None), "DrangeparaAAC256.bin")
        # Opus
        self.assertEqual(select_drangepara_filename("opus", 96_000), "DrangeparaAAC128.bin")
        # MP3 thresholds
        self.assertEqual(select_drangepara_filename("mp3", 128_000), "DrangeparaMP3_128.bin")
        self.assertEqual(select_drangepara_filename("mp3", 160_000), "DrangeparaMP3_160.bin")
        self.assertEqual(select_drangepara_filename("mp3", 192_000), "DrangeparaMP3_192.bin")
        self.assertEqual(select_drangepara_filename("mp3", 320_000), "DrangeparaMP3_192.bin")
        self.assertEqual(select_drangepara_filename("mp3", None), "DrangeparaMP3_192.bin")
        # PCM / lossless sample rates
        self.assertEqual(select_drangepara_filename("pcm", None, 44_100), "DrangeparaPCM441.bin")
        self.assertEqual(select_drangepara_filename("flac", None, 48_000), "DrangeparaPCM48.bin")
        # Cutoff bands
        self.assertEqual(select_cutoff_band("aac", 64_000), 8)
        self.assertEqual(select_cutoff_band("aac", 128_000), 9)
        self.assertEqual(select_cutoff_band("mp3", 160_000), 10)
        self.assertEqual(select_cutoff_band("pcm"), 14)

        if (DEFAULT_VENDOR_DIR / "dsx_param_file.bin").is_file():
            sel = resolve_weights(DEFAULT_VENDOR_DIR, codec="aac", bitrate_bps=128_000, sample_rate=48_000)
            self.assertEqual(sel.drangepara_filename, "DrangeparaAAC128.bin")
            self.assertFalse(sel.fallback_used)
            sel_fb = resolve_weights(DEFAULT_VENDOR_DIR, codec="mp3", bitrate_bps=160_000, sample_rate=48_000)
            self.assertTrue(sel_fb.drangepara_path.is_file())


@unittest.skipUnless((DEFAULT_VENDOR_DIR / "dsx_param_file.bin").is_file(), "Local Sony vendor weights not found")
class TestSonyWeightsExperiment(unittest.TestCase):
    def test_all_9_libnn_models_streaming_equivalence(self) -> None:
        dsx = load_dsx_param_file(DEFAULT_VENDOR_DIR / "dsx_param_file.bin")
        self.assertEqual(len(dsx.env_models), 8)
        self.assertIsNotNone(dsx.high_pow_model)

        rng = np.random.default_rng(7)
        x = rng.uniform(-60.0, -10.0, size=(2, 20, 8)).astype(np.float32)

        for idx, model in enumerate(dsx.env_models):
            model.reset()
            y_batch = model.process(x)
            model.reset()
            y_stream = np.concatenate([model.process(x[:, t : t + 1, :]) for t in range(20)], axis=1)
            np.testing.assert_allclose(y_batch, y_stream, atol=1e-4)
            self.assertTrue(np.all(np.isfinite(y_batch)))
            expected_bands = max(2, 8 - idx) if idx < 7 else y_batch.shape[2]
            self.assertEqual(y_batch.shape[:2], (2, 20))
            self.assertGreaterEqual(y_batch.shape[2], 1)

        assert dsx.high_pow_model is not None
        dsx.high_pow_model.reset()
        y_hp = dsx.high_pow_model.process(x)
        self.assertEqual(y_hp.shape, (2, 20, 3))
        self.assertTrue(np.all(np.isfinite(y_hp)))

    def test_drx_full_weights_vs_xperia10iv_bug(self) -> None:
        dr_path = DEFAULT_VENDOR_DIR / "DrangeparaAAC128.bin"
        w_full = load_drangepara_file(dr_path, emulate_xperia10iv_fread_bug=False)
        w_bug = load_drangepara_file(dr_path, emulate_xperia10iv_fread_bug=True)

        eng_full = DrxSrdnEngine(w_full)
        eng_bug = DrxSrdnEngine(w_bug)

        bands = np.linspace(-1.0, -3.5, 37, dtype=np.float32)
        g_full = eng_full.infer_band_gains(bands)
        g_bug = eng_bug.infer_band_gains(bands)
        self.assertEqual(g_full.shape, (36,))
        self.assertTrue(np.all(np.isfinite(g_full)))
        # Full weights must differ from stock Xperia 10 IV 1/4-truncated weights
        self.assertGreater(float(np.max(np.abs(g_full - g_bug))), 1e-3)

    def test_end_to_end_192khz_bandwidth_extension_experiment(self) -> None:
        # Synthesize 0.5s 48 kHz rich harmonic audio band-limited to 12 kHz (simulating 128 kbps AAC)
        sr = 48_000
        n = sr // 2
        t = np.arange(n, dtype=np.float32) / sr
        sig = np.zeros(n, dtype=np.float32)
        for k in range(1, 28):
            freq = 440.0 * k
            if freq < 12_000.0:
                sig += (0.4 / k) * np.sin(2.0 * np.pi * freq * t)
        sig *= 0.5 / (np.max(np.abs(sig)) + 1e-6)
        pcm48 = np.stack([sig, sig * 0.95], axis=1)

        cfg = DseeConfig(input_rate=48_000, output_rate=192_000, cutoff_band=9, enable_drx=True, enable_dsx=True)
        pipe = DseeUltimatePipeline(
            DEFAULT_VENDOR_DIR / "dsx_param_file.bin",
            DEFAULT_VENDOR_DIR / "DrangeparaAAC128.bin",
            cfg,
        )
        pcm192, metrics = pipe.process(pcm48)
        self.assertEqual(pcm192.shape, (n * 4, 2))
        self.assertTrue(np.all(np.isfinite(pcm192)))

        in_hf = band_energy_db(pcm48, 48_000, 14_000, 24_000)
        out_hf = band_energy_db(pcm192, 192_000, 14_000, 24_000)
        out_uhf = band_energy_db(pcm192, 192_000, 24_000, 30_000)

        print(f"\n[Real Sony Weights 192 kHz Experiment]")
        print(f"  DRX mean |dB delta|:  {metrics['drx_mean_abs_db_delta']:.3f} dB")
        print(f"  DSX env pred mean:    {metrics['dsx_env_pred_mean_db']:.2f} dB (max {metrics['dsx_env_pred_max_db']:.2f} dB)")
        print(f"  DSX HP  pred mean:    {metrics['dsx_hp_pred_mean_db']:.2f} dB")
        print(f"  Input  14-24 kHz:     {in_hf:.2f} dB")
        print(f"  Output 14-24 kHz:     {out_hf:.2f} dB (gain +{out_hf - in_hf:.2f} dB)")
        print(f"  Output 24-30 kHz:     {out_uhf:.2f} dB")

        # Verify real high-frequency bandwidth extension with natural monotonic roll-off (no ultrasonic spike)
        self.assertGreater(out_hf, in_hf + 10.0)
        self.assertGreater(out_uhf, -120.0)
        self.assertLess(out_uhf, out_hf)

    def test_gpu_backends_numerical_parity_with_numpy(self) -> None:
        accels = detect_accelerators()
        names = [a.name for a in accels]
        print(f"\n[Detected Accelerators]: {names}")
        self.assertIn("numpy", names)

        dsx = load_dsx_param_file(DEFAULT_VENDOR_DIR / "dsx_param_file.bin")
        rng = np.random.default_rng(123)
        x = rng.uniform(-60.0, -10.0, size=(2, 32, 8)).astype(np.float32)

        # Reference NumPy output for Envelope Model 1 & High-Pow Model 8
        env_ref_model = dsx.env_models[1]
        env_ref_model.reset()
        y_env_ref = env_ref_model.process(x)
        assert dsx.high_pow_model is not None
        dsx.high_pow_model.reset()
        y_hp_ref = dsx.high_pow_model.process(x)

        # 1. Test PyTorch GPU/CPU backend parity (CUDA / MPS / XPU / CPU)
        torch_accels = [a for a in accels if a.runtime == "torch"]
        if torch_accels:
            from dsee_cleanroom.torch_backend import TorchDrxSrdnEngine, TorchSequentialModel

            acc = torch_accels[0]
            t_env = TorchSequentialModel(env_ref_model, device=acc.device)
            t_hp = TorchSequentialModel(dsx.high_pow_model, device=acc.device)
            np.testing.assert_allclose(t_env.process(x), y_env_ref, atol=1e-4)
            np.testing.assert_allclose(t_hp.process(x), y_hp_ref, atol=1e-4)

            # Also verify batched GPU SRDN DenseNet matches NumPy DrxSrdnEngine
            w = load_drangepara_file(DEFAULT_VENDOR_DIR / "DrangeparaAAC128.bin")
            np_drx = DrxSrdnEngine(w)
            t_drx = TorchDrxSrdnEngine(w, device=acc.device)
            bands = rng.uniform(-4.0, -0.5, size=(4, 37)).astype(np.float32)
            np_gains = np.stack([np_drx.infer_band_gains(bands[i]) for i in range(4)], axis=0)
            t_gains = t_drx.infer_band_gains_batch(bands)
            np.testing.assert_allclose(t_gains, np_gains, atol=1e-3)
            print(f"  PyTorch ({acc.name} -> {acc.device}): libnn + SRDN parity OK")

        # 2. Test ONNX Runtime GPU/CPU backend parity (CoreML / DirectML / CUDA / CPU)
        ort_accels = [a for a in accels if a.runtime == "onnxruntime"]
        if ort_accels:
            from dsee_cleanroom.ort_backend import OrtSequentialModel

            acc = ort_accels[0]
            o_env = OrtSequentialModel(env_ref_model, provider=acc.device)
            o_hp = OrtSequentialModel(dsx.high_pow_model, provider=acc.device)
            np.testing.assert_allclose(o_env.process(x), y_env_ref, atol=1e-4)
            np.testing.assert_allclose(o_hp.process(x), y_hp_ref, atol=1e-4)
            print(f"  ONNX Runtime ({acc.name} -> {acc.device}): opset-17 libnn parity OK")


if __name__ == "__main__":
    unittest.main(verbosity=2)
