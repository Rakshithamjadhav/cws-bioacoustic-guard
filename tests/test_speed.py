"""Run-pipeline speed-ups: SHA-256 keyed result cache, shared BirdNET Analyzer, soxr_hq pinning, screen-optimised figures."""
import copy, os, sys, tempfile, time, types, unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import numpy as np
import pandas as pd
from cws import bird, pipeline, synth
from cws.audio_io import Audio
from cws.queue_store import QueueStore


class CountingBird:
    """A stand-in classifier that returns one deterministic detection per window and counts how often it is asked."""
    name, can_identify = "counting", True

    def __init__(self, delay=0.0):
        self.calls, self.delay = 0, delay

    def predict(self, seg, sr, *, lat=None, lon=None, date=None, min_conf=0.25, **kw):
        self.calls += 1
        time.sleep(self.delay)
        return pd.DataFrame([dict(start_s=0.5, end_s=2.5, species="Ficedula nigrorufa", common_name="Black-and-orange Flycatcher", confidence=0.8)])[bird.COLUMNS]


class Base(unittest.TestCase):
    def setUp(self):
        pipeline.clear_cache()
        self.tmp = tempfile.TemporaryDirectory()
        self.store = QueueStore(Path(self.tmp.name) / "q.csv")
        self.audio = Audio(synth.make_bird_sample(duration_s=20.0), 32_000)
        self.be = CountingBird()

    def tearDown(self):
        self.tmp.cleanup()

    def run_it(self, audio=None, **kw):
        kw.setdefault("bird_backend", self.be)
        return pipeline.run_pipeline(audio or self.audio, "field_clip.wav", "bird", self.store, **kw)


class ResultCache(Base):
    def test_identical_run_is_a_cache_hit_with_identical_results(self):
        a = self.run_it()
        n = self.be.calls
        self.assertGreater(n, 0)
        self.assertFalse(a.cache_hit)
        b = self.run_it()
        self.assertTrue(b.cache_hit)
        self.assertEqual(self.be.calls, n)                                         # BirdNET was not asked again
        pd.testing.assert_frame_equal(a.detections, b.detections)                  # exact, full-precision equality
        pd.testing.assert_frame_equal(a.queue.drop(columns=["audio_path"]), b.queue.drop(columns=["audio_path"]))
        self.assertEqual(a.gate.summary, b.gate.summary)
        self.assertEqual(pipeline.cache_info()["hits"], 1)

    def test_every_setting_that_changes_the_answer_is_part_of_the_key(self):
        self.run_it()
        n = self.be.calls
        for kw in (dict(min_conf=0.5), dict(use_gate=False), dict(lat=13.0, lon=77.6), dict(restrict_to_list=True)):
            r = self.run_it(**kw)
            self.assertFalse(r.cache_hit, kw)
        self.assertGreater(self.be.calls, n)
        self.assertFalse(self.run_it(bird_backend=CountingBird()).cache_hit)       # another classifier instance never reuses these results
        te = Audio(self.audio.samples, 32_000, time_expansion=10)
        self.assertFalse(self.run_it(audio=te).cache_hit)                          # nor another time-expansion factor

    def test_new_audio_runs_full_inference(self):
        self.run_it()
        other = Audio(synth.make_bird_sample(duration_s=20.0, seed=99), 32_000)
        n = self.be.calls
        r = self.run_it(audio=other)
        self.assertFalse(r.cache_hit)
        self.assertGreater(self.be.calls, n)
        flipped = self.audio.samples.copy(); flipped[1000] += 1e-3                  # a single changed sample is a different file
        self.assertFalse(self.run_it(audio=Audio(flipped, 32_000)).cache_hit)

    def test_side_effects_still_happen_on_a_hit(self):
        self.run_it()
        with mock.patch.object(self.store, "log_run") as log, mock.patch.object(self.store, "ingest") as ing:
            r = self.run_it()
        self.assertTrue(r.cache_hit)
        self.assertEqual(log.call_count, 1)                                         # the run is still logged
        self.assertEqual(ing.call_count, 1)                                         # and the queue still receives the detections

    def test_callers_cannot_poison_the_cache(self):
        a = self.run_it()
        a.detections.loc[:, "species"] = "tampered"
        a.gate.clips.clear()
        b = self.run_it()
        self.assertTrue(b.cache_hit)
        self.assertNotIn("tampered", set(b.detections.species))
        self.assertTrue(len(b.gate.clips) > 0)

    def test_second_run_is_fast_even_if_inference_is_slow(self):
        self.be = CountingBird(delay=0.1)
        t0 = time.time(); self.run_it(); first = time.time() - t0
        t0 = time.time(); self.run_it(); second = time.time() - t0
        self.assertGreater(first, 0.9 * 0.1 * self.be.calls)                       # the first run paid for every window
        self.assertLess(second, first / 3)

    def test_kill_switch_and_lru_bound(self):
        with mock.patch.dict(os.environ, {"CWS_RESULT_CACHE": "0"}):
            self.run_it(); self.assertFalse(self.run_it().cache_hit)
        pipeline.clear_cache()
        for seed in range(pipeline._CACHE_MAX + 3):
            self.run_it(audio=Audio(synth.make_bird_sample(duration_s=8.0, seed=100 + seed), 32_000))
        self.assertLessEqual(pipeline.cache_info()["size"], pipeline._CACHE_MAX)

    def test_bat_mode_is_cached_too(self):
        bat = Audio(synth.make_bat_mix(duration_s=12.0), 192_000)
        a = pipeline.run_pipeline(bat, "bats.wav", "bat", self.store)
        b = pipeline.run_pipeline(bat, "bats.wav", "bat", self.store)
        self.assertFalse(a.cache_hit); self.assertTrue(b.cache_hit)
        pd.testing.assert_frame_equal(a.pulses, b.pulses)
        pd.testing.assert_frame_equal(a.detections, b.detections)

    def test_constants_untouched(self):
        self.assertEqual((pipeline.WINDOW_S, pipeline.OVERLAP), (5.0, 0.5))


class SharedAnalyzer(unittest.TestCase):
    def test_one_analyzer_per_class_and_failures_are_not_cached(self):
        made = []
        class A:
            def __init__(self): made.append(1)
        self.assertIs(bird.shared_analyzer(A), bird.shared_analyzer(A))
        self.assertEqual(len(made), 1)
        class B:
            n = 0
            def __init__(self):
                B.n += 1
                if B.n == 1:
                    raise OSError("offline")
        with self.assertRaises(OSError):
            bird.shared_analyzer(B)
        self.assertIsInstance(bird.shared_analyzer(B), B)                           # retried, then cached


class SoxrAndFigures(unittest.TestCase):
    def test_audio_loader_pins_soxr_hq(self):
        src = (ROOT / "cws" / "audio_io.py").read_text()
        self.assertIn('librosa.load(str(src), sr=None, mono=True, res_type="soxr_hq")', src)
        self.assertNotIn("kaiser", src)

    def test_birdnet_resampling_is_soxr_hq_by_default_and_can_be_switched_off(self):
        seen = {}
        fake = types.SimpleNamespace(resample=lambda x, a, b, quality: (seen.update(args=(a, b, quality)) or np.zeros(int(len(x) * b / a), np.float32)))
        wrote = {}
        def fake_write(path, rate, data):
            wrote["rate"] = rate
        pkg = types.ModuleType("birdnetlib"); pkg.Recording = lambda *a, **k: types.SimpleNamespace(analyze=lambda: None, detections=[])
        clip = np.random.default_rng(0).normal(0, 0.1, 32_000 * 4).astype(np.float32)
        be = bird.BirdNETBackend.__new__(bird.BirdNETBackend); be._analyzer = object()
        with mock.patch.dict(sys.modules, {"birdnetlib": pkg, "soxr": fake}), mock.patch.object(bird.wavfile, "write", fake_write):
            be.predict(clip, 32_000)
            self.assertEqual(wrote["rate"], 48_000)                                  # default: soxr_hq to 48 kHz
            self.assertEqual(seen["args"], (32_000, 48_000, "HQ"))
            with mock.patch.dict(os.environ, {"CWS_BIRDNET_RESAMPLE": "off"}):
                be.predict(clip, 32_000)
            self.assertEqual(wrote["rate"], 32_000)                                  # switched off: unchanged path

    def test_figures_are_120_dpi_and_leave_the_pyplot_registry(self):
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from cws import viz
        from cws.preprocess import gate_recording
        x = synth.make_bat_mix(duration_s=10.0)
        gate = gate_recording(x, 192_000, mode="bat")
        before = set(plt.get_fignums())
        fig = viz.before_after_figure(x, 192_000, gate, "bat")
        pulses = pd.DataFrame(dict(call_type=["CF", "FM"], t_start_s=[1.0, 2.0], fmaxe_khz=[80.0, 40.0]))
        fig2 = viz.pulse_figure(pulses)
        self.assertEqual(set(plt.get_fignums()), before)                            # closed straight after drawing
        self.assertEqual((viz.FIG_DPI, fig.dpi, fig2.dpi), (120, 120, 120))
        import io; buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=viz.FIG_DPI)   # a closed figure still renders
        self.assertGreater(len(buf.getvalue()), 1000)

    def test_app_renders_figures_as_png_images_at_120_dpi(self):
        import test_app_smoke as _T
        _T.AppSmoke.setUpClass.__func__(_T.AppSmoke)
        st = _T.run_app(press=["Run pipeline"])
        self.assertFalse(st.pyplot.called)                                       # no savefig kwargs through st.pyplot (deprecated)
        self.assertTrue(st.image.called)
        pngs = [c for c in st.image.call_args_list if c.args and isinstance(c.args[0], (bytes, bytearray))]
        self.assertGreaterEqual(len(pngs), 1)                                    # the before/after spectrogram
        for c in pngs:
            self.assertTrue(bytes(c.args[0]).startswith(b"\x89PNG"))
            self.assertEqual(c.kwargs.get("width"), "stretch")                  # width="stretch", not the deprecated use_container_width


if __name__ == "__main__":
    unittest.main(verbosity=2)
