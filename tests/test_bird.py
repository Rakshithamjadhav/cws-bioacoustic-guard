import os, sys, tempfile, types, unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cws import bird
from cws.synth import forest_noise, add_bird_note


def synth_species(kind, seed, dur=20.0, sr=32000):
    """Two fake 'species' with different song structure over the same rain/wind/drone background."""
    rng = np.random.default_rng(seed)
    x = forest_noise(dur, sr, rng, rain=0.02, wind=0.05, drone_hz=3800)
    for t0 in np.arange(1.0, dur - 1, 2.5):
        if kind == "A":                       # low whistle with slow vibrato
            add_bird_note(x, sr, t0, f0=2500, dur_s=0.5, amp=0.25, vibrato_hz=8, depth_hz=200)
        else:                                 # high, fast trill
            add_bird_note(x, sr, t0, f0=6500, dur_s=0.3, amp=0.25, vibrato_hz=40, depth_hz=700)
    return x.astype(np.float32), sr


class TestMerge(unittest.TestCase):
    def test_merge_same_species_only(self):
        df = pd.DataFrame(dict(start_s=[0, 2, 3, 20, 1], end_s=[3, 5, 6, 23, 4], species=["A", "A", "A", "A", "B"],
                               common_name="", confidence=[0.3, 0.6, 0.4, 0.5, 0.9]))
        m = bird.merge_detections(df, gap_s=1.0).set_index(["species", "start_s"])
        self.assertEqual(len(m), 3)                                   # A 0-6, A 20-23, B 1-4
        self.assertEqual(m.loc[("A", 0), "end_s"], 6)
        self.assertEqual(m.loc[("A", 0), "confidence"], 0.6)
        self.assertEqual(m.loc[("A", 0), "n_windows"], 3)
        self.assertEqual(len(bird.merge_detections(bird.empty_detections())), 0)


class TestBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        items = []
        for kind, name in (("A", "Ficedula nigrorufa"), ("B", "Myophonus horsfieldii")):
            for seed in range(3):
                x, sr = synth_species(kind, seed)
                p = cls.tmp / f"{kind}{seed}.wav"
                wavfile.write(p, sr, (x * 32767).astype(np.int16))
                items.append((str(p), name))
        cls.model_path = cls.tmp / "m.joblib"
        cls.info = bird.train_baseline(items, cls.model_path)

    def test_trained_classes(self):
        self.assertEqual(self.info["classes"], ["Ficedula nigrorufa", "Myophonus horsfieldii"])
        self.assertGreater(self.info["windows"], 10)

    def test_predicts_held_out_recordings(self):
        be = bird.BaselineBackend(self.model_path)
        for kind, truth, other in (("A", "Ficedula nigrorufa", "Myophonus horsfieldii"),
                                   ("B", "Myophonus horsfieldii", "Ficedula nigrorufa")):
            x, sr = synth_species(kind, seed=99)
            d = be.predict(x, sr, min_conf=0.5)
            self.assertGreater(len(d), 0)
            self.assertGreater((d.species == truth).sum(), (d.species == other).sum())
            self.assertEqual(set(d.columns), set(bird.COLUMNS))

    def test_background_gets_no_detection(self):
        be = bird.BaselineBackend(self.model_path)
        x = forest_noise(15, 32000, np.random.default_rng(5), rain=0.02, wind=0.05, drone_hz=3800)
        self.assertEqual(len(be.predict(x, 32000, min_conf=0.5)), 0)

    def test_get_backend_falls_back_to_baseline_then_none(self):
        b, msg = bird.get_backend(baseline_path=self.model_path)       # birdnetlib not installed here
        self.assertIsInstance(b, bird.BaselineBackend)
        self.assertIn("Baseline", msg)
        b, msg = bird.get_backend(baseline_path=self.tmp / "missing.joblib", manifest_path=self.tmp / "none.csv",
                                  profiles_path=self.tmp / "none.json")
        self.assertIsInstance(b, bird.FeatureOnlyBackend)                # never None any more
        self.assertFalse(b.can_identify)
        self.assertIn("birdnetlib", msg)                                # tells the user what to install
        self.assertIn("fetch_xenocanto", msg)


class TestMatcher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        items = []
        for kind, name in (("A", "Ficedula nigrorufa"), ("B", "Myophonus horsfieldii")):
            for seed in range(3):
                x, sr = synth_species(kind, seed)
                p = cls.tmp / f"{kind}{seed}.wav"
                wavfile.write(p, sr, (x * 32767).astype(np.int16))
                items.append((str(p), name, ))
        cls.items = items
        cls.m = bird.AcousticMatcherBackend(bird.build_profiles(items))

    def test_identifies_known_species_and_rejects_noise(self):
        for kind, truth in (("A", "Ficedula nigrorufa"), ("B", "Myophonus horsfieldii")):
            d = self.m.predict(*synth_species(kind, 99))
            self.assertGreater(len(d), 0)
            self.assertEqual(set(d.species), {truth})
            self.assertGreater(d.confidence.min(), 0.6)
            self.assertIn("pitch", d.detail.iloc[0])
        noise = forest_noise(60, 32000, np.random.default_rng(7), rain=0.02, wind=0.05, drone_hz=3800, drops_per_s=5, drop_amp=0.3)
        self.assertEqual(len(self.m.predict(noise, 32000)), 0)            # rain, clicks and insect drone are not calls

    def test_novel_species_is_unidentified_not_mislabelled(self):
        x = forest_noise(20, 32000, np.random.default_rng(3), rain=0.02, wind=0.05, drone_hz=3800)
        for t0 in np.arange(1.0, 19, 2.5):
            add_bird_note(x, 32000, t0, f0=9500, dur_s=0.4, amp=0.25, vibrato_hz=15, depth_hz=300)
        d = self.m.predict(x, 32000)
        self.assertGreater(len(d), 0)
        self.assertEqual(set(d.species), {bird.UNIDENTIFIED})
        self.assertEqual(d.confidence.max(), 0.0)

    def test_feature_only_backend_reports_features_never_species(self):
        d = bird.FeatureOnlyBackend().predict(*synth_species("A", 5))
        self.assertGreater(len(d), 0)
        self.assertEqual(set(d.species), {bird.UNIDENTIFIED})
        self.assertRegex(d.detail.iloc[0], r"pitch \d\.\d kHz")

    def test_profiles_are_built_automatically_from_the_step1_manifest_and_cached(self):
        man = self.tmp / "dataset_manifest.csv"
        pd.DataFrame([dict(scientific_name=n, local_path=p, group="birds") for p, n in self.items]).to_csv(man, index=False)
        prof = self.tmp / "profiles.json"
        b, msg = bird.get_backend(baseline_path=self.tmp / "no.joblib", manifest_path=man, profiles_path=prof)
        self.assertIsInstance(b, bird.AcousticMatcherBackend)
        self.assertTrue(b.can_identify)
        self.assertTrue(prof.exists())
        self.assertIn("2 species", msg)
        m1 = prof.stat().st_mtime_ns
        b2, _ = bird.get_backend(baseline_path=self.tmp / "no.joblib", manifest_path=man, profiles_path=prof)
        self.assertEqual(prof.stat().st_mtime_ns, m1)                      # second start reuses the cache

    def test_undecodable_reference_audio_degrades_to_feature_only(self):
        man = self.tmp / "bad_manifest.csv"
        bad = self.tmp / "broken.mp3"
        bad.write_bytes(b"not audio" * 200)
        pd.DataFrame([dict(scientific_name="Ficedula nigrorufa", local_path=str(bad), group="birds")]).to_csv(man, index=False)
        b, msg = bird.get_backend(baseline_path=self.tmp / "no.joblib", manifest_path=man, profiles_path=self.tmp / "p2.json")
        self.assertIsInstance(b, bird.FeatureOnlyBackend)


class TestBirdNETAdapter(unittest.TestCase):
    """Adapter wiring against a stand-in for birdnetlib (NOT a test of BirdNET itself)."""
    def setUp(self):
        calls = self.calls = {}
        pkg, an = types.ModuleType("birdnetlib"), types.ModuleType("birdnetlib.analyzer")

        class Analyzer: pass

        class Recording:
            def __init__(s, analyzer, path, **kw):
                calls["kw"], calls["exists"] = kw, os.path.exists(path)
                calls["sr"], calls["n"] = wavfile.read(path)[0], len(wavfile.read(path)[1])
                s.detections = [dict(common_name="Nilgiri Laughingthrush", scientific_name="Trochalopteron cachinnans",
                                     start_time=0.0, end_time=3.0, confidence=0.81, label="x")]
            def analyze(s): pass

        pkg.Recording, an.Analyzer = Recording, Analyzer
        sys.modules["birdnetlib"], sys.modules["birdnetlib.analyzer"] = pkg, an

    def tearDown(self):
        sys.modules.pop("birdnetlib", None); sys.modules.pop("birdnetlib.analyzer", None)

    def test_adapter(self):
        be = bird.BirdNETBackend()
        d = be.predict(np.random.randn(32000).astype(np.float32) * 0.1, 32000, lat=11.4, lon=76.7,
                       date=__import__("datetime").date(2026, 12, 1), min_conf=0.3)
        self.assertEqual(d.iloc[0].species, "Montecincla cachinnans")    # synonym mapped to canonical config name
        self.assertAlmostEqual(d.iloc[0].confidence, 0.81)
        self.assertTrue(self.calls["exists"])
        self.assertGreaterEqual(self.calls["n"], 3 * 32000)             # padded to BirdNET's 3 s minimum
        self.assertEqual(self.calls["kw"]["lat"], 11.4)
        self.assertEqual(self.calls["kw"]["min_conf"], 0.10)            # BirdNET is asked for weak candidates; our threshold (0.3) is applied after
        self.assertEqual(self.calls["kw"]["overlap"], 2.5)              # a 3 s chunk every 0.5 s
        self.assertEqual(self.calls["kw"]["week_48"], -1)

    def test_model_load_failure_is_graceful(self):
        sys.modules["birdnetlib.analyzer"].Analyzer = type("A", (), {"__init__": lambda s: (_ for _ in ()).throw(OSError("offline"))})
        b, msg = bird.get_backend(baseline_path="/nonexistent.joblib", manifest_path="/nonexistent.csv", profiles_path="/nonexistent.json")
        self.assertIsInstance(b, bird.FeatureOnlyBackend)
        self.assertIn("offline", msg)                                   # the reason is still reported


if __name__ == "__main__":
    unittest.main(verbosity=2)
