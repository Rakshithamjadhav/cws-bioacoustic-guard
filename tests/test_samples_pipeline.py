import json, os, sys, tempfile, unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from generate_samples import generate_all
from cws import AudioConfigError, load_audio, gate_recording, analyze_bat_audio, QueueStore
from cws.pipeline import run_pipeline


class FakeBird:
    name = "Fake backend"

    def predict(self, samples, sr, *, lat=None, lon=None, date=None, min_conf=0.25):
        self.last = dict(lat=lat, lon=lon, n=len(samples))
        return pd.DataFrame([
            dict(start_s=0.0, end_s=3.0, species="Trochalopteron cachinnans", common_name="Nilgiri Laughingthrush", confidence=0.9),
            dict(start_s=2.0, end_s=5.0, species="Trochalopteron cachinnans", common_name="Nilgiri Laughingthrush", confidence=0.6),
            dict(start_s=0.0, end_s=3.0, species="Parus major", common_name="Great Tit", confidence=0.7)])


class TestSamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp())
        cls.manifest = {m["id"]: m for m in generate_all(cls.dir)}

    def test_three_files_with_documented_properties(self):
        self.assertEqual(set(self.manifest), {"bat_mix_1x", "bat_te_10x", "bird_forest_noisy"})
        self.assertEqual(self.manifest["bat_te_10x"]["effective_sr"], 192_000)
        for m in self.manifest.values():
            self.assertTrue((self.dir / m["file"]).exists())
            self.assertTrue(m["synthetic"])

    def test_gate_keeps_exactly_the_documented_windows(self):
        for m in self.manifest.values():
            a = load_audio(self.dir / m["file"], m["time_expansion"])
            g = gate_recording(a.samples, a.sr, mode=m["mode"])
            self.assertEqual(sorted(g.windows.window[g.windows.keep]), m["expected_windows_kept"], m["id"])

    def test_bat_mix_pulse_counts_and_frequencies(self):
        m = self.manifest["bat_mix_1x"]
        a = load_audio(self.dir / m["file"], 1)
        g = gate_recording(a.samples, a.sr, mode="bat")
        res = [analyze_bat_audio(c, a.sr) for _, c in g.clips]
        self.assertEqual([len(r) for r in res], [34, 30, 25])
        self.assertAlmostEqual(res[0].fmaxe_khz.median(), 80.0, delta=1.5)

    def test_time_expanded_file_needs_the_factor(self):
        m = self.manifest["bat_te_10x"]
        wrong = load_audio(self.dir / m["file"], 1)
        with self.assertRaises(AudioConfigError) as cm:
            gate_recording(wrong.samples, wrong.sr, mode="bat")
        self.assertIn("time-expansion", str(cm.exception))
        right = load_audio(self.dir / m["file"], 10)
        g = gate_recording(right.samples, right.sr, mode="bat")
        self.assertAlmostEqual(analyze_bat_audio(g.clips[0][1], right.sr).fmaxe_khz.median(), 85.0, delta=1.5)


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.store = QueueStore(tempfile.mkdtemp())
        d = Path(tempfile.mkdtemp())
        self.m = {m["id"]: m for m in generate_all(d)}
        self.dir = d

    def test_bat_priority_and_clips_are_saved_slowed(self):
        a = load_audio(self.dir / self.m["bat_mix_1x"]["file"])
        r = run_pipeline(a, "bat_mix.wav", "bat", self.store)
        self.assertEqual(set(r.queue.tier), {"AUTO_VERIFIED", "EXPERT_REVIEW"})
        self.assertNotIn("BACKGROUND", set(r.queue.tier))
        clip = r.queue[r.queue.tier == "EXPERT_REVIEW"].iloc[0]
        from scipy.io import wavfile
        sr, _ = wavfile.read(clip.audio_path)
        self.assertEqual(sr, 19200)                                   # 192 kHz clip written 10x slower
        self.assertIn("slower", clip.audio_note)

    def test_bird_branch_with_backend(self):
        a = load_audio(self.dir / self.m["bird_forest_noisy"]["file"])
        be = FakeBird()
        r = run_pipeline(a, "bird.wav", "bird", self.store, bird_backend=be, lat=11.4, lon=76.7)
        self.assertEqual(be.last["lat"], 11.4)
        self.assertEqual(r.backend_name, "Fake backend")
        sp = set(r.queue.species)
        self.assertEqual(sp, {"Montecincla cachinnans", "Parus major"})          # synonym canonicalised, merged per window
        nil = r.queue[r.queue.species == "Montecincla cachinnans"].iloc[0]
        self.assertEqual(nil.iucn_status, "NT")                                  # looked up from config
        self.assertEqual(r.queue[r.queue.species == "Parus major"].iloc[0].iucn_status, "NE")
        self.assertTrue(r.queue.start_s.max() > 20)                              # window offsets applied (bouts at 27 s, 46 s)
        r2 = run_pipeline(a, "bird.wav", "bird", QueueStore(tempfile.mkdtemp()), bird_backend=FakeBird(), restrict_to_list=True)
        self.assertEqual(set(r2.queue.species), {"Montecincla cachinnans"})      # starter-list filter

    def test_out_of_range_location_blocks_auto_verification(self):
        a = load_audio(self.dir / self.m["bat_mix_1x"]["file"])
        ooty = run_pipeline(a, "ooty.wav", "bat", QueueStore(tempfile.mkdtemp()), lat=11.41, lon=76.70)
        cf = ooty.queue[ooty.queue.species == "Rhinolophus rouxii"].iloc[0]
        self.assertEqual((cf.tier, bool(cf.out_of_range)), ("AUTO_VERIFIED", False))
        self.assertIn("Western Ghats", cf.range_note)
        blr = run_pipeline(a, "blr.wav", "bat", QueueStore(tempfile.mkdtemp()), lat=12.97, lon=77.59)
        cf = blr.queue[blr.queue.species == "Rhinolophus rouxii"].iloc[0]
        self.assertEqual((cf.tier, bool(cf.out_of_range)), ("EXPERT_REVIEW", True))      # same call, same confidence, different place
        self.assertIn("documented range", cf.reason)
        self.assertIn("Out-of-range", cf.range_note)

    def test_no_location_means_no_range_columns_and_no_warning(self):
        a = load_audio(self.dir / self.m["bat_mix_1x"]["file"])
        r = run_pipeline(a, "x.wav", "bat", self.store)
        self.assertNotIn("out_of_range", r.queue.columns)

    def test_feature_only_backend_queues_unidentified_calls_for_experts(self):
        from cws.bird import FeatureOnlyBackend
        a = load_audio(self.dir / self.m["bird_forest_noisy"]["file"])
        r = run_pipeline(a, "bird.wav", "bird", self.store, bird_backend=FeatureOnlyBackend())
        self.assertEqual(set(r.queue.species), {"Unidentified bird"})
        self.assertEqual(set(r.queue.tier), {"EXPERT_REVIEW"})
        self.assertEqual(len(r.queue), 3)                                            # the three synthetic song bouts
        self.assertIn("pitch", r.queue.detail.iloc[0])
        self.assertTrue(any("Unidentified bird" in n for n in r.notices))
        self.assertEqual(self.store.counts()["pending"], 3)

    def test_bird_without_backend_still_gates(self):
        a = load_audio(self.dir / self.m["bird_forest_noisy"]["file"])
        r = run_pipeline(a, "bird.wav", "bird", self.store, bird_backend=None)
        self.assertEqual(r.gate.summary["windows_kept"], 3)
        self.assertTrue(any("No bird classifier was supplied" in n for n in r.notices))
        self.assertEqual(len(r.queue), 0)


if __name__ == "__main__":
    unittest.main()
