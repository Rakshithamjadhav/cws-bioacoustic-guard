import os, sys, tempfile, unittest
from datetime import datetime, timedelta

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cws import (Audio, load_wav, suggest_mode, gate_recording, analyze_bat_audio, match_species,
                 TriageConfig, triage, Detection, haversine_m, assess_movement, find_movement_pairs)
from cws.bat import summarize_pulses
from cws.synth import make_bat_recording, make_bird_recording


class TestIO(unittest.TestCase):
    def test_roundtrip_and_time_expansion(self):
        x = (0.5 * np.sin(2 * np.pi * 1000 * np.arange(4410) / 44100)).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.wav")
            wavfile.write(p, 44100, (x * 32767).astype(np.int16))
            a = load_wav(p)
            b = load_wav(p, time_expansion=10)
        self.assertEqual(a.sr, 44100)
        self.assertEqual(b.sr, 441000)                      # true rate
        self.assertAlmostEqual(a.duration_s, 0.1, places=3)
        self.assertAlmostEqual(b.duration_s, 0.01, places=4)  # real-time duration is 10x shorter
        self.assertLess(np.abs(a.samples - x).max(), 1e-3)

    def test_mode_suggestion(self):
        self.assertEqual(suggest_mode(192000)[0], "bat")
        self.assertEqual(suggest_mode(32000)[0], "bird")


class TestGate(unittest.TestCase):
    def test_bird_gate_keeps_only_call_windows(self):
        x = make_bird_recording(60.0, 32000)
        g = gate_recording(x, 32000, mode="bird")
        kept = set(g.windows.window[g.windows.keep])
        self.assertEqual(kept, {1, 8})            # 7-9 s -> window 1, 41-43 s -> window 8
        self.assertGreater(g.summary["reduction_pct"], 80)

    def test_bird_gate_ignores_pure_noise(self):
        x = make_bird_recording(30.0, 32000)[: 32000 * 5]   # first 5 s: noise + drone only
        g = gate_recording(x, 32000, mode="bird")
        self.assertEqual(g.summary["windows_kept"], 0)

    def test_bat_gate(self):
        x, _ = make_bat_recording(60.0, 192000)
        g = gate_recording(x, 192000, mode="bat")
        kept = set(g.windows.window[g.windows.keep])
        self.assertTrue({2, 3, 6, 7} <= kept, kept)     # pulse trains at 12-17 s and 31-36 s
        self.assertTrue(kept <= {2, 3, 6, 7}, kept)     # nothing else survives
        self.assertGreater(g.summary["reduction_pct"], 60)


class TestRobustness(unittest.TestCase):
    """Regression tests for the failure modes found while tuning (see README)."""
    sr = 192000

    def test_no_false_alarms_under_heavy_rain_clicks(self):
        from cws.synth import forest_noise
        for drops, amp in ((0, 0), (5, 0.1), (50, 0.6)):
            y = forest_noise(300, self.sr, np.random.default_rng(3), rain=0.01, wind=0.02,
                             drops_per_s=drops, drop_amp=amp)
            g = gate_recording(y, self.sr, mode="bat")
            self.assertEqual(g.summary["windows_kept"], 0, (drops, amp))

    def test_detects_calls_at_noise_level_amplitude(self):
        from cws.synth import forest_noise, add_cf_pulse
        y = forest_noise(30, self.sr, np.random.default_rng(1), rain=0.01, wind=0.02, drops_per_s=5, drop_amp=0.1)
        for t0 in np.arange(12.0, 17.0, 0.09):
            add_cf_pulse(y, self.sr, t0, 80000, 0.025, 0.02)      # pulse amplitude = 2x noise sigma
        kept = set(gate_recording(y, self.sr, mode="bat").windows.query("keep").window)
        self.assertEqual(kept, {2, 3})
        df = analyze_bat_audio(y[12 * self.sr:17 * self.sr], self.sr)
        self.assertGreaterEqual(len(df), 50)
        self.assertAlmostEqual(df.fmaxe_khz.median(), 80.0, delta=1.5)


class TestBat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.truth = make_bat_recording(60.0, 192000)
        cls.sr = 192000

    def _pulses(self, t0, t1):
        df = analyze_bat_audio(self.x[int(t0 * self.sr):int(t1 * self.sr)], self.sr)
        return df

    def test_cf_features(self):
        df = self._pulses(12, 17)
        self.assertGreaterEqual(len(df), 45)             # 56 emitted
        self.assertTrue((df.call_type == "CF").mean() > 0.9)
        self.assertAlmostEqual(df.fmaxe_khz.median(), 80.0, delta=1.5)
        self.assertAlmostEqual(df.duration_ms.median(), 25.0, delta=5.0)
        self.assertAlmostEqual(df.ipi_ms.median(), 90.0, delta=3.0)

    def test_fm_features(self):
        df = self._pulses(31, 36)
        self.assertGreaterEqual(len(df), 40)             # 50 emitted
        self.assertTrue((df.call_type == "FM").mean() > 0.8)
        self.assertGreater(df.start_khz.median(), df.end_khz.median() + 15)
        self.assertAlmostEqual(df.start_khz.median(), 60.0, delta=8)
        self.assertAlmostEqual(df.end_khz.median(), 30.0, delta=8)
        self.assertAlmostEqual(df.ipi_ms.median(), 100.0, delta=3.0)
        self.assertLess(df.duration_ms.median(), 8.0)

    def test_noise_only_gives_no_pulses(self):
        df = self._pulses(40, 45)
        self.assertEqual(len(df), 0)

    def test_species_match(self):
        s = summarize_pulses(self._pulses(12, 17))
        top = match_species(s).iloc[0]
        self.assertEqual(top.species, "Rhinolophus rouxii")
        s2 = summarize_pulses(self._pulses(31, 36))           # FM sweep must not match a CF horseshoe bat
        self.assertNotEqual(match_species(s2).iloc[0].species, "Rhinolophus rouxii")
        self.assertIn(match_species(s2).iloc[0].species,
                      {"Pipistrellus ceylonicus", "Scotophilus heathii", "Miniopterus fuliginosus"})  # FM guild


class TestConfidence(unittest.TestCase):
    def test_ambiguous_fm_is_not_reported_as_certain(self):
        s = dict(n_pulses=40, median_fmaxe_khz=48.0, median_duration_ms=4.0, median_ipi_ms=100.0,
                 dominant_call_type="FM")          # inside both Pipistrellus and Miniopterus ranges
        top = match_species(s).iloc[0]
        self.assertLess(top.confidence, 0.7)       # must route to expert review, not auto-verify

    def test_unambiguous_cf_is_confident(self):
        s = dict(n_pulses=40, median_fmaxe_khz=80.0, median_duration_ms=25.0, median_ipi_ms=90.0,
                 dominant_call_type="CF")
        top = match_species(s).iloc[0]
        self.assertEqual(top.species, "Rhinolophus rouxii")
        self.assertGreater(top.confidence, 0.85)


class TestTriage(unittest.TestCase):
    def test_tiers_and_safeguards(self):
        import pandas as pd
        d = pd.DataFrame(dict(species=["A", "B", "C", "D", "E"],
                              confidence=[0.95, 0.60, 0.10, 0.95, 0.30],
                              iucn_status=["LC", "LC", "LC", "EN", "EN"]))
        t = triage(d, TriageConfig(audit_fraction=0.0)).set_index("species")
        self.assertEqual(t.loc["A", "tier"], "AUTO_VERIFIED")
        self.assertEqual(t.loc["B", "tier"], "EXPERT_REVIEW")
        self.assertEqual(t.loc["C", "tier"], "BACKGROUND")
        self.assertEqual(t.loc["D", "tier"], "EXPERT_REVIEW")   # endangered never auto-verified
        self.assertEqual(t.loc["E", "tier"], "EXPERT_REVIEW")   # lower threshold for threatened
        first_review = triage(d, TriageConfig()).iloc[0]
        self.assertEqual(first_review.species, "D")               # EN jumps to top of the queue


class TestPriorityTriage(unittest.TestCase):
    def test_data_deficient_priority_species_never_auto_verified(self):
        import pandas as pd
        d = pd.DataFrame(dict(species=["Otomops wroughtoni", "Scotophilus heathii", "Pipistrellus ceylonicus"],
                              confidence=[0.95, 0.95, 0.30], iucn_status=["DD", "LC", "LC"]))
        plain = triage(d, TriageConfig(audit_fraction=0)).set_index("species")
        self.assertEqual(plain.loc["Otomops wroughtoni", "tier"], "AUTO_VERIFIED")       # DD alone is not enough
        cfg = TriageConfig(audit_fraction=0, priority_species=("Otomops wroughtoni",))
        t = triage(d, cfg)
        self.assertEqual(t.iloc[0].species, "Otomops wroughtoni")                          # top of the queue
        self.assertEqual(t.iloc[0].tier, "EXPERT_REVIEW")
        self.assertIn("priority", t.iloc[0].reason)


class TestPromotion(unittest.TestCase):
    def test_clear_pulse_train_with_unsure_species_goes_to_expert_not_background(self):
        import pandas as pd
        d = pd.DataFrame(dict(species=["A", "B", "C"], confidence=[0.2, 0.2, 0.2], iucn_status="LC", n_events=[25, 2, 0]))
        t = triage(d, TriageConfig(audit_fraction=0)).set_index("species")
        self.assertEqual(t.loc["A", "tier"], "EXPERT_REVIEW")
        self.assertIn("25 events", t.loc["A", "reason"])
        self.assertEqual(t.loc["B", "tier"], "BACKGROUND")       # too few pulses to trust
        self.assertEqual(t.loc["C", "tier"], "BACKGROUND")


class TestTriageGuardrails(unittest.TestCase):
    def test_out_of_range_never_auto_verified(self):
        import pandas as pd
        d = pd.DataFrame(dict(species=["A", "B", "C"], confidence=[0.95, 0.60, 0.10], iucn_status="LC", out_of_range=[True, True, True]))
        t = triage(d, TriageConfig(audit_fraction=0)).set_index("species")
        self.assertEqual(t.loc["A", "tier"], "EXPERT_REVIEW")
        self.assertIn("documented range", t.loc["A", "reason"])
        self.assertIn("also outside", t.loc["B", "reason"])
        self.assertEqual(t.loc["C", "tier"], "BACKGROUND")            # a weak, out-of-range detection stays background

    def test_unidentified_calls_always_go_to_an_expert(self):
        import pandas as pd
        d = pd.DataFrame(dict(species=["Unidentified bird"], confidence=[0.0], iucn_status="NE"))
        t = triage(d, TriageConfig(audit_fraction=0))
        self.assertEqual(t.iloc[0].tier, "EXPERT_REVIEW")
        self.assertIn("species unknown", t.iloc[0].reason)


class TestRangeGuardrail(unittest.TestCase):
    def check(self, sp, lat, lon):
        from cws.gis import range_check
        return range_check(sp, lat, lon)

    def test_known_places(self):
        self.assertEqual(self.check("Montecincla cachinnans", 11.41, 76.70)["status"], "within")        # Ooty
        self.assertEqual(self.check("Sholicola albiventris", 10.09, 77.06)["status"], "within")         # Munnar
        self.assertEqual(self.check("Rhinolophus rouxii", 13.68, 79.35)["region"], "Eastern Ghats")      # Tirupati hills
        bl = self.check("Montecincla cachinnans", 12.97, 77.59)                                          # Bengaluru
        self.assertEqual(bl["status"], "out_of_range")
        self.assertGreater(bl["km_outside"], 100)
        self.assertIn("Route to expert", bl["message"])
        self.assertEqual(self.check("Montecincla cachinnans", 31.10, 77.17)["status"], "out_of_range")  # Shimla
        self.assertEqual(self.check("Culicicapa ceylonensis", 31.10, 77.17)["status"], "within")        # Pan-India species

    def test_unknown_species_and_missing_location_never_warn(self):
        from cws.gis import range_level
        u = self.check("Parus major", 11.4, 76.7)
        self.assertEqual((u["status"], range_level(u)), ("unknown_species", "info"))
        n = self.check("Montecincla cachinnans", None, None)
        self.assertEqual(n["status"], "no_location")
        self.assertEqual(range_level(self.check("Montecincla cachinnans", 11.41, 76.70)), "success")
        self.assertEqual(range_level(self.check("Montecincla cachinnans", 12.97, 77.59)), "warning")

    def test_map_uses_esri_topo_and_colours_markers(self):
        from cws.gis import render_leaflet_html
        h = render_leaflet_html([dict(id="A", lat=11.4, lon=76.7, status="warn", note="x")], None)
        self.assertIn("World_Topo_Map/MapServer/tile/{z}/{y}/{x}", h)
        self.assertIn("Esri", h)
        for bad in ("cartocdn", "tile.openstreetmap.org"):
            self.assertNotIn(bad, h)
        self.assertIn("circleMarker", h)


class TestGIS(unittest.TestCase):
    def test_haversine_bengaluru_chennai(self):
        d = haversine_m(12.9716, 77.5946, 13.0827, 80.2707) / 1000
        self.assertAlmostEqual(d, 290, delta=5)

    def test_movement_verdicts(self):
        t0 = datetime(2026, 12, 1, 5, 30, 0)
        a = Detection("R1", 12.9000, 77.5000, t0, "Rhinolophus rouxii")
        far = Detection("R2", 12.9090, 77.5000, t0 + timedelta(seconds=10), "Rhinolophus rouxii")  # ~1 km
        near = Detection("R3", 12.9018, 77.5000, t0 + timedelta(seconds=60), "Rhinolophus rouxii")  # ~200 m
        self.assertEqual(assess_movement(a, far)["verdict"], "different_individuals")
        self.assertEqual(assess_movement(a, near)["verdict"], "cannot_exclude_same_individual")
        self.assertEqual(assess_movement(far, a)["from_recorder"], "R1")   # order-independent
        pairs = find_movement_pairs([a, far, near])
        self.assertEqual(len(pairs), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
