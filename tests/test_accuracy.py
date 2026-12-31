"""Accuracy upgrades: BirdNET location prior + SNR fusion, 50% overlapping windows with NMS, bat morphology features and
calibrated scoring, realistic synthetic samples. Synthetic data only: these tests show the logic is right and consistent,
not how accurate the system is on real animals."""
import json, os, sys, tempfile, types, unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from cws import Audio, QueueStore, analyze_bat_audio, bird, gate_recording
from cws import accuracy as A
from cws import synth as S
from cws.bat import (ipi_stats, match_species, morphology_fit, reliability, summarize_pulses)
from cws.pipeline import bat_pulses_overlapped, run_pipeline


# ------------------------------------------------------------------------------------------------ 1. BirdNET
class StandIn(unittest.TestCase):
    """Stand-in for birdnetlib (NOT a test of BirdNET itself)."""
    raw = 0.5

    def setUp(self):
        calls = self.calls = {}
        raw = self.raw
        pkg, an = types.ModuleType("birdnetlib"), types.ModuleType("birdnetlib.analyzer")

        class Analyzer: pass

        class Recording:
            def __init__(s, analyzer, path, **kw):
                calls["kw"] = kw
                s.detections = [dict(common_name="Nilgiri Laughingthrush", scientific_name="Trochalopteron cachinnans",
                                     start_time=0.0, end_time=3.0, confidence=raw, label="x")]
            def analyze(s): pass

        pkg.Recording, an.Analyzer = Recording, Analyzer
        sys.modules["birdnetlib"], sys.modules["birdnetlib.analyzer"] = pkg, an

    def tearDown(self):
        sys.modules.pop("birdnetlib", None); sys.modules.pop("birdnetlib.analyzer", None)


def tone_clip(sr=32_000, seconds=5.0, call=True, seed=0):
    rng = np.random.default_rng(seed)
    x = 0.02 * rng.standard_normal(int(seconds * sr)).astype(np.float32)
    if call:
        S.add_tracked_call(x, sr, 1.0, [(0, 3500), (1, 3000)], 1.5, 0.4, (1.0, 0.4), rng)
    return x


class TestBirdNETPrior(StandIn):
    def test_default_location_is_the_western_ghats_and_threshold_is_010(self):
        bird.BirdNETBackend().predict(tone_clip(), 32_000)
        kw = self.calls["kw"]
        self.assertEqual((kw["lat"], kw["lon"]), (11.403, 76.695))
        self.assertEqual(kw["min_conf"], 0.10)
        self.assertEqual(kw["overlap"], 2.5)                         # a 3 s chunk every 0.5 s
        self.assertEqual(kw["week_48"], -1)                          # every season
        self.assertNotIn("date", kw)

    def test_given_location_and_date_are_passed_through(self):
        import datetime
        bird.BirdNETBackend().predict(tone_clip(), 32_000, lat=13.0, lon=77.6, date=datetime.date(2026, 5, 1))
        kw = self.calls["kw"]
        self.assertEqual((kw["lat"], kw["lon"], kw["min_conf"]), (13.0, 77.6, 0.10))
        self.assertEqual(kw["week_48"], -1)                          # the date never narrows the species list
        self.assertNotIn("date", kw)

    def test_without_fusion_raw_score_and_user_threshold_apply(self):
        be = bird.BirdNETBackend()
        self.assertEqual(len(be.predict(tone_clip(), 32_000, min_conf=0.4)), 1)
        self.assertEqual(len(be.predict(tone_clip(), 32_000, min_conf=0.6)), 0)
        self.assertEqual(self.calls["kw"]["min_conf"], 0.10)         # still asked for weak candidates

    def test_fusion_lowers_noise_and_lifts_clear_calls(self):
        be = bird.BirdNETBackend()
        clear = be.predict(tone_clip(call=True), 32_000, min_conf=0.0, fuse_snr=True).iloc[0]
        faint = be.predict(tone_clip(call=False), 32_000, min_conf=0.0, fuse_snr=True).iloc[0]
        self.assertAlmostEqual(clear.raw_confidence, 0.5)
        self.assertGreater(clear.confidence, 0.5)
        self.assertLess(faint.confidence, 0.5)
        self.assertGreater(clear.snr_db, faint.snr_db + 10)

    def test_threshold_is_applied_after_fusion(self):
        be = bird.BirdNETBackend()
        self.assertEqual(len(be.predict(tone_clip(call=False), 32_000, min_conf=0.45, fuse_snr=True)), 0)   # noise: 0.5 fused below 0.45
        self.assertEqual(len(be.predict(tone_clip(call=True), 32_000, min_conf=0.45, fuse_snr=True)), 1)


class TestBirdNETWeakButClear(StandIn):
    raw = 0.2                                                       # below our 0.25 default, above BirdNET's 0.15

    def test_weak_raw_score_on_a_clear_call_can_pass_after_fusion(self):
        be = bird.BirdNETBackend()
        self.assertEqual(len(be.predict(tone_clip(call=True), 32_000, min_conf=0.25)), 0)                    # raw rule: dropped
        self.assertEqual(len(be.predict(tone_clip(call=True), 32_000, min_conf=0.25, fuse_snr=True)), 1)    # fused: kept
        self.assertEqual(len(be.predict(tone_clip(call=False), 32_000, min_conf=0.25, fuse_snr=True)), 0)   # same score on noise: dropped


class TestFusionMath(unittest.TestCase):
    def test_bounded_monotone_and_never_certain(self):
        snr = np.linspace(-20, 80, 50)
        for c in (0.05, 0.3, 0.6, 0.9):
            f = A.fuse_confidence(c, snr)
            self.assertTrue(np.all(np.diff(f) >= -1e-12))
            self.assertTrue(np.all((f > 0) & (f < 1)))
        self.assertLess(A.fuse_confidence(0.3, 100), 0.5)           # a clear clip cannot turn a weak score into a likely one
        self.assertGreater(A.fuse_confidence(0.9, -50), 0.6)        # nor can noise erase a strong one
        self.assertAlmostEqual(A.fuse_confidence(0.5, 22.0), 0.5)   # neutral SNR leaves the score alone
        self.assertIsInstance(A.fuse_confidence(0.5, 30.0), float)

    def test_band_snr_separates_noise_from_calls(self):
        n, c = A.band_snr(tone_clip(call=False), 32_000), A.band_snr(tone_clip(call=True), 32_000)
        self.assertLess(n["snr_db"], 18)
        self.assertGreater(c["snr_db"], 30)
        self.assertGreater(A.snr_quality(c["snr_db"]), 0.9)
        self.assertLess(A.snr_quality(n["snr_db"]), 0.3)
        self.assertEqual(A.band_snr(np.zeros(10), 32_000), dict(snr_db=0.0, energy_db=0.0))

    def test_energy_is_higher_for_the_window_holding_the_whole_phrase(self):
        sr, rng = 32_000, np.random.default_rng(1)
        x = 0.02 * rng.standard_normal(5 * sr).astype(np.float32)
        S.add_tracked_call(x, sr, 1.0, [(0, 3500), (1, 3000)], 1.5, 0.4, (1.0,), rng)
        whole, half = A.band_snr(x[: 3 * sr], sr), A.band_snr(x[: int(1.75 * sr)], sr)
        self.assertGreater(whole["energy_db"], half["energy_db"] + 1.5)


# ------------------------------------------------------------------------------------------------ 2. overlap + NMS
class TestWindows(unittest.TestCase):
    def test_fifty_percent_overlap_and_coverage(self):
        w = A.sliding_windows(20.0, 5.0, 0.5)
        self.assertEqual(w[0], (0.0, 5.0))
        self.assertEqual([round(b[0] - a[0], 6) for a, b in zip(w[:-1], w[1:])], [2.5] * (len(w) - 1))
        self.assertEqual(w[-1][1], 20.0)
        self.assertEqual(len(w), 7)

    def test_last_window_is_never_a_stub_and_short_clips_get_one(self):
        w = A.sliding_windows(11.0, 5.0, 0.5)
        self.assertEqual(w[-1], (6.0, 11.0))
        self.assertTrue(all(abs(b - a - 5.0) < 1e-9 for a, b in w))
        self.assertEqual(A.sliding_windows(3.2), [(0.0, 3.2)])
        self.assertEqual(A.sliding_windows(0), [])

    def test_any_event_up_to_half_a_window_fits_whole_in_some_window(self):
        rng = np.random.default_rng(0)
        for dur in (7.3, 20.0, 41.9):
            w = A.sliding_windows(dur)
            for _ in range(300):
                length = rng.uniform(0.05, 2.5)
                a = rng.uniform(0, dur - length)
                self.assertTrue(any(s <= a and a + length <= e for s, e in w), (dur, a, length))
        plain = [(i * 5.0, (i + 1) * 5.0) for i in range(4)]       # what non-overlapping windows do to an event at 4.4-5.6 s
        self.assertFalse(any(s <= 4.4 and 5.6 <= e for s, e in plain))

    def test_overlap_seconds(self):
        self.assertAlmostEqual(A.overlap_seconds([(0, 5), (10, 15)], 4.0, 11.0), 2.0)


class TestNms(unittest.TestCase):
    def df(self):
        return pd.DataFrame([
            dict(start_s=0.0, end_s=3.0, species="A", confidence=0.6, energy_db=30.0),
            dict(start_s=0.2, end_s=3.2, species="A", confidence=0.5, energy_db=35.0),     # same event, better window
            dict(start_s=0.1, end_s=3.1, species="B", confidence=0.7, energy_db=20.0),     # other species at the same time: kept
            dict(start_s=8.0, end_s=11.0, species="A", confidence=0.4, energy_db=25.0)])   # a different event: kept

    def test_keeps_the_highest_snr_copy_per_event_and_species(self):
        k = A.nms_intervals(self.df(), group="species")
        self.assertEqual(len(k), 3)
        a = k[k.species == "A"].sort_values("start_s")
        self.assertEqual(list(a.energy_db), [35.0, 25.0])
        self.assertEqual(len(k[k.species == "B"]), 1)

    def test_ungrouped_and_threshold_behaviour(self):
        self.assertEqual(len(A.nms_intervals(self.df())), 2)
        shifted = pd.DataFrame([dict(start_s=0, end_s=3, confidence=.5, energy_db=1.0), dict(start_s=2.5, end_s=5.5, confidence=.5, energy_db=2.0)])
        self.assertEqual(len(A.nms_intervals(shifted, iou=0.5)), 2)         # 50%-shifted windows (IoU 0.09) are different events
        self.assertEqual(len(A.nms_intervals(shifted, iou=0.05)), 1)

    def test_ties_go_to_confidence_and_empty_is_fine(self):
        d = pd.DataFrame([dict(start_s=0, end_s=2, confidence=.3, energy_db=5.0), dict(start_s=0, end_s=2, confidence=.9, energy_db=5.0)])
        self.assertAlmostEqual(A.nms_intervals(d).confidence[0], 0.9)
        self.assertTrue(A.nms_intervals(pd.DataFrame(columns=["start_s", "end_s", "energy_db"])).empty)


class WindowRecorder:
    name = "Recorder"
    def __init__(self): self.segs = []
    def predict(self, samples, sr, *, lat=None, lon=None, date=None, min_conf=0.25):
        self.segs.append(len(samples) / sr)
        return pd.DataFrame([dict(start_s=0.0, end_s=3.0, species="Parus major", common_name="Great Tit", confidence=0.8)])


class TestPipelineOverlap(unittest.TestCase):
    def store(self):
        return QueueStore(Path(tempfile.mkdtemp()))

    def test_bird_windows_overlap_and_one_event_comes_out(self):
        sr, rng = 32_000, np.random.default_rng(3)
        x = S.forest_noise(30.0, sr, rng, rain=0.01, wind=0.02)
        for t in (4.4, 5.2):                                         # a phrase right across the 5 s gate boundary
            S.add_tracked_call(x, sr, t, [(0, 4000), (1, 3500)], 0.6, 0.4, (1.0, 0.3), rng)
        be = WindowRecorder()
        r = run_pipeline(Audio(x, sr), "t.wav", "bird", self.store(), bird_backend=be)
        self.assertGreater(len(be.segs), len(set(r.gate.windows.window[r.gate.windows.keep])))   # more windows than the gate's own
        self.assertTrue(all(abs(s - 5.0) < 1e-6 for s in be.segs))
        self.assertEqual(len(r.detections), 1)                       # duplicates from overlapping windows merged to one event
        self.assertEqual(r.detections.species[0], "Parus major")

    def test_bat_pulse_straddling_a_window_edge_is_measured_whole(self):
        sr = 192_000
        rng = np.random.default_rng(4)
        x = S.forest_noise(15.0, sr, rng, rain=0.008, wind=0.01)
        for t in np.arange(4.0, 6.0, 0.09):                          # 25 ms pulses; the one at 4.99-5.015 s crosses the edge
            S.add_cf_pulse(x, sr, t, 80_000, 0.025, 0.08)
        g = gate_recording(x, sr, mode="bat")
        naive = pd.concat([analyze_bat_audio(c, sr).assign(w=s) for s, c in g.clips], ignore_index=True)
        merged = bat_pulses_overlapped(x, sr, g)
        n_true = len(np.arange(4.0, 6.0, 0.09))
        self.assertGreater(len(naive), n_true)                       # edge pulse is split in two by non-overlapping clips
        self.assertEqual(len(merged), n_true)                        # one row per real pulse after NMS
        self.assertGreater(merged.duration_ms.min(), 19.0)           # none of them clipped
        self.assertLess(naive.duration_ms.min(), 15.0)
        self.assertTrue(merged.t_start_s.is_monotonic_increasing)
        self.assertEqual(list(merged.pulse_id), list(range(len(merged))))
        self.assertAlmostEqual(float(merged.ipi_ms.median()), 90.0, delta=2.0)


# ------------------------------------------------------------------------------------------------ 3. bat morphology
def train(kind, n=25, sr=192_000, seed=0, rain=0.008, jitter=0.0, ipi=0.1):
    rng = np.random.default_rng(seed)
    x = S.forest_noise(n * ipi + 1.0, sr, rng, rain=rain, wind=0.01)
    t = 0.3
    fn = dict(cf=S.rhinolophus_cf_fm, pip=S.pipistrellus_fm_qcf, scot=S.scotophilus_qcf)[kind]
    for _ in range(n):
        fn(x, sr, t, rng)
        t += ipi * (1 + jitter * rng.standard_normal())
    return x, sr


def summary_of(kind, **kw):
    x, sr = train(kind, **kw)
    return summarize_pulses(analyze_bat_audio(x, sr))


class TestMorphology(unittest.TestCase):
    def test_all_new_features_present_and_consistent(self):
        x, sr = train("pip")
        df = analyze_bat_audio(x, sr)
        for c in ("fpeak_khz", "fstart_khz", "fend_khz", "sweep_bw_khz", "sweep_rate_khz_ms", "cf_tail_ratio", "event_snr_db", "ipi_ms"):
            self.assertIn(c, df)
        self.assertTrue((df.fpeak_khz == df.fmaxe_khz).all())
        self.assertTrue(np.allclose(df.sweep_bw_khz, df.fstart_khz - df.fend_khz))
        self.assertTrue(np.allclose(df.sweep_rate_khz_ms, df.sweep_bw_khz.abs() / df.duration_ms))
        self.assertGreater(df.sweep_bw_khz.median(), 8)             # downward FM sweep: Fstart above Fend
        self.assertTrue(((df.cf_tail_ratio >= 0) & (df.cf_tail_ratio <= 1)).all())

    def test_cf_versus_fm_separation(self):
        cf, pip = summary_of("cf"), summary_of("pip")
        self.assertGreater(cf["median_cf_tail_ratio"], 0.85)
        self.assertLess(cf["median_sweep_rate_khz_ms"], 0.8)
        self.assertLess(abs(cf["median_sweep_bw_khz"]), 8)
        self.assertGreater(pip["median_sweep_rate_khz_ms"], 1.0)
        self.assertGreater(pip["median_sweep_bw_khz"], 8)
        self.assertGreater(cf["median_duration_ms"], pip["median_duration_ms"] * 2)

    def test_a_pure_fm_sweep_has_a_small_cf_tail(self):
        sr, rng = 192_000, np.random.default_rng(0)
        x = S.forest_noise(4.0, sr, rng, rain=0.008, wind=0.01)
        for t in np.arange(0.3, 3.5, 0.1):
            S.add_fm_pulse(x, sr, t, 70_000, 35_000, 0.006, 0.1)
        s = summarize_pulses(analyze_bat_audio(x, sr))
        self.assertLess(s["median_cf_tail_ratio"], 0.6)
        self.assertGreater(s["median_sweep_bw_khz"], 20)

    def test_ipi_consistency_separates_steady_trains_from_erratic_ones(self):
        steady, erratic = summary_of("pip", jitter=0.02), summary_of("pip", jitter=0.45, seed=1)
        self.assertLess(steady["ipi_cv"], 0.1)
        self.assertGreater(steady["ipi_consistency"], 0.8)
        self.assertGreater(erratic["ipi_cv"], 0.25)
        self.assertLess(erratic["ipi_consistency"], steady["ipi_consistency"])
        self.assertEqual(ipi_stats([100.0, 100.0, 100.0, 100.0]), (0.0, 1.0))
        self.assertEqual(ipi_stats([100.0, float("nan")]), (None, None))

    def test_summary_still_works_for_frames_without_the_new_columns(self):
        df = analyze_bat_audio(*train("cf", n=10)).drop(columns=["cf_tail_ratio"])
        self.assertNotIn("median_cf_tail_ratio", summarize_pulses(df))


class TestCalibratedScoring(unittest.TestCase):
    def top(self, kind, **kw):
        m = match_species(summary_of(kind, **kw))
        return m.species[0], float(m.confidence[0]), m

    def test_clean_calls_name_the_right_species_with_high_confidence(self):
        for kind, name in (("cf", "Rhinolophus rouxii"), ("pip", "Pipistrellus ceylonicus"), ("scot", "Scotophilus heathii")):
            sp, conf, _ = self.top(kind)
            self.assertEqual(sp, name)
            self.assertGreater(conf, 0.85, kind)

    def test_confidence_is_discounted_for_short_erratic_or_noisy_trains(self):
        _, full, _ = self.top("pip", n=25)
        _, few, _ = self.top("pip", n=2)
        _, erratic, _ = self.top("pip", jitter=0.5, seed=2)
        self.assertLess(few, full - 0.1)
        self.assertLess(erratic, full)
        self.assertGreater(reliability(dict(n_pulses=30, ipi_consistency=1.0)), reliability(dict(n_pulses=3, ipi_consistency=1.0)))
        self.assertAlmostEqual(reliability(dict(n_pulses=1000, ipi_consistency=1.0)), 1.0, places=3)

    def test_ambiguous_calls_are_not_reported_as_certain(self):
        # a 36 kHz call sits in the overlap of the documented Pipistrellus (35-50) and Scotophilus (28-40) ranges
        s = dict(n_pulses=30, median_fmaxe_khz=37.0, median_duration_ms=8.0, dominant_call_type="FM", median_cf_tail_ratio=0.7,
                 median_sweep_bw_khz=8.0, median_sweep_rate_khz_ms=1.0, ipi_consistency=1.0, ipi_cv=0.02)
        m = match_species(s)
        self.assertLess(m.confidence[0], 0.7)
        self.assertGreater(m.confidence[1], 0.15)

    def test_morphology_overrides_a_frequency_coincidence(self):
        # 80 kHz FMAXE but a steep broadband sweep: not a horseshoe-bat CF call
        s = dict(n_pulses=30, median_fmaxe_khz=80.0, median_duration_ms=3.0, dominant_call_type="FM", median_cf_tail_ratio=0.2,
                 median_sweep_bw_khz=30.0, median_sweep_rate_khz_ms=10.0, ipi_consistency=1.0)
        self.assertLess(match_species(s).confidence[0], 0.3)

    def test_legacy_summaries_use_the_original_rule(self):
        s = dict(n_pulses=30, median_fmaxe_khz=80.0, median_duration_ms=25.0, dominant_call_type="CF")
        self.assertIsNone(morphology_fit(s, "Rhinolophus rouxii", "CF"))
        m = match_species(s)
        self.assertEqual(m.species[0], "Rhinolophus rouxii")
        self.assertGreater(m.confidence[0], 0.85)

    def test_synthetic_holdout_accuracy_and_calibration(self):
        """Random synthetic trains (different noise, jitter, seeds, pulse counts). Synthetic and self-consistent only."""
        rows = []
        for kind, name in (("cf", "Rhinolophus rouxii"), ("pip", "Pipistrellus ceylonicus"), ("scot", "Scotophilus heathii")):
            for seed in range(4):
                rain = (0.008, 0.02, 0.035, 0.05)[seed]
                s = summary_of(kind, n=(10, 14, 20, 28)[seed], seed=100 + seed, rain=rain, jitter=0.03 * seed)
                m = match_species(s)
                rows.append((m.species[0] == name, float(m.confidence[0])))
        ok = np.array([r[0] for r in rows]); conf = np.array([r[1] for r in rows])
        self.assertGreaterEqual(ok.mean(), 0.9)
        self.assertGreater(conf[ok].mean(), 0.8)
        if (~ok).any():
            self.assertLess(conf[~ok].mean(), conf[ok].mean() - 0.2)


# ------------------------------------------------------------------------------------------------ 4. realistic samples
def peak_track(x, sr, t0, t1, lo=500, hi=12_000):
    f, t, Sx = signal.spectrogram(x[int(t0 * sr):int(t1 * sr)], fs=sr, nperseg=512, noverlap=384)
    sel = (f >= lo) & (f <= hi)
    return f[sel][np.argmax(Sx[sel], axis=0)]


class TestRealisticSamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from generate_samples import generate_all, generate_realistic, generate_everything
        cls.dir = Path(tempfile.mkdtemp())
        cls.base = generate_all(cls.dir)
        cls.new = generate_realistic(cls.dir)
        cls.gen_all = staticmethod(generate_everything)

    def test_files_and_manifest(self):
        self.assertEqual({m["id"] for m in self.new}, {"ghats_bats", "ghats_birds"})
        ids = [m["id"] for m in json.loads((self.dir / "samples_manifest.json").read_text())]
        self.assertEqual(ids[:3], ["bat_mix_1x", "bat_te_10x", "bird_forest_noisy"])      # original order untouched: indexes unchanged
        self.assertEqual(ids[3:], ["ghats_bats", "ghats_birds"])
        for m in self.new:
            self.assertTrue((self.dir / m["file"]).exists() and m["synthetic"])
        d2 = Path(tempfile.mkdtemp())
        self.gen_all(d2); self.gen_all(d2)                                                # idempotent: no duplicate entries
        self.assertEqual(len(json.loads((d2 / "samples_manifest.json").read_text())), 5)

    def test_montecincla_duet_has_harmonics_and_two_descending_voices(self):
        sr, rng = 32_000, np.random.default_rng(0)
        x = np.zeros(4 * sr, np.float32)
        S.montecincla_duet(x, sr, 0.5, rng)
        f, P = signal.welch(x, fs=sr, nperseg=4096)
        band = lambda lo, hi: P[(f >= lo) & (f <= hi)].sum()
        self.assertGreater(band(5500, 8000) / band(2200, 4200), 0.05)                     # overtones (2nd harmonic of the 2.4-4.1 kHz notes)
        a, b = peak_track(x, sr, 0.5, 0.65), peak_track(x, sr, 0.5 + 4 * 0.21 + 0.12, 0.5 + 4 * 0.21 + 0.24)
        self.assertGreater(np.median(a[:4]), np.median(a[-4:]) + 300)                     # downslur
        self.assertGreater(np.median(b), np.median(a))                                    # the partner sings higher

    def test_ficedula_phrase_rises_then_falls_on_a_high_whistle(self):
        sr, rng = 32_000, np.random.default_rng(0)
        x = np.zeros(3 * sr, np.float32)
        S.ficedula_phrase(x, sr, 0.5, rng)
        rise, fall = peak_track(x, sr, 0.5, 0.82), peak_track(x, sr, 0.5 + 0.72, 0.5 + 1.14)
        self.assertGreater(np.median(rise[-5:]), np.median(rise[:5]) + 600)
        self.assertGreater(np.median(fall[:5]), np.median(fall[-5:]) + 800)
        self.assertGreater(np.median(peak_track(x, sr, 0.5, 1.7)), 5000)

    def test_bat_pulse_shapes(self):
        sr, rng = 192_000, np.random.default_rng(0)
        def one(fn):
            x = np.zeros(int(0.05 * sr), np.float32)
            fn(x, sr, 0.01, rng)
            f, t, Sx = signal.spectrogram(x, fs=sr, nperseg=256, noverlap=192)
            act = Sx.max(axis=0) > Sx.max() * 0.05
            return f[np.argmax(Sx, axis=0)][act] / 1000, 1000 * act.sum() * 64 / sr
        cf, cf_ms = one(S.rhinolophus_cf_fm)
        self.assertAlmostEqual(np.median(cf), 80, delta=2)                                  # long constant-frequency stretch
        self.assertGreater(cf_ms, 15)
        self.assertLess(cf.min(), np.median(cf) - 4)                                        # with FM ends
        pip, _ = one(S.pipistrellus_fm_qcf)
        self.assertGreater(pip[:2].mean(), pip[-2:].mean() + 8)                             # FM sweep down...
        self.assertLess(abs(pip[-3:].max() - pip[-3:].min()), 3)                            # ...into a flat QCF tail
        self.assertAlmostEqual(np.median(pip[-3:]), 43, delta=3)

    def test_realistic_bat_sample_gives_three_confident_correct_detections(self):
        m = next(z for z in self.new if z["id"] == "ghats_bats")
        from cws import load_audio
        a = load_audio(self.dir / m["file"], 1)
        r = run_pipeline(a, m["file"], "bat", QueueStore(Path(tempfile.mkdtemp())))
        best = r.queue.sort_values("confidence", ascending=False).groupby("species").confidence.max()
        for sp in ("Rhinolophus rouxii", "Pipistrellus ceylonicus", "Scotophilus heathii"):
            self.assertGreater(best[sp], 0.85, sp)
        self.assertEqual(set(r.queue.species), {"Rhinolophus rouxii", "Pipistrellus ceylonicus", "Scotophilus heathii"})

    def test_realistic_bird_sample_is_identified_offline(self):
        m = next(z for z in self.new if z["id"] == "ghats_birds")
        from cws import load_audio
        a = load_audio(self.dir / m["file"], 1)
        r = run_pipeline(a, m["file"], "bird", QueueStore(Path(tempfile.mkdtemp())), bird_backend=None)      # None: only tests and the benchmark do this
        self.assertIn("Demo template matcher", r.backend_name)
        self.assertEqual(set(r.queue.species), {"Montecincla cachinnans", "Ficedula nigrorufa"})
        mc = r.queue[r.queue.species == "Montecincla cachinnans"]
        self.assertTrue((mc.confidence > 0.85).all())
        self.assertGreaterEqual(len(mc), 2)
        self.assertTrue((r.queue[r.queue.species == "Ficedula nigrorufa"].confidence > 0.5).all())

    def test_the_demo_matcher_is_never_applied_to_other_files(self):
        m = next(z for z in self.new if z["id"] == "ghats_birds")
        from cws import load_audio
        a = load_audio(self.dir / m["file"], 1)
        r = run_pipeline(a, "someone_elses_recording.wav", "bird", QueueStore(Path(tempfile.mkdtemp())), bird_backend=bird.FeatureOnlyBackend())
        self.assertNotIn("Demo", r.backend_name)
        self.assertEqual(set(r.queue.species), {"Unidentified bird"})                        # no reference audio -> never invents a name

    def test_old_samples_are_unchanged(self):
        m = next(z for z in self.base if z["id"] == "bat_mix_1x")
        from cws import load_audio
        a = load_audio(self.dir / m["file"], 1)
        r = run_pipeline(a, m["file"], "bat", QueueStore(Path(tempfile.mkdtemp())))
        self.assertEqual(sorted(r.gate.windows.window[r.gate.windows.keep]), [1, 4, 7])
        by = r.queue.set_index("start_s")
        self.assertEqual(by.loc[5.0, "species"], "Rhinolophus rouxii")
        self.assertGreater(by.loc[5.0, "confidence"], 0.85)
        self.assertLess(by.loc[20.0, "confidence"], 0.85)                                    # crude FM sweeps stay uncertain: expert review
        self.assertLess(by.loc[35.0, "confidence"], 0.85)


if __name__ == "__main__":
    unittest.main(verbosity=2)
