"""BirdNET conditioning: location/season prior that keeps Ghats endemics, 1 s chunk grid, raw-score aggregation, optional high-pass, dates."""
import datetime, sys, tempfile, types, unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from cws import accuracy as AC, autonomous as A, bird, species as spp
from cws.audio_io import Audio
from cws.pipeline import run_pipeline
from cws.queue_store import QueueStore
from test_app_smoke import run_app

SR = 32_000
CLIP = np.random.default_rng(0).normal(0, 0.1, SR * 12).astype(np.float32)


def det(sp, t, c, pred=True):
    return dict(start_time=float(t), end_time=float(t + 3), scientific_name=sp, common_name=sp, confidence=c, is_predicted_for_location_and_date=pred)


def backend(dets, seen=None):
    pkg = types.ModuleType("birdnetlib")

    def rec(analyzer, path, **kw):
        if seen is not None:
            seen.append((kw, bird.wavfile.read(path)))
        return types.SimpleNamespace(analyze=lambda: None, detections=dets)
    pkg.Recording = rec
    be = bird.BirdNETBackend.__new__(bird.BirdNETBackend); be._analyzer = object()
    return be, mock.patch.dict(sys.modules, {"birdnetlib": pkg})


class Prior(unittest.TestCase):
    def test_endemics_missing_from_the_location_model_are_kept_and_foreign_birds_dropped(self):
        be, p = backend([det("Ficedula nigrorufa", 0, .7, False), det("Streptopelia chinensis", 1, .7, False), det("Cyanocitta cristata", 2, .9, False),
                         det("Corvus splendens", 3, .6, True)])
        with p:
            d = be.predict(CLIP, SR)
        self.assertEqual(set(d.species), {"Ficedula nigrorufa", "Streptopelia chinensis", "Corvus splendens"})
        self.assertEqual(d.set_index("species").geo_prior["Ficedula nigrorufa"], "Ghats list")

    def test_all_arguments_reach_birdnet(self):
        seen = []
        be, p = backend([], seen)
        with p:
            be.predict(CLIP, SR)
        kw = seen[0][0]
        self.assertEqual((kw["lat"], kw["lon"], kw["overlap"], kw["min_conf"], kw["week_48"]), (11.403, 76.695, 2.5, 0.10, -1))
        self.assertNotIn("date", kw)
        self.assertTrue(kw["return_all_detections"])

    def test_birdnet_label_names_are_on_the_ghats_list(self):
        for n in ("Leptocoma minima", "Argya striata", "Dumetia atriceps", "Sholicola major", "Myophonus horsfieldii"):
            self.assertTrue(spp.on_ghats_list(n), n)
        self.assertFalse(spp.on_ghats_list("Poecile atricapillus"))

    def test_a_bird_called_rain_quail_is_not_treated_as_rain(self):
        self.assertTrue(A.on_allowlist("Coturnix coromandelica"))
        self.assertFalse(A.on_allowlist("Rain"))


class Precondition(unittest.TestCase):
    def test_bandpass_removes_rumble_and_hiss_only(self):
        t = np.arange(SR * 4) / SR
        x = 0.1 * sum(np.sin(2 * np.pi * f * t) for f in (100, 3000, 15_000))
        amp = lambda y, f: 2 * abs(np.mean(y[SR:-SR] * np.exp(-2j * np.pi * f * t[SR:-SR])))
        plain, bp = AC.precondition(x, SR), AC.precondition(x, SR, AC.BANDPASS_HZ)
        self.assertAlmostEqual(amp(plain, 100), amp(plain, 3000), places=2)
        self.assertGreater(amp(bp, 3000), 50 * amp(bp, 100))
        self.assertGreater(amp(bp, 3000), 5 * amp(bp, 15_000))

    def test_rms_level_with_peak_limit(self):
        n = np.random.default_rng(0).normal(0, 1e-4, SR * 3)
        self.assertAlmostEqual(float(np.sqrt(np.mean(AC.precondition(n, SR) ** 2))), 0.1, places=3)      # a faint clip is lifted
        n[SR] = 1.0
        self.assertAlmostEqual(float(np.abs(AC.precondition(n, SR)).max()), 0.95, places=3)              # a click cannot push it into clipping

    def test_bandpass_is_zero_phase(self):
        x = np.zeros(SR); x[SR // 2] = 1.0
        self.assertEqual(int(np.argmax(AC.precondition(x, SR, AC.BANDPASS_HZ))), SR // 2)

    def test_silence_empty_and_low_rates_are_safe(self):
        self.assertEqual(float(np.abs(AC.precondition(np.zeros(SR), SR, AC.BANDPASS_HZ)).max()), 0.0)
        self.assertEqual(len(AC.precondition(np.zeros(0), SR, AC.BANDPASS_HZ)), 0)
        self.assertTrue(np.isfinite(AC.precondition(CLIP[:16_000], 16_000, AC.BANDPASS_HZ)).all())

    def test_switch_is_off_by_default(self):
        with mock.patch.object(bird, "precondition", side_effect=AC.precondition) as pc:
            be, p = backend([])
            with p:
                be.predict(CLIP, SR); be.predict(CLIP, SR, bandpass=True)
        self.assertEqual([c.args[2] for c in pc.call_args_list], [None, (350.0, 11_000.0)])


class GridAndAggregation(unittest.TestCase):
    def test_merge_reports_peak_top3_and_count_from_raw_scores(self):
        df = pd.DataFrame([dict(start_s=i, end_s=i + 3, species="A", common_name="", confidence=.99, raw_confidence=c) for i, c in enumerate((.2, .6, .5, .4))])
        m = bird.merge_detections(df).iloc[0]
        self.assertEqual(m.n_windows, 4)
        self.assertAlmostEqual(m.max_confidence, .6)
        self.assertAlmostEqual(m.mean_top3_confidence, .5)

    def test_birdnet_gets_whole_stretches_and_every_chunk_counts(self):
        seen = []
        be, p = backend([det("Corvus splendens", t, .6) for t in (2, 3, 4, 5)], seen)
        with p:
            r = run_pipeline(Audio(CLIP, SR, 1), "x.wav", "bird", QueueStore(Path(tempfile.mkdtemp())), bird_backend=be, use_gate=False, ingest=False,
                             lat=11.403, lon=76.695, min_conf=.15, decider=A.make_decider(A.Station("R", 11.403, 76.695)))
        self.assertEqual(len(seen), 1)                                                   # one call for 12 s, not one per 5 s window
        q = r.queue.iloc[0]
        self.assertEqual((q.n_windows, q.max_confidence), (4, .6))
        self.assertTrue(q.gate_l2)

    def test_bandpass_and_season_are_part_of_the_cache_key(self):
        seen = []
        be, p = backend([], seen)
        st = QueueStore(Path(tempfile.mkdtemp()))
        go = lambda **k: run_pipeline(Audio(CLIP, SR, 1), "x.wav", "bird", st, bird_backend=be, use_gate=False, ingest=False, **k)
        with p:
            go(); go(); self.assertEqual(len(seen), 1)
            go(bandpass=True); go(date=datetime.date(2026, 7, 1)); go(prior_lat=12.0, prior_lon=76.0)
        self.assertEqual(len(seen), 4)
        self.assertEqual(seen[-1][0]["lat"], 12.0)


class Dates(unittest.TestCase):
    def test_file_name_date_wins_and_missing_date_is_marked_assumed(self):
        fb = datetime.date(2026, 3, 15)
        s, src = A.start_from_name("20260704_054010.WAV", fb)
        self.assertEqual((s.isoformat(), src), ("2026-07-04T05:40:10+00:00", "file name"))
        self.assertEqual(A.start_from_name("REC1_2026-12-01.wav", fb)[0].date(), datetime.date(2026, 12, 1))
        for n in ("XC563936.mp3", "20269999.wav", "clip.wav"):
            s, src = A.start_from_name(n, fb)
            self.assertEqual((s.date(), src), (fb, "assumed"))

    def test_csv_says_where_the_date_came_from(self):
        self.assertIn(b"date_source", A.masked_csv(pd.DataFrame()))


class Sidebar(unittest.TestCase):
    def test_controls_and_defaults(self):
        st = run_app()
        num = {c.kwargs.get("key"): c.kwargs.get("value") for c in st.number_input.call_args_list}
        self.assertEqual((num["auto_raw_lat"], num["auto_raw_lon"]), (11.403, 76.695))
        self.assertIn(datetime.date(2026, 3, 15), [c.kwargs.get("value") for c in st.date_input.call_args_list])
        tog = [c for c in st.toggle.call_args_list if c.kwargs.get("key") == "auto_bandpass"]
        self.assertFalse(tog[0].kwargs["value"])

    def test_role_without_analyse_does_not_see_station_coordinates(self):
        st = run_app(role="reviewer")
        self.assertNotIn("auto_raw_lat", [c.kwargs.get("key") for c in st.number_input.call_args_list])


if __name__ == "__main__":
    unittest.main()
