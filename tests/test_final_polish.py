"""Shown-peak Ghats gate, Top Match tables, replaced results on re-analysis, real recordings only."""
import re, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from cws import accuracy as AC, autonomous as A
from cws.queue_store import QueueStore
import test_app_smoke as _T
from test_app_smoke import run_app, texts

STN = A.Station("R", 11.403, 76.695)


def cand(**k):
    return {**dict(species="Cyornis pallidipes", common_name="", confidence=.39, engine="bird", n_events=0, n_windows=3, n_windows_025=0, max_confidence=.22,
                   mean_top3_confidence=.15, snr_db=51., kept_frac=1., agree_frac=float("nan"), bounds_ok=True, iucn_status="LC", start_s=0., end_s=3.,
                   clip_id="Audio_2__1"), **k}


class ShownPeak(unittest.TestCase):
    def test_the_reported_case_publishes(self):
        self.assertAlmostEqual(AC.fuse_confidence(.223, 51.0), .39, places=2)            # what a table entry of 0.39 at 51 dB means
        out = A.make_decider(STN)(pd.DataFrame([cand()])).iloc[0]
        self.assertEqual((out.tier, out.l2_rule), ("AUTO_VERIFIED", "ghats"))
        self.assertIn("peak confidence 0.39 (raw score 0.22)", out.reason)

    def test_the_mean_is_never_used(self):
        self.assertTrue(A.layer_checks(NS(**cand(mean_top3_confidence=.01)), STN)[1][0])
        self.assertFalse(A.layer_checks(NS(**cand(confidence=.29, mean_top3_confidence=.9)), STN)[1][0])

    def test_other_species_and_noise_still_fail(self):
        for k in (dict(species="Unlisted bird"), dict(snr_db=14.0), dict(iucn_status="EN")):
            self.assertFalse(A.layer_checks(NS(**cand(**k)), STN)[1][0], k)


class Supersede(unittest.TestCase):
    def test_reanalysis_replaces_automatic_rows_but_never_human_ones(self):
        s = QueueStore(Path(tempfile.mkdtemp()))
        dec = A.make_decider(STN)
        old = dec(pd.DataFrame([cand(clip_id="a"), cand(clip_id="b", start_s=10., end_s=13.), cand(clip_id="c", start_s=20., end_s=23.)]))
        s.ingest(old.assign(audio_path="", spot_check=False), "Audio 2.mp3")
        s.add_quarantine(old.assign(source_file="Audio 2.mp3", gates_failed="L2"))
        s.add_quarantine(old.assign(source_file="Audio 9.mp3", gates_failed="L2", clip_id=["x", "y", "z"]))
        s.apply_action("b", "confirm", reviewer="r")
        s.supersede_auto("Audio 2.mp3", pd.DataFrame([cand(clip_id="n1", start_s=.5, end_s=4.), cand(clip_id="n2", start_s=10., end_s=13.)]))
        self.assertEqual(set(s.load_verified().clip_id), {"b", "c"})                      # a: replaced; b: confirmed by a person; c: no overlap
        self.assertEqual(set(s.load_quarantine().source_file), {"Audio 9.mp3"})


class Tables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _T.AppSmoke.setUpClass.__func__(_T.AppSmoke)
        cls.tmp = Path(_T.AppSmoke.tmp)

    def test_sorted_with_one_top_match_per_recording(self):
        st = run_app(press=["Scan entire data/raw folder"])
        self.assertFalse(st.error.called, texts(st.error))
        tables = [c.args[0] for c in st.dataframe.call_args_list if hasattr(c.args[0], "data") and "Match" in c.args[0].data]
        self.assertGreaterEqual(len(tables), 1)
        for t in tables:
            d = t.data
            conf = "confidence" if "confidence" in d else "original_confidence"
            self.assertEqual(list(d[conf]), sorted(d[conf], reverse=True))
            top = d[d.Match.str.contains("Top Match")]
            self.assertEqual(len(top), d.source_file.nunique())
            for r in top.itertuples():
                self.assertEqual(getattr(r, conf), d[d.source_file == r.source_file][conf].max())
            self.assertEqual(t.to_html().count("rgba(46, 111, 101, 0.28)") > 0, True)
        self.assertIn("still unconfirmed", texts(st.caption))

    def test_start_without_staged_files_explains_itself(self):
        st = run_app(press=["Start Autonomous Watchdog (Process All Field Recordings)"])
        self.assertIn("No recordings are staged", texts(st.info))
        self.assertFalse(st.progress.called and "auto_report" in st.session_state)

    def test_manual_mode_follows_the_sample_rate(self):
        st = run_app()
        idx = [c.kwargs["index"] for c in st.radio.call_args_list if c.args and c.args[0] == "Mode"]
        self.assertEqual(idx, [0])                                                          # first file is 192 kHz: bat
        st = run_app(pick={"Recording": 2})
        self.assertEqual([c.kwargs["index"] for c in st.radio.call_args_list if c.args and c.args[0] == "Mode"], [1])

    def test_an_upload_named_like_a_demo_file_does_not_reach_the_synthetic_matcher(self):
        from cws.audio_io import Audio
        from cws.bird import FeatureOnlyBackend
        from cws.pipeline import run_pipeline
        x = np.random.default_rng(0).normal(0, .05, 32_000 * 6).astype(np.float32)
        r = run_pipeline(Audio(x, 32_000, 1), "ghats_birds_32k.wav", "bird", QueueStore(Path(tempfile.mkdtemp())), bird_backend=FeatureOnlyBackend(), ingest=False)
        self.assertNotIn("Demo", r.backend_name)


if __name__ == "__main__":
    unittest.main()
