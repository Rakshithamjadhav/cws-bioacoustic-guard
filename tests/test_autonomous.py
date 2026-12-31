"""Autonomous (zero-human) watchdog: the 4 layers, publish / quarantine, GPS-masked CSV, audit chain and honest badges."""
import hashlib, json, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as NS

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "scripts"))
from cws import autonomous as A
from cws import security as S
from cws import theme
from cws.audio_io import load_audio
from cws.pipeline import run_pipeline
from cws.queue_store import QueueStore

STN = A.Station("REC-A", 11.4, 76.7)
OKBAT = dict(species="Rhinolophus rouxii", confidence=0.95, engine="bat", n_events=20, n_windows=1, snr_db=40.0, kept_frac=1.0,
             agree_frac=1.0, bounds_ok=True, iucn_status="LC")
OKBIRD = dict(species="Montecincla cachinnans", confidence=0.9, engine="bird", n_events=0, n_windows=3, snr_db=30.0, kept_frac=1.0,
              agree_frac=float("nan"), bounds_ok=True, iucn_status="LC")


def row(base, **kw):
    return NS(**{**base, **kw})


class Layers(unittest.TestCase):
    def passes(self, r, stn=STN):
        res = A.layer_checks(r, stn)
        return [res[i][0] for i in range(3)]

    def test_clean_calls_pass_all_three_per_recording_layers(self):
        self.assertEqual(self.passes(row(OKBAT)), [True] * 3)
        self.assertEqual(self.passes(row(OKBIRD)), [True] * 3)

    def test_layer1_low_snr_or_mostly_removed_audio_fails(self):
        self.assertFalse(self.passes(row(OKBAT, snr_db=4.0))[0])
        self.assertFalse(self.passes(row(OKBAT, kept_frac=0.1))[0])

    def test_layer2_single_window_bird_fails_and_bat_needs_agreement_and_band(self):
        for w, c, ok in ((1, 0.79, False), (1, 0.80, True), (2, 0.54, False), (2, 0.55, True), (9, 0.54, False)):
            self.assertEqual(self.passes(row(OKBIRD, species="Unlisted bird", n_windows=w, confidence=c))[1], ok, (w, c))
        # the raw peak decides, not the SNR-fused score shown to people
        self.assertFalse(self.passes(row(OKBIRD, species="Unlisted bird", n_windows=2, confidence=0.70, max_confidence=0.50))[1])
        self.assertTrue(self.passes(row(OKBIRD, n_windows=2, confidence=0.50, max_confidence=0.60))[1])
        self.assertFalse(self.passes(row(OKBAT, agree_frac=0.5))[1])
        self.assertFalse(self.passes(row(OKBAT, bounds_ok=False))[1])
        self.assertFalse(self.passes(row(OKBAT, n_events=2))[1])

    def test_layer2_unidentified_birds_are_never_published(self):
        self.assertFalse(self.passes(row(OKBIRD, species="Unidentified bird"))[1])

    def test_layer3_out_of_range_still_fails(self):
        far = A.Station("X", 28.6, 77.2)                                                   # Delhi: outside the Western Ghats corridor
        self.assertFalse(self.passes(row(OKBIRD), far)[2])

    def test_layer3_is_allowlist_only(self):
        for sp in ("Totally madeup bird", "Melopsittacus undulatus", "Dog"):
            self.assertFalse(self.passes(row(OKBIRD, species=sp))[2], sp)

    def test_threatened_species_need_more_evidence(self):
        self.assertFalse(self.passes(row(OKBIRD, iucn_status="EN", confidence=0.85, n_windows=3))[1])
        self.assertTrue(self.passes(row(OKBIRD, iucn_status="EN", confidence=0.95, n_windows=3))[1])


class DeciderAndLayer4(unittest.TestCase):
    def test_decider_has_no_review_tier(self):
        df = pd.DataFrame([dict(OKBAT, start_s=0.0, end_s=5.0, clip_id="a"), dict(OKBAT, snr_db=2.0, start_s=5.0, end_s=10.0, clip_id="b")])
        out = A.make_decider(STN)(df)
        self.assertEqual(list(out.tier), ["AUTO_VERIFIED", "BACKGROUND"])
        self.assertNotIn("EXPERT_REVIEW", set(out.tier))
        self.assertFalse(out.spot_check.any())
        self.assertIn("L1", out.reason.iloc[1])

    def test_layer4_rejects_impossible_station_metadata(self):
        pub = pd.DataFrame([dict(clip_id="p", station="R1", lat=11.4, lon=76.7, timestamp="2026-12-19T05:40:00+00:00", species="s"),
                            dict(clip_id="q", station="R1", lat=11.9, lon=76.7, timestamp="2026-12-19T05:41:00+00:00", species="s"),
                            dict(clip_id="r", station="R2", lat=-60.0, lon=10.0, timestamp="2026-12-19T05:41:00+00:00", species="s"),
                            dict(clip_id="t", station="R3", lat=11.4, lon=76.7, timestamp="garbage", species="s")])
        bad, _ = A.cross_recorder_check(pub)
        self.assertEqual(set(bad), {"p", "q", "r", "t"})

    def test_layer4_flight_speed_rule_runs_on_distinct_recorders(self):
        pub = pd.DataFrame([dict(clip_id="a", station="R1", lat=11.40, lon=76.70, timestamp="2026-12-19T05:40:00+00:00", species="Rhinolophus rouxii"),
                            dict(clip_id="b", station="R2", lat=11.60, lon=76.70, timestamp="2026-12-19T05:40:30+00:00", species="Rhinolophus rouxii")])
        bad, pairs = A.cross_recorder_check(pub)
        self.assertEqual(bad, {})
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs.iloc[0].verdict, "different_individuals")                  # ~22 km in 30 s: cannot be one animal


class Watchdog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        from generate_samples import generate_everything
        generate_everything(cls.tmp / "samples")
        ms = json.loads((cls.tmp / "samples" / "samples_manifest.json").read_text())
        cls.items = [dict(name=m["file"], mode=m["mode"], te=m["time_expansion"], station=A.Station(*A.DEMO_STATIONS[i % 3]),
                          loader=(lambda m=m: load_audio(cls.tmp / "samples" / m["file"], m["time_expansion"]))) for i, m in enumerate(ms)]
        cls.store = QueueStore(cls.tmp / "store")
        cls.audit = S.AuditLog()
        cls.rep = A.run_watchdog(cls.items, cls.store, run_pipeline, audit=cls.audit)
        cls.bench = A.run_benchmark(cls.tmp / "store", run_pipeline)

    def test_no_errors_and_every_recording_processed(self):
        self.assertEqual(self.rep.errors, [])
        self.assertEqual(len(self.rep.recordings), len(self.items))

    def test_nothing_waits_for_a_human(self):
        q = self.store.load_queue()
        self.assertEqual(int((q.status == "pending").sum()), 0)
        self.assertEqual(self.rep.human_actions_required, 0)

    def test_published_go_to_verified_dataset_and_quarantine_is_separate(self):
        v = self.store.load_verified()
        self.assertEqual(len(v), len(self.rep.published))
        self.assertEqual(set(v.action), {"auto"})
        qn = self.store.load_quarantine()
        self.assertEqual(len(qn), len(self.rep.quarantined))
        self.assertTrue(len(qn) > 0)                                                        # the ambiguous synthetic calls are held back
        self.assertFalse(set(qn.clip_id) & set(v.clip_id))
        self.assertTrue(qn.gates_failed.str.contains("L").all())

    def test_zero_false_positives_on_labelled_reference_recordings(self):
        self.assertGreater(self.rep.labelled_published, 0)
        self.assertEqual(self.rep.labelled_false_positives, 0)
        self.assertEqual(self.rep.precision, 1.0)

    def test_every_published_row_passed_all_four_layers(self):
        p = self.rep.published
        self.assertTrue(len(p) > 0)
        self.assertTrue(p[["gate_l1", "gate_l2", "gate_l3", "gate_l4"]].all().all())

    def test_csv_is_gps_masked_and_hash_matches_file_and_audit(self):
        f = self.tmp / "store" / "autonomous_published.csv"
        self.assertEqual(hashlib.sha256(f.read_bytes()).hexdigest(), self.rep.csv_sha256)
        df = pd.read_csv(f)
        self.assertTrue(((df.lat * 10).round(6) % 1 == 0).all())                          # 1 decimal only
        self.assertNotIn("11.4030", f.read_text())
        pub = [e for e in self.audit.entries if e["event"] == "auto_publish"][0]
        self.assertEqual(pub["detail"]["csv_sha256"], self.rep.csv_sha256)

    def test_audit_events_and_chain(self):
        ev = [e["event"] for e in self.audit.entries]
        self.assertEqual(ev, ["auto_watchdog_start", "auto_publish", "auto_quarantine", "auto_watchdog_done"])
        self.assertEqual(self.audit.verify(), (True, None))

    def test_benchmark_is_computed_and_perfect_with_clean_negative_controls(self):
        self.assertEqual(self.bench.n_clips, 15)
        self.assertEqual(self.bench.n_correct, 15, [d for d in self.bench.detail if not d[2]])
        self.assertEqual(self.bench.controls_published, 0)
        self.assertGreater(self.bench.n_controls, 0)

    def test_badges_are_computed_values(self):
        b = A.badges(self.rep, self.bench)
        self.assertEqual(b[0][0] + ": " + b[0][1], "Published Dataset Precision: 100% (0 False Positives Passed Gate)")
        self.assertEqual(b[1][0] + ": " + b[1][1], "Reference Benchmark Accuracy: 100%")
        self.assertEqual(b[2][0] + ": " + b[2][1], "Human Interventions Required: 0")


class HonestBadges(unittest.TestCase):
    def test_unlabelled_run_does_not_claim_a_precision(self):
        rep = A.WatchdogReport(published=pd.DataFrame({"a": [1, 2]}))
        label, value, note, ok = A.badges(rep, None)[0]
        self.assertEqual(value, "not measurable")
        self.assertFalse(ok)
        self.assertIn("ground-truth", note)

    def test_a_false_positive_lowers_the_badge(self):
        rep = A.WatchdogReport(labelled_published=10, labelled_false_positives=1)
        self.assertEqual(A.badges(rep, None)[0][1], "90% (1 False Positives Passed Gate)")
        self.assertFalse(A.badges(rep, None)[0][3])

    def test_imperfect_benchmark_is_shown_as_is(self):
        bm = A.Benchmark(15, 14, 4, 0, [])
        self.assertEqual(A.badges(A.WatchdogReport(), bm)[1][1], "93%")

    def test_true_positive_rule(self):
        truth = A.REFERENCE_TRUTH["ghats_bats_192k.wav"]
        self.assertTrue(A.is_true_positive(NS(species="Rhinolophus rouxii", start_s=0.0, end_s=5.0), truth))
        self.assertFalse(A.is_true_positive(NS(species="Rhinolophus rouxii", start_s=20.0, end_s=25.0), truth))
        self.assertFalse(A.is_true_positive(NS(species="Scotophilus heathii", start_s=0.0, end_s=5.0), truth))


class Styling(unittest.TestCase):
    def test_strip_html_escapes_and_marks_warn(self):
        h = theme.auto_strip_html([("<b>x</b>", "1", "n", True), ("L", "v", "n", False)])
        self.assertNotIn("<b>x</b>", h)
        self.assertIn("cws-ab-ok", h); self.assertIn("cws-ab-warn", h)

    def test_css_in_every_mode_without_forbidden_hues(self):
        from test_theme_mask import hue_problems
        for mode in theme.MODES:
            css = theme.build_css(mode)
            self.assertIn(".cws-ab-strip", css)
            self.assertEqual(hue_problems(css), [])
        self.assertNotIn("#0E1116", theme._auto_css(True))                                  # light strip carries no dark surface


if __name__ == "__main__":
    unittest.main()
