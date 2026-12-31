"""TFLite lock + one clean retry, L3 allowlist, data/raw isolation for the watchdog dropzone."""
import json, sys, tempfile, threading, time, types, unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from cws import autonomous as A
from cws import bird
import test_app_smoke as _T
from test_app_smoke import run_app

REF = "RuntimeError: There is at least 1 reference to internal data in the interpreter"


def backend_with(analyzer_cls, recording):
    pkg = types.ModuleType("birdnetlib"); pkg.Recording = recording
    be = bird.BirdNETBackend.__new__(bird.BirdNETBackend)
    be._analyzer_cls = analyzer_cls
    be._analyzer = bird.shared_analyzer(analyzer_cls)
    return be, pkg


CLIP = np.random.default_rng(0).normal(0, 0.1, 32_000 * 4).astype(np.float32)


class TfliteLock(unittest.TestCase):
    def test_reference_error_rebuilds_the_analyzer_once_and_retries_cleanly(self):
        built, calls = [], []

        class An:
            def __init__(self):
                built.append(self)

        def rec(analyzer, path, **k):
            def analyze():
                calls.append(analyzer)
                if len(calls) == 1:
                    raise RuntimeError("There is at least 1 reference to internal data in the interpreter")
            return NS(analyze=analyze, detections=[dict(start_time=0.0, end_time=3.0, scientific_name="Ficedula nigrorufa", common_name="x", confidence=0.9)])
        be, pkg = backend_with(An, rec)
        with mock.patch.dict(sys.modules, {"birdnetlib": pkg}):
            df = be.predict(CLIP, 32_000)
        self.assertEqual(len(df), 1)
        self.assertEqual(len(built), 2)                                                     # a fresh Analyzer was built...
        self.assertIsNot(calls[0], calls[1])                                                # ...and used for the retry
        self.assertIs(bird.shared_analyzer(An), built[1])                                   # and is the one now cached

    def test_a_second_failure_is_reported_not_looped(self):
        class An: pass

        def rec(analyzer, path, **k):
            return NS(analyze=lambda: (_ for _ in ()).throw(RuntimeError(REF.split(": ", 1)[1])), detections=[])
        be, pkg = backend_with(An, rec)
        with mock.patch.dict(sys.modules, {"birdnetlib": pkg}), self.assertRaises(bird.BirdBackendError):
            be.predict(CLIP, 32_000)

    def test_other_errors_do_not_trigger_a_rebuild(self):
        built = []

        class An:
            def __init__(self):
                built.append(1)

        def rec(analyzer, path, **k):
            return NS(analyze=lambda: (_ for _ in ()).throw(ValueError("bad audio")), detections=[])
        be, pkg = backend_with(An, rec)
        n = len(built)
        with mock.patch.dict(sys.modules, {"birdnetlib": pkg}), self.assertRaises(bird.BirdBackendError):
            be.predict(CLIP, 32_000)
        self.assertEqual(len(built), n)

    def test_inference_is_serialised_across_threads(self):
        class An: pass
        active, peak, lock = [0], [0], threading.Lock()

        def rec(analyzer, path, **k):
            def analyze():
                with lock:
                    active[0] += 1; peak[0] = max(peak[0], active[0])
                time.sleep(0.05)
                with lock:
                    active[0] -= 1
            return NS(analyze=analyze, detections=[])
        be, pkg = backend_with(An, rec)
        with mock.patch.dict(sys.modules, {"birdnetlib": pkg}):
            ts = [threading.Thread(target=be.predict, args=(CLIP, 32_000)) for _ in range(5)]
            [t.start() for t in ts]; [t.join() for t in ts]
        self.assertEqual(peak[0], 1)


class L3Allowlist(unittest.TestCase):
    NAMED = ["Myophonus horsfieldii", "Cyornis pallidipes", "Cyornis tickelliae", "Montecincla cachinnans", "Sholicola major",
             "Pellorneum ruficeps", "Acrocephalus dumetorum", "Phylloscopus trochiloides", "Cinnyris minimus"]

    def test_named_species_are_on_the_allowlist_and_pass_l3(self):
        cfg = json.loads((ROOT / "config" / "regional_birds.json").read_text())
        names = {e["scientific_name"] for e in cfg["allowlist"]}
        self.assertGreaterEqual(len(names), 100)
        stn = A.Station("REC-A", 11.4, 76.7)
        base = dict(confidence=0.9, engine="bird", n_events=0, n_windows=3, snr_db=30.0, kept_frac=1.0, agree_frac=float("nan"),
                    bounds_ok=True, iucn_status="LC")
        for s in self.NAMED:
            self.assertIn(s, names, s)
            self.assertTrue(A.layer_checks(NS(species=s, **base), stn)[2][0], s)
            self.assertTrue(A.on_allowlist(s))

    def test_membership(self):
        for s in ("Melopsittacus undulatus", "Gallus gallus domesticus", "Human vocal", "Something new"):
            self.assertFalse(A.on_allowlist(s), s)
        self.assertTrue(A.on_allowlist("Gallus gallus"))                                     # Red Junglefowl is a wild bird of the Eastern Ghats

    def test_range_checked_species_keep_their_corridor_rule(self):
        far = A.Station("X", 28.6, 77.2)
        r = NS(species="Montecincla cachinnans", confidence=0.9, engine="bird", n_events=0, n_windows=3, snr_db=30.0, kept_frac=1.0,
               agree_frac=float("nan"), bounds_ok=True, iucn_status="NT")
        self.assertFalse(A.layer_checks(r, far)[2][0])

    def test_unlisted_species_is_quarantined_by_l3_alone(self):
        import pandas as pd
        df = pd.DataFrame([dict(species="Some unlisted warbler", common_name="", confidence=0.99, engine="bird", n_events=0, n_windows=9,
                                snr_db=40.0, kept_frac=1.0, agree_frac=float("nan"), bounds_ok=True, iucn_status="NE", start_s=0.0, end_s=5.0, clip_id="c")])
        out = A.make_decider(A.Station("REC-A", 11.4, 76.7))(df).iloc[0]
        self.assertEqual((out.tier, out.gate_l1, out.gate_l2, out.gate_l3), ("BACKGROUND", True, True, False))
        self.assertIn("L3: Rejected — species outside Western & Eastern Ghats of India", out.reason)


class RawIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _T.AppSmoke.setUpClass.__func__(_T.AppSmoke)
        cls.tmp = Path(_T.AppSmoke.tmp)

    def setUp(self):
        self.raw = self.tmp / "raw"
        self.raw.mkdir(exist_ok=True)
        for f in ("triage_queue.csv", "verified_dataset.csv", "run_log.csv", "auto_quarantine.csv", "auto_domains.csv", "security_audit_log.jsonl"):
            (self.tmp / f).unlink(missing_ok=True)
        import wave
        self.old = self.raw / "stale_old_session.wav"
        with wave.open(str(self.old), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(32_000); w.writeframes(b"\x00\x00" * 32_000 * 6)

    def tearDown(self):
        self.old.unlink(missing_ok=True)

    def domains(self):
        p = self.tmp / "auto_domains.csv"
        import pandas as pd
        return set(pd.read_csv(p).source_file) if p.exists() else set()

    def test_start_ignores_stale_raw_files(self):
        run_app(press=["Start Autonomous Watchdog (Process All Field Recordings)"])
        self.assertNotIn("stale_old_session.wav", self.domains())

    def test_scan_button_processes_the_whole_raw_folder(self):
        run_app(press=["Scan entire data/raw folder"])
        self.assertIn("stale_old_session.wav", self.domains())

    def test_buttons_exist(self):
        st = run_app()
        labels = [c.args[0] for c in st.button.call_args_list if c.args]
        for b in ("Scan entire data/raw folder", "Clear staged raw files"):
            self.assertIn(b, labels)

    def test_clear_only_removes_files_staged_this_session(self):
        src = (ROOT / "app.py").read_text()
        body = src[src.index("def clear_staged"):src.index("def save_dropped")]
        self.assertIn("auto_staged", body)
        self.assertIn("p.parent == RAW.resolve()", body)
        self.assertIn("auto_drop_gen", body)


if __name__ == "__main__":
    unittest.main()
