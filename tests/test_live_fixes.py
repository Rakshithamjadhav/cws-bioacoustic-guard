"""Stored benchmark, percentage progress, no lost uploads, a row per file, Ghats L2 rule, Protected Audio Vault."""
import hashlib, io, json, re, runpy, stat, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np
import pandas as pd
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from cws import autonomous as A, bird, security as S, theme
from cws.audio_io import load_audio
from cws.pipeline import run_pipeline
from cws.queue_store import QueueStore
from cws.vault import AudioVault, VaultError
import test_app_smoke as _T
from test_app_smoke import make_streamlit, run_app, texts

GO = "Start Autonomous Watchdog (Process All Field Recordings)"
DROP = "Drop field recordings into Autonomous Watchdog (.wav, .mp3, .flac)"
STN = A.Station("R", 11.403, 76.695)


def wav(seed, sr=32_000, s=6):
    b = io.BytesIO()
    wavfile.write(b, sr, (0.05 * np.random.default_rng(seed).standard_normal(sr * s) * 32767).astype(np.int16))
    return b.getvalue()


def up(name, data):
    return NS(name=name, getvalue=lambda: data)


class StoredBenchmark(unittest.TestCase):
    def test_shipped_result_describes_the_shipped_code(self):
        b = A.load_benchmark()
        self.assertTrue(b.current, "run scripts/run_benchmark.py: the stored benchmark is older than the code")
        self.assertEqual((b.n_correct, b.n_clips, b.controls_published), (15, 15, 0))
        self.assertIn("Stored result, measured", A.badges(A.WatchdogReport(), b)[1][2])

    def test_result_from_other_code_is_not_shown_as_a_clean_pass(self):
        d = Path(tempfile.mkdtemp())
        A.save_benchmark(A.Benchmark(15, 15, 4, 0, []), d / "benchmark_result.json")
        with mock.patch.object(A, "code_fingerprint", lambda: "changed"):
            badge = A.badges(A.WatchdogReport(), A.load_benchmark(d))[1]
        self.assertFalse(badge[3])
        self.assertIn("Re-run Benchmark", badge[2])

    def test_own_rerun_is_preferred_and_garbage_is_ignored(self):
        d = Path(tempfile.mkdtemp())
        A.save_benchmark(A.Benchmark(15, 14, 4, 0, []), d / "benchmark_result.json")
        self.assertEqual(A.load_benchmark(d).n_correct, 14)
        (d / "benchmark_result.json").write_text("{broken")
        self.assertEqual(A.load_benchmark(d).n_correct, 15)


class GhatsRule(unittest.TestCase):
    def l2(self, sp="Cyornis pallidipes", snr=20.0, peak=.31, w=1, w25=1, iucn="LC"):
        r = NS(species=sp, confidence=.2, engine="bird", n_events=0, n_windows=w, n_windows_025=w25, max_confidence=peak, snr_db=snr, kept_frac=1.0,
               agree_frac=float("nan"), bounds_ok=True, iucn_status=iucn)
        out = A.layer_checks(r, STN)
        return out[1][0], out["l2_rule"]

    def test_named_species_pass_at_the_requested_thresholds_and_are_tagged(self):
        for sp in ("Cyornis pallidipes", "Myophonus horsfieldii", "Montecincla cachinnans", "Sholicola major", "Pellorneum ruficeps"):
            self.assertEqual(self.l2(sp), (True, "ghats"), sp)
        self.assertEqual(self.l2(peak=.26, w=2, w25=2), (True, "ghats"))
        self.assertEqual(self.l2(peak=.85), (True, "standard"))

    def test_boundaries_and_exclusions(self):
        self.assertFalse(self.l2(peak=.29)[0])
        self.assertFalse(self.l2(snr=14.9)[0])
        self.assertFalse(self.l2(peak=.26, w=2, w25=1)[0])                 # the second window is below 0.25
        self.assertFalse(self.l2(sp="Unlisted bird")[0])
        self.assertFalse(self.l2(iucn="EN")[0])                            # endangered species keep the strict rule

    def test_rule_is_visible_in_reason_and_csv(self):
        df = pd.DataFrame([dict(species="Cyornis pallidipes", common_name="", confidence=.2, engine="bird", n_events=0, n_windows=1, n_windows_025=1,
                                max_confidence=.33, snr_db=20., kept_frac=1., agree_frac=float("nan"), bounds_ok=True, iucn_status="LC", start_s=0.,
                                end_s=3., clip_id="c")])
        out = A.make_decider(STN)(df)
        self.assertIn("Ghats species rule", out.reason.iloc[0])
        self.assertIn("ghats", A.masked_csv(out).decode().splitlines()[1])

    def test_window_count_uses_raw_scores(self):
        d = pd.DataFrame([dict(start_s=i, end_s=i + 3, species="A", common_name="", confidence=.9, raw_confidence=c) for i, c in enumerate((.2, .25, .3))])
        self.assertEqual(bird.merge_detections(d).n_windows_025.iloc[0], 2)


class RowsAndProgress(unittest.TestCase):
    def test_every_file_gets_an_outcome_and_progress_is_monotonic(self):
        tmp = Path(tempfile.mkdtemp())
        for i in range(10):
            (tmp / f"Audio {i}.wav").write_bytes(wav(i))
        (tmp / "Audio 4.wav").write_bytes(b"not audio")
        items = [dict(name=p.name, te=1, station=STN, loader=(lambda p=p: load_audio(p))) for p in sorted(tmp.glob("*.wav"))]
        seen = []
        rep = A.run_watchdog(items, QueueStore(tmp / "s"), run_pipeline, stage=lambda i, n, name, f: seen.append((i + f) / n))
        rows = {r["name"]: r for r in rep.recordings + rep.failed}
        self.assertEqual(set(rows), {f"Audio {i}.wav" for i in range(10)})
        self.assertIn("Could not be processed", rows["Audio 4.wav"]["outcome"])
        self.assertTrue(all(r["outcome"] for r in rows.values()))
        self.assertEqual(seen, sorted(seen))
        html = theme.domain_table_html(rows.values())
        self.assertEqual(html.count("<tr>"), 11)

    def test_outcome_names_the_best_rejected_candidate(self):
        q = pd.DataFrame([dict(species="X y", confidence=.2, max_confidence=.2, tier="BACKGROUND", clip_id="a", reason="L2: weak"),
                          dict(species="Z w", confidence=.1, max_confidence=.4, tier="BACKGROUND", clip_id="b", reason="L2: weaker SNR")])
        out = A._outcome({}, [q], {})
        self.assertIn("Best candidate Z w (0.40): L2: weaker SNR", out)

    def test_a_file_with_only_out_of_region_birds_says_so(self):
        import types
        pkg = types.ModuleType("birdnetlib")
        pkg.Recording = lambda *a, **k: NS(analyze=lambda: None, detections=[dict(start_time=0., end_time=3., scientific_name="Junco hyemalis",
                                           common_name="", confidence=.97, is_predicted_for_location_and_date=False)])
        be = bird.BirdNETBackend.__new__(bird.BirdNETBackend); be._analyzer = object()
        tmp = Path(tempfile.mkdtemp()); (tmp / "a.wav").write_bytes(wav(1))
        with mock.patch.dict(sys.modules, {"birdnetlib": pkg}):
            rep = A.run_watchdog([dict(name="a.wav", te=1, station=STN, loader=lambda: load_audio(tmp / "a.wav"))], QueueStore(tmp / "s"),
                                 lambda *a, **k: run_pipeline(*a, **{**k, "use_gate": False}), bird_backend=be)
        self.assertIn("L3: Rejected — species outside Western & Eastern Ghats of India: Junco hyemalis (raw score 0.97)", rep.recordings[0]["outcome"])
        self.assertEqual(len(rep.published), 0)

    def test_bar_is_sage_teal_in_every_mode(self):
        for m in theme.MODES:
            self.assertRegex(theme.build_css(m), r"st-key-auto_progress [^{]*\{background:#2E6F65 !important;\}")


class App(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _T.AppSmoke.setUpClass.__func__(_T.AppSmoke)
        cls.tmp = Path(_T.AppSmoke.tmp)

    def setUp(self):
        import shutil
        shutil.rmtree(self.tmp / "vault", ignore_errors=True)
        for f in ("triage_queue.csv", "verified_dataset.csv", "run_log.csv", "auto_quarantine.csv", "auto_domains.csv", "security_audit_log.jsonl"):
            (self.tmp / f).unlink(missing_ok=True)
        for p in (self.tmp / "raw").glob("Audio*"):
            p.unlink()

    def run_files(self, files, session=None, **kw):
        st = make_streamlit(**kw)
        st.file_uploader.side_effect = lambda label, *a, **k: files if label == DROP else None
        if session is not None:
            st.session_state.update(session)
        try:
            runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
        except KeyboardInterrupt:
            pass
        return st

    def rows(self, st):
        return set(st.session_state.get("auto_rows", {}))

    def test_all_dropped_files_run_in_one_batch(self):
        names = [f"Audio {i}.wav" for i in range(2, 12)]
        st = self.run_files([up(n, wav(i)) for i, n in enumerate(names)])
        self.assertFalse(st.error.called, texts(st.error))
        self.assertEqual(self.rows(st), set(names))
        self.assertEqual(st.session_state["auto_pending"], [])
        bar = [c.kwargs.get("text", "") for c in st.progress.return_value.progress.call_args_list]
        self.assertTrue(any(re.match(r"Processing file 6 of 10 \(\d+%\): ", t) for t in bar), bar[:5])
        self.assertIn("(100%)", bar[-1])
        self.assertNotIn("benchmark", " ".join(bar).lower())

    def test_a_restart_in_the_middle_of_a_batch_loses_nothing(self):
        two, three = up("Audio 2.wav", wav(2)), up("Audio 3.wav", wav(3))
        with mock.patch.object(A, "run_watchdog", side_effect=KeyboardInterrupt):      # like Streamlit's rerun: a BaseException
            first = self.run_files([two])
        self.assertEqual(first.session_state["auto_pending"], ["Audio 2.wav"])
        keep = {k: v for k, v in first.session_state.items() if k.startswith("auto_") and k in ("auto_pending", "auto_seen", "auto_staged")}
        st = self.run_files([two, three], session=keep)
        self.assertEqual(self.rows(st), {"Audio 2.wav", "Audio 3.wav"})

    def test_same_audio_under_two_names_is_processed_twice(self):
        d = wav(7)
        st = self.run_files([up("Audio 2.wav", d), up("Audio 3.wav", d)])
        self.assertEqual(self.rows(st), {"Audio 2.wav", "Audio 3.wav"})

    def test_benchmark_runs_only_on_request(self):
        with mock.patch.object(A, "run_benchmark", side_effect=AssertionError("benchmark ran")) as rb:
            st = self.run_files([up("Audio 2.wav", wav(1))])
        self.assertFalse(rb.called)
        self.assertIn("Reference Benchmark Accuracy", texts(st.markdown))
        with mock.patch.object(A, "run_benchmark", return_value=A.Benchmark(15, 15, 4, 0, [])) as rb:
            self.run_files([up("Audio 2.wav", wav(1))], press=["Re-run Benchmark"])
        self.assertTrue(rb.call_args.kwargs["force"])
        (self.tmp / "benchmark_result.json").unlink()

    def test_uploads_are_archived_and_audited(self):
        d = wav(5)
        self.run_files([up("Audio 2.wav", d)])
        e = AudioVault(self.tmp / "vault").entries()
        self.assertEqual([(x["name"], x["sha256"]) for x in e], [("Audio 2.wav", hashlib.sha256(d).hexdigest())])
        log = S.AuditLog(self.tmp / "security_audit_log.jsonl")
        self.assertEqual(log.verify(), (True, None))
        self.assertIn("vault_store", [x["event"] for x in log.entries])

    def events(self):
        return [x["event"] for x in S.AuditLog(self.tmp / "security_audit_log.jsonl").entries]

    def test_vault_is_invisible_until_step_up(self):
        AudioVault(self.tmp / "vault").store(wav(1), "Audio 2.wav")
        st = run_app(press=["Open recording"])
        self.assertIn("LOCKED — Anti-Poaching Masking & Audio Vault Firewall Active", texts(st.markdown))
        self.assertIn("All ingested field audio recordings are stored in the firewalled Audio Vault and locked behind Step-Up OTP verification", texts(st.caption))
        self.assertNotIn("Protected Audio Vault", texts(st.subheader))
        self.assertNotIn("vault_open", self.events())
        for role in ("tech", "reviewer"):
            self.assertNotIn("Protected Audio Vault", texts(run_app(role=role, press=["Open recording"]).subheader))

    def test_unlocked_lead_can_open_and_download_with_audit(self):
        d = wav(1)
        AudioVault(self.tmp / "vault").store(d, "Audio 2.wav")
        st = run_app(unlock=True, press=["Open recording"])
        self.assertIn("Protected Audio Vault", texts(st.subheader))
        dl = [c for c in st.download_button.call_args_list if c.kwargs.get("key") == "vault_dl"][0]
        self.assertEqual(dl.args[1], d)
        dl.kwargs["on_click"](*dl.kwargs["args"])
        self.assertEqual([e for e in self.events() if e.startswith("vault")], ["vault_open", "vault_download"])

    def test_tampered_recording_is_refused_and_logged(self):
        v = AudioVault(self.tmp / "vault")
        e, _ = v.store(wav(1), "Audio 2.wav")
        (v.root / f"{e['sha256']}.wav").write_bytes(b"changed")
        st = run_app(unlock=True, press=["Open recording"])
        self.assertIn("vault_integrity_failed", self.events())
        self.assertNotIn("vault_dl", [c.kwargs.get("key") for c in st.download_button.call_args_list])


class VaultStore(unittest.TestCase):
    def test_dedupe_permissions_and_path_safety(self):
        v = AudioVault(Path(tempfile.mkdtemp()) / "vault")
        e, new = v.store(b"abc", "../../x/Audio 1.mp3")
        self.assertTrue(new)
        self.assertEqual(e["name"], "Audio 1.mp3")
        self.assertFalse(v.store(b"abc", "Audio 1.mp3")[1])
        self.assertTrue(v.store(b"abc", "copy.mp3")[1])                       # second name, same bytes: listed, stored once
        self.assertEqual(len(list(v.root.glob("*.mp3"))), 1)
        self.assertEqual(v.read(e["sha256"], ".mp3"), b"abc")
        if sys.platform != "win32":
            self.assertEqual(stat.S_IMODE((v.root / f"{e['sha256']}.mp3").stat().st_mode), 0o600)
        for sha, ext in (("../../etc/passwd", ".wav"), ("a" * 64, "/../x")):
            with self.assertRaises(VaultError):
                v.read(sha, ext)
        with self.assertRaises(VaultError):
            v.store(b"x", "a.exe")

    def test_no_coordinates_in_the_manifest(self):
        v = AudioVault(Path(tempfile.mkdtemp()))
        v.store(b"abc", "a.wav", source="demo", stored_by="x@y.org")
        self.assertFalse({"lat", "lon"} & set(json.loads(v.manifest.read_text())))

    def test_events_have_categories(self):
        for e in ("vault_store", "vault_open", "vault_download", "vault_denied", "vault_integrity_failed"):
            self.assertNotEqual(theme.audit_category(e)[1], "System Event")
            self.assertEqual(sum(e in (v or ()) for v in S.AUDIT_FILTERS.values()), 1)


if __name__ == "__main__":
    unittest.main()
