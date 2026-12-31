"""Automatic Bird / Bat / Dual router, its use inside the watchdog, and the multi-file dropzone."""
import io, json, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "scripts"))
from cws import autonomous as A
from cws import router, synth, theme
from cws import security as S
from cws.audio_io import load_audio
from cws.pipeline import run_pipeline
from cws.queue_store import QueueStore
import test_app_smoke as _T
from test_app_smoke import run_app, texts


def wav_bytes(x, sr):
    b = io.BytesIO()
    wavfile.write(b, sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))
    return b.getvalue()


def dual_clip():
    sr = 192_000
    x = synth.make_ghats_bat_recording(20.0, sr, seed=5)
    for t0 in (3.0, 3.8, 4.6, 8.0, 8.8, 9.6, 13.0, 13.8, 14.6):
        synth.add_bird_note(x, sr, t0, f0=4300, dur_s=0.35, amp=0.25)
    return x.astype(np.float32), sr


class Router(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        from generate_samples import generate_everything
        generate_everything(cls.tmp / "samples")
        cls.ms = json.loads((cls.tmp / "samples" / "samples_manifest.json").read_text())

    def test_every_demo_sample_is_tagged_from_the_audio_alone(self):
        want = {"bird": router.BIRD, "bat": router.BAT}
        for m in self.ms:
            a = load_audio(self.tmp / "samples" / m["file"], m["time_expansion"])
            r = router.route(a.samples, a.sr)
            self.assertEqual(r.domain, want[m["mode"]], m["file"])
            self.assertEqual(r.engines, ("bird",) if m["mode"] == "bird" else ("bat",))

    def test_low_sample_rate_is_always_bird(self):
        x = synth.forest_noise(10.0, 22_050, np.random.default_rng(1))
        self.assertEqual(router.route(x, 22_050).domain, router.BIRD)

    def test_both_birdsong_and_bat_pulses_run_both_engines(self):
        x, sr = dual_clip()
        r = router.route(x, sr)
        self.assertEqual(r.domain, router.DUAL)
        self.assertEqual(set(r.engines), {"bat", "bird"})

    def test_high_rate_noise_only_is_not_called_dual(self):
        x = synth.forest_noise(15.0, 192_000, np.random.default_rng(2), rain=0.02, wind=0.05, drops_per_s=3, drop_amp=0.1)
        self.assertNotEqual(router.route(x, 192_000).domain, router.DUAL)

    def test_badge_text(self):
        self.assertEqual(router.route(np.zeros(32_000 * 5, np.float32), 32_000).badge, "Auto-Detected Domain: Bird (Avian)")
        h = theme.domain_badge_html("Bat (Ultrasonic)")
        self.assertIn("Auto-Detected Domain: Bat (Ultrasonic)", h)
        self.assertNotIn("<script", theme.domain_table_html([dict(name="<script>", domain="x", mode="m", station="s", why="<b>")]))


class WatchdogRouting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        x, sr = dual_clip()
        (cls.tmp / "dual.wav").write_bytes(wav_bytes(x, sr))
        from generate_samples import generate_everything
        generate_everything(cls.tmp / "samples")
        cls.store = QueueStore(cls.tmp / "store")
        items = [dict(name="dual.wav", loader=lambda: load_audio(cls.tmp / "dual.wav"), te=1, mode="bird", station=A.Station("REC-A", 11.4, 76.7)),
                 dict(name="ghats_birds_32k.wav", loader=lambda: load_audio(cls.tmp / "samples" / "ghats_birds_32k.wav"), te=1, mode="bat",
                      station=A.Station("REC-B", 11.4, 76.7))]                # wrong manual modes are ignored
        cls.rep = A.run_watchdog(items, cls.store, run_pipeline)

    def test_domains_recorded_per_file_and_manual_mode_ignored(self):
        d = {r["name"]: r for r in self.rep.recordings}
        self.assertEqual(d["dual.wav"]["domain"], router.DUAL)
        self.assertEqual(d["ghats_birds_32k.wav"]["domain"], router.BIRD)
        self.assertEqual(d["ghats_birds_32k.wav"]["mode"], "bird")
        self.assertEqual(self.store.load_domains()["dual.wav"], router.DUAL)
        self.assertEqual(self.rep.errors, [])

    def test_dual_file_ran_both_engines(self):
        runs = pd.read_csv(self.tmp / "store" / "run_log.csv")
        self.assertEqual(set(runs[runs.source_file == "dual.wav"]["mode"].iloc[0].split("+")), {"bat", "bird"})
        self.assertEqual(len(runs[runs.source_file == "dual.wav"]), 1)                 # one KPI row per file, no double counting

    def test_published_csv_carries_the_domain(self):
        df = pd.read_csv(self.tmp / "store" / "autonomous_published.csv")
        self.assertIn("domain", df)
        self.assertTrue(df.domain.isin([router.BIRD, router.BAT, router.DUAL]).all())
        self.assertEqual(set(df[df.source_file == "ghats_birds_32k.wav"].domain), {router.BIRD})


GO = "Start Autonomous Watchdog (Process All Field Recordings)"
DROP = "Drop field recordings into Autonomous Watchdog (.wav, .mp3, .flac)"


class Dropzone(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _T.AppSmoke.setUpClass.__func__(_T.AppSmoke)
        cls.tmp = Path(_T.AppSmoke.tmp)

    def setUp(self):
        for f in ("triage_queue.csv", "verified_dataset.csv", "run_log.csv", "auto_quarantine.csv", "auto_domains.csv", "security_audit_log.jsonl"):
            (self.tmp / f).unlink(missing_ok=True)
        for p in (self.tmp / "raw").glob("drop_*"):
            p.unlink()

    def up(self, name, data):
        return NS(name=name, getvalue=lambda: data, read=lambda: data)

    def run_with(self, files, **kw):
        import test_app_smoke as T
        orig = T.make_streamlit

        def patched(**k):
            st = orig(**k)
            st.file_uploader.side_effect = lambda label, *a, **kk: files if label == DROP else None
            return st
        T.make_streamlit = patched
        try:
            return run_app(**kw)
        finally:
            T.make_streamlit = orig

    def test_uploader_label_type_and_multiple(self):
        st = run_app()
        c = [c for c in st.file_uploader.call_args_list if c.args and c.args[0] == DROP]
        self.assertEqual(len(c), 1)
        self.assertEqual(c[0].kwargs["type"], ["wav", "mp3", "flac"])
        self.assertTrue(c[0].kwargs["accept_multiple_files"])

    def test_dropped_file_is_saved_and_processed_without_a_click(self):
        x, sr = dual_clip()
        st = self.run_with([self.up("drop_field1.wav", wav_bytes(x, sr))])
        self.assertFalse(st.error.called, texts(st.error))
        self.assertTrue((self.tmp / "raw" / "drop_field1.wav").exists())
        self.assertIn("Auto-Detected Domain", texts(st.markdown))
        self.assertEqual(S.AuditLog(self.tmp / "security_audit_log.jsonl").verify(), (True, None))
        ev = [e["event"] for e in S.AuditLog(self.tmp / "security_audit_log.jsonl").entries]
        self.assertIn("auto_watchdog_start", ev)
        self.assertEqual(pd.read_csv(self.tmp / "auto_domains.csv").domain.iloc[0], router.DUAL)

    def test_bad_names_and_types_are_refused(self):
        st = self.run_with([self.up("../../evil.wav", b"x"), self.up("notes.txt", b"hello")])
        self.assertFalse((self.tmp / "evil.wav").exists())
        self.assertFalse((self.tmp.parent / "evil.wav").exists())
        self.assertTrue(st.error.called)


if __name__ == "__main__":
    unittest.main()
