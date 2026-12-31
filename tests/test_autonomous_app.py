"""Autonomous Mode in the Streamlit app: toggle default ON, watchdog button, strip, optional-expert-queue caption, roles."""
import sys, unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from cws import security as S
import test_app_smoke as _T
from test_app_smoke import run_app, texts

GO = "Start Autonomous Watchdog (Process All Field Recordings)"
SCAN = "Scan entire data/raw folder"
TOGGLE = "Autonomous Mode (Zero-Human Pipeline)"


class AutonomousApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _T.AppSmoke.setUpClass.__func__(_T.AppSmoke)
        cls.tmp = Path(_T.AppSmoke.tmp)

    def setUp(self):
        for f in ("triage_queue.csv", "verified_dataset.csv", "run_log.csv", "auto_quarantine.csv", "security_audit_log.jsonl"):
            (self.tmp / f).unlink(missing_ok=True)

    def test_toggle_exists_defaults_on_and_button_is_offered(self):
        st = run_app()
        toggles = [c for c in st.toggle.call_args_list if c.args and c.args[0] == TOGGLE]
        self.assertEqual(len(toggles), 1)
        self.assertTrue(toggles[0].kwargs["value"])
        self.assertIn(GO, [c.args[0] for c in st.button.call_args_list if c.args])

    def test_toggle_off_hides_the_watchdog_button(self):
        st = run_app(pick={TOGGLE: False})
        self.assertNotIn(GO, [c.args[0] for c in st.button.call_args_list if c.args])
        self.assertIn("Run pipeline", [c.args[0] for c in st.button.call_args_list if c.args])

    def test_expert_queue_is_labelled_optional(self):
        st = run_app()
        self.assertIn("Optional Post-Hoc Audit Overrides — 0 Human Action Required", texts(st.caption))

    def test_watchdog_runs_hands_free(self):
        st = run_app(press=[SCAN])
        self.assertFalse(st.error.called, texts(st.error))
        md = texts(st.markdown)
        self.assertIn("Published Dataset Precision", md)
        self.assertIn("Reference Benchmark Accuracy", md)
        self.assertIn("Human Interventions Required", md)
        self.assertIn("Verified Conservation Dataset", texts(st.subheader))
        self.assertIn("Auto-Quarantined Noise", texts(st.subheader))
        q = pd.read_csv(self.tmp / "triage_queue.csv", keep_default_na=False)
        self.assertEqual(int((q.status == "pending").sum()), 0)
        a = S.AuditLog(self.tmp / "security_audit_log.jsonl")
        self.assertEqual(a.verify(), (True, None))
        ev = [e["event"] for e in a.entries]
        for name in ("auto_watchdog_start", "auto_publish", "auto_quarantine", "auto_watchdog_done"):
            self.assertIn(name, ev)

    def test_csv_download_needs_the_export_permission(self):
        st = run_app(press=[SCAN])
        self.assertIn("Download published CSV (GPS masked)", [c.args[0] for c in st.download_button.call_args_list if c.args])
        st = run_app(press=[SCAN], role="tech")
        self.assertNotIn("Download published CSV (GPS masked)", [c.args[0] for c in st.download_button.call_args_list if c.args])

    def test_reviewer_role_cannot_start_the_watchdog(self):
        st = run_app(role="reviewer")
        self.assertNotIn(GO, [c.args[0] for c in st.button.call_args_list if c.args])


if __name__ == "__main__":
    unittest.main()
