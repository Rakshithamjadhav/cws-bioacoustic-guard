"""Expert queue: Accept / Validate / Reject buttons, session counters, audit trail and styling."""
import json, sys, unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from cws import security as S
from cws import theme
import test_app_smoke as _T
from test_app_smoke import run_app, texts
from test_theme_mask import hue_problems


class QueueActions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _T.AppSmoke.setUpClass.__func__(_T.AppSmoke)
        cls.tmp = Path(_T.AppSmoke.tmp)

    def setUp(self):
        for f in ("triage_queue.csv", "verified_dataset.csv", "run_log.csv", "security_audit_log.jsonl"):
            (self.tmp / f).unlink(missing_ok=True)
        run_app(press=["Run pipeline"])                              # fills the queue (2 pending, 1 auto-verified)

    def queue(self):
        return pd.read_csv(self.tmp / "triage_queue.csv", keep_default_na=False)

    def verified(self):
        return pd.read_csv(self.tmp / "verified_dataset.csv", keep_default_na=False)

    def audit(self):
        a = S.AuditLog(self.tmp / "security_audit_log.jsonl")
        self.assertEqual(a.verify(), (True, None))
        return a.entries

    def first_pending(self):
        q = self.queue()
        return q[q.status == "pending"].sort_values(["threat_weight", "confidence"], ascending=[False, False]).iloc[0]

    def test_buttons_are_labelled_accept_validate_reject(self):
        st = run_app()
        labels = [c.args[0] for c in st.button.call_args_list if c.args]
        for lab in ("✓ Accept", "↻ Validate", "✕ Reject"):
            self.assertIn(lab, labels)
        for old in ("✓ Confirm", "✎ Relabel"):
            self.assertNotIn(old, labels)
        accept = [c for c in st.button.call_args_list if c.args and c.args[0] == "✓ Accept"][0]
        self.assertEqual(accept.kwargs["type"], "primary")

    def test_reject_removes_the_detection_and_keeps_it_out_of_the_verified_dataset(self):
        target = self.first_pending()
        before_pending = int((self.queue().status == "pending").sum())
        st = run_app(click_prefix="reject_")
        row = self.queue().set_index("clip_id").loc[target.clip_id]
        self.assertEqual(row.status, "rejected")
        self.assertEqual(row.final_species, "")
        self.assertEqual(int((self.queue().status == "pending").sum()), before_pending - 1)         # gone from the active queue
        self.assertNotIn(target.clip_id, set(self.verified().clip_id))                               # never in verified_dataset.csv
        import re
        ui = re.sub(r"<div class='cws-au-wrap'>.*?</table></div>", "", texts(st.markdown), flags=re.S)   # the audit log legitimately records the clip id
        self.assertNotIn(target.clip_id, ui + texts(st.caption).replace("rejected", ""))
        entry = [e for e in self.audit() if e["event"] == "queue_reject"]
        self.assertEqual(len(entry), 1)
        self.assertEqual(entry[0]["detail"]["clip_id"], target.clip_id)
        self.assertEqual(entry[0]["detail"]["original_species"], target.species)
        self.assertEqual(entry[0]["detail"]["outcome"], "false_positive_artifact")
        self.assertEqual(entry[0]["actor"], "tester@cwsindia.org")
        self.assertEqual(st.session_state["review_counts"], {"accepted": 0, "validated": 0, "rejected": 1})

    def test_rejecting_an_item_that_was_accepted_first_removes_it_from_the_dataset(self):
        run_app(click_prefix="accept_")
        cid = self.verified()[self.verified().action == "confirm"].clip_id.iloc[0]
        from cws import QueueStore
        store = QueueStore(self.tmp)
        store.apply_action(cid, "reject")
        self.assertNotIn(cid, set(self.verified().clip_id))

    def test_accept_verifies_the_prediction_and_is_audited(self):
        target = self.first_pending()
        st = run_app(click_prefix="accept_")
        row = self.queue().set_index("clip_id").loc[target.clip_id]
        self.assertEqual((row.status, row.final_species), ("confirmed", target.species))
        v = self.verified().set_index("clip_id").loc[target.clip_id]
        self.assertEqual((v.action, v.final_species, v.original_species), ("confirm", target.species, target.species))
        e = [x for x in self.audit() if x["event"] == "queue_accept"]
        self.assertEqual(e[0]["detail"]["clip_id"], target.clip_id)
        self.assertEqual(st.session_state["review_counts"]["accepted"], 1)

    def test_validate_logs_both_the_prediction_and_the_reviewers_label(self):
        target = self.first_pending()
        st = run_app(click_prefix="validate_")                        # the dropdown default is the first species in the config
        row = self.queue().set_index("clip_id").loc[target.clip_id]
        self.assertEqual(row.status, "relabelled")
        v = self.verified().set_index("clip_id").loc[target.clip_id]
        self.assertEqual(v.original_species, target.species)
        self.assertEqual(v.final_species, row.final_species)
        self.assertTrue(row.final_species)
        e = [x for x in self.audit() if x["event"] == "queue_validate"][0]
        self.assertEqual(e["detail"]["original_species"], target.species)
        self.assertEqual(e["detail"]["validated_species"], row.final_species)
        self.assertEqual(st.session_state["review_counts"], {"accepted": 0, "validated": 1, "rejected": 0})

    def test_counter_text(self):
        self.assertIn("Accepted 0 (0 validated with a species label) · Rejected 0", texts(run_app().caption))
        import runpy
        from test_app_smoke import make_streamlit
        st = make_streamlit()
        st.session_state["review_counts"] = {"accepted": 2, "validated": 1, "rejected": 3}
        runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
        self.assertIn("Accepted 3 (1 validated with a species label) · Rejected 3", texts(st.caption))

    def test_undo_restores_the_item_and_the_counter_and_is_audited(self):
        target = self.first_pending()
        st = run_app(click_prefix="reject_")
        st = run_app()                                               # shows "Recently reviewed" with an Undo button
        undo = [c for c in st.button.call_args_list if c.args and c.args[0] == "↩ Undo"][0]
        st.session_state["review_counts"] = {"accepted": 0, "validated": 0, "rejected": 1}
        undo.kwargs["on_click"](*undo.kwargs["args"])
        self.assertEqual(self.queue().set_index("clip_id").loc[undo.kwargs["args"][0]].status, "pending")
        self.assertEqual(st.session_state["review_counts"]["rejected"], 0)
        self.assertIn("queue_undo", [e["event"] for e in self.audit()])

    def test_roles(self):
        tech = run_app(role="tech")
        for lab in ("✓ Accept", "↻ Validate", "✕ Reject"):
            calls = [c for c in tech.button.call_args_list if c.args and c.args[0] == lab]
            self.assertTrue(calls and all(c.kwargs["disabled"] for c in calls), lab)
        st = run_app(role="tech", click_prefix="reject_")            # forced click on a disabled button
        self.assertIn("cannot verify", st.session_state.get("queue_error", ""))
        self.assertEqual(int((self.queue().status == "rejected").sum()), 0)
        self.assertNotIn("queue_reject", [e["event"] for e in self.audit()])
        rev = run_app(role="reviewer", click_prefix="reject_")        # reviewers may reject
        self.assertEqual(int((self.queue().status == "rejected").sum()), 1)
        self.assertEqual([e["role"] for e in self.audit() if e["event"] == "queue_reject"], [S.REVIEWER])

    def test_sign_out_clears_the_counters(self):
        st = run_app(click_prefix="reject_")
        so = [c for c in st.button.call_args_list if c.args and c.args[0] == "Sign Out / Lock Session"][0]
        so.kwargs["on_click"]()
        self.assertNotIn("review_counts", st.session_state)


class ActionStyling(unittest.TestCase):
    def test_colours_pill_hover_lift_and_no_green_or_purple(self):
        for mode in (m for m in theme.MODES if m != theme.LOGBOOK_LIGHT):
            css = theme.build_css(mode)
            for col in ("#2E6F65", "#4BA396", "#3B6E8C", "#6BA3C4", "#943C3C", "#D16B6B"):     # matte borders / text (hollow buttons)
                self.assertIn(col, css)
            self.assertIn("border-radius:999px", css)                      # the three buttons are pills
            self.assertGreaterEqual(css.count("transform:translateY(-1px)"), 3 + 1)   # 3 action buttons + KPI cards (+ metric cards)
            self.assertNotIn("translateY(-2px)", css)
            self.assertIn("background:#13171F !important", css)
            self.assertEqual(hue_problems(css), [])
        self.assertEqual(hue_problems(" ".join((theme.ACCEPT, theme.VALIDATE, theme.REJECT))), [])     # teal sits outside the green band

    def test_each_button_is_targeted_by_its_own_key(self):
        css = theme.build_css(theme.ADAPTIVE)
        for k in ("accept", "validate", "reject"):
            self.assertIn(f"[class*='st-key-{k}_'][class*='st-key-{k}_'] button", css)
        self.assertIn(":disabled{opacity:0.45", css)


if __name__ == "__main__":
    unittest.main(verbosity=2)
