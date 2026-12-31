"""Header/sidebar cleanup, uniform dark Expert-queue styling, stacked action buttons, the Verified & Reviewed tab
(counters, four tables, spot-check), the Settings tab and the strict anti-poaching GIS behaviour."""
import json, runpy, sys, tempfile, unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from cws import QueueStore, security as S, theme
import test_app_smoke as _T
from test_app_smoke import make_streamlit, run_app, texts
from test_theme_mask import hue_problems

MASK = "Mask exact GPS coordinates (anti-poaching protection)"


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _T.AppSmoke.setUpClass.__func__(_T.AppSmoke)
        cls.tmp = Path(_T.AppSmoke.tmp)

    def setUp(self):
        for f in ("triage_queue.csv", "verified_dataset.csv", "run_log.csv", "security_audit_log.jsonl"):
            (self.tmp / f).unlink(missing_ok=True)
        run_app(press=["Run pipeline"])

    def store(self):
        return QueueStore(self.tmp)

    def events(self):
        a = S.AuditLog(self.tmp / "security_audit_log.jsonl")
        self.assertEqual(a.verify(), (True, None))
        return a.entries

    @staticmethod
    def verified_metrics(st):
        calls = [c.args for c in st.metric.call_args_list if len(c.args) >= 2]
        out = {}
        for label, value in calls[-5:]:                              # the Verified & Reviewed tab renders after the queue tab
            out[label] = value
        return out

    @staticmethod
    def click(st, label, nth=0):
        c = [c for c in st.button.call_args_list if c.args and c.args[0] == label][nth]
        c.kwargs["on_click"](*c.kwargs["args"])


class Cleanup(Base):
    def test_subtitle_and_local_data_path_are_gone(self):
        st = run_app()
        md = texts(st.markdown)
        self.assertIn("CWS BioAcoustic Guard", md)
        self.assertNotIn("IUCN-aware priorities", md)
        self.assertNotIn("expert-in-the-loop", md)
        self.assertNotIn('<div class="cws-sub">', md)
        self.assertNotIn("Data folder", texts(st.caption) + md)
        self.assertNotIn(str(self.tmp), texts(st.caption) + md + texts(st.write))
        self.assertIn("SECURITY CLEARANCE", md.upper())                  # badge kept
        self.assertTrue(st.success.called or st.info.called)             # the BirdNET / fallback badge is still shown

    def test_banner_without_subtitle_has_no_empty_line(self):
        self.assertNotIn("cws-sub", theme.banner_html("T"))
        self.assertIn("cws-sub", theme.banner_html("T", "sub"))


class Styling(unittest.TestCase):
    def test_metric_cards_lift_like_the_kpi_cards(self):
        css = theme.build_css(theme.ADAPTIVE)
        self.assertIn("[data-testid='stMetric']:hover{transform:translateY(-1px);", css)
        self.assertIn("transition:all 0.16s ease", css)
        for mode in theme.MODES:
            self.assertIn("[data-testid='stTabPanel'] [data-testid='stMetric']:hover", theme.build_css(mode))
        self.assertNotIn("[data-testid='stSidebar'] [data-testid='stMetric']:hover", css)      # sidebar metric untouched

    def test_expert_queue_is_dark_graphite(self):
        css = theme.build_css(theme.ADAPTIVE)
        scope = "[data-testid='stTabPanel']:has(.ws-queue) [data-testid='stMetric']{background:#151921;"
        self.assertIn(scope, css)
        self.assertTrue(theme.QUEUE_DARK["dark"])
        self.assertEqual(theme.QUEUE_DARK["panel"], "#151921")
        self.assertIn("[data-testid='stTabPanel']:has(.ws-queue) [class*='st-key-card_']{background:#151921", css)
        self.assertNotIn("invert(0.93)", css)                                          # no light dataframe filter in adaptive mode
        self.assertEqual(hue_problems(css), [])

    def test_buttons_hollow_traffic_light(self):
        css = theme.build_css(theme.ADAPTIVE)
        for key, c, text, fill, hb in (("accept", "#2E6F65", "#4BA396", "#182624", "#3D8B7E"), ("validate", "#3B6E8C", "#6BA3C4", "#17222B", "#4E89AC"),
                                       ("reject", "#943C3C", "#D16B6B", "#261717", "#B34B4B")):
            s = f"[data-testid='stApp'][data-testid='stApp'][data-testid='stApp'] [class*='st-key-{key}_'][class*='st-key-{key}_'] button"
            self.assertIn(f"{s}{{background:#13171F !important;border:1.5px solid {c} !important;border-radius:999px !important;", css)
            self.assertIn(f"{s}, {s} *{{color:{text} !important;}}", css)                           # matching text colour
            self.assertIn(f"{s}:hover:not(:disabled){{transform:translateY(-1px);background:{fill} !important;border-color:{hb} !important;}}", css)
        self.assertEqual(hue_problems(css), [])

    def test_range_cards_alternate_blue_and_amber(self):
        css = theme.build_css(theme.ADAPTIVE)
        self.assertIn(f".cws-range-a{{--c:{theme.STEEL};", css)
        self.assertIn(f".cws-range-b{{--c:{theme.AMBER};", css)
        self.assertEqual(hue_problems(css), [])


class QueueLayout(Base):
    def test_three_same_width_buttons_stacked_in_the_right_column(self):
        st = run_app()
        calls = [c for c in st.button.call_args_list if c.args and c.args[0] in ("✓ Accept", "↻ Validate", "✕ Reject")]
        self.assertEqual([c.args[0] for c in calls[:3]], ["✓ Accept", "↻ Validate", "✕ Reject"])       # one stack, fixed order
        self.assertTrue(all(c.kwargs.get("width") == "stretch" for c in calls))                         # same width
        cols = [c.args[0] for c in st.columns.call_args_list if c.args and isinstance(c.args[0], list)]
        self.assertIn([3, 1], cols)                                                                      # inputs left, buttons right

    def test_buttons_update_session_audit_and_csv_immediately(self):
        t = Base.store(self).load_queue()
        pending = t[t.status == "pending"].clip_id.tolist()
        st = run_app(click_prefix="accept_")
        self.assertEqual(st.session_state["review_counts"]["accepted"], 1)
        self.assertEqual(int((self.store().load_queue().status == "confirmed").sum()), 1)
        self.assertIn("queue_accept", [e["event"] for e in self.events()])
        self.assertEqual(len(self.store().load_verified().query("action == 'confirm'")), 1)
        self.assertEqual(len(pending), 2)


class VerifiedTab(Base):
    TABS_LEAD = ["Analyse audio", "Expert queue", "Verified & Reviewed", "Two-recorder GIS", "Security & Audit", "Settings"]

    def test_tab_order(self):
        self.assertEqual(run_app().tabs.call_args_list[0].args[0], self.TABS_LEAD)
        self.assertEqual(run_app(role="reviewer").tabs.call_args_list[0].args[0],
                         ["Analyse audio", "Expert queue", "Verified & Reviewed", "Two-recorder GIS", "Settings"])
        self.assertEqual(run_app(role="tech").tabs.call_args_list[0].args[0][-1], "Settings")

    def test_five_cards_and_four_tables_start_empty_of_decisions(self):
        st = run_app()
        m = self.verified_metrics(st)
        self.assertEqual(list(m), ["Accepted", "Validated", "Rejected", "Spot-Checked", "Auto-Verified"])
        self.assertEqual((m["Accepted"], m["Validated"], m["Rejected"], m["Spot-Checked"]), (0, 0, 0, 0))
        self.assertEqual(m["Auto-Verified"], 1)
        heads = texts(st.subheader)
        for h in ("Accepted Detections (0)", "Validated (Relabelled) Detections (0)", "Rejected Detections (0)", "Spot-Checked Detections (0)"):
            self.assertIn(h, heads)

    def test_each_action_moves_the_item_to_its_own_table_and_counters_follow(self):
        run_app(click_prefix="accept_")
        run_app(click_prefix="validate_")
        run_app(click_prefix="reject_")
        st = run_app()
        m = self.verified_metrics(st)
        q = self.store().load_queue()
        n = q.status.value_counts().to_dict()
        self.assertEqual((m["Accepted"], m["Validated"], m["Rejected"]), (n.get("confirmed", 0), n.get("relabelled", 0), n.get("rejected", 0)))
        self.assertGreaterEqual(m["Accepted"] + m["Validated"] + m["Rejected"], 2)
        tables = [c.args[0] for c in st.dataframe.call_args_list if c.args]
        cols = [list(df.columns) for df in tables if hasattr(df, "columns")]
        self.assertTrue(any("validated_species" in c and "predicted_species" in c for c in cols) or m["Validated"] == 0)
        self.assertTrue(any("rejected_prediction" in c for c in cols) or m["Rejected"] == 0)

    def test_reject_then_undo_adjusts_counts(self):
        run_app(click_prefix="reject_")
        self.assertEqual(self.verified_metrics(run_app())["Rejected"], 1)
        st = run_app()
        self.click(st, "↩ Move back to pending")                    # first control belongs to a non-empty table: Rejected
        after = self.verified_metrics(run_app())
        self.assertEqual(after["Rejected"], 0)
        self.assertEqual(self.store().counts()["pending"], 2)
        self.assertIn("queue_undo", [e["event"] for e in self.events()])

    def test_changed_decision_moves_between_tables(self):
        run_app(click_prefix="accept_")
        cid = self.store().load_queue().query("status == 'confirmed'").clip_id.iloc[0]
        self.store().undo(cid)
        self.store().apply_action(cid, "reject")
        m = self.verified_metrics(run_app())
        self.assertEqual((m["Accepted"], m["Rejected"]), (0, 1))

    def test_spot_check_checkbox_verifies_logs_and_moves_the_row(self):
        st = run_app()
        boxes = [c for c in st.checkbox.call_args_list if c.args and c.args[0] == "spot_check"]
        self.assertEqual(len(boxes), 1)                              # one auto-verified detection from the demo run
        cid = boxes[0].kwargs["key"].removeprefix("spot_")
        st.session_state[boxes[0].kwargs["key"]] = True              # what Streamlit does before firing on_change
        boxes[0].kwargs["on_change"](*boxes[0].kwargs["args"])
        row = self.store().load_queue().set_index("clip_id").loc[cid]
        self.assertTrue(row.spot_checked)
        self.assertEqual(row.spot_checked_by, "tester@cwsindia.org")
        v = self.store().load_verified().set_index("clip_id").loc[cid]
        self.assertEqual((v.action, bool(v.needs_spot_check)), ("spot_checked", False))
        e = [x for x in self.events() if x["event"] == "queue_spot_check"]
        self.assertEqual(e[0]["detail"]["clip_id"], cid)
        st2 = run_app()
        m = self.verified_metrics(st2)
        self.assertEqual((m["Spot-Checked"], m["Auto-Verified"]), (1, 0))
        self.assertIn("Spot-Checked Detections (1)", texts(st2.subheader))
        self.assertEqual([c for c in st2.checkbox.call_args_list if c.args and c.args[0] == "spot_check"], [])   # row left the checklist
        # remove the spot-check again
        self.click(st2, "↩ Remove spot-check")
        m = self.verified_metrics(run_app())
        self.assertEqual((m["Spot-Checked"], m["Auto-Verified"]), (0, 1))
        self.assertIn("queue_spot_uncheck", [x["event"] for x in self.events()])

    def test_spot_check_needs_review_permission(self):
        st = run_app(role="tech")
        box = [c for c in st.checkbox.call_args_list if c.args and c.args[0] == "spot_check"][0]
        self.assertTrue(box.kwargs["disabled"])
        st.session_state[box.kwargs["key"]] = True
        box.kwargs["on_change"](*box.kwargs["args"])                 # forced
        self.assertEqual(int(self.store().load_queue().spot_checked.sum()), 0)
        self.assertIn("permission_denied", [e["event"] for e in self.events()])

    def test_reingest_keeps_a_spot_check(self):
        cid = self.store().load_queue().query("status == 'auto'").clip_id.iloc[0]
        self.store().spot_check(cid, "x")
        run_app(press=["Run pipeline"])
        self.assertTrue(self.store().load_queue().set_index("clip_id").loc[cid].spot_checked)

    def test_store_rules(self):
        s = self.store()
        with self.assertRaises(KeyError):
            s.spot_check("nope")
        pend = s.load_queue().query("status == 'pending'").clip_id.iloc[0]
        with self.assertRaises(KeyError):
            s.spot_check(pend)                                       # only auto-verified clips can be spot-checked
        with self.assertRaises(KeyError):
            s.unspot_check(pend)
        c = s.counts()
        self.assertEqual((c["auto"], c["spotchecked"]), (1, 0))


class SettingsAndPrivacy(Base):
    def test_mask_toggle_lives_in_settings_only_and_defaults_on(self):
        st = run_app(unlock=True)
        cb = [c for c in st.checkbox.call_args_list if c.args and c.args[0] == MASK]
        self.assertEqual(len(cb), 1)
        self.assertTrue(cb[0].kwargs["value"])
        self.assertFalse(cb[0].kwargs["disabled"])
        self.assertEqual(cb[0].kwargs["key"], "mask_gps")
        for role in ("tech", "reviewer"):
            cb = [c for c in run_app(role=role).checkbox.call_args_list if c.args and c.args[0] == MASK]
            self.assertTrue(cb[0].kwargs["disabled"])

    def test_gis_tab_has_no_toggle_of_its_own(self):
        import re
        src = (ROOT / "app.py").read_text()
        gis = src[src.index("def gis_tab"):src.index("def _esc")]
        self.assertNotIn("st.checkbox", gis)

    def test_masked_gis_hides_editor_expander_and_map(self):
        st = run_app()
        titles = [c.args[0] for c in st.expander.call_args_list if c.args]
        self.assertFalse([t for t in titles if "Recorder detections" in t])
        st.data_editor.assert_not_called()
        self.assertFalse(st._comp.html.called)
        notice = "Interactive map hidden while Anti-Poaching GPS Masking is active. Disable masking in Settings (Senior Conservation Lead only) to inspect exact locations."
        self.assertIn(notice, texts(st.info))
        exact = ("11.4030", "11.403", "76.7000", "31.1000", "77.1700", "77.17")
        everything = " ".join(texts(m) for m in (st.markdown, st.write, st.caption, st.info, st.warning, st.success, st.text, st.error))
        for e in exact:
            self.assertNotIn(e, everything)
        shown = [c.args[0] for c in st.dataframe.call_args_list if c.args and "latitude" in getattr(c.args[0], "columns", [])]
        self.assertTrue(shown and all(len(str(v).split(".")[-1]) <= 1 for v in shown[-1]["latitude"]))
        for c in st.selectbox.call_args_list:                                           # no dropdown carries coordinates
            self.assertFalse(any("11.403" in str(o) for o in (c.args[1] if len(c.args) > 1 else [])))

    def test_unmasked_lead_gets_editor_and_map(self):
        st = run_app(pick={MASK: False})
        titles = [c.args[0] for c in st.expander.call_args_list if c.args]
        self.assertTrue([t for t in titles if "Recorder detections" in t])
        self.assertTrue(st.data_editor.called)
        self.assertTrue(st._comp.html.called)
        self.assertNotIn("Interactive map hidden", texts(st.info))

    def test_non_lead_never_sees_editor_or_map_even_if_the_widget_lies(self):
        for role in ("tech", "reviewer"):
            st = run_app(role=role, pick={MASK: False})
            st.data_editor.assert_not_called()
            self.assertFalse(st._comp.html.called)
            self.assertIn("Interactive map hidden", texts(st.info))

    def test_range_cards_alternate_blue_orange(self):
        st = run_app()
        cards = [str(c.args[0]) for c in st.markdown.call_args_list if c.args and "cws-range " in str(c.args[0])]
        self.assertGreaterEqual(len(cards), 4)
        tones = ["a" if "cws-range-a" in c else "b" for c in cards]
        self.assertEqual(tones, ["ab"[i % 2] for i in range(len(cards))])
        self.assertTrue(all("cws-range-tag" in c for c in cards))
        self.assertIn("Out of range", " ".join(cards))

    def test_range_cards_escape_html(self):
        import test_app_smoke as T
        orig = T.make_streamlit
        def mk(**kw):
            st = orig(**kw)
            def ed(df, **k):
                df = df.copy(); df.loc[0, "species"] = "Rhinolophus rouxii"
                return df
            st.data_editor.side_effect = ed
            return st
        T.make_streamlit = mk
        try:
            st = run_app(pick={MASK: False})
        finally:
            T.make_streamlit = orig
        for c in st.markdown.call_args_list:
            if c.args and "cws-range " in str(c.args[0]):
                self.assertNotIn("<script", str(c.args[0]).lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
