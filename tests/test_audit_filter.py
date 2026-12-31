"""Security & Audit category filter: logic, app wiring (radio + caption + untouched chain badge) and the matte styling."""
import os, runpy, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "scripts"))
from cws import security as S, theme
import test_app_smoke as _T
from test_app_smoke import make_streamlit, texts
from test_theme_mask import hue_problems

OPTIONS = ["All Events", "Intrusion & Lockouts", "Authentication & Settings", "Triage Decisions"]
EVENTS = ["login", "logout", "blocked_login", "login_failed", "lockout", "waf_block", "passkey_enrolled", "queue_accept", "queue_validate",
          "queue_reject", "queue_undo", "queue_spot_check", "SETTINGS_STEP_UP_FAILED", "SETTINGS_STEP_UP_LOCKOUT",
          "SETTINGS_STEP_UP_UNLOCKED", "settings_demo_unlock", "SETTINGS_STEP_UP_RELOCKED", "csv_export"]


def sample_log():
    log = S.AuditLog()
    for ev in EVENTS:
        log.append(ev, "a@cwsindia.org", S.LEAD, {})
    return log


class FilterLogic(unittest.TestCase):
    def test_exactly_the_four_options_in_order_all_first(self):
        self.assertEqual(list(S.AUDIT_FILTERS), OPTIONS)

    def test_all_events_returns_everything(self):
        log = sample_log()
        self.assertEqual(len(S.filter_audit(log.entries, "All Events")), len(EVENTS))
        self.assertEqual(len(S.filter_audit(log.entries, "something unknown")), len(EVENTS))

    def names(self, cat):
        return {e["event"] for e in S.filter_audit(sample_log().entries, cat)}

    def test_intrusion_and_lockouts(self):
        self.assertEqual(self.names("Intrusion & Lockouts"),
                         {"blocked_login", "login_failed", "lockout", "waf_block", "SETTINGS_STEP_UP_FAILED", "SETTINGS_STEP_UP_LOCKOUT"})

    def test_authentication_and_settings(self):
        self.assertEqual(self.names("Authentication & Settings"),
                         {"login", "logout", "passkey_enrolled", "settings_demo_unlock", "SETTINGS_STEP_UP_UNLOCKED", "SETTINGS_STEP_UP_RELOCKED"})

    def test_triage_decisions(self):
        self.assertEqual(self.names("Triage Decisions"),
                         {"queue_accept", "queue_validate", "queue_reject", "queue_undo", "queue_spot_check"})

    def test_names_from_the_brief_are_matched_too(self):
        log = S.AuditLog()
        for ev in ("login_domain_blocked", "auth_otp_failed", "auth_lockout_triggered", "waf_input_blocked", "login_success",
                   "settings_otp_unmask", "settings_relocked"):
            log.append(ev)
        self.assertEqual(len(S.filter_audit(log.entries, "Intrusion & Lockouts")), 4)
        self.assertEqual(len(S.filter_audit(log.entries, "Authentication & Settings")), 3)

    def test_filtering_never_touches_the_chain(self):
        log = sample_log()
        before = [dict(e) for e in log.entries]
        S.filter_audit(log.entries, "Triage Decisions")
        self.assertEqual(log.entries, before)
        self.assertEqual(log.verify()[0], True)

    def test_categories_do_not_overlap(self):
        sets = [S.AUDIT_FILTERS[o] for o in OPTIONS[1:]]
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertFalse(sets[i] & sets[j], (OPTIONS[i + 1], OPTIONS[j + 1]))


class AppWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _T.AppSmoke.setUpClass.__func__(_T.AppSmoke)

    def run_lead(self, idx=None):
        st = make_streamlit(pick={"Event category": idx} if idx is not None else None)
        st.session_state["cws_auth"] = S.make_session(S.DEMO_EMAIL, S.LEAD)
        runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
        return st

    def radio_call(self, st):
        calls = [c for c in st.radio.call_args_list if c.args and c.args[0] == "Event category"]
        self.assertEqual(len(calls), 1)
        return calls[0]

    def test_radio_is_horizontal_with_the_four_options_default_all(self):
        st = self.run_lead()
        c = self.radio_call(st)
        self.assertEqual(list(c.args[1]), OPTIONS)
        self.assertTrue(c.kwargs["horizontal"])
        self.assertEqual(c.kwargs["key"], "audit_filter")
        self.assertIn("Chain integrity verified", texts(st.success))             # badge covers the whole chain
        self.assertRegex(texts(st.caption), r"Showing (\d+) of \1 verified SHA-256 chain entries")     # All Events: X == Y

    def test_filtering_changes_the_count_but_not_the_badge(self):
        st = self.run_lead(idx=3)                                                  # Triage Decisions
        import re
        m = re.search(r"Showing (\d+) of (\d+) verified SHA-256 chain entries", texts(st.caption))
        self.assertTrue(m)
        self.assertLessEqual(int(m.group(1)), int(m.group(2)))
        self.assertIn("Chain integrity verified", texts(st.success))
        self.assertIn(f"{m.group(2)} entries", texts(st.success))                  # the badge still counts the full chain

    def test_reviewer_has_no_audit_tab_and_no_filter(self):
        st = make_streamlit(role="reviewer")
        runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
        self.assertFalse([c for c in st.radio.call_args_list if c.args and c.args[0] == "Event category"])


class Styling(unittest.TestCase):
    def test_matte_pills_with_amber_ochre_selection_and_no_glow(self):
        for mode in (m for m in theme.MODES if m != theme.LOGBOOK_LIGHT):
            css = theme.build_css(mode)
            pill = "[data-testid='stApp'] [class*='st-key-audit_filter'] label[data-testid='stRadioOption']"
            self.assertIn(f"{pill}{{background:#151921;border:1px solid rgba(255, 255, 255, 0.08);border-radius:999px;", css)
            self.assertIn(f"{pill}[data-selected='true']{{border:1px solid #B4691E;}}", css)
            self.assertIn(f"{pill}:hover{{transform:translateY(-1px);", css)
            block = theme._audit_filter_css()
            self.assertNotIn("gradient", block)
            self.assertNotRegex(block, r"box-shadow:\s*0 0")
            self.assertEqual(hue_problems(css), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)


class CustomAuditTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _T.AppSmoke.setUpClass.__func__(_T.AppSmoke)

    def entries(self):
        log = S.AuditLog(clock=lambda: "2026-12-25T10:26:20.294270Z")
        log.append("blocked_login", "<script>alert(1)</script>@evil.com", "", {"reason": "non_ngo_domain"})
        log.append("login_failed", "a@cwsindia.org", S.LEAD, {"reason": "Wrong or expired code."})
        log.append("login", "a@cwsindia.org", S.LEAD, {"method": "otp"})
        log.append("queue_accept", "a@cwsindia.org", S.LEAD, {"clip_id": "c1"})
        log.append("queue_validate", "a@cwsindia.org", S.LEAD, {"clip_id": "c2"})
        log.append("queue_reject", "a@cwsindia.org", S.LEAD, {"clip_id": "c3"})
        log.append("gps_unmask", "a@cwsindia.org", S.LEAD, {})
        return log

    def test_columns_and_one_row_per_real_entry_newest_first(self):
        log = self.entries()
        h = theme.audit_table_html(log.entries)
        for col in ("#", "Timestamp (IST)", "Actor / Identity", "Event Type", "Category Badge", "Event Details &amp; Cryptographic Context", "Entry Hash (SHA-256)"):
            self.assertIn(f"<th>{col}</th>", h)
        self.assertEqual(h.count("<tr>"), len(log.entries) + 1)                         # header + one row each, nothing hard-coded
        self.assertLess(h.index("queue_validate"), h.index("blocked_login"))           # newest first
        self.assertIn(log.entries[3]["entry_hash"][:16], h)
        self.assertIn(log.entries[3]["entry_hash"], h)                                  # full hash in the tooltip
        self.assertEqual(theme.audit_table_html([]).count("<tr>"), 1)                   # empty chain -> header only, no mock rows

    def test_timestamps_are_shown_in_ist(self):
        self.assertIn("2026-12-25 15:56:20", theme.audit_table_html(self.entries().entries))
        self.assertEqual(theme._ist("garbage"), "garbage")

    def test_pills_follow_the_event_type(self):
        c = theme.audit_category
        self.assertEqual(c("blocked_login"), ("rust", "Blocked · Intrusion"))
        self.assertEqual(c("waf_block")[0], "rust")
        self.assertEqual(c("lockout"), ("rust", "Critical · Lockout"))
        self.assertEqual(c("SETTINGS_STEP_UP_LOCKOUT")[0], "rust")
        self.assertEqual(c("login_failed"), ("amber", "Warning · Auth Fail"))
        self.assertEqual(c("SETTINGS_STEP_UP_FAILED")[0], "amber")
        self.assertEqual(c("login"), ("blue", "Authenticated"))
        self.assertEqual(c("gps_unmask"), ("amber", "Step-Up Privilege"))
        self.assertEqual(c("settings_demo_unlock"), ("amber", "Step-Up Privilege"))
        self.assertEqual(c("queue_accept"), ("teal", "Triage · Accepted"))
        self.assertEqual(c("queue_spot_check")[0], "teal")
        self.assertEqual(c("queue_validate"), ("blue", "Triage · Validated"))
        self.assertEqual(c("queue_reject"), ("rust", "Triage · Rejected"))
        self.assertEqual(c("csv_export"), ("slate", "System Event"))
        for alias in ("waf_input_blocked", "auth_lockout_triggered", "settings_lockout_triggered", "auth_otp_failed", "settings_otp_failed", "login_success", "demo_login"):
            self.assertNotEqual(c(alias)[1], "System Event", alias)

    def test_pill_colours_are_the_specified_matte_tones(self):
        h = theme.audit_table_html(self.entries().entries)
        for border, text, fill in (("#943C3C", "#D16B6B", "rgba(148, 60, 60, 0.16)"), ("#B4691E", "#D98A36", "rgba(180, 105, 30, 0.16)"),
                                   ("#2E6F65", "#4BA396", "rgba(46, 111, 101, 0.16)"), ("#3B6E8C", "#6BA3C4", "rgba(59, 110, 140, 0.16)")):
            self.assertIn(f"border-color:{border};color:{text};background:{fill};", h)
        self.assertEqual(hue_problems(h), [])

    def test_hostile_text_is_escaped(self):
        h = theme.audit_table_html(self.entries().entries)
        self.assertNotIn("<script>", h)
        self.assertIn("&lt;script&gt;", h)

    def test_matte_css_has_no_glow_and_a_scroll_wrapper(self):
        css = theme._audit_table_css()
        self.assertIn("overflow-x:auto", css)
        self.assertIn("border-bottom:1px solid rgba(255, 255, 255, 0.08)", css)
        self.assertIn("background:#151921", css)
        self.assertNotIn("gradient", css)
        self.assertNotRegex(css, r"box-shadow:\s*0 0")
        self.assertIn(css, theme.build_css(theme.ADAPTIVE))

    def test_app_renders_the_custom_table_not_a_dataframe(self):
        st = make_streamlit()
        st.session_state["cws_auth"] = S.make_session(S.DEMO_EMAIL, S.LEAD)
        runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
        md = texts(st.markdown)
        self.assertIn("cws-au-wrap", md)
        self.assertIn("Showing", texts(st.caption))
        self.assertIn("Chain integrity verified", texts(st.success))
