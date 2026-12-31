"""Gate/sidebar cleanup, fast sign-in (non-blocking classifier warm-up), hollow traffic-light buttons, colour-coded table cards
and the Settings quick demo unlock."""
import json, os, re, runpy, sys, threading, time, unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import test_app_smoke as _T
from test_app_smoke import make_streamlit, run_app, texts
from test_theme_mask import hue_problems
from cws import security as S, theme

MASK = "Mask exact GPS coordinates (anti-poaching protection)"
DEMO_UNLOCK = "Quick Demo Unlock (Senior Conservation Lead)"


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _T.AppSmoke.setUpClass.__func__(_T.AppSmoke)
        cls.tmp = Path(_T.AppSmoke.tmp)

    def setUp(self):
        for f in ("triage_queue.csv", "verified_dataset.csv", "run_log.csv", "security_audit_log.jsonl"):
            (self.tmp / f).unlink(missing_ok=True)

    def audit(self):
        a = S.AuditLog(self.tmp / "security_audit_log.jsonl")
        self.assertEqual(a.verify(), (True, None))
        return a.entries

    @staticmethod
    def labels(mock_):
        return [c.args[0] for c in mock_.call_args_list if c.args]

    @staticmethod
    def press(st, label):
        c = [c for c in st.button.call_args_list if c.args and c.args[0] == label][-1]
        c.kwargs["on_click"](*c.kwargs.get("args", ()))

    def render(self, st):
        for m in (st.checkbox, st.info, st.markdown, st.caption, st.error, st.warning, st.button, st.container):
            m.reset_mock()
        runpy.run_path(str(ROOT / "app.py"), run_name="__main__")


class GateAndSidebar(Base):
    def test_gate_opens_on_the_login_card(self):
        st = run_app(role=None)
        md, cap = texts(st.markdown), texts(st.caption)
        for gone in ("CWS Zero-Trust Field Access Gate", "Institutional e-mail &middot; role clearance", "one-time code or device passkey"):
            self.assertNotIn(gone, md)
        self.assertFalse(st.markdown.call_args_list and any('class="cws-banner"' in str(c.args[0]) for c in st.markdown.call_args_list if c.args))
        for gone in ("Upload and analyse audio, queue detections, GPS always masked.", "Presenting? One click, same checks, logged as a demo login:"):
            self.assertNotIn(gone, cap)
        for role_text in S.ROLE_SUMMARY.values():                              # no role summary line under the dropdown at all
            self.assertNotIn(role_text, cap)
        self.assertIn("Quick Demo Login (Senior Conservation Lead)", self.labels(st.button))          # the button itself is intact
        self.assertIn("Verify code & sign in", self.labels(st.button))
        self.assertIn("Role", self.labels(st.selectbox))

    def test_sidebar_has_no_title_and_opens_on_display_mode(self):
        st = run_app()
        self.assertNotIn("CWS prototype", texts(st.header) + texts(st.title) + texts(st.markdown) + texts(st.subheader))
        self.assertFalse(st.header.called)
        self.assertIn("Display Mode", self.labels(st.radio))
        self.assertIn("SECURITY CLEARANCE", texts(st.markdown).upper())
        self.assertIn("Sign Out / Lock Session", self.labels(st.button))


class FastSignIn(Base):
    def slow_backend(self, release):
        def slow(*a, **k):
            release.wait(10)
            return mock.MagicMock(name="backend", can_identify=False), "Using test backend"
        return slow

    def test_dashboard_renders_without_waiting_for_the_classifier(self):
        release = threading.Event()
        with mock.patch("cws.get_backend", self.slow_backend(release)), mock.patch.dict(os.environ, {"CWS_BACKEND_GRACE_S": "0.05"}):
            t0 = time.time()
            st = run_app()
            took = time.time() - t0
            self.assertFalse(release.is_set())
            self.assertLess(took, 8)                                            # returned long before the 10 s the loader would take
            self.assertIn("Bird classifier is loading in the background", texts(st.info))
            self.assertIn("Analyse audio", st.tabs.call_args_list[0].args[0])   # the full dashboard is already built
            self.assertTrue(st.metric.called)
            release.set()

    def test_pipeline_waits_for_the_classifier_only_when_it_is_needed(self):
        release = threading.Event()
        timer = threading.Timer(0.5, release.set)
        timer.start()
        with mock.patch("cws.get_backend", self.slow_backend(release)), mock.patch.dict(os.environ, {"CWS_BACKEND_GRACE_S": "0.05"}):
            st = run_app(press=["Run pipeline"])
        timer.join()
        self.assertTrue(release.is_set())
        self.assertFalse(st.error.called, texts(st.error))
        self.assertIn("reduction", texts(st.success))                           # the run completed with the late classifier

    def test_gate_starts_the_warm_up_in_the_background(self):
        release = threading.Event()
        started = threading.Event()
        def slow(*a, **k):
            started.set()
            release.wait(10)
            return mock.MagicMock(), "m"
        with mock.patch("cws.get_backend", slow):
            t0 = time.time()
            run_app(role=None)
            self.assertLess(time.time() - t0, 5)                                # the gate did not wait for it
            self.assertTrue(started.wait(5))                                    # but loading did start while signed out
            release.set()

    def test_quick_demo_login_signs_in_and_the_dashboard_follows(self):
        st = make_streamlit(role=None, press=["Quick Demo Login (Senior Conservation Lead)"])
        runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
        self.assertEqual(st.session_state["cws_auth"].email, S.DEMO_EMAIL)
        self.assertTrue(st.rerun.called)
        self.assertFalse(st.tabs.called)                                        # the workspace is only built on the rerun, after sign-in
        self.render(st)
        self.assertTrue(st.tabs.called)

    def test_build_css_is_cached_between_reruns(self):
        theme.build_css.cache_clear()
        a = theme.build_css(theme.ADAPTIVE); b = theme.build_css(theme.ADAPTIVE)
        self.assertIs(a, b)
        self.assertGreaterEqual(theme.build_css.cache_info().hits, 1)


class HollowButtonsAndUndo(unittest.TestCase):
    def test_undo_is_a_matte_neutral_with_a_crisp_hover(self):
        css = theme.build_css(theme.ADAPTIVE)
        u = "[data-testid='stApp'][data-testid='stApp'][data-testid='stApp'] [class*='st-key-undo_'][class*='st-key-undo_'] button"
        self.assertIn(f"{u}{{background:#13171F !important;border:1px solid rgba(255, 255, 255, 0.16) !important;transition:all 0.16s ease;"
                      "box-shadow:none !important;}", css)
        self.assertIn(f"{u}, {u} *{{color:#94A3B8 !important;}}", css)
        self.assertIn(f"{u}:hover:not(:disabled){{transform:translateY(-1px);background:#1E2430 !important;"
                      "border-color:rgba(255, 255, 255, 0.28) !important;}", css)
        self.assertIn("{color:#E2E8F0 !important;}", css)

    def test_no_green_exception_any_more_and_no_glows(self):
        self.assertFalse(hasattr(theme, "ALLOWED_GREEN"))
        self.assertFalse(hasattr(theme, "STATUS_GREEN"))
        for mode in theme.MODES:
            css = theme.build_css(mode)
            self.assertEqual(hue_problems(css), [])                              # strict: the teal is outside the green band
            self.assertNotIn("#22C55E", css.upper())
            self.assertNotRegex(css, r"box-shadow:\s*0 0 \d+px")                 # no outer neon halos anywhere
            self.assertNotRegex(css, r"box-shadow:0 6px 16px")
            self.assertNotIn("color-mix", css)
        self.assertEqual(hue_problems("#22C55E"), ["#22C55E"])
        self.assertEqual(hue_problems("#10B981 #8B5CF6 #4ADE80"), ["#10B981", "#4ADE80", "#8B5CF6"])

    def test_primary_buttons_are_matte_amber_ochre(self):
        css = theme.build_css(theme.ADAPTIVE)
        S3 = "[data-testid='stApp'][data-testid='stApp'][data-testid='stApp']"
        for sel in (f"{S3} [data-testid='stBaseButton-primary']", f"{S3} [class*='st-key-gate_demo'] button",
                    f"{S3} [class*='st-key-stepup_verify'] button", f"{S3} [class*='st-key-stepup_demo'] button"):
            self.assertIn(sel, css)
        self.assertIn("{background:#B4691E !important;border:1px solid #B4691E !important;box-shadow:none !important;", css)
        self.assertIn(":hover:not(:disabled){background:#C97826 !important;border-color:#C97826 !important;transform:translateY(-1px);", css)
        self.assertIn("{color:#FFFFFF !important;}", css)

    def test_button_labels_and_order_unchanged(self):
        # layout is untouched: same widgets, same keys
        run_app(press=["Run pipeline"])
        st = run_app()
        self.assertEqual([c.args[0] for c in st.button.call_args_list if c.args and c.args[0] in ("✓ Accept", "↻ Validate", "✕ Reject")][:3],
                         ["✓ Accept", "↻ Validate", "✕ Reject"])


class TableCards(Base):
    def test_each_table_sits_in_its_own_keyed_card(self):
        st = run_app()
        keys = [c.kwargs.get("key") for c in st.container.call_args_list if c.kwargs.get("key", "").startswith("vrtable_")]
        self.assertEqual(keys, ["vrtable_accepted", "vrtable_validated", "vrtable_rejected", "vrtable_spotchecked"])
        heads = texts(st.subheader)
        for h in ("Accepted Detections", "Validated (Relabelled) Detections", "Rejected Detections", "Spot-Checked Detections"):
            self.assertIn(h, heads)

    def test_card_css_colours_and_hover(self):
        css = theme.build_css(theme.ADAPTIVE)
        for kind, c, fill, text, label in (("accepted", "#2E6F65", "rgba(46, 111, 101, 0.18)", "#4BA396", "Accepted"),
                                           ("validated", "#3B6E8C", "rgba(59, 110, 140, 0.18)", "#6BA3C4", "Validated"),
                                           ("rejected", "#943C3C", "rgba(148, 60, 60, 0.18)", "#D16B6B", "Rejected"),
                                           ("spotchecked", "#B4691E", "rgba(180, 105, 30, 0.18)", "#D98A36", "Spot-checked")):
            s = f"[data-testid='stApp'] [class*='st-key-vrtable_{kind}']"
            self.assertIn(f"{s}{{background:#151921;border:1px solid {c};border-radius:12px;", css)
            self.assertIn("transition:all 0.16s ease;}", css)
            self.assertIn(f"{s}:hover{{transform:translateY(-1px);border-color:", css)
            self.assertIn(f"{s} [data-testid='stHeading']{{background:#181D26;", css)             # tinted header band
            self.assertIn(f"content:'{label}'", css)
            self.assertIn(f"background:{fill};color:{text};}}", css)                              # matte status pill

    def test_move_back_controls_still_inside_their_cards(self):
        run_app(press=["Run pipeline"])
        run_app(click_prefix="reject_")
        st = run_app()
        self.assertIn("↩ Move back to pending", self.labels(st.button))
        self.assertTrue(st.dataframe.called)


class QuickDemoUnlock(Base):
    def lead(self, **kw):
        st = make_streamlit(**kw)
        st.session_state["cws_auth"] = S.make_session(S.DEMO_EMAIL, S.LEAD)
        return st

    def test_button_sits_right_below_verify_and_is_styled_like_the_gate_demo_button(self):
        st = self.lead()
        runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
        order = self.labels(st.button)
        self.assertEqual(order[order.index("Verify OTP & Unlock Settings") + 1], DEMO_UNLOCK)
        gate = run_app(role=None)
        g = [c for c in gate.button.call_args_list if c.args and c.args[0].startswith("Quick Demo Login")][0]
        u = [c for c in st.button.call_args_list if c.args and c.args[0] == DEMO_UNLOCK][0]
        self.assertEqual(g.kwargs.get("type"), u.kwargs.get("type"))             # same (default) button type, no extra styling
        self.assertEqual(u.kwargs["key"], "stepup_demo")

    def test_click_unlocks_settings_and_is_audited_with_the_sha_chain(self):
        st = self.lead()
        runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
        self.assertNotIn(MASK, self.labels(st.checkbox))
        self.press(st, DEMO_UNLOCK)
        self.render(st)
        self.assertIn(MASK, self.labels(st.checkbox))
        self.assertIn("Re-Lock Settings", self.labels(st.button))
        ev = [e for e in self.audit() if e["event"] == "settings_demo_unlock"]
        self.assertEqual(len(ev), 1)
        self.assertEqual((ev[0]["actor"], ev[0]["role"]), (S.DEMO_EMAIL, S.LEAD))
        self.assertEqual(len(ev[0]["entry_hash"]), 64)                                 # SHA-256, chained to the previous entry

    def test_presenter_can_then_show_exact_coordinates_and_the_map(self):
        st = self.lead()
        runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
        self.assertFalse(st._comp.html.called)                                  # masked: map hidden
        self.press(st, DEMO_UNLOCK)
        st.checkbox.side_effect = lambda label, value=False, **k: False if label == MASK else value     # presenter unticks masking
        self.render(st)
        self.assertTrue(st._comp.html.called)                                   # map shown
        self.assertTrue(st.data_editor.called)                                  # exact-coordinate table shown
        self.assertIn("gps_unmask", [e["event"] for e in self.audit()])

    def test_relock_after_demo_unlock_locks_again(self):
        st = self.lead()
        runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
        self.press(st, DEMO_UNLOCK)
        self.render(st)
        self.press(st, "Re-Lock Settings")
        self.render(st)
        self.assertNotIn(MASK, self.labels(st.checkbox))
        self.assertIn(DEMO_UNLOCK, self.labels(st.button))

    def test_not_offered_when_demo_mode_is_off_and_refused_if_forced(self):
        with mock.patch.dict(os.environ, {"CWS_DEMO_MODE": "0"}):
            st = self.lead()
            runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
            self.assertNotIn(DEMO_UNLOCK, self.labels(st.button))
            su = S.StepUp(st.session_state.setdefault("stepup", {}), st.session_state["cws_auth"], S.AuditLog(self.tmp / "security_audit_log.jsonl"))
            r = su.demo_unlock(False)
        self.assertFalse(r.ok)
        self.assertFalse(su.unlocked)
        self.assertIn("settings_demo_unlock_denied", [e["event"] for e in self.audit()])
        self.assertNotIn("settings_demo_unlock", [e["event"] for e in self.audit()])

    def test_only_the_lead_role_can_use_it(self):
        audit = S.AuditLog(clock=lambda: "t")
        for role in (S.FIELD_TECH, S.REVIEWER):
            su = S.StepUp({}, S.make_session(S.DEMO_EMAIL, role), audit)
            self.assertFalse(su.demo_unlock(True).ok)
            self.assertFalse(su.unlocked)
        self.assertEqual(audit.entries, [])

    def test_demo_unlock_needs_no_phone_and_clears_a_lockout(self):
        audit = S.AuditLog(clock=lambda: "t")
        sess = S.make_session("someone.else@cwsindia.org", S.LEAD)              # no number on file
        su = S.StepUp({"locked_until": time.time() + 60, "attempts": 2}, sess, audit)
        self.assertGreater(su.lock_remaining(), 0)
        self.assertTrue(su.demo_unlock(True).ok)
        self.assertTrue(su.unlocked)
        self.assertEqual(su.lock_remaining(), 0)
        self.assertEqual(audit.entries[-1]["event"], "settings_demo_unlock")

    def test_other_roles_see_no_step_up_card_or_demo_button(self):
        for role in ("tech", "reviewer"):
            self.assertNotIn(DEMO_UNLOCK, self.labels(run_app(role=role).button))


if __name__ == "__main__":
    unittest.main(verbosity=2)
