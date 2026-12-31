"""UI polish: masked amber OTP inputs (gate + Settings step-up) and skeleton shimmer loaders / no rerun dimming."""
import re
import os, sys, tempfile, unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "scripts"))
from cws import security as S, theme
import test_app_smoke as _T
from test_app_smoke import make_streamlit, run_app, texts
from test_theme_mask import hue_problems


class OtpInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _T.AppSmoke.setUpClass.__func__(_T.AppSmoke)

    def kw(self, st, key):
        calls = [c for c in st.text_input.call_args_list if c.kwargs.get("key") == key]
        self.assertEqual(len(calls), 1, key)
        return calls[0].kwargs

    def test_gate_login_code_is_masked(self):
        st = run_app(role=None)
        k = self.kw(st, "gate_code")
        self.assertEqual(k["type"], "password")
        self.assertEqual(k["autocomplete"], "one-time-code")
        self.assertEqual(k["max_chars"], 8)                         # unchanged
        for other in ("gate_email",):
            self.assertNotIn("type", self.kw(st, other))             # the e-mail box stays plain text

    def test_step_up_code_is_masked(self):
        st = make_streamlit()
        st.session_state["cws_auth"] = S.make_session(S.DEMO_EMAIL, S.LEAD)
        import runpy
        runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
        k = self.kw(st, "stepup_code")
        self.assertEqual((k["type"], k["max_chars"]), ("password", 6))

    def test_other_text_inputs_are_not_masked(self):
        st = run_app(unlock=True)
        for c in st.text_input.call_args_list:
            if c.kwargs.get("key") not in ("gate_code", "stepup_code"):
                self.assertNotEqual(c.kwargs.get("type"), "password", c.kwargs.get("key"))

    def test_otp_css_matches_the_brief(self):
        for mode in (m for m in theme.MODES if m != theme.LOGBOOK_LIGHT):
            css = theme.build_css(mode)
            for key in ("gate_code", "stepup_code"):
                w = f"[class*='st-key-{key}'][class*='st-key-{key}']"
                self.assertIn(w, css)
            self.assertIn("background:#12151C !important;border:1.5px solid #B4691E !important", css)
            self.assertIn("focus-within{box-shadow:none !important;border-color:#C97826 !important;}", css)      # border shift, no ring/glow
            self.assertNotIn("0 0 0 2px", css)
            self.assertIn("color:#D98A36 !important", css)
            self.assertIn("letter-spacing:0.25em;font-weight:700", css)
            self.assertIn("button{display:none !important;}", css)    # no show/hide eye
            self.assertEqual(hue_problems(css), [])


class Skeleton(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _T.AppSmoke.setUpClass.__func__(_T.AppSmoke)

    def test_stale_elements_are_not_dimmed(self):
        css = theme.build_css(theme.ADAPTIVE)
        self.assertIn("[data-stale='true']", css)
        self.assertIn("opacity:1 !important;filter:none !important;transition:none !important", css)

    def test_shimmer_css_uses_the_graphite_surfaces_and_no_green_or_purple(self):
        css = theme.build_css(theme.ADAPTIVE)
        self.assertIn("@keyframes cws-shimmer", css)
        self.assertIn("animation:cws-shimmer", css)
        self.assertIn("linear-gradient(90deg,#151921 0%,#1B202A 50%,#151921 100%)", css)
        self.assertIn("prefers-reduced-motion", css)
        self.assertEqual(hue_problems(css), [])
        self.assertIn("#E2E8F0", theme._skeleton_css(theme.LOGBOOK))              # light mode gets light placeholders

    def test_layout_is_four_kpis_one_spectrogram_and_detection_cards(self):
        h = theme.skeleton_html("Running pipeline…")
        self.assertEqual(h.count("cws-sk-kpi"), 4)
        self.assertEqual(h.count("cws-sk-spec"), 1)
        self.assertEqual(h.count("cws-sk-card"), 3)
        self.assertIn('role="status"', h)
        self.assertIn("Running pipeline…", h)
        self.assertNotIn("<script", theme.skeleton_html("<script>x</script>").lower())

    def test_run_pipeline_shows_the_skeleton_in_a_slot_then_the_results(self):
        idle = run_app()
        self.assertNotIn('class="cws-sk cws-sk-kpi"', texts(idle.markdown) + texts(idle.empty.return_value.markdown))
        st = run_app(press=["Run pipeline"])
        self.assertTrue(st.empty.called)
        slot_md = st.empty.return_value.markdown
        self.assertTrue(slot_md.called)
        self.assertIn('class="cws-sk cws-sk-kpi"', texts(slot_md))
        self.assertIn("Running pipeline", texts(slot_md))
        self.assertIn("reduction", texts(st.success))                # results still render afterwards
        self.assertFalse(st.error.called)

    def test_the_app_has_no_sample_generator(self):
        st = run_app()
        labels = [str(c.args[0]) for w in (st.button, st.radio, st.selectbox) for c in w.call_args_list if c.args]
        options = [str(o) for c in st.radio.call_args_list if len(c.args) > 1 for o in c.args[1]]
        self.assertFalse([x for x in labels + options if re.search(r"demo (sample|recording)|generate", x, re.I)])
        src = (ROOT / "app.py").read_text()
        for word in ("generate_samples", "sample_manifest", "cws.synth", "Demo samples"):
            self.assertNotIn(word, src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
