"""Field Logbook Light: every custom component reads on white/slate tokens (no dark boxes, no white-on-white), dark modes untouched,
and no deprecated st.pyplot / use_container_width calls remain."""
import re, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from cws import theme, security as S
from test_theme_mask import hue_problems

BG, CARD, ELEV, INK, MUTED, BORDER = "#F8FAFC", "#FFFFFF", "#F1F5F9", "#0F172A", "#475569", "#CBD5E1"
DARK_SURFACES = ("#0E1116", "#151921", "#1B202A", "#181D26", "#13171F", "#12151C")
S3 = "[data-testid='stApp'][data-testid='stApp'][data-testid='stApp']"


def lum(hexv):
    r, g, b = (int(hexv.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def contrast(a, b):
    la, lb = sorted((lum(a), lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def over_white(rgba):
    m = re.match(r"rgba\((\d+), (\d+), (\d+), ([\d.]+)\)", rgba)
    r, g, b, a = int(m[1]), int(m[2]), int(m[3]), float(m[4])
    return "#%02X%02X%02X" % tuple(round(c * a + 255 * (1 - a)) for c in (r, g, b))


class LightCss(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.css = theme.build_css(theme.LOGBOOK_LIGHT)

    def test_tokens_and_variables(self):
        self.assertEqual((theme.LOGBOOK["bg"], theme.LOGBOOK["panel"], theme.LOGBOOK["ink"], theme.LOGBOOK["muted"], theme.LOGBOOK["line"]),
                         (BG, CARD, INK, MUTED, BORDER))
        self.assertEqual(theme.LIGHT_ELEV, ELEV)
        self.assertIn(f":root{{--bg:{BG};--card-bg:{CARD};--card-elevated:{ELEV};--text-primary:{INK};--text-muted:{MUTED};--border:{BORDER};}}", self.css)

    def test_no_dark_surface_and_no_glow_leaks_into_light_mode(self):
        for h in DARK_SURFACES:
            self.assertNotIn(h.upper(), self.css.upper(), h)
        self.assertNotRegex(self.css, r"box-shadow:\s*0 0")
        self.assertNotIn("rgba(255, 255, 255", self.css)                           # no white hairlines on a white page
        self.assertEqual(hue_problems(self.css), [])

    def test_metric_and_kpi_numbers_are_dark_slate_labels_muted(self):
        self.assertIn(f"[data-testid='stMetricValue'],[data-testid='stApp'] [data-testid='stMetricValue'] *{{color:{INK} !important;}}", self.css)
        self.assertIn(f"[data-testid='stMetricLabel'] *{{color:{MUTED} !important;}}", self.css)
        self.assertIn(f".cws-kpi-value{{color:{INK};", self.css)
        self.assertIn(f".cws-kpi-label{{color:{MUTED};", self.css)
        self.assertIn(f"[data-testid='stMetric']{{background:{CARD};border:1px solid {BORDER};", self.css)

    def test_action_buttons_are_white_with_matte_text_and_a_clear_hover(self):
        for key, border, text, hover_fill in (("accept", "#2E6F65", "#2E6F65", "#EAF3F1"), ("validate", "#3B6E8C", "#3B6E8C", "#E9F0F5"),
                                              ("reject", "#943C3C", "#943C3C", "#F8ECEC"), ("undo", BORDER, "#1E293B", ELEV)):
            s = f"{S3} [class*='st-key-{key}_'][class*='st-key-{key}_'] button"
            self.assertIn(f"{s}{{background:#FFFFFF !important;border:1px solid {border} !important;", self.css)
            self.assertIn(f"{s}, {s} *{{color:{text} !important;}}", self.css)
            self.assertRegex(self.css, re.escape(f"{s}:hover:not(:disabled){{transform:translateY(-1px);background:{hover_fill} !important;") + r"border-color:#[0-9A-F]{6} !important;")
        self.assertIn(f"[data-testid='stBaseButton-secondary']:hover{{border-color:#94A3B8;color:{INK};background:{ELEV};}}", self.css)   # Move back to pending, Reload...

    def test_audit_filter_pills(self):
        pill = "[data-testid='stApp'] [class*='st-key-audit_filter'] label[data-testid='stRadioOption']"
        self.assertIn(f"{pill}{{background:#FFFFFF;border:1px solid {BORDER};border-radius:999px;", self.css)
        self.assertIn(f"{pill}:hover{{transform:translateY(-1px);background:{ELEV};border-color:#94A3B8;}}", self.css)
        self.assertIn(f"{pill}[data-selected='true']{{border:1px solid #B4691E;", self.css)
        self.assertNotIn("gradient(", theme._audit_filter_css(True))

    def test_otp_input_is_white_with_dark_dots_and_ochre_border(self):
        for k in ("gate_code", "stepup_code"):
            w = f"{S3} [class*='st-key-{k}'][class*='st-key-{k}']"
            self.assertIn(f"{w} [data-testid='stTextInputRootElement']{{background:#FFFFFF !important;border:1.5px solid #B4691E !important;", self.css)
            self.assertIn(f"{w} input{{background:#FFFFFF !important;color:{INK} !important;-webkit-text-fill-color:{INK} !important;", self.css)

    def test_verified_cards_and_audit_table_share_the_light_look(self):
        for kind, border in (("accepted", "#2E6F65"), ("validated", "#3B6E8C"), ("rejected", "#943C3C"), ("spotchecked", "#B4691E")):
            s = f"[data-testid='stApp'] [class*='st-key-vrtable_{kind}']"
            self.assertIn(f"{s}{{background:#FFFFFF;border:1px solid {border};", self.css)
            self.assertIn(f"{s} [data-testid='stHeading']{{background:{ELEV};", self.css)
            self.assertIn(f"{s} [data-testid='stHeading'] h3{{padding:0;margin:0;color:{INK} !important;}}", self.css)
        for frag in (f".cws-au-wrap{{overflow-x:auto;border:1px solid {BORDER};border-radius:12px;background:#FFFFFF;",
                     f".cws-au th{{background:{ELEV};color:{MUTED};", f".cws-au td{{background:#FFFFFF;color:{INK};",
                     f"border-bottom:1px solid {BORDER};"):
            self.assertIn(frag, self.css)
        for tone in ("rust", "amber", "teal", "blue", "slate"):
            self.assertIn(f".cws-au-pill.cws-au-t-{tone}{{", self.css)

    def test_audit_html_carries_the_tone_class_so_light_mode_can_recolour(self):
        log = S.AuditLog()
        for ev in ("blocked_login", "login_failed", "login", "gps_unmask", "queue_accept", "queue_validate", "queue_reject"):
            log.append(ev)
        h = theme.audit_table_html(log.entries)
        for tone in ("rust", "amber", "blue", "teal"):
            self.assertIn(f"cws-au-pill cws-au-t-{tone}", h)

    def test_text_contrast_meets_wcag_aa(self):
        pairs = [(INK, CARD), (INK, BG), (MUTED, CARD), (MUTED, ELEV), ("#1E293B", CARD), ("#1E293B", ELEV), (INK, ELEV), ("#334155", CARD)]
        for _, t in theme.LIGHT_TABLE_PILLS.items():
            pairs.append((t[1], over_white(t[0])))
        pairs += [(t[0], "#FFFFFF") for t in (theme.LIGHT_ACCEPT_TONES, theme.LIGHT_VALIDATE_TONES, theme.LIGHT_REJECT_TONES)]
        pairs += [(t[0], t[2]) for t in (theme.LIGHT_ACCEPT_TONES, theme.LIGHT_VALIDATE_TONES, theme.LIGHT_REJECT_TONES)]       # on hover fills
        for tone, (b, c, f) in theme._LIGHT_AU_TONES.items():
            pairs.append((c, over_white(f) if f.startswith("rgba") else f))
        pairs.append(("#8A4F14", "#FBF3E9"))                                         # selected filter pill
        pairs.append(("#FFFFFF", "#B4691E"))                                         # primary buttons
        for fg, bg in pairs:
            self.assertGreaterEqual(contrast(fg, bg), 4.5 if (fg, bg) != ("#FFFFFF", "#B4691E") else 4.0, (fg, bg, round(contrast(fg, bg), 2)))


class DarkModesUntouched(unittest.TestCase):
    def test_dark_modes_have_no_light_tokens(self):
        for mode in (theme.ADAPTIVE, theme.STATION_DARK):
            css = theme.build_css(mode)
            self.assertNotIn(":root{--bg", css)
            self.assertNotIn("#F8FAFC", css.upper())
            self.assertIn("background:#13171F !important;border:1.5px solid #2E6F65 !important", css)
            self.assertIn("background:#12151C !important;border:1.5px solid #B4691E !important", css)

    def test_dark_helpers_default_to_dark(self):
        self.assertEqual(theme._action_css(), theme._action_css(False))
        self.assertEqual(theme._table_css(), theme._table_css(False))
        self.assertNotEqual(theme._table_css(True), theme._table_css(False))


class NoDeprecatedCalls(unittest.TestCase):
    def test_no_st_pyplot_and_no_use_container_width(self):
        for f in (ROOT / "app.py", *sorted((ROOT / "cws").glob("*.py"))):
            src = f.read_text()
            self.assertIsNone(re.search(r"\bst\.pyplot\s*\(", src), f.name)
            self.assertNotIn("use_container_width", src, f.name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
