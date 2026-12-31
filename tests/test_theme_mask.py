"""Theme (zero green, zero purple), per-tab palettes, map zoom cap and anti-poaching coordinate masking."""
import colorsys, json, re, sys, unittest
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cws import theme, viz
from cws.gis import (Detection, assess_movement, find_movement_pairs, format_coord, haversine_m, mask_frame,
                     mask_value, range_check, render_leaflet_html, MAX_ZOOM)

HEX = re.compile(r"#[0-9A-Fa-f]{6}\b")


def hue_problems(text):
    """Hex colours that read as green (75-165 deg) or purple (250-320 deg); greys (low saturation) are ignored."""
    bad = []
    for h in set(HEX.findall(text)):
        r, g, b = (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
        hue, light, sat = colorsys.rgb_to_hls(r, g, b)
        hue *= 360
        if sat > 0.15 and 0.05 < light < 0.97 and (75 <= hue <= 165 or 250 <= hue <= 320):
            bad.append(h)
    return sorted(bad)


class TestZeroGreenZeroPurple(unittest.TestCase):
    def test_audit_catches_what_it_should(self):
        self.assertEqual(hue_problems("#10B981 #8B5CF6"), ["#10B981", "#8B5CF6"])
        self.assertEqual(hue_problems("#D99B26 #4A7C96 #E65100 #C85A17 #B24A15 #F4F5F7 #1A1D20"), [])

    def test_every_css_mode(self):
        for mode in theme.MODES:
            self.assertEqual(hue_problems(theme.build_css(mode)), [], mode)
        self.assertEqual(hue_problems(theme.banner_html("T", "S")), [])

    def test_palettes_config_viz_and_map(self):
        self.assertEqual(hue_problems(json.dumps(theme.ALL_PALETTES, default=str)), [])
        self.assertEqual(hue_problems((ROOT / ".streamlit" / "config.toml").read_text().replace("violetColor", "")), [])
        self.assertEqual(hue_problems(Path(viz.__file__).read_text()), [])
        html = render_leaflet_html([dict(id="A", lat=11.4, lon=76.7, status="ok", note="n"),
                                    dict(id="B", lat=11.5, lon=76.7, status="warn", note="n")], None)
        self.assertEqual(hue_problems(html), [])
        self.assertIn("#4A7C96", html)
        self.assertIn("#E65100", html)

    def test_spec_hexes_are_used(self):
        css = theme.build_css(theme.ADAPTIVE)
        for h in ("#0E1116", "#151921", "#1B202A", "#181D26",          # Enterprise Matte surfaces: page / card / elevated / table header
                  "#D99B26", "#C85A17", "#E8833A", "#E65100", "#4A7C96"):   # workbench / queue / telemetry accents
            self.assertIn(h.upper(), css.upper(), h)
        self.assertIn("rgba(255, 255, 255, 0.08)", css)                          # hairline border token
        light = theme.build_css(theme.LOGBOOK_LIGHT).upper()                 # the light logbook palette survives as its own mode
        for h in ("#F8FAFC", "#F1F5F9", "#0F172A", "#B24A15"):
            self.assertIn(h, light, h)


class TestModes(unittest.TestCase):
    def test_adaptive_scopes_each_tab_but_overrides_are_global(self):
        a = theme.build_css(theme.ADAPTIVE)
        for m in ("ws-analyse", "ws-queue", "ws-gis"):
            self.assertIn(f":has(.{m})", a)
        for mode in (theme.STATION_DARK, theme.LOGBOOK_LIGHT):
            css = theme.build_css(mode)
            for m in ("ws-analyse", "ws-queue", "ws-gis"):
                self.assertNotIn(f":has(.{m})", css)
        self.assertIn("#F8FAFC", theme.build_css(theme.LOGBOOK_LIGHT))

    def test_status_icons_have_no_green(self):
        self.assertNotIn("🟢", "".join(theme.STATUS_ICON.values()))

    def test_config_toml_values(self):
        cfg = (ROOT / ".streamlit" / "config.toml").read_text()
        for line in ('base = "dark"', 'primaryColor = "#D99B26"', 'backgroundColor = "#0E1116"',
                     'secondaryBackgroundColor = "#151921"', 'textColor = "#F4F5F7"'):
            self.assertIn(line, cfg)


class TestKpiCards(unittest.TestCase):
    def test_css_wraps_labels_and_lifts_on_hover(self):
        for mode in theme.MODES:
            css = theme.build_css(mode)
            self.assertIn("white-space:normal", css)
            self.assertIn("text-overflow:unset", css)
            self.assertIn("transform:translateY(-1px)", css)
            self.assertIn("transition:all 0.16s ease", css)
            self.assertNotIn("text-overflow:ellipsis", css)

    def test_cards_have_title_tooltips_and_full_labels(self):
        import re
        from test_app_smoke import run_app
        st = run_app()
        h = [c.args[0] for c in st.markdown.call_args_list if c.args and "cws-kpis" in str(c.args[0])][-1]
        titles = re.findall(r'class="cws-kpi" title="([^"]+)"', h)
        self.assertEqual(len(titles), 4)
        for label in ("Raw Audio Scanned", "Noise &amp; Rain Stripped", "Auto-Verified", "IUCN Priority Queue"):
            self.assertTrue(any(x.startswith(label) for x in titles), label)
        self.assertTrue(all(len(x) > 40 for x in titles))                 # a real description, not just the label


class TestMapZoom(unittest.TestCase):
    def test_max_zoom_15_on_map_and_tiles(self):
        self.assertEqual(MAX_ZOOM, 15)
        h = render_leaflet_html([dict(id="A", lat=11.4, lon=76.7)], None)
        self.assertIn("const MAXZ=15", h)
        self.assertGreaterEqual(h.count("MAXZ"), 4)          # const + map + tile maxZoom + maxNativeZoom (+ fitBounds)
        self.assertIn("maxNativeZoom", h)


class TestMasking(unittest.TestCase):
    def test_mask_value_and_format(self):
        self.assertEqual(mask_value(11.40312), 11.4)
        self.assertEqual(mask_value(77.17), 77.2)
        self.assertEqual(mask_value(-0.04), -0.0)
        self.assertTrue(pd.isna(mask_value(float("nan"))))
        self.assertIsNone(mask_value(None))
        self.assertEqual(format_coord(11.40312, 76.70499, 1), "11.4, 76.7")
        self.assertEqual(format_coord(11.40312, 76.70499), "11.4031, 76.7050")

    def test_mask_frame_rounds_a_copy(self):
        df = pd.DataFrame({"latitude": [11.4031, 31.1], "longitude": [76.7049, 77.17], "recorder_id": ["A", "B"]})
        m = mask_frame(df)
        self.assertEqual(list(m["latitude"]), [11.4, 31.1])
        self.assertEqual(list(m["longitude"]), [76.7, 77.2])
        self.assertEqual(df["latitude"][0], 11.4031)                 # original untouched
        self.assertEqual(list(m["recorder_id"]), ["A", "B"])

    def test_map_html_has_no_exact_coordinates_when_masked(self):
        recs = [dict(id="A", lat=11.40312, lon=76.70499, status="ok", note="x"),
                dict(id="B", lat=11.41987, lon=76.70611, status="warn", note="y")]
        exact = render_leaflet_html(recs, None)
        masked = render_leaflet_html(recs, None, mask_decimals=1)
        for s in ("11.40312", "76.70499", "11.41987", "76.70611"):
            self.assertIn(s, exact)
            self.assertNotIn(s, masked)
        self.assertIn("masked", masked)
        self.assertIn("11.4", masked)

    def test_physics_uses_exact_coordinates(self):
        t0 = datetime(2026, 1, 1, 22, 0, 0)
        a = Detection("A", 12.9000, 77.5000, t0, "Rhinolophus rouxii")
        b = Detection("B", 12.9018, 77.5000, t0 + timedelta(seconds=10), "Rhinolophus rouxii")
        exact_m = haversine_m(a.lat, a.lon, b.lat, b.lon)
        self.assertAlmostEqual(exact_m, 200, delta=2)
        # at display precision both rounded points collapse to the same spot: distance 0, which would be wrong
        self.assertEqual(haversine_m(mask_value(a.lat), mask_value(a.lon), mask_value(b.lat), mask_value(b.lon)), 0)
        pairs = find_movement_pairs([a, b])
        self.assertAlmostEqual(float(pairs.iloc[0]["distance_m"]), exact_m, delta=1)
        # rendering a masked map must not alter the analysis data frame
        before = pairs.copy()
        render_leaflet_html([dict(id="A", lat=a.lat, lon=a.lon)], pairs, mask_decimals=1)
        pd.testing.assert_frame_equal(pairs, before)

    def test_range_message_hides_distance_when_masked(self):
        full = range_check("Rhinolophus rouxii", 31.1, 77.17)
        hid = range_check("Rhinolophus rouxii", 31.1, 77.17, show_distance=False)
        self.assertEqual(full["status"], hid["status"])
        self.assertRegex(full["message"], r"\d+ km")
        self.assertNotRegex(hid["message"], r"\d+ km")
        self.assertIsNone(hid["km_outside"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
