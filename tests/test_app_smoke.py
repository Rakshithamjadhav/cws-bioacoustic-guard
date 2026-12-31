"""Drives app.py against a stand-in `streamlit` (NOT the real library): catches NameErrors, wrong arguments and
broken callback wiring. It cannot judge layout or appearance; run `streamlit run app.py` for that."""
import os
os.environ.setdefault("CWS_BACKEND_GRACE_S", "30")      # tests render the sidebar badge deterministically (production grace is 0.3 s)
import os, runpy, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))


class SS(dict):
    __setattr__ = dict.__setitem__

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)


class Ctx:
    """Stand-in for a column/tab/container: usable in `with`, and its widget methods behave like st.<widget>."""
    def __init__(self, st):
        self._st = st

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __getattr__(self, name):
        return getattr(self._st, name)


def make_streamlit(press=(), click_prefix=None, pick=None, role="lead", unlock=False):
    """press: button labels to click. click_prefix: click the first button whose key starts with it.
    pick: {widget label: option index} for selectbox/radio, or {label: value} for the TE selectbox.
    unlock: start with the Settings step-up already verified (also implied when `pick` sets the GPS-mask checkbox)."""
    pick, fired, st = pick or {}, set(), MagicMock(name="st")
    st.session_state = SS()
    if role:                                                  # tests start already signed in; role=None shows the gate
        from cws import security as _sec_mod
        st.session_state["cws_auth"] = _sec_mod.make_session(
            "tester@cwsindia.org", {"lead": _sec_mod.LEAD, "tech": _sec_mod.FIELD_TECH, "reviewer": _sec_mod.REVIEWER}[role])
    if role == "lead" and (unlock or "Mask exact GPS coordinates (anti-poaching protection)" in pick):
        st.session_state["stepup"] = {"unlocked": True}       # Settings step-up already passed (tests of the gate itself start locked)
    st.cache_resource = lambda *a, **k: a[0] if a and callable(a[0]) else (lambda f: f)
    st.tabs.side_effect = lambda labels: [Ctx(st) for _ in labels]
    st.columns.side_effect = lambda spec, **k: [Ctx(st) for _ in range(spec if isinstance(spec, int) else len(spec))]
    st.container.side_effect = lambda *a, **k: Ctx(st)
    st.expander.side_effect = lambda *a, **k: Ctx(st)
    st.sidebar = Ctx(st)

    def choose(label, options, index=0, key=None, **k):
        opts = list(options)
        v = opts[pick[label]] if label in pick and label != "Time-expansion factor" else (pick[label] if label in pick else (opts[index] if opts else None))
        if key:
            st.session_state.setdefault(key, v)
        return v
    st.selectbox.side_effect = choose
    st.radio.side_effect = choose
    st.slider.side_effect = lambda label, mn, mx, value=None, step=None, **k: value
    st.checkbox.side_effect = lambda label, value=False, **k: pick.get(label, value)
    st.toggle.side_effect = lambda label, value=False, **k: pick.get(label, value)
    st.number_input.side_effect = lambda label, *a, value=0.0, **k: pick.get(label, value)
    st.date_input.side_effect = lambda label, value=None, **k: value
    st.file_uploader.return_value = None

    def text_input(label, key=None, value="", **k):
        if key:
            st.session_state.setdefault(key, value)
        return value
    st.text_input.side_effect = text_input
    st.data_editor.side_effect = lambda df, **k: df

    def button(label, key=None, on_click=None, args=(), **k):
        hit = label in press
        if click_prefix and key and key.startswith(click_prefix) and "p" not in fired:
            fired.add("p"); hit = True
        if hit and on_click:
            on_click(*args)
        return hit
    st.button.side_effect = button
    comp = MagicMock(name="components.v1")
    comps = MagicMock(v1=comp)
    st.components = comps                      # `import streamlit.components.v1 as c` resolves via attributes
    sys.modules.update({"streamlit": st, "streamlit.components": comps, "streamlit.components.v1": comp})
    st._comp = comp
    return st


LOC_LABEL = "Check detections against each species' documented range (also feeds BirdNET's species filter)"


def run_app(**kw):
    st = make_streamlit(**kw)
    runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
    return st


def texts(mock):
    return " ".join(str(c.args[0]) for c in mock.call_args_list if c.args)


class AppSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        os.environ["CWS_DATA_DIR"] = cls.tmp
        from generate_samples import generate_all
        generate_all(Path(cls.tmp) / "raw")                    # test audio; the app itself has no generator

    def setUp(self):
        for f in ("triage_queue.csv", "verified_dataset.csv", "run_log.csv"):
            (Path(self.tmp) / f).unlink(missing_ok=True)

    def test_01_empty_state_renders(self):
        st = run_app()
        self.assertFalse(st.error.called)

    def test_02_bat_pipeline_fills_queue_and_audio(self):
        st = run_app(press=["Run pipeline"])
        self.assertFalse(st.error.called, texts(st.error))
        self.assertIn("reduction", texts(st.success))
        self.assertTrue(st.audio.called)
        q = pd.read_csv(Path(self.tmp) / "triage_queue.csv")
        self.assertEqual(set(q.status), {"pending", "auto"})          # no real bat call is silently discarded
        self.assertTrue(all(Path(p).exists() for p in q.audio_path.dropna() if p))

    def test_03_confirm_and_relabel_update_both_csvs(self):
        run_app(press=["Run pipeline"])
        run_app(click_prefix="accept_")
        v = pd.read_csv(Path(self.tmp) / "verified_dataset.csv")
        self.assertIn("confirmed", set(pd.read_csv(Path(self.tmp) / "triage_queue.csv").status))
        self.assertIn("confirm", set(v.action))
        run_app(click_prefix="validate_")                      # selectbox default = first species in the config
        v = pd.read_csv(Path(self.tmp) / "verified_dataset.csv")
        self.assertIn("relabel", set(v.action))
        self.assertIn("Ficedula nigrorufa", set(v[v.action == "relabel"].final_species))

    def test_03b_reject_removes_from_dataset_and_undo_restores_pending(self):
        run_app(press=["Run pipeline"])
        run_app(click_prefix="reject_")
        q = pd.read_csv(Path(self.tmp) / "triage_queue.csv")
        rejected = q[q.status == "rejected"].clip_id.tolist()
        self.assertEqual(len(rejected), 1)
        self.assertNotIn(rejected[0], set(pd.read_csv(Path(self.tmp) / "verified_dataset.csv").clip_id))
        run_app(click_prefix="undo_")
        q = pd.read_csv(Path(self.tmp) / "triage_queue.csv")
        self.assertEqual(set(q[q.clip_id == rejected[0]].status), {"pending"})

    def test_04_forgotten_time_expansion_shows_helpful_error(self):
        st = run_app(press=["Run pipeline"], pick={"Recording": 1, "Time-expansion factor": 1, "Mode": 0})
        self.assertIn("time-expansion", texts(st.error).lower())

    def test_05_time_expanded_sample_works_at_10x(self):
        st = run_app(press=["Run pipeline"], pick={"Recording": 1, "Time-expansion factor": 10, "Mode": 0})
        self.assertFalse(st.error.called, texts(st.error))
        self.assertTrue(len(pd.read_csv(Path(self.tmp) / "triage_queue.csv")) > 0)

    def test_06_bird_mode_always_produces_output_even_without_any_reference(self):
        st = run_app(press=["Run pipeline"], pick={"Recording": 2, "Mode": 1})
        self.assertFalse(st.error.called, texts(st.error))
        self.assertNotIn("No bird species classifier", texts(st.info) + texts(st.warning))     # the old dead-end warning is gone
        self.assertIn("reference audio", texts(st.info))                                      # sidebar says how to enable species names
        self.assertIn("Unidentified bird", texts(st.info))
        q = pd.read_csv(Path(self.tmp) / "triage_queue.csv")
        self.assertEqual(set(q.species), {"Unidentified bird"})
        self.assertEqual(set(q.status), {"pending"})                                          # every call reaches an expert

    def test_07_gis_badges_range_guardrail_and_esri_tiles(self):
        st = run_app()
        shown = texts(st.success) + texts(st.warning) + texts(st.markdown)                  # range cards are HTML since the banner rework
        for phrase in ("Could be one animal", "Different individuals", "Within documented range: Western Ghats",
                       "Out-of-range geographic anomaly"):
            self.assertIn(phrase, shown)
        self.assertNotIn("cannot_exclude", shown + texts(st.dataframe))
        self.assertNotIn("different_individuals", shown)
        self.assertFalse(st._comp.html.called)                                                # masking is ON by default: no map
        html = run_app(pick={"Mask exact GPS coordinates (anti-poaching protection)": False})._comp.html.call_args.args[0]
        self.assertIn("World_Topo_Map/MapServer/tile/{z}/{y}/{x}", html)
        self.assertNotIn("cartocdn", html)
        self.assertNotIn("tile.openstreetmap.org", html)
        self.assertIn('"status": "warn"', html)                                               # REC-C marker is flagged

    def test_08_kpi_cards_reflect_the_run_immediately_and_accumulate(self):
        def kpis(st):
            import html, re
            h = [c.args[0] for c in st.markdown.call_args_list if c.args and "cws-kpis" in str(c.args[0])][-1]
            return {html.unescape(m[0]): html.unescape(m[1]) for m in re.findall(
                r'class="cws-kpi-label">(.*?)</div><div class="cws-kpi-value">(.*?)</div>', h)}
        k0 = kpis(run_app())
        self.assertEqual(k0["Raw Audio Scanned"], "0 s")
        self.assertEqual(k0["Auto-Verified"], "0")
        k1 = kpis(run_app(press=["Run pipeline"]))                                            # same pass as the click
        self.assertEqual(k1["Raw Audio Scanned"], "40 s")
        self.assertEqual(k1["Noise & Rain Stripped (% Saved)"], "62%")                        # 5 of 8 windows removed
        self.assertEqual(k1["Auto-Verified"], "1")
        self.assertEqual(k1["IUCN Priority Queue Pending"], "2")
        k2 = kpis(run_app(press=["Run pipeline"]))                                            # same file again: no double counting
        self.assertEqual(k2["Raw Audio Scanned"], "40 s")
        k3 = kpis(run_app(press=["Run pipeline"], pick={"Recording": 1, "Time-expansion factor": 10, "Mode": 0}))                        # different file adds up
        self.assertEqual(k3["Raw Audio Scanned"], "55 s")

    def test_09_location_option_routes_out_of_range_detections_to_experts(self):
        run_app(press=["Run pipeline"], pick={LOC_LABEL: True, "Latitude": 12.97, "Longitude": 77.59})      # Bengaluru
        q = pd.read_csv(Path(self.tmp) / "triage_queue.csv")
        cf = q[q.species == "Rhinolophus rouxii"]                                               # Ghats-only species
        self.assertTrue(len(cf) and cf.out_of_range.all())
        self.assertEqual(set(cf.status), {"pending"})                                          # 0.99 confidence, still not auto-verified
        pan = q[q.species != "Rhinolophus rouxii"]                                              # Pan-India species: fine anywhere in India
        self.assertFalse(pan.out_of_range.any())
        self.assertFalse((q.out_of_range & (q.status == "auto")).any())
        st = run_app()
        self.assertIn("Out-of-range geographic anomaly", texts(st.warning))                    # shown on the review cards
        self.assertTrue(st.audio.called)

    def test_10_theme_and_banner(self):
        st = run_app()
        css = texts(st.markdown)
        self.assertIn("CWS BioAcoustic Guard", css)
        self.assertIn("Ultrasonic Bat &amp; Ghats Bird Triage", css)
        cfg = (ROOT / ".streamlit" / "config.toml").read_text()
        self.assertIn('base = "dark"', cfg)
        for hexv in ("#D99B26", "#0E1116", "#151921", "#F4F5F7"):                              # ochre / charcoal / panel / text
            self.assertIn(hexv, cfg)
        self.assertNotIn("#10B981", cfg)                                                       # old emerald primary is gone

    def test_11_display_mode_radio_and_tab_workspaces(self):
        from cws import theme
        st = run_app()
        labels = [c.args[0] for c in st.radio.call_args_list if c.args]
        self.assertIn("Display Mode", labels)
        opts = [c.args[1] for c in st.radio.call_args_list if c.args and c.args[0] == "Display Mode"][0]
        self.assertEqual(list(opts), ["Task-Adaptive (Default)", "Field Station Dark", "Field Logbook Light"])
        md = texts(st.markdown)
        for marker in ("ws-analyse", "ws-queue", "ws-gis"):                                    # one scoped workspace per tab
            self.assertIn(marker, md)
        self.assertIn("stTabPanel", md)
        light = run_app(pick={"Display Mode": 2})
        self.assertIn("#F8FAFC", texts(light.markdown))

    def test_12_gps_masking_checkbox_masks_table_and_map_but_not_physics(self):
        label = "Mask exact GPS coordinates (anti-poaching protection)"
        off, on = run_app(pick={label: False}), run_app()           # masking is ON by default; the lead unticks it
        self.assertIn(label, [c.args[0] for c in off.checkbox.call_args_list if c.args])
        h_off = off._comp.html.call_args.args[0]
        self.assertIn("11.403", h_off)
        self.assertIn("const MAXZ=15", h_off)
        self.assertFalse(on._comp.html.called)                                                 # map is not rendered while masked
        self.assertIn("Interactive map hidden while Anti-Poaching GPS Masking is active", texts(on.info))
        self.assertNotIn("11.403", texts(on.markdown) + texts(on.write) + texts(on.caption))
        masked_tbl = [c.args[0] for c in on.dataframe.call_args_list if c.args and "latitude" in getattr(c.args[0], "columns", [])]
        self.assertTrue(masked_tbl)
        self.assertTrue(all(len(str(v).split(".")[-1]) <= 1 for v in masked_tbl[-1]["latitude"]))
        self.assertNotIn("km outside", texts(on.markdown))                                     # distance hint withheld when masked
        on.data_editor.assert_not_called()                                                     # exact-coordinate table not rendered either


if __name__ == "__main__":
    unittest.main(verbosity=2)
