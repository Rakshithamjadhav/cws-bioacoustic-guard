"""Strict L3: Western & Eastern Ghats allowlist only, and no Ghats label for a recording dominated by a foreign bird."""
import json, sys, tempfile, types, unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from cws import autonomous as A, bird, species as spp
from cws.audio_io import Audio
from cws.pipeline import run_pipeline
from cws.queue_store import QueueStore

STN = A.Station("R", 11.403, 76.695)
CFG = json.loads((ROOT / "config" / "regional_birds.json").read_text(encoding="utf-8"))
MSG = "L3: Rejected — species outside Western & Eastern Ghats of India"
FOREIGN = {"South America": ["Cranioleuca curtata", "Ramphastos toco", "Piaya cayana"], "South Africa": ["Lamprotornis nitens", "Cossypha caffra"],
           "Europe": ["Erithacus rubecula", "Turdus merula", "Pyrrhula pyrrhula", "Sturnus vulgaris"], "North America": ["Junco hyemalis", "Cyanocitta cristata"],
           "Australia": ["Dacelo novaeguineae", "Gymnorhina tibicen"], "East Asia": ["Horornis diphone", "Garrulax canorus"]}
CLIP = np.random.default_rng(0).normal(0, .1, 32_000 * 8).astype(np.float32)


def rows(*items, engine="bird"):
    return pd.DataFrame([dict(species=s, common_name="", confidence=c, max_confidence=c, engine=engine, n_events=20, n_windows=5, n_windows_025=5, snr_db=40.,
                              kept_frac=1., agree_frac=1., bounds_ok=True, iucn_status="LC", start_s=float(i), end_s=i + 3., clip_id=f"c{i}")
                         for i, (s, c) in enumerate(items)])


class Allowlist(unittest.TestCase):
    def test_foreign_birds_are_rejected_at_any_confidence(self):
        for area, names in FOREIGN.items():
            for n in names:
                out = A.make_decider(STN)(rows((n, 1.0))).iloc[0]
                self.assertEqual(out.tier, "BACKGROUND", (area, n))
                self.assertIn(MSG, out.reason)

    def test_residents_endemics_and_migrants_pass(self):
        for n in ("Myophonus horsfieldii", "Buceros bicornis", "Batrachostomus moniliger", "Spilornis cheela", "Ocyceros griseus", "Pycnonotus xantholaemus",
                  "Phylloscopus trochiloides", "Clamator jacobinus", "Pastor roseus", "Schoenicola platyurus"):
            self.assertEqual(A.make_decider(STN)(rows((n, .9))).iloc[0].tier, "AUTO_VERIFIED", n)

    def test_every_entry_says_where_it_came_from_and_is_unique(self):
        names = [e["scientific_name"] for e in CFG["allowlist"]]
        self.assertEqual(len(names), len(set(names)))
        self.assertGreater(len(names), 400)
        self.assertTrue(all(e["source"] in ("curated", "occurrence model") for e in CFG["allowlist"]))
        self.assertTrue(all(v in names or spp.resolve(v) for v in CFG["synonyms"].values()))

    def test_wider_allowlist_does_not_widen_the_low_confidence_rule(self):
        self.assertTrue(spp.is_ghats_target("Cyornis pallidipes"))
        self.assertTrue(spp.is_ghats_target("Leptocoma minima"))
        self.assertFalse(spp.is_ghats_target("Anthus trivialis"))
        r = NS(**rows(("Anthus trivialis", .45)).iloc[0].to_dict()); r.n_windows = 1; r.n_windows_025 = 1
        self.assertFalse(A.layer_checks(r, STN)[1][0])

    def test_bats_are_unaffected_but_equally_strict(self):
        self.assertTrue(A.on_allowlist("Rhinolophus rouxii", "bat"))
        self.assertFalse(A.on_allowlist("Eptesicus fuscus", "bat"))


class Dominance(unittest.TestCase):
    def test_foreign_top_match_rejects_the_whole_recording(self):
        out = A.make_decider(STN)(rows(("Erithacus rubecula", .90), ("Cyornis pallidipes", .89), ("Cyornis tickelliae", .60)))
        self.assertEqual(set(out.tier), {"BACKGROUND"})
        self.assertTrue(out.reason.str.contains("Erithacus rubecula", regex=False).sum() >= 2)
        line = A._outcome({}, [out], {})
        self.assertTrue(line.startswith("0 published. " + MSG), line)
        self.assertIn("outscores the best Ghats candidate, Cyornis pallidipes (0.89)", line)

    def test_no_ratio_lets_a_runner_up_through(self):
        for ghats in (.12, .50, .66, .99):                                 # including best_ghats >= 0.12 and >= 0.65 x best_global
            out = A.make_decider(STN)(rows(("Turdus merula", 1.0), ("Turdus simillimus", ghats)))
            self.assertEqual(set(out.tier), {"BACKGROUND"}, ghats)

    def test_ghats_top_match_publishes_and_the_foreign_row_does_not(self):
        out = A.make_decider(STN)(rows(("Cyornis pallidipes", .80), ("Erithacus rubecula", .60))).set_index("species")
        self.assertEqual(out.tier["Cyornis pallidipes"], "AUTO_VERIFIED")
        self.assertEqual(out.tier["Erithacus rubecula"], "BACKGROUND")

    def test_noise_frogs_and_unidentified_calls_do_not_veto(self):
        for n in ("Human vocal", "Lithobates clamitans", "Unidentified bird"):
            out = A.make_decider(STN)(rows((n, .99), ("Cyornis pallidipes", .80))).set_index("species")
            self.assertEqual(out.tier["Cyornis pallidipes"], "AUTO_VERIFIED", n)
        self.assertFalse(spp.is_non_bird("Piaya cayana"))                  # Squirrel Cuckoo is a bird
        self.assertFalse(spp.is_non_bird("Falco rufigularis"))             # Bat Falcon too

    def test_bat_rows_of_a_dual_recording_survive_a_foreign_bird(self):
        d = pd.concat([rows(("Erithacus rubecula", .9)), rows(("Rhinolophus rouxii", .95), engine="bat").assign(start_s=9., end_s=12., clip_id="bat")])
        out = A.make_decider(STN)(d.reset_index(drop=True)).set_index("species")
        self.assertEqual(out.tier["Rhinolophus rouxii"], "AUTO_VERIFIED")


class EndToEnd(unittest.TestCase):
    def run_with(self, dets, **kw):
        pkg = types.ModuleType("birdnetlib")
        pkg.Recording = lambda *a, **k: NS(analyze=lambda: None, detections=[dict(start_time=t, end_time=t + 3, scientific_name=s, common_name="",
                                           confidence=c, is_predicted_for_location_and_date=p) for s, t, c, p in dets])
        be = bird.BirdNETBackend.__new__(bird.BirdNETBackend); be._analyzer = object()
        with mock.patch.dict(sys.modules, {"birdnetlib": pkg}):
            return run_pipeline(Audio(CLIP, 32_000, 1), "a.wav", "bird", QueueStore(Path(tempfile.mkdtemp())), bird_backend=be, min_conf=A.BIRD_FLOOR,
                                lat=11.403, lon=76.695, use_gate=False, ingest=False, **kw)

    DETS = [("Erithacus rubecula", 0., .9, False), ("Junco hyemalis", 1., .5, False), ("Junco hyemalis", 4.5, .4, False), ("Cyornis pallidipes", 0., .8, True)]

    def test_gate_sees_the_foreign_bird_birdnet_filtering_used_to_hide(self):
        q = self.run_with(self.DETS, decider=A.make_decider(STN)).queue
        self.assertEqual(set(q.species), {"Erithacus rubecula", "Cyornis pallidipes"})       # only the strongest foreign bird is kept as evidence
        self.assertEqual(set(q.tier), {"BACKGROUND"})

    def test_manual_analysis_is_unchanged(self):
        self.assertEqual(set(self.run_with(self.DETS).queue.species), {"Cyornis pallidipes"})


if __name__ == "__main__":
    unittest.main()
