import os, sys, tempfile, unittest
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cws.queue_store import QueueStore


def triaged():
    return pd.DataFrame([
        dict(clip_id="c1", engine="bat", start_s=0, end_s=5, species="Otomops wroughtoni", common_name="", confidence=0.9, iucn_status="DD",
             tier="EXPERT_REVIEW", reason="r", spot_check=False, threat_weight=5, detail="", audio_path="a.wav", audio_note=""),
        dict(clip_id="c2", engine="bat", start_s=5, end_s=10, species="Rhinolophus rouxii", common_name="", confidence=0.99, iucn_status="LC",
             tier="AUTO_VERIFIED", reason="r", spot_check=True, threat_weight=1, detail="", audio_path="b.wav", audio_note=""),
        dict(clip_id="c3", engine="bat", start_s=10, end_s=15, species="Scotophilus heathii", common_name="", confidence=0.1, iucn_status="LC",
             tier="BACKGROUND", reason="r", spot_check=False, threat_weight=1, detail="", audio_path="", audio_note="")])


class TestStore(unittest.TestCase):
    def setUp(self):
        self.s = QueueStore(tempfile.mkdtemp())
        self.s.ingest(triaged(), "f.wav")

    def test_ingest_statuses_and_auto_logging(self):
        self.assertEqual(self.s.counts(), dict(pending=1, confirmed=0, relabelled=0, rejected=0, auto=1, background=1, spotchecked=0))
        v = self.s.load_verified()
        self.assertEqual(list(v.clip_id), ["c2"])                      # auto-verified goes straight into the dataset
        self.assertEqual(v.iloc[0].action, "auto")
        self.assertTrue(bool(v.iloc[0].needs_spot_check))

    def test_confirm_relabel_reject_update_both_files_live(self):
        self.s.apply_action("c1", "confirm", reviewer="Sushma")
        q, v = self.s.load_queue().set_index("clip_id"), self.s.load_verified().set_index("clip_id")
        self.assertEqual(q.loc["c1", "status"], "confirmed")
        self.assertEqual(v.loc["c1", "final_species"], "Otomops wroughtoni")
        self.assertEqual(v.loc["c1", "reviewer"], "Sushma")
        self.s.apply_action("c1", "relabel", "Rhinolophus lepidus", "Sampath")      # changing mind overwrites, no duplicate
        v = self.s.load_verified()
        self.assertEqual(len(v[v.clip_id == "c1"]), 1)
        self.assertEqual(v[v.clip_id == "c1"].iloc[0].final_species, "Rhinolophus lepidus")
        self.assertEqual(v[v.clip_id == "c1"].iloc[0].original_species, "Otomops wroughtoni")
        self.s.apply_action("c1", "reject")
        self.assertEqual(self.s.load_queue().set_index("clip_id").loc["c1", "status"], "rejected")
        self.assertNotIn("c1", set(self.s.load_verified().clip_id))                 # rejected clips leave the dataset

    def test_undo_and_validation(self):
        self.s.apply_action("c1", "confirm")
        self.s.undo("c1")
        self.assertEqual(self.s.counts()["pending"], 1)
        self.assertNotIn("c1", set(self.s.load_verified().clip_id))
        with self.assertRaises(ValueError): self.s.apply_action("c1", "relabel", "  ")
        with self.assertRaises(ValueError): self.s.apply_action("c1", "delete")
        with self.assertRaises(KeyError): self.s.apply_action("nope", "confirm")

    def test_reingest_never_overwrites_expert_decisions(self):
        self.s.apply_action("c1", "reject")
        self.s.ingest(triaged(), "f.wav")                                           # same analysis re-run
        self.assertEqual(self.s.load_queue().set_index("clip_id").loc["c1", "status"], "rejected")
        self.assertEqual(len(self.s.load_queue()), 3)                               # no duplicates


class TestKpis(unittest.TestCase):
    def test_kpis_accumulate_and_do_not_double_count(self):
        s = QueueStore(tempfile.mkdtemp())
        self.assertEqual(s.kpis()["raw_seconds"], 0)
        s.log_run("a.wav", "bat", 60, 20)
        s.log_run("b.wav", "bird", 40, 10)
        s.log_run("a.wav", "bat", 60, 20)                       # same file analysed again: replaces, not adds
        d = triaged(); d["threat_weight"] = [5, 1, 1]
        s.ingest(d, "a.wav")
        k = s.kpis()
        self.assertEqual((k["recordings"], k["raw_seconds"], k["kept_seconds"]), (2, 100, 30))
        self.assertAlmostEqual(k["pct_saved"], 70.0)
        self.assertEqual((k["auto"], k["spot_checks"], k["pending"], k["pending_priority"]), (1, 1, 1, 1))


if __name__ == "__main__":
    unittest.main()
