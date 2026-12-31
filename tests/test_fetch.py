import csv, hashlib, json, os, re, sys, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import fetch_xenocanto as fx

KEY = "testkey-SECRET-123"


def rec(i, who, lic, length, gen="Ficedula", sp="nigrorufa", port=0, q="A"):
    return {"id": str(i), "gen": gen, "sp": sp, "en": "Black-and-orange Flycatcher", "rec": who, "cnt": "India",
            "loc": "Ooty", "lat": "11.4", "lng": "76.7", "type": "song", "q": q, "length": length,
            "date": "2020-03-01", "time": "06:30", "url": f"//xeno-canto.org/{i}",
            "file": f"//127.0.0.1:{port}/dl/{i}", "file-name": f"XC{i}-test.mp3",
            "lic": f"//creativecommons.org/licenses/{lic}/"}


class Mock(BaseHTTPRequestHandler):
    state = {}

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json", headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode())

    def do_GET(self):
        st, u = self.state, urlparse(self.path)
        st.setdefault("ua", []).append(self.headers.get("User-Agent", ""))
        if u.path.startswith("/dl/"):
            i = u.path.split("/")[-1]
            return self._send(200, b"x" * (100 if i == "99" else 2000 + int(i)), "audio/mpeg")
        q = parse_qs(u.query)
        if q.get("key", [""])[0] != st["key"]:
            return self._send(401, {"error": "invalid key"})
        if not st.get("throttled"):
            st["throttled"] = True
            st["n429"] = st.get("n429", 0) + 1
            return self._send(429, {"error": "slow down"}, headers={"Retry-After": "0"})
        st.setdefault("queries", []).append(q["query"][0])
        m = re.search(r"gen:(\w+)\s+sp:(\w+)", q["query"][0])
        recs = st["data"].get((m.group(1), m.group(2)), []) if m else []
        page, per = int(q.get("page", ["1"])[0]), 3             # server caps page size at 3 -> forces pagination
        npages = max(1, -(-len(recs) // per))
        self._send(200, {"numRecordings": str(len(recs)), "numSpecies": "1", "page": page, "numPages": npages,
                         "recordings": recs[(page - 1) * per: page * per]})


class FetchTests(unittest.TestCase):
    def setUp(self):
        self.srv = HTTPServer(("127.0.0.1", 0), Mock)
        port = self.srv.server_port
        Mock.state = dict(key=KEY, data={
            ("Ficedula", "nigrorufa"): [rec(1, "A", "by-nc-sa/4.0", "0:30", port=port), rec(2, "A", "by/4.0", "1:00", port=port),
                                        rec(3, "B", "by-nc-nd/4.0", "0:30", port=port), rec(4, "B", "by-sa/3.0", "0:03", port=port),
                                        rec(5, "C", "by-nc-sa/4.0", "0:20", port=port), rec(6, "B", "by-nc-sa/4.0", "0:15", port=port),
                                        rec(7, "A", "by/4.0", "0:40", port=port)],
            ("Tiny", "file"): [rec(99, "Z", "by/4.0", "0:30", gen="Tiny", sp="file", port=port)]})
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.tmp = Path(tempfile.mkdtemp())
        self.base = f"http://127.0.0.1:{port}/api/3/recordings"
        cfg = {"species": [
            {"scientific_name": "Ficedula nigrorufa", "group": "birds",
             "xc_queries": ["gen:Wrong sp:alias", "gen:Ficedula sp:nigrorufa"]},      # first alias: taxonomy miss
            {"scientific_name": "Cyornis pallipes", "group": "birds", "xc_queries": ["gen:Cyornis sp:pallipes"]}]}
        (self.tmp / "cfg.json").write_text(json.dumps(cfg))
        os.environ.pop("XENO_CANTO_API_KEY", None)

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def args(self, *extra, key=KEY, cfg="cfg.json"):
        return fx.parse_args(["--config", str(self.tmp / cfg), "--out", str(self.tmp / "raw"), "--manifest", str(self.tmp / "m.csv"),
                              "--report", str(self.tmp / "r.json"), "--base-url", self.base, "--delay", "0", "--key", key,
                              "--user-agent", "cws-test/0.1", *extra])

    def go(self, *extra, **kw):
        return fx.run(self.args(*extra, **kw), sleep=lambda s: None)

    def test_end_to_end(self):
        rep = self.go("--dry-run", "--max-per-species", "4")                         # scouting only
        self.assertFalse((self.tmp / "m.csv").exists())
        self.assertFalse((self.tmp / "raw").exists())
        self.assertEqual(rep["species"][0]["available"], 7)

        Mock.state["throttled"] = False
        rep = self.go("--max-per-species", "4")
        a = rep["species"][0]
        self.assertEqual((a["downloaded"], a["after_filters"]), (4, 4))
        self.assertEqual(a["dropped"], {"license": 1, "too_short": 1})                # ND + 3 s clip excluded
        self.assertIn("Wrong sp:alias", Mock.state["queries"][0])                     # alias fallback was exercised
        self.assertIn("gen:Ficedula sp:nigrorufa q:A cnt:India", [q for q in Mock.state["queries"] if "Ficedula" in q][-1])
        self.assertGreaterEqual(Mock.state["n429"], 1)                                # retry-after path exercised
        self.assertTrue(all(u == "cws-test/0.1" for u in Mock.state["ua"]))           # User-Agent always sent

        rows = list(csv.DictReader((self.tmp / "m.csv").open()))
        self.assertEqual(len(rows), 4)
        self.assertEqual({r["recordist"] for r in rows}, {"A", "B", "C"})            # rotated across recordists
        self.assertNotIn("3", {r["xc_id"] for r in rows})                             # ND excluded
        r1 = next(r for r in rows if r["xc_id"] == "1")
        self.assertEqual(r1["license_code"], "CC-BY-NC-SA-4.0")
        self.assertEqual((r1["non_commercial"], r1["no_derivatives"], r1["share_alike"]), ("True", "False", "True"))
        self.assertTrue(r1["source_url"].startswith("https://xeno-canto.org/1"))
        self.assertIn("A, XC1", r1["attribution"])
        f = Path(r1["local_path"])
        self.assertTrue(f.exists() and not list(self.tmp.rglob("*.part")))
        self.assertEqual(hashlib.sha256(f.read_bytes()).hexdigest(), r1["sha256"])
        self.assertEqual(float(r1["latitude"]), 11.4)

        z = rep["species"][1]                                                         # misspelt species -> loud warning
        self.assertEqual(z["available"], 0)
        self.assertIn("ZERO", z["warnings"][0])
        self.assertEqual(rep["summary"]["zero_hit_species"], ["Cyornis pallipes"])

        blob = (self.tmp / "r.json").read_text() + (self.tmp / "m.csv").read_text()
        self.assertNotIn(KEY, blob)                                                   # key never persisted

        Mock.state["throttled"] = True
        rep2 = self.go("--max-per-species", "4")                                      # resume: nothing re-downloaded
        self.assertEqual((rep2["species"][0]["downloaded"], rep2["species"][0]["already_had"]), (0, 4))
        self.assertEqual(len(list(csv.DictReader((self.tmp / "m.csv").open()))), 4)

    def test_missing_and_bad_key(self):
        with self.assertRaises(fx.AuthError):
            self.go(key="")
        Mock.state["throttled"] = True
        with self.assertRaises(fx.AuthError) as cm:
            self.go(key="wrong-key-XYZ")
        self.assertNotIn("wrong-key-XYZ", str(cm.exception))                          # key redacted from errors

    def test_bot_check_page_is_rejected(self):
        (self.tmp / "tiny.json").write_text(json.dumps({"species": [
            {"scientific_name": "Tiny file", "group": "birds", "xc_queries": ["gen:Tiny sp:file"]}]}))
        Mock.state["throttled"] = True
        rep = self.go(cfg="tiny.json")
        self.assertEqual((rep["species"][0]["downloaded"], rep["species"][0]["failed"]), (0, 1))
        self.assertFalse((self.tmp / "m.csv").exists())                               # no manifest row for a bad file


class UnitTests(unittest.TestCase):
    def test_license_parsing(self):
        p = fx.parse_license("//creativecommons.org/licenses/by-nc-nd/4.0/")
        self.assertEqual((p["code"], p["nc"], p["nd"]), ("CC-BY-NC-ND-4.0", True, True))
        self.assertEqual(fx.parse_license("//creativecommons.org/licenses/by-sa/3.0/")["base"], "BY-SA")
        self.assertEqual(fx.parse_license("//creativecommons.org/publicdomain/zero/1.0/")["base"], "CC0")
        u = fx.parse_license("")
        self.assertTrue(u["nc"] and u["nd"])                                          # unknown => most restrictive
        self.assertNotIn(u["base"], fx.DEFAULT_ALLOWED)

    def test_helpers(self):
        self.assertEqual(fx.length_seconds("1:02"), 62)
        self.assertEqual(fx.length_seconds("1:02:03"), 3723)
        self.assertEqual(fx.length_seconds("garbage"), 0)
        self.assertEqual(fx.normalize_url("//xeno-canto.org/1/download"), "https://xeno-canto.org/1/download")
        self.assertEqual(fx.normalize_url("http://www.xeno-canto.org/1"), "https://www.xeno-canto.org/1")
        self.assertEqual(fx.build_query("gen:Ficedula sp:nigrorufa", "A", "India"), "gen:Ficedula sp:nigrorufa q:A cnt:India")
        self.assertEqual(fx.build_query("gen:A sp:b", "", "Sri Lanka"), 'gen:A sp:b cnt:"Sri Lanka"')


class ConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads((ROOT / "config" / "species_config.json").read_text())
        cls.sp = cls.cfg["species"]

    def test_schema(self):
        names = [s["scientific_name"] for s in self.sp]
        self.assertEqual(len(names), len(set(names)))
        for s in self.sp:
            self.assertIn(s["group"], ("birds", "bats"))
            self.assertIn(s["iucn_status"], self.cfg["_meta"]["iucn_status_codes"])
            self.assertTrue(s["xc_queries"] and all(q.startswith(("gen:", "en:")) for q in s["xc_queries"]), s["scientific_name"])
            if s["iucn_verified"]:
                self.assertTrue(s["iucn_source"], f"{s['scientific_name']} marked verified but has no source")

    def test_known_corrections(self):
        by = {s["scientific_name"]: s for s in self.sp}
        self.assertNotIn("Cyornis pallipes", by)                                      # misspelling must not return
        self.assertIn("Cyornis pallidipes", by)
        self.assertEqual(by["Montecincla cachinnans"]["iucn_status"], "NT")
        w = by["Otomops wroughtoni"]
        self.assertEqual(w["iucn_status"], "DD")
        self.assertTrue(w["priority_review"])                                         # DD but must stay top priority

    def test_matches_bat_reference_table(self):
        import pandas as pd
        ref = pd.read_csv(ROOT / "data" / "bat_reference.csv")
        by = {s["scientific_name"]: s["iucn_status"] for s in self.sp}
        for r in ref.itertuples():
            if r.species in by and r.iucn_status != "TBD":
                self.assertEqual(r.iucn_status, by[r.species], r.species)


if __name__ == "__main__":
    unittest.main(verbosity=2)
