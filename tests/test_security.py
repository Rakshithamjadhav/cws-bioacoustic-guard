"""cws/security.py: NGO domain gate, RBAC, passkey, one-time code, rate limit, input filter, encryption, audit chain,
and the way app.py uses them (gate, locked masking, blocked input, audited export)."""
import json, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from cws import security as S


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t
    def __call__(self):
        return self.t


def make(demo=True, roles_file=None):
    clk = Clock()
    audit = S.AuditLog(clock=lambda: "2026-01-01T00:00:00.000000Z")
    return clk, audit, S.Authenticator(audit, S.RateLimiter(clock=clk), clock=clk, demo=demo, key=b"k" * 32, roles_file=roles_file)


class TestDomainGate(unittest.TestCase):
    def test_only_ngo_domains(self):
        for good in ("a.b@cwsindia.org", "X@Wildlife-Partner.org", " lead@cwsindia.org "):
            self.assertTrue(S.check_email(good)[0], good)
        for bad in ("me@gmail.com", "me@cwsindia.org.evil.com", "me@evilcwsindia.org", "me@sub.cwsindia.org", "a@x.com@cwsindia.org",
                    "cwsindia.org", "", "me@cwsindia.org\n@gmail.com", "<x>@cwsindia.org", "me @cwsindia.org"):
            self.assertFalse(S.check_email(bad)[0], bad)

    def test_blocked_login_is_refused_and_logged(self):
        clk, audit, auth = make()
        r = auth.login_otp("intruder@gmail.com", S.LEAD, "123456", "s1")
        self.assertFalse(r.ok)
        self.assertIn("institutional", r.message)
        self.assertEqual([e["event"] for e in audit.entries][:1], ["blocked_login"])
        self.assertEqual(audit.entries[0]["detail"]["reason"], "non_ngo_domain")

    def test_good_code_signs_in_and_wrong_code_does_not(self):
        clk, audit, auth = make()
        e = "ranger@cwsindia.org"
        self.assertFalse(auth.login_otp(e, S.LEAD, "000000", "s1").ok)
        r = auth.login_otp(e, S.LEAD, auth.demo_code(e), "s1")
        self.assertTrue(r.ok)
        self.assertEqual((r.session.email, r.session.role), (e, S.LEAD))
        self.assertEqual(len(r.session.fingerprint), 12)
        self.assertEqual(audit.entries[-1]["event"], "login")

    def test_code_cannot_be_replayed_and_expires(self):
        clk, audit, auth = make()
        e = "ranger@cwsindia.org"
        code = auth.demo_code(e)
        self.assertTrue(auth.login_otp(e, S.LEAD, code, "s1").ok)
        self.assertFalse(auth.login_otp(e, S.LEAD, code, "s2").ok)          # same code again
        clk.t += 300
        self.assertFalse(auth.login_otp(e, S.LEAD, code, "s3").ok)          # five minutes later: expired
        self.assertTrue(auth.login_otp(e, S.LEAD, auth.demo_code(e), "s4").ok)

    def test_totp_matches_rfc6238_vector(self):
        # RFC 6238 appendix B, SHA-1, secret "12345678901234567890", T=59 -> 94287082 (8 digits)
        self.assertEqual(S.totp(b"12345678901234567890", 59, digits=8), "94287082")


class TestRateLimit(unittest.TestCase):
    def test_three_failures_lock_for_sixty_seconds(self):
        clk, audit, auth = make()
        e = "ranger@cwsindia.org"
        for _ in range(2):
            self.assertFalse(auth.login_otp(e, S.LEAD, "111111", "s1").ok)
        third = auth.login_otp(e, S.LEAD, "111111", "s1")
        self.assertGreater(third.locked_s, 0)
        locked = auth.login_otp(e, S.LEAD, auth.demo_code(e), "s1")        # even the right code is refused while locked
        self.assertFalse(locked.ok)
        self.assertIn("Locked", locked.message)
        self.assertFalse(auth.login_otp(e, S.LEAD, auth.demo_code(e), "other-session").ok)   # lock follows the account
        clk.t += 59
        self.assertFalse(auth.login_otp(e, S.LEAD, auth.demo_code(e), "s1").ok)
        clk.t += 2
        self.assertTrue(auth.login_otp(e, S.LEAD, auth.demo_code(e), "s1").ok)
        self.assertIn("lockout", [x["event"] for x in audit.entries])

    def test_success_resets_the_counter(self):
        clk, audit, auth = make()
        e = "ranger@cwsindia.org"
        auth.login_otp(e, S.LEAD, "111111", "s1"); auth.login_otp(e, S.LEAD, "111111", "s1")
        self.assertTrue(auth.login_otp(e, S.LEAD, auth.demo_code(e), "s1").ok)
        self.assertFalse(auth.login_otp(e, S.LEAD, "111111", "s1").locked_s)

    def test_probing_with_non_ngo_addresses_locks_the_session(self):
        clk, audit, auth = make()
        for i in range(3):
            r = auth.login_otp(f"x{i}@gmail.com", S.LEAD, "1", "probe")
        self.assertGreater(r.locked_s, 0)


class TestPasskey(unittest.TestCase):
    def setUp(self):
        self.clk, self.audit, self.auth = make()
        self.e, self.dev = "ranger@cwsindia.org", b"D" * 32

    def test_enrolled_device_signs_in(self):
        self.assertTrue(self.auth.login_otp(self.e, S.LEAD, self.auth.demo_code(self.e), "s1", self.dev).ok)
        r = self.auth.passkey_login(self.e, S.LEAD, "s1", self.dev)
        self.assertTrue(r.ok)
        self.assertEqual(r.session.method, "passkey")

    def test_wrong_device_wrong_session_and_replay_fail(self):
        self.auth.login_otp(self.e, S.LEAD, self.auth.demo_code(self.e), "s1", self.dev)
        self.assertFalse(self.auth.passkey_login(self.e, S.LEAD, "s1", b"X" * 32).ok)          # different device key
        ch = self.auth.issue_challenge(self.e)
        resp = S.Authenticator.passkey_response(self.dev, ch, self.e, "s1")
        self.assertFalse(self.auth.verify_passkey(self.e, S.LEAD, "s2", ch, resp).ok)           # answer replayed in another browser session
        ch = self.auth.issue_challenge(self.e)
        resp = S.Authenticator.passkey_response(self.dev, ch, self.e, "s1")
        self.assertTrue(self.auth.verify_passkey(self.e, S.LEAD, "s1", ch, resp).ok)
        self.assertFalse(self.auth.verify_passkey(self.e, S.LEAD, "s1", ch, resp).ok)           # challenge is single use

    def test_challenge_expires(self):
        self.auth.login_otp(self.e, S.LEAD, self.auth.demo_code(self.e), "s1", self.dev)
        ch = self.auth.issue_challenge(self.e)
        self.clk.t += 61
        self.assertFalse(self.auth.verify_passkey(self.e, S.LEAD, "s1", ch, S.Authenticator.passkey_response(self.dev, ch, self.e, "s1")).ok)

    def test_non_demo_mode_does_not_enrol_on_first_use(self):
        clk, audit, auth = make(demo=False)
        self.assertFalse(auth.passkey_login(self.e, S.FIELD_TECH, "s1", self.dev).ok)

    def test_passkey_for_non_ngo_address_refused(self):
        self.assertFalse(self.auth.passkey_login("me@gmail.com", S.LEAD, "s1", self.dev).ok)


class TestRbac(unittest.TestCase):
    def test_only_the_lead_may_unmask_gps(self):
        self.assertFalse(S.can(S.FIELD_TECH, "unmask_gps"))
        self.assertFalse(S.can(S.REVIEWER, "unmask_gps"))
        self.assertTrue(S.can(S.LEAD, "unmask_gps"))

    def test_other_permissions(self):
        self.assertTrue(S.can(S.FIELD_TECH, "analyse")); self.assertFalse(S.can(S.FIELD_TECH, "review")); self.assertFalse(S.can(S.FIELD_TECH, "export"))
        self.assertTrue(S.can(S.REVIEWER, "review")); self.assertTrue(S.can(S.REVIEWER, "export")); self.assertFalse(S.can(S.REVIEWER, "analyse"))
        self.assertFalse(S.can(S.REVIEWER, "view_audit")); self.assertTrue(S.can(S.LEAD, "view_audit"))
        self.assertFalse(S.can("Made Up Role", "analyse"))

    def test_vault_reveal_is_role_checked_and_audited(self):
        audit = S.AuditLog()
        secret = b"s" * 32
        tok = S.CoordVault(secret).seal([{"lat": 11.403, "lon": 76.7}])
        for role in (S.FIELD_TECH, S.REVIEWER):
            with self.assertRaises(PermissionError):
                S.CoordVault(secret).reveal(tok, S.make_session("a@cwsindia.org", role), audit)
        self.assertEqual([e["event"] for e in audit.entries], ["gps_unmask_denied"] * 2)
        rows = S.CoordVault(secret).reveal(tok, S.make_session("a@cwsindia.org", S.LEAD), audit)
        self.assertEqual(rows[0]["lat"], 11.403)
        self.assertEqual(audit.entries[-1]["event"], "gps_unmask")
        self.assertNotIn("11.403", json.dumps(audit.entries))            # the log never holds the coordinates

    def test_roles_outside_demo_come_from_the_directory(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "roles.json"
            f.write_text(json.dumps({"boss@cwsindia.org": S.LEAD}))
            self.assertEqual(S.allowed_roles("boss@cwsindia.org", False, f), (S.LEAD,))
            self.assertEqual(S.allowed_roles("new@cwsindia.org", False, f), (S.FIELD_TECH,))
            self.assertEqual(S.allowed_roles("new@cwsindia.org", True, f), S.ROLE_ORDER)
            clk, audit, auth = make(demo=False, roles_file=f)
            e = "new@cwsindia.org"
            self.assertFalse(auth.login_otp(e, S.LEAD, auth.demo_code(e), "s1").ok)         # cannot self-promote
            self.assertTrue(auth.login_otp(e, S.FIELD_TECH, auth.demo_code(e), "s1").ok)


class TestQuickDemo(unittest.TestCase):
    def test_one_click_is_a_real_audited_login(self):
        clk, audit, auth = make()
        r = auth.quick_demo_login("s1", b"D" * 32)
        self.assertTrue(r.ok and r.session.role == S.LEAD)
        self.assertEqual(audit.entries[-1]["detail"]["method"], "demo_quick")
        self.assertFalse(make(demo=False)[2].quick_demo_login("s1").ok)


class TestWaf(unittest.TestCase):
    def test_blocks_each_attack_family(self):
        cases = {
            "sql_injection": ["x' OR '1'='1", "a; DROP TABLE users", "1 UNION SELECT password FROM users", "name -- comment", "x/**/y", "SELECT * FROM t"],
            "path_traversal": ["../../etc/passwd", "..\\windows\\system32", "%2e%2e/secret", "/etc/passwd", "C:\\boot.ini", "~/x"],
            "xss": ["<script>alert(1)</script>", "<img src=x onerror=alert(1)>", "javascript:alert(1)", "x onload=evil()", "%3Cscript%3E"],
            "command_injection": ["a; rm -rf /", "a | nc evil 1", "$(whoami)", "`id`", "a && b", "a\nb"],
        }
        for rule, values in cases.items():
            for v in values:
                r = S.inspect("reviewer", v)
                self.assertFalse(r.allowed, v)
        self.assertEqual(S.inspect("reviewer", "../../etc/passwd").rule, "path_traversal")
        self.assertEqual(S.inspect("reviewer", "<script>x</script>").rule, "xss")
        self.assertEqual(S.inspect("reviewer", "x' OR '1'='1").rule, "sql_injection")
        self.assertEqual(S.inspect("reviewer", "a; ls").rule, "command_injection")
        self.assertEqual(S.inspect("reviewer", "a\x00b").rule, "null_byte")
        self.assertEqual(S.inspect("reviewer", "x" * 500).rule, "too_long")

    def test_ordinary_input_passes(self):
        for field, v in (("reviewer", "Dr. Priya O'Brien-Rao"), ("species", "Black-and-orange Flycatcher (Ficedula nigrorufa)"),
                         ("species", "Rhinolophus rouxii"), ("recorder_id", "REC-A_01"), ("reviewer", "María José"),
                         ("filename", "bat_mix_192k_1x.wav"), ("filename", "XC123456 - Great Tit (Parus major).mp3")):
            self.assertTrue(S.inspect(field, v).allowed, v)

    def test_filename_allow_list(self):
        for bad in ("evil.exe", "a.wav.exe", "../a.wav", "a/b.wav", ".wav", "a.wav ", "x;y.wav", "<s>.wav"):
            self.assertFalse(S.inspect("filename", bad).allowed, bad)

    def test_clean_collapses_whitespace(self):
        self.assertEqual(S.inspect("reviewer", "  A   B  ").clean, "A B")

    def test_waf_logs_a_block_once_without_storing_the_payload(self):
        audit = S.AuditLog()
        waf, seen = S.Waf(audit), set()
        sess = S.make_session("a@cwsindia.org", S.LEAD)
        payload = "<script>steal()</script>"
        for _ in range(3):
            self.assertFalse(waf.check("species", payload, sess, seen).allowed)
        self.assertEqual([e["event"] for e in audit.entries], ["waf_block"])
        self.assertNotIn("steal", json.dumps(audit.entries))
        self.assertEqual(audit.entries[0]["detail"]["rule"], "xss")


class TestEncryption(unittest.TestCase):
    def test_round_trip_and_fresh_nonce(self):
        k = b"k" * 32
        a, b = S.encrypt(k, b"11.4031,76.7049"), S.encrypt(k, b"11.4031,76.7049")
        self.assertNotEqual(a, b)
        self.assertEqual(S.decrypt(k, a), b"11.4031,76.7049")
        self.assertNotIn("11.4031", a)
        self.assertEqual(S.decrypt(k, S.encrypt(k, b"")), b"")
        self.assertEqual(S.decrypt(k, S.encrypt(k, bytes(range(256)) * 20)), bytes(range(256)) * 20)   # longer than one keystream block

    def test_tamper_and_wrong_key_are_detected(self):
        k, tok = b"k" * 32, S.encrypt(b"k" * 32, b"secret coordinates")
        v, n, c, t = tok.split(".")
        flipped = ".".join([v, n, c[:-2] + ("AA" if c[-2:] != "AA" else "BB"), t])
        for bad in (flipped, tok[:-3] + "AAA", "garbage", "v2." + ".".join(tok.split(".")[1:]), ""):
            with self.assertRaises(S.IntegrityError):
                S.decrypt(k, bad)
        with self.assertRaises(S.IntegrityError):
            S.decrypt(b"z" * 32, tok)

    def test_vault_is_bound_to_its_session(self):
        rows = [{"lat": 11.4031, "lon": 76.7049}]
        tok = S.CoordVault(b"A" * 32).seal(rows)
        self.assertNotIn("11.4031", tok)
        self.assertEqual(S.CoordVault(b"A" * 32).open(tok), rows)
        with self.assertRaises(S.IntegrityError):
            S.CoordVault(b"B" * 32).open(tok)


class TestAuditChain(unittest.TestCase):
    def build(self, path=None):
        a = S.AuditLog(path)
        for ev in ("login", "gps_unmask", "csv_export", "waf_block"):
            a.append(ev, "a@cwsindia.org", S.LEAD, {"n": ev})
        return a

    def test_chain_links_and_verifies(self):
        a = self.build()
        self.assertEqual(a.entries[0]["prev_hash"], "0" * 64)
        self.assertTrue(all(a.entries[i]["prev_hash"] == a.entries[i - 1]["entry_hash"] for i in range(1, 4)))
        self.assertEqual(a.verify(), (True, None))

    def test_edit_delete_reorder_and_forged_insert_are_detected(self):
        import copy
        a = self.build()
        e = copy.deepcopy(a.entries); e[1]["actor"] = "someone.else@cwsindia.org"
        self.assertEqual(a.verify(e), (False, 1))
        e = copy.deepcopy(a.entries); del e[1]
        self.assertFalse(a.verify(e)[0])
        e = copy.deepcopy(a.entries); e[1], e[2] = e[2], e[1]
        self.assertFalse(a.verify(e)[0])
        e = copy.deepcopy(a.entries); e[2]["detail"] = {"n": "x"}
        self.assertEqual(a.verify(e), (False, 2))
        e = copy.deepcopy(a.entries); e[-1]["entry_hash"] = "0" * 64
        self.assertEqual(a.verify(e), (False, 3))
        e = copy.deepcopy(a.entries)[:-1]                          # dropping the tail is invisible to the chain itself...
        self.assertTrue(a.verify(e)[0])                             # ...which is why the head hash should be kept elsewhere
        self.assertNotEqual(e[-1]["entry_hash"], a.head)

    def test_persists_and_detects_file_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "audit.jsonl"
            self.build(p)
            b = S.AuditLog(p)                                       # reload continues the same chain
            b.append("login", "z@cwsindia.org", S.LEAD, {})
            self.assertEqual(S.AuditLog(p).verify(), (True, None))
            self.assertEqual(len(S.AuditLog(p).entries), 5)
            p.write_text(p.read_text().replace("gps_unmask", "nothing_here"))
            self.assertEqual(S.AuditLog(p).verify(), (False, 1))

    def test_export_json_reports_validity(self):
        d = json.loads(self.build().to_json())
        self.assertTrue(d["chain_valid"]); self.assertEqual(d["count"], 4); self.assertEqual(len(d["head_hash"]), 64)


class TestAppWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os
        from test_app_smoke import AppSmoke
        AppSmoke.setUpClass.__func__(AppSmoke)                      # temp data dir with generated samples
        cls.tmp = AppSmoke.tmp

    def setUp(self):
        for f in ("triage_queue.csv", "verified_dataset.csv", "run_log.csv", "security_audit_log.jsonl"):
            (Path(self.tmp) / f).unlink(missing_ok=True)

    def events(self):
        a = S.AuditLog(Path(self.tmp) / "security_audit_log.jsonl")
        return [e["event"] for e in a.entries], a

    def test_signed_out_user_sees_only_the_gate(self):
        from test_app_smoke import run_app, texts
        st = run_app(role=None)
        self.assertNotIn("Zero-Trust Field Access Gate", texts(st.markdown))      # the gate opens straight onto the login card
        self.assertNotIn("one-time code or device passkey", texts(st.markdown))
        self.assertIn("Institutional e-mail", [c.args[0] for c in st.text_input.call_args_list if c.args])
        self.assertIn("Quick Demo Login (Senior Conservation Lead)", [c.args[0] for c in st.button.call_args_list if c.args])
        self.assertFalse(st.tabs.called)                            # workspace never built
        self.assertFalse(st.metric.called)

    def test_gate_rejects_gmail_and_logs_it(self):
        from test_app_smoke import run_app, texts
        import test_app_smoke as T
        orig = T.make_streamlit
        def mk(**kw):
            st = orig(**kw)
            st.text_input.side_effect = lambda label, key=None, value="", **k: "intruder@gmail.com" if key == "gate_email" else ("123456" if key == "gate_code" else value)
            return st
        T.make_streamlit = mk
        try:
            st = run_app(role=None, press=["Verify code & sign in"])
        finally:
            T.make_streamlit = orig
        self.assertIn("institutional", texts(st.error))
        self.assertNotIn("cws_auth", st.session_state)
        self.assertIn("blocked_login", self.events()[0])

    def test_quick_demo_login_signs_in(self):
        from test_app_smoke import run_app
        st = run_app(role=None, press=["Quick Demo Login (Senior Conservation Lead)"])
        self.assertEqual(st.session_state["cws_auth"].role, S.LEAD)
        self.assertIn("login", self.events()[0])

    def test_badge_and_sign_out(self):
        from test_app_smoke import run_app, texts
        st = run_app()
        md = texts(st.markdown)
        for s in ("Security clearance", "tester@cwsindia.org", S.LEAD, st.session_state["cws_auth"].fingerprint):
            self.assertIn(s, md)
        self.assertIn("Sign Out / Lock Session", [c.args[0] for c in st.button.call_args_list if c.args])
        so = [c for c in st.button.call_args_list if c.args and c.args[0] == "Sign Out / Lock Session"][0]
        so.kwargs["on_click"]()                                      # what Streamlit does when the button is clicked
        self.assertNotIn("cws_auth", st.session_state)
        self.assertNotIn("coord_vault", st.session_state)             # sealed coordinates are dropped with the session
        self.assertIn("logout", self.events()[0])

    def test_non_lead_roles_cannot_unmask(self):
        from test_app_smoke import run_app
        label = "Mask exact GPS coordinates (anti-poaching protection)"
        for role in ("tech", "reviewer"):
            st = run_app(role=role, pick={label: False})            # even if the widget somehow returned "unmasked"
            self.assertFalse(st._comp.html.called)                  # the map never renders for them
            cb = [c for c in st.checkbox.call_args_list if c.args and c.args[0] == label][0]
            self.assertTrue(cb.kwargs.get("disabled"))
            self.assertNotIn("gps_unmask", self.events()[0])
            st.data_editor.assert_not_called()                      # no raw-coordinate editor for these roles

    def test_lead_unmask_is_audited_once(self):
        from test_app_smoke import run_app
        label = "Mask exact GPS coordinates (anti-poaching protection)"
        st = run_app(pick={label: False})
        self.assertIn("11.403", st._comp.html.call_args.args[0])
        self.assertTrue(st.data_editor.called)                      # the editable table appears only once masking is off
        ev, a = self.events()
        self.assertEqual(ev.count("gps_unmask"), 1)
        self.assertNotIn("11.403", json.dumps(a.entries))

    def test_default_is_masked_for_the_lead(self):
        from test_app_smoke import run_app
        st = run_app()
        self.assertFalse(st._comp.html.called)
        st.data_editor.assert_not_called()
        self.assertNotIn("gps_unmask", self.events()[0])

    def test_hostile_recorder_id_is_blocked_before_processing(self):
        from test_app_smoke import run_app, texts
        import test_app_smoke as T
        orig = T.make_streamlit
        def mk(**kw):
            st = orig(**kw)
            def ed(df, **k):
                df = df.copy(); df.loc[0, "recorder_id"] = "REC-A'; DROP TABLE x; --"
                return df
            st.data_editor.side_effect = ed
            return st
        T.make_streamlit = mk
        try:
            st = run_app(pick={"Mask exact GPS coordinates (anti-poaching protection)": False})
        finally:
            T.make_streamlit = orig
        self.assertIn("blocked by the input filter", texts(st.error))
        self.assertIn("waf_block", self.events()[0])
        self.assertNotIn("DROP TABLE", st._comp.html.call_args.args[0])

    def test_role_limits_in_the_queue(self):
        from test_app_smoke import run_app
        run_app(press=["Run pipeline"])                              # fill the queue as the lead
        tech, rev = run_app(role="tech"), run_app(role="reviewer")
        def disabled(st, label):
            return [c.kwargs.get("disabled") for c in st.button.call_args_list if c.args and c.args[0] == label]
        self.assertTrue(disabled(tech, "✓ Accept") and all(disabled(tech, "✓ Accept")))
        self.assertTrue(disabled(rev, "✓ Accept") and not any(disabled(rev, "✓ Accept")))
        dl = lambda st: [c for c in st.download_button.call_args_list if c.args and c.args[0].startswith("Download triage")]
        self.assertTrue(dl(tech)[0].kwargs["disabled"] and dl(tech)[0].args[1] == b"")       # nothing handed to the widget
        self.assertFalse(dl(rev)[0].kwargs["disabled"])
        self.assertTrue(len(dl(rev)[0].args[1]) > 10)
        from test_app_smoke import texts
        self.assertIn("cannot upload or analyse", texts(rev.info))

    def test_forced_action_by_a_technician_is_refused(self):
        from test_app_smoke import run_app
        run_app(press=["Run pipeline"])
        st = run_app(role="tech", click_prefix="accept_")           # callback fires although the button is "disabled"
        self.assertIn("cannot verify", st.session_state.get("queue_error", ""))
        self.assertIn("permission_denied", self.events()[0])

    def test_csv_export_is_audited_and_audit_tab_is_lead_only(self):
        from test_app_smoke import run_app
        st = run_app(press=["Run pipeline"])
        names = [c.args[0] for c in st.tabs.call_args_list]
        self.assertIn("Security & Audit", names[0])
        self.assertEqual(len(st.tabs.call_args_list[0].args[0]), 6)
        self.assertEqual(len(run_app(role="reviewer").tabs.call_args_list[0].args[0]), 5)       # no Security & Audit tab
        dl = [c for c in st.download_button.call_args_list if c.args and c.args[0] == "Download triage_queue.csv"][0]
        dl.kwargs["on_click"](*dl.kwargs["args"])                    # what Streamlit does on click
        ev, a = self.events()
        self.assertIn("csv_export", ev)
        self.assertEqual(a.verify(), (True, None))
        aj = [c for c in st.download_button.call_args_list if c.args and c.args[0] == "Download security_audit_log.json"]
        self.assertTrue(aj and json.loads(aj[0].args[1])["chain_valid"])

    def test_tampered_log_shows_an_error_in_the_audit_tab(self):
        from test_app_smoke import run_app
        run_app(role=None, press=["Quick Demo Login (Senior Conservation Lead)"])      # writes the first entries
        p = Path(self.tmp) / "security_audit_log.jsonl"
        p.write_text(p.read_text().replace('"event": "', '"event": "x', 1))
        st = run_app()
        from test_app_smoke import texts
        self.assertIn("TAMPERING DETECTED", texts(st.error))


class TestStepUp(unittest.TestCase):
    """Step-up SMS one-time code in front of the Settings (GPS masking) switch: cws.security.StepUp."""

    def setUp(self):
        self.clk = Clock()
        self.audit = S.AuditLog(clock=lambda: "2026-01-01T00:00:00.000000Z")
        self.state = {}
        self.lead = S.make_session(S.DEMO_EMAIL, S.LEAD)
        self.su = S.StepUp(self.state, self.lead, self.audit, clock=self.clk)

    def send(self, code=424242):
        from unittest import mock
        with mock.patch.object(S.secrets, "randbelow", return_value=code):
            return self.su.send()

    def events(self):
        return [e["event"] for e in self.audit.entries]

    def test_phone_is_masked_to_country_code_and_last_four(self):
        self.assertEqual(self.su.masked_phone, "+91 ••••• •4821")
        self.assertEqual(S.mask_phone("+91 98765 24821"), "+91 ••••• •4821")
        self.assertEqual(S.mask_phone("12"), "")
        self.assertNotIn("98765", self.su.masked_phone)

    def test_starts_locked_and_send_creates_a_six_digit_code(self):
        self.assertFalse(self.su.unlocked)
        r = self.send(42)
        self.assertTrue(r.ok)
        self.assertEqual(r.code, "000042")                         # zero padded, always 6 digits
        self.assertRegex(S.StepUp(self.state, self.lead, self.audit, clock=self.clk).send().code, r"^\d{6}$")
        self.assertEqual(self.events()[0], "SETTINGS_STEP_UP_OTP_SENT")

    def test_code_is_never_stored_or_audited_in_clear(self):
        r = self.send(123456)
        self.assertNotIn("123456", json.dumps(self.state))
        self.assertNotIn("123456", json.dumps(self.audit.entries))
        self.assertIn("+91 ••••• •4821", json.dumps(self.audit.entries, ensure_ascii=False))   # only the masked phone is logged
        self.assertNotIn("98765", json.dumps(self.audit.entries))
        self.assertTrue(self.su.verify(r.code).ok)

    def test_correct_code_unlocks_and_is_audited(self):
        r = self.send()
        v = self.su.verify(r.code)
        self.assertTrue(v.ok)
        self.assertTrue(self.su.unlocked)
        self.assertIn("SETTINGS_STEP_UP_UNLOCKED", self.events())
        self.assertEqual(self.audit.verify(), (True, None))
        self.assertNotIn("otp_mac", self.state)                    # single use

    def test_wrong_codes_count_down_then_lock_for_60_seconds(self):
        self.send(111111)
        self.assertIn("2 attempt", self.su.verify("000000").message)
        self.assertIn("1 attempt", self.su.verify("000001").message)
        third = self.su.verify("000002")
        self.assertFalse(third.ok)
        self.assertIn("Security alert", third.message)
        self.assertEqual(self.su.lock_remaining(), 60)
        self.assertEqual(self.events().count("SETTINGS_STEP_UP_FAILED"), 2)
        lock = [e for e in self.audit.entries if e["event"] == "SETTINGS_STEP_UP_LOCKOUT"]
        self.assertEqual(len(lock), 1)
        self.assertEqual(lock[0]["detail"]["lock_s"], 60)
        self.assertFalse(self.su.unlocked)

    def test_locked_out_even_the_right_code_is_refused_and_send_is_blocked(self):
        self.send(111111)
        for c in ("000000", "000001", "000002"):
            self.su.verify(c)
        self.assertFalse(self.su.verify("111111").ok)              # the old code died with the lockout
        self.assertFalse(self.su.send().ok)                        # no resend to dodge the lock
        self.clk.t += 30
        self.assertFalse(self.su.verify("111111").ok)
        self.assertEqual(self.su.lock_remaining(), 30)
        self.assertFalse(self.su.unlocked)

    def test_after_the_lock_a_fresh_code_works_with_a_fresh_attempt_budget(self):
        self.send(111111)
        for c in ("000000", "000001", "000002"):
            self.su.verify(c)
        self.clk.t += 61
        self.assertEqual(self.su.lock_remaining(), 0)
        self.assertEqual(self.su.attempts_left(), 3)
        r = self.send(222222)
        self.assertTrue(r.ok)
        self.assertTrue(self.su.verify("222222").ok)

    def test_resending_does_not_reset_the_attempt_counter(self):
        self.send(111111)
        self.su.verify("000000")
        self.su.verify("000001")
        self.send(222222)                                          # a new code, but the two misses still count
        self.assertFalse(self.su.verify("000003").ok)
        self.assertGreater(self.su.lock_remaining(), 0)

    def test_code_expires_after_five_minutes_without_using_an_attempt(self):
        r = self.send()
        self.clk.t += 301
        v = self.su.verify(r.code)
        self.assertFalse(v.ok)
        self.assertIn("expired", v.message)
        self.assertEqual(self.su.attempts_left(), 3)
        self.assertIn("SETTINGS_STEP_UP_EXPIRED", self.events())

    def test_malformed_or_early_input_does_not_burn_attempts(self):
        self.assertIn("first", self.su.verify("123456").message)   # nothing sent yet
        self.send()
        for bad in ("", "12345", "1234567", "abcdef", "12 456", "١٢٣٤٥٦"):
            self.assertFalse(self.su.verify(bad).ok, bad)
        self.assertEqual(self.su.attempts_left(), 3)

    def test_relock_and_replay(self):
        r = self.send()
        self.su.verify(r.code)
        self.su.relock()
        self.assertFalse(self.su.unlocked)
        self.assertIn("SETTINGS_STEP_UP_RELOCKED", self.events())
        self.assertFalse(self.su.verify(r.code).ok)                # an old code cannot unlock again

    def test_no_phone_on_file_fails_closed(self):
        other = S.make_session("someone.else@cwsindia.org", S.LEAD)
        su = S.StepUp({}, other, self.audit, clock=self.clk)
        self.assertEqual(su.masked_phone, "")
        r = su.send()
        self.assertFalse(r.ok)
        self.assertIn("No registered phone", r.message)
        self.assertFalse(su.unlocked)
        self.assertIn("SETTINGS_STEP_UP_NO_PHONE", self.events())

    def test_phones_file_registers_a_number(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "phones.json"
            f.write_text(json.dumps({"someone.else@cwsindia.org": "+91 91234 55555"}))
            su = S.StepUp({}, S.make_session("someone.else@cwsindia.org", S.LEAD), self.audit, clock=self.clk, phones_file=f)
            self.assertEqual(su.masked_phone, "+91 ••••• •5555")
            self.assertTrue(su.send().ok)

    def test_other_roles_can_never_unlock(self):
        for role in (S.FIELD_TECH, S.REVIEWER):
            su = S.StepUp({"unlocked": True}, S.make_session(S.DEMO_EMAIL, role), self.audit, clock=self.clk)
            self.assertFalse(su.unlocked)                          # even a forged state flag does nothing
            self.assertFalse(su.send().ok)
            self.assertFalse(su.verify("123456").ok)

    def test_a_code_cannot_be_verified_from_another_session(self):
        r = self.send(333333)
        other = S.StepUp(dict(self.state), S.make_session(S.DEMO_EMAIL, S.LEAD), self.audit, clock=self.clk)   # new session secret
        self.assertFalse(other.verify(r.code).ok)


class TestStepUpApp(unittest.TestCase):
    """The Settings tab as app.py renders it, driven through one stand-in Streamlit session."""
    MASK = "Mask exact GPS coordinates (anti-poaching protection)"
    SEND, VERIFY, RELOCK = "Send 6-Digit SMS OTP to Registered Phone", "Verify OTP & Unlock Settings", "Re-Lock Settings"

    @classmethod
    def setUpClass(cls):
        from test_app_smoke import AppSmoke
        AppSmoke.setUpClass.__func__(AppSmoke)
        cls.tmp = AppSmoke.tmp

    def setUp(self):
        for f in ("triage_queue.csv", "verified_dataset.csv", "run_log.csv", "security_audit_log.jsonl"):
            (Path(self.tmp) / f).unlink(missing_ok=True)

    def session(self, **kw):
        import runpy
        from test_app_smoke import make_streamlit
        as_demo_lead = kw.pop("as_demo_lead", True)
        st = make_streamlit(**kw)
        if as_demo_lead and kw.get("role", "lead") == "lead":
            st.session_state["cws_auth"] = S.make_session(S.DEMO_EMAIL, S.LEAD)       # the account that has +91 ••••• •4821 on file
        self.root = ROOT
        self.runpy = runpy
        return st

    def render(self, st):
        for m in (st.checkbox, st.info, st.markdown, st.caption, st.error, st.warning, st.button):
            m.reset_mock()
        self.runpy.run_path(str(ROOT / "app.py"), run_name="__main__")

    def press(self, st, label):
        c = [c for c in st.button.call_args_list if c.args and c.args[0] == label][-1]
        c.kwargs["on_click"](*c.kwargs.get("args", ()))

    def labels(self, st, mock):
        return [c.args[0] for c in mock.call_args_list if c.args]

    def audit(self):
        a = S.AuditLog(Path(self.tmp) / "security_audit_log.jsonl")
        self.assertEqual(a.verify(), (True, None))
        return a

    def sms_code(self, st):
        import re
        m = re.search(r"\[Demo SMS Gateway → \+91 ••••• •4821\] Your CWS step-up verification code is: (\d{6})", " ".join(self.labels(st, st.info)))
        self.assertTrue(m, self.labels(st, st.info))
        return m.group(1)

    def test_settings_opens_locked_with_the_card_and_without_the_toggle(self):
        from test_app_smoke import texts
        st = self.session()
        self.render(st)
        self.assertNotIn(self.MASK, self.labels(st, st.checkbox))
        self.assertIn("LOCKED — Anti-Poaching Masking & Audio Vault Firewall Active", texts(st.markdown))
        self.assertIn("+91 ••••• •4821", texts(st.caption))
        self.assertNotIn("98765", texts(st.caption) + texts(st.markdown))
        self.assertIn(self.SEND, self.labels(st, st.button))
        self.assertIn(self.VERIFY, self.labels(st, st.button))
        self.assertTrue(st.session_state["gps_mask_effective"])

    def test_full_unlock_flow_then_relock(self):
        st = self.session()
        self.render(st)
        self.press(st, self.SEND)
        self.render(st)
        code = self.sms_code(st)                                    # the simulated SMS banner shows the code
        self.assertIn("SETTINGS_STEP_UP_OTP_SENT", [e["event"] for e in self.audit().entries])
        self.assertNotIn(code, json.dumps(self.audit().entries))
        st.session_state["stepup_code"] = code
        self.press(st, self.VERIFY)
        self.render(st)
        self.assertIn(self.MASK, self.labels(st, st.checkbox))      # toggle now available
        self.assertIn(self.RELOCK, self.labels(st, st.button))
        self.assertEqual(sum(e["event"] == "SETTINGS_STEP_UP_UNLOCKED" for e in self.audit().entries), 1)
        self.press(st, self.RELOCK)
        self.render(st)
        self.assertNotIn(self.MASK, self.labels(st, st.checkbox))
        self.assertIn("SETTINGS_STEP_UP_RELOCKED", [e["event"] for e in self.audit().entries])
        self.assertTrue(st.session_state["mask_gps"])               # relocking switches masking back on
        self.assertTrue(st.session_state["gps_mask_effective"])

    def test_three_wrong_codes_lock_and_raise_an_alert(self):
        from unittest import mock
        from test_app_smoke import texts
        st = self.session()
        self.render(st)
        self.press(st, self.SEND)
        self.render(st)
        code = self.sms_code(st)
        wrong = "000000" if code != "000000" else "000001"
        for _ in range(3):
            st.session_state["stepup_code"] = wrong
            self.press(st, self.VERIFY)
        self.render(st)
        self.assertIn("Security alert", texts(st.warning))
        ev = [e["event"] for e in self.audit().entries]
        self.assertEqual(ev.count("SETTINGS_STEP_UP_FAILED"), 2)
        self.assertEqual(ev.count("SETTINGS_STEP_UP_LOCKOUT"), 1)
        self.press(st, self.SEND)                                   # a new code cannot be requested while locked
        self.assertNotIn("stepup_sms", st.session_state)
        self.assertIn("locked", st.session_state["stepup_msg"][1])
        st.session_state["stepup_code"] = code                      # the right code is useless during the lock
        self.press(st, self.VERIFY)
        self.render(st)
        self.assertNotIn(self.MASK, self.labels(st, st.checkbox))
        later = S.time.time() + 61
        with mock.patch("cws.security.time.time", return_value=later):
            self.render(st)
            self.assertNotIn("Security alert", texts(st.warning))
            self.press(st, self.SEND)                               # after the lock a click works without any other interaction
            self.render(st)
            self.sms_code(st)

    def test_sign_out_relocks_settings(self):
        st = self.session(unlock=True)
        self.render(st)
        self.assertIn(self.MASK, self.labels(st, st.checkbox))
        self.press(st, "Sign Out / Lock Session")
        self.assertNotIn("stepup", st.session_state)
        self.assertNotIn("mask_gps", st.session_state)
        self.assertNotIn("cws_auth", st.session_state)

    def test_lead_without_a_phone_on_file_stays_locked(self):
        from test_app_smoke import texts
        st = self.session(as_demo_lead=False)                       # tester@cwsindia.org has no registered number
        self.render(st)
        self.assertIn("No registered phone number is on file", texts(st.caption))
        send = [c for c in st.button.call_args_list if c.args and c.args[0] == self.SEND][0]
        self.assertTrue(send.kwargs["disabled"])
        self.assertNotIn(self.MASK, self.labels(st, st.checkbox))
        self.press(st, self.SEND)                                   # forced click is refused server-side too
        self.assertNotIn("stepup_sms", st.session_state)

    def test_other_roles_get_no_step_up_card(self):
        for role in ("tech", "reviewer"):
            st = self.session(role=role)
            self.render(st)
            self.assertNotIn(self.SEND, self.labels(st, st.button))
            cb = [c for c in st.checkbox.call_args_list if c.args and c.args[0] == self.MASK][0]
            self.assertTrue(cb.kwargs["disabled"])

    def test_locked_settings_keep_the_gis_masked_even_if_the_widget_was_unticked(self):
        from test_app_smoke import run_app, texts
        st = run_app()                                              # lead, step-up not passed
        self.assertFalse(st._comp.html.called)
        st.data_editor.assert_not_called()
        self.assertIn("Interactive map hidden", texts(st.info))


if __name__ == "__main__":
    unittest.main(verbosity=2)
