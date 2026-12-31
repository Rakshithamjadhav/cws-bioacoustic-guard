"""Application-layer access control for the CWS prototype (standard library only).

What this module is: role-based access control, a login gate with a one-time code and a device "passkey", an input
filter (WAF-style), an encrypted holder for coordinates, a hash-chained audit log and a login rate limiter.

What it is NOT (read before relying on it):
* The e-mail check is a domain allow-list. It cannot prove the person owns that mailbox.
* DEMO_MODE (default on) shows the one-time code on screen, lets anyone choose any role and enrols a passkey on first
  use. That is for live demos only. Set CWS_DEMO_MODE=0 (and CWS_AUTH_KEY, and config/roles.json) to switch it off.
* The "passkey" is an HMAC challenge-response with a key held in server memory. Real WebAuthn uses a hardware-backed
  public-key pair and a browser API; the Python standard library has neither.
* The encryption is encrypt-then-MAC built from HMAC-SHA256. It is a home-made construction that nobody has audited.
  For production use AES-GCM from the `cryptography` package.
* The audit log is tamper-EVIDENT, not immutable: anyone who can rewrite the whole file can recompute every hash.
  Copy the head hash somewhere they cannot reach to make that detectable.
* The input filter is a pattern list. It cuts casual abuse and logs it; it is no substitute for parameterised queries,
  output escaping and not passing user text to a shell.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import struct
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

# ------------------------------------------------------------------------------------------- roles and e-mail
ALLOWED_DOMAINS = ("cwsindia.org", "wildlife-partner.org")
FIELD_TECH, REVIEWER, LEAD = "Field Technician", "Taxonomist / Reviewer", "Senior Conservation Lead"
ROLE_ORDER = (FIELD_TECH, REVIEWER, LEAD)
PERMISSIONS = {
    FIELD_TECH: frozenset({"analyse", "queue_view", "gis_view"}),
    REVIEWER: frozenset({"queue_view", "review", "export", "gis_view"}),
    LEAD: frozenset({"analyse", "queue_view", "review", "export", "gis_view", "unmask_gps", "view_audit", "vault_access"}),
}
ROLE_SUMMARY = {
    FIELD_TECH: "Upload and analyse audio, queue detections. GPS always masked.",
    REVIEWER: "Verify and relabel in the expert queue, export CSV. GPS always masked.",
    LEAD: "Full clearance. May unmask exact GPS (every unmask is audited).",
}
DEMO_EMAIL = "demo.lead@cwsindia.org"
ROLES_FILE = Path(__file__).resolve().parent.parent / "config" / "roles.json"
_EMAIL = re.compile(r"^[a-z0-9._%+\-]{1,64}@([a-z0-9\-]+(?:\.[a-z0-9\-]+)+)$")


def demo_mode() -> bool:
    return os.environ.get("CWS_DEMO_MODE", "1").strip().lower() not in ("0", "false", "no", "off")


def can(role: str, permission: str) -> bool:
    return permission in PERMISSIONS.get(role, frozenset())


def check_email(email: str):
    """-> (ok, normalised_email, reason). Exact domain match only: 'a@cwsindia.org.evil.com' and 'a@x.com@cwsindia.org' fail."""
    e = (email or "").strip().lower()
    m = _EMAIL.match(e)
    if not m:
        return False, e, "That does not look like a valid e-mail address."
    if m.group(1) not in ALLOWED_DOMAINS:
        return False, e, "Access is limited to verified institutional addresses (@cwsindia.org or @wildlife-partner.org)."
    return True, e, ""


def allowed_roles(email: str, demo: bool | None = None, roles_file: Path | None = None) -> tuple:
    """Demo: any role may be chosen. Otherwise the role comes from config/roles.json ({email: role}); an unlisted
    address gets Field Technician only."""
    if demo_mode() if demo is None else demo:
        return ROLE_ORDER
    try:
        listed = json.loads(Path(roles_file or ROLES_FILE).read_text()).get(email.strip().lower())
    except (OSError, ValueError):
        listed = None
    return (listed,) if listed in ROLE_ORDER else (FIELD_TECH,)


# ------------------------------------------------------------------------------------------- encryption
class IntegrityError(Exception):
    """Ciphertext failed its integrity tag (wrong key or modified)."""


def _subkey(key: bytes, label: bytes) -> bytes:
    return hmac.new(key, b"cws-subkey|" + label, hashlib.sha256).digest()


def _keystream(k: bytes, nonce: bytes, n: int) -> bytes:
    out, i = bytearray(), 0
    while len(out) < n:
        out += hmac.new(k, nonce + struct.pack(">Q", i), hashlib.sha256).digest()
        i += 1
    return bytes(out[:n])


def encrypt(key: bytes, plaintext: bytes) -> str:
    """HMAC-SHA256 stream cipher + HMAC-SHA256 tag (encrypt-then-MAC). Fresh random nonce every call."""
    nonce = secrets.token_bytes(16)
    ct = bytes(a ^ b for a, b in zip(plaintext, _keystream(_subkey(key, b"enc"), nonce, len(plaintext))))
    tag = hmac.new(_subkey(key, b"mac"), b"v1" + nonce + ct, hashlib.sha256).digest()
    return "v1." + ".".join(base64.urlsafe_b64encode(x).decode() for x in (nonce, ct, tag))


def decrypt(key: bytes, token: str) -> bytes:
    try:
        ver, n, c, t = token.split(".")
        nonce, ct, tag = (base64.urlsafe_b64decode(x.encode()) for x in (n, c, t))
    except (ValueError, AttributeError):
        raise IntegrityError("malformed ciphertext")
    if ver != "v1" or not hmac.compare_digest(tag, hmac.new(_subkey(key, b"mac"), b"v1" + nonce + ct, hashlib.sha256).digest()):
        raise IntegrityError("integrity check failed")
    return bytes(a ^ b for a, b in zip(ct, _keystream(_subkey(key, b"enc"), nonce, len(ct))))


class CoordVault:
    """Keeps exact coordinates only as ciphertext. The key is derived from the session secret, so a different session
    (or a signed-out one) cannot read them. `open` is for server-side maths; `reveal` is the audited, role-checked
    route to show exact values to a person."""

    def __init__(self, session_secret: bytes):
        self._key = _subkey(session_secret, b"coord-vault")

    def seal(self, rows: list) -> str:
        return encrypt(self._key, json.dumps(rows, separators=(",", ":")).encode())

    def open(self, token: str) -> list:
        return json.loads(decrypt(self._key, token))

    def reveal(self, token: str, session: "Session", audit: "AuditLog", detail: str = "", log: bool = True) -> list:
        if not can(session.role, "unmask_gps"):
            audit.append("gps_unmask_denied", session.email, session.role, {"detail": detail})
            raise PermissionError("Your role cannot unmask exact GPS coordinates.")
        if log:
            audit.append("gps_unmask", session.email, session.role, {"detail": detail, "session": session.fingerprint})
        return self.open(token)


# ------------------------------------------------------------------------------------------- audit log
def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


GENESIS = "0" * 64


def entry_hash(e: dict) -> str:
    body = {k: e[k] for k in ("seq", "ts", "event", "actor", "role", "detail", "prev_hash")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ---- audit-view categories (display filter only: the chain itself is always verified end to end) -------------------------------
# Event names are matched case-insensitively. Each list holds the events this code really writes plus the aliases named in the brief.
AUDIT_ALL = "All Events"
AUDIT_INTRUSION = "Intrusion & Lockouts"
AUDIT_AUTH = "Authentication & Settings"
AUDIT_TRIAGE = "Triage Decisions"
AUDIT_FILTERS = {
    AUDIT_ALL: None,
    AUDIT_INTRUSION: frozenset(e.lower() for e in (
        "blocked_login", "login_failed", "passkey_failed", "lockout", "waf_block", "permission_denied", "gps_unmask_denied",
        "login_domain_blocked", "auth_otp_failed", "auth_lockout_triggered", "waf_input_blocked",                     # names used in the brief
        "SETTINGS_STEP_UP_FAILED", "SETTINGS_STEP_UP_LOCKOUT", "SETTINGS_STEP_UP_EXPIRED", "SETTINGS_STEP_UP_NO_PHONE",
        "settings_demo_unlock_denied", "vault_denied", "vault_integrity_failed")),
    AUDIT_AUTH: frozenset(e.lower() for e in (
        "login", "logout", "passkey_enrolled", "gps_unmask", "gps_remask",
        "login_success", "settings_otp_unmask", "settings_relocked",                                                   # names used in the brief
        "settings_demo_unlock", "SETTINGS_STEP_UP_OTP_SENT", "SETTINGS_STEP_UP_UNLOCKED", "SETTINGS_STEP_UP_RELOCKED",
        "vault_open", "vault_download")),
    AUDIT_TRIAGE: frozenset(e.lower() for e in (
        "queue_accept", "queue_validate", "queue_reject", "queue_undo", "queue_spot_check", "queue_spot_uncheck",
        "auto_watchdog_start", "auto_publish", "auto_quarantine", "auto_watchdog_done",
        "vault_store")),
}


def filter_audit(entries, category: str = AUDIT_ALL) -> list:
    """The entries belonging to one audit-view category (All Events returns them all). An unknown label behaves like All Events."""
    wanted = AUDIT_FILTERS.get(category)
    if wanted is None:
        return list(entries)
    return [e for e in entries if str(e.get("event", "")).lower() in wanted]


class AuditLog:
    """Append-only, hash-chained: entry_hash = SHA-256(entry fields + prev_hash). Editing, deleting or re-ordering any
    earlier entry breaks every hash after it. With `path` set, entries are appended to a JSON-lines file and reloaded."""

    def __init__(self, path=None, clock=_utc_iso):
        self.path, self._clock, self.entries = (Path(path) if path else None), clock, []
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        self.entries.append(json.loads(line))
                    except ValueError:
                        self.entries.append({"seq": -1, "event": "UNREADABLE_LINE", "entry_hash": "", "prev_hash": ""})

    @property
    def head(self) -> str:
        return self.entries[-1].get("entry_hash", GENESIS) if self.entries else GENESIS

    def append(self, event: str, actor: str = "", role: str = "", detail: dict | None = None) -> dict:
        e = dict(seq=len(self.entries), ts=self._clock(), event=event, actor=actor or "", role=role or "",
                 detail=detail or {}, prev_hash=self.head)
        e["entry_hash"] = entry_hash(e)
        self.entries.append(e)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(e, sort_keys=True) + "\n")
        return e

    def verify(self, entries: list | None = None):
        """-> (ok, index_of_first_bad_entry or None)."""
        prev = GENESIS
        for i, e in enumerate(self.entries if entries is None else entries):
            try:
                good = e["seq"] == i and e["prev_hash"] == prev and hmac.compare_digest(e["entry_hash"], entry_hash(e))
            except (KeyError, TypeError):
                good = False
            if not good:
                return False, i
            prev = e["entry_hash"]
        return True, None

    def to_json(self) -> str:
        ok, bad = self.verify()
        return json.dumps({"chain_valid": ok, "first_bad_index": bad, "head_hash": self.head, "count": len(self.entries),
                           "entries": self.entries}, indent=2, sort_keys=True)


# ------------------------------------------------------------------------------------------- input filter (WAF)
@dataclass(frozen=True)
class WafVerdict:
    allowed: bool
    rule: str = ""
    field: str = ""
    clean: str = ""


MAX_LEN = {"filename": 120, "reviewer": 80, "species": 120, "recorder_id": 40, "email": 120}
FILENAME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.()\-]{0,115}\.(wav|mp3|flac|ogg)$", re.I)
_RULES = (
    ("path_traversal", re.compile(r"(\.\.[/\\]|[/\\]\.\.|%2e%2e|%252e|^[/\\]|^[a-z]:[/\\]|~[/\\]|/etc/|/proc/|\\windows\\)", re.I)),
    ("xss", re.compile(r"(<\s*/?\s*[a-z!]|javascript\s*:|vbscript\s*:|\bon[a-z]{3,}\s*=|data\s*:\s*text/html|%3c\s*/?\s*[a-z])", re.I)),
    ("sql_injection", re.compile(r"(\bunion\b.{0,30}\bselect\b|\bselect\b[^;]{0,60}\bfrom\b|\b(?:or|and)\b\s+['\"]?\w+['\"]?\s*=\s*['\"]?\w+|"
                                 r"'\s*(?:or|and)\s+'|;\s*(?:drop|delete|insert|update|alter|truncate|exec)\b|--\s|/\*|\*/|"
                                 r"\bxp_\w+|\bsleep\s*\(|\bbenchmark\s*\(|\binformation_schema\b|\bwaitfor\s+delay\b)", re.I)),
    ("command_injection", re.compile(r"(;|\|\||&&|\||`|\$\(|\$\{|[\r\n])")),
)


def inspect(field_name: str, value) -> WafVerdict:
    """Check one user-supplied string. field_name selects the length limit ('filename' also gets a strict allow-list)."""
    v = "" if value is None else str(value)
    if "\x00" in v:
        return WafVerdict(False, "null_byte", field_name)
    if len(v) > MAX_LEN.get(field_name, 200):
        return WafVerdict(False, "too_long", field_name)
    for rule, rx in _RULES:
        if rx.search(v):
            return WafVerdict(False, rule, field_name)
    if field_name == "filename" and not FILENAME_OK.match(v):
        return WafVerdict(False, "filename_not_allowed", field_name)
    return WafVerdict(True, "", field_name, clean=re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f\x7f]", "", v)).strip())


class Waf:
    """inspect() plus an audit entry for every block (once per distinct bad value per `seen` set). The offending text
    is never stored, only its SHA-256 prefix, so the log cannot be used to store an attack payload."""

    def __init__(self, audit: AuditLog):
        self.audit = audit

    def check(self, field_name: str, value, session=None, seen: set | None = None) -> WafVerdict:
        r = inspect(field_name, value)
        if not r.allowed:
            fp = hashlib.sha256(str(value).encode("utf-8", "replace")).hexdigest()[:12]
            if seen is None or (field_name, fp) not in seen:
                if seen is not None:
                    seen.add((field_name, fp))
                self.audit.append("waf_block", getattr(session, "email", ""), getattr(session, "role", ""),
                                  {"field": field_name, "rule": r.rule, "value_sha256_12": fp})
        return r


# ------------------------------------------------------------------------------------------- rate limiter
class RateLimiter:
    """3 failures lock the key for 60 s. A success clears it. Attempts during a lock are refused and not counted."""

    def __init__(self, max_failures: int = 3, lockout_s: float = 60.0, clock=time.time):
        self.max_failures, self.lockout_s, self.clock = max_failures, lockout_s, clock
        self._fails, self._until = {}, {}

    def locked_for(self, key: str) -> float:
        left = self._until.get(key, 0.0) - self.clock()
        if left <= 0:
            self._until.pop(key, None)
            return 0.0
        return left

    def record_failure(self, key: str) -> float:
        """-> seconds now locked (0 if not locked yet)."""
        if self.locked_for(key):
            return self.locked_for(key)
        self._fails[key] = self._fails.get(key, 0) + 1
        if self._fails[key] >= self.max_failures:
            self._fails[key] = 0
            self._until[key] = self.clock() + self.lockout_s
            return self.lockout_s
        return 0.0

    def failures_left(self, key: str) -> int:
        return self.max_failures - self._fails.get(key, 0)

    def reset(self, key: str):
        self._fails.pop(key, None)
        self._until.pop(key, None)


# ------------------------------------------------------------------------------------------- one-time code (TOTP)
def totp(secret: bytes, at: float | None = None, step: int = 30, digits: int = 6) -> str:
    """RFC 6238 (HMAC-SHA1, as every authenticator app uses)."""
    return _hotp(secret, int((time.time() if at is None else at) // step), digits)


def _hotp(secret: bytes, counter: int, digits: int = 6) -> str:
    h = hmac.new(secret, struct.pack(">Q", counter), hashlib.sha1).digest()
    o = h[-1] & 0x0F
    return str((struct.unpack(">I", h[o:o + 4])[0] & 0x7FFFFFFF) % 10 ** digits).zfill(digits)


_SERVER_KEY = secrets.token_bytes(32)           # per process unless CWS_AUTH_KEY is set


def server_key() -> bytes:
    k = os.environ.get("CWS_AUTH_KEY")
    return hashlib.sha256(k.encode()).digest() if k else _SERVER_KEY


# ------------------------------------------------------------------------------------------- sessions and login
@dataclass
class Session:
    email: str
    role: str
    token: str = field(default_factory=lambda: secrets.token_urlsafe(24))
    secret: bytes = field(default_factory=lambda: secrets.token_bytes(32), repr=False)
    method: str = "otp"

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.token.encode()).hexdigest()[:12]

    def can(self, permission: str) -> bool:
        return can(self.role, permission)


def make_session(email: str, role: str, method: str = "test") -> Session:
    """Build a session directly (tests, scripts). The app itself only obtains one through Authenticator."""
    if role not in ROLE_ORDER:
        raise ValueError("unknown role")
    return Session(email, role, method=method)


@dataclass
class AuthResult:
    ok: bool
    message: str = ""
    session: Session | None = None
    locked_s: float = 0.0
    level: str = "error"


class Authenticator:
    def __init__(self, audit: AuditLog, limiter: RateLimiter | None = None, clock=time.time, demo: bool | None = None,
                 key: bytes | None = None, roles_file=None):
        self.audit, self.limiter, self.clock = audit, limiter or RateLimiter(clock=clock), clock
        self.demo = demo_mode() if demo is None else demo
        self._key, self.roles_file = key, roles_file
        self._last_counter, self._passkeys, self._challenges = {}, {}, {}

    # -- helpers
    def user_secret(self, email: str) -> bytes:
        return hmac.new(self._key or server_key(), b"totp|" + email.encode(), hashlib.sha256).digest()[:20]

    def demo_code(self, email: str) -> str:
        """The code a device authenticator would show. Only call this to DISPLAY it in demo mode."""
        return totp(self.user_secret(email), self.clock())

    def _keys(self, email, sid):
        return [f"sid:{sid}", f"mail:{email}"] if email else [f"sid:{sid}"]

    def _locked(self, email, sid):
        return max((self.limiter.locked_for(k) for k in self._keys(email, sid)), default=0.0)

    def _fail(self, email, role, sid, why, event="login_failed"):
        locked = max(self.limiter.record_failure(k) for k in self._keys(email, sid))
        self.audit.append(event, email, role, {"reason": why, "locked_s": locked})
        if locked:
            self.audit.append("lockout", email, role, {"seconds": locked})
        left = min(self.limiter.failures_left(k) for k in self._keys(email, sid))
        msg = (f"Too many failed attempts. Locked for {int(locked)} seconds." if locked
               else f"{why} {left} attempt(s) left before a 60 s lockout.")
        return AuthResult(False, msg, locked_s=locked)

    def _gate(self, email, role, sid):
        """Common checks. -> (AuthResult to return, or None, normalised email)."""
        left = self._locked(email, sid)
        if left:
            return AuthResult(False, f"Locked. Try again in {int(left) + 1} seconds.", locked_s=left), email
        ok, e, why = check_email(email)
        if not ok:
            self.audit.append("blocked_login", e[:120], role, {"reason": "non_ngo_domain" if "@" in e else "invalid_email"})
            r = self._fail("", role, sid, why, event="login_failed")
            if not r.locked_s:
                r.message = why + f" ({self.limiter.failures_left(f'sid:{sid}')} attempt(s) left before a 60 s lockout.)"
            return r, e
        if role not in allowed_roles(e, self.demo, self.roles_file):
            self.audit.append("blocked_login", e, role, {"reason": "role_not_entitled"})
            return self._fail(e, role, sid, "You are not entitled to that role."), e
        return None, e

    def _success(self, e, role, sid, method, extra=None):
        for k in self._keys(e, sid):
            self.limiter.reset(k)
        s = Session(e, role, method=method)
        self.audit.append("login", e, role, {"method": method, "session": s.fingerprint, **(extra or {})})
        return AuthResult(True, "Signed in.", s, level="success")

    # -- one-time code
    def login_otp(self, email, role, code, sid, device_key: bytes | None = None, method="otp") -> AuthResult:
        r, e = self._gate(email, role, sid)
        if r:
            return r
        code, now = re.sub(r"\s", "", code or ""), self.clock()
        secret, hit = self.user_secret(e), None
        if re.fullmatch(r"\d{6}", code):
            for off in (0, -1, 1):                                # +-30 s for clock drift
                c = int(now // 30) + off
                if hmac.compare_digest(_hotp(secret, c), code):
                    hit = c
        if hit is None:
            return self._fail(e, role, sid, "Wrong or expired code.")
        if hit <= self._last_counter.get(e, -1):
            return self._fail(e, role, sid, "That code was already used.")
        self._last_counter[e] = hit
        if device_key:                                            # bind this browser session's device key to the account
            self._passkeys[e] = hashlib.sha256(device_key).hexdigest(), device_key
            self.audit.append("passkey_enrolled", e, role, {"device": hashlib.sha256(device_key).hexdigest()[:12]})
        return self._success(e, role, sid, method)

    def quick_demo_login(self, sid, device_key: bytes | None = None) -> AuthResult:
        """One click for a live presenter. Goes through the SAME checks with the real current code; audited as demo."""
        if not self.demo:
            return AuthResult(False, "Quick demo login is disabled (CWS_DEMO_MODE=0).")
        return self.login_otp(DEMO_EMAIL, LEAD, self.demo_code(DEMO_EMAIL), sid, device_key, method="demo_quick")

    # -- device passkey (HMAC challenge-response)
    def issue_challenge(self, email: str) -> str:
        ch = secrets.token_urlsafe(24)
        self._challenges[ch] = (email.strip().lower(), self.clock() + 60)
        return ch

    @staticmethod
    def passkey_response(device_key: bytes, challenge: str, email: str, sid: str) -> str:
        """What the device computes. Binds the answer to the challenge, the account AND this browser session."""
        return hmac.new(device_key, f"cws-passkey|{challenge}|{email}|{sid}".encode(), hashlib.sha256).hexdigest()

    def verify_passkey(self, email, role, sid, challenge, response) -> AuthResult:
        r, e = self._gate(email, role, sid)
        if r:
            return r
        entry = self._challenges.pop(challenge, None)             # single use
        reg = self._passkeys.get(e)
        if not entry or entry[0] != e or entry[1] < self.clock():
            return self._fail(e, role, sid, "Passkey challenge expired or unknown.", "passkey_failed")
        if not reg or not hmac.compare_digest(response or "", self.passkey_response(reg[1], challenge, e, sid)):
            return self._fail(e, role, sid, "Passkey not recognised for this device.", "passkey_failed")
        return self._success(e, role, sid, "passkey")

    def passkey_login(self, email, role, sid, device_key: bytes) -> AuthResult:
        """Browser-side button. In this prototype the 'device' runs in the same process, so this demonstrates the
        protocol, not hardware possession. In demo mode an unknown device is enrolled on first use."""
        ok, e, _ = check_email(email)
        if ok and e not in self._passkeys and self.demo:
            r, _ = self._gate(e, role, sid)
            if r:
                return r
            self._passkeys[e] = hashlib.sha256(device_key).hexdigest(), device_key
            self.audit.append("passkey_enrolled", e, role, {"device": self._passkeys[e][0][:12], "mode": "demo_first_use"})
        ch = self.issue_challenge(e)
        return self.verify_passkey(e, role, sid, ch, self.passkey_response(device_key, ch, e, sid))


# ----------------------------------------------------------------------------- step-up SMS one-time code (Settings gate)
# Phone numbers on file. The demo lead has one built in; other accounts need config/phones.json ({"email": "+91 ..."}).
# A person without a number on file can never complete step-up, so Settings stays locked for them (fail closed).
PHONES_FILE = Path(__file__).resolve().parent.parent / "config" / "phones.json"
DEMO_PHONES = {DEMO_EMAIL: "+91 98765 24821"}
STEP_UP_TTL_S, STEP_UP_MAX_ATTEMPTS, STEP_UP_LOCK_S = 300, 3, 60


def phone_on_file(email: str, phones_file: Path | None = None) -> str:
    e = (email or "").strip().lower()
    p = phones_file or PHONES_FILE
    if p.exists():
        try:
            n = json.loads(p.read_text()).get(e)
            if n:
                return str(n)
        except (ValueError, OSError):
            pass
    return DEMO_PHONES.get(e, "") if demo_mode() else ""


def mask_phone(number: str) -> str:
    """'+91 98765 24821' -> '+91 ••••• •4821' (country code and last four digits only)."""
    digits = re.sub(r"\D", "", number or "")
    if len(digits) < 8:
        return ""
    cc = (number.split() or ["+"])[0] if number.strip().startswith("+") else "+"
    return f"{cc} ••••• •{digits[-4:]}"


@dataclass
class StepUpResult:
    ok: bool
    message: str
    code: str = ""                      # only set by send(): the demo gateway displays it instead of sending an SMS


class StepUp:
    """Second factor in front of the GPS-masking switch. All state lives in the plain dict `state` (kept in the user's
    session): the code is stored only as an HMAC under the session secret, compared in constant time, expires after
    5 minutes, and 3 wrong codes lock verification for 60 s (and invalidate the code). The code itself is never audited."""

    def __init__(self, state: dict, session: Session, audit: AuditLog, clock=None, phones_file: Path | None = None):
        self.s, self.sess, self.audit = state, session, audit
        self._clock = clock or (lambda: time.time())
        self.phone = phone_on_file(session.email, phones_file)
        self.s.setdefault("unlocked", False)

    # -- read-only views
    @property
    def unlocked(self) -> bool:
        return bool(self.s.get("unlocked")) and self.sess.can("unmask_gps")

    @property
    def masked_phone(self) -> str:
        return mask_phone(self.phone)

    def lock_remaining(self) -> int:
        return max(0, int(round(self.s.get("locked_until", 0) - self._clock())))

    def attempts_left(self) -> int:
        return max(0, STEP_UP_MAX_ATTEMPTS - int(self.s.get("attempts", 0)))

    def _log(self, event, **detail):
        self.audit.append(event, self.sess.email, self.sess.role, dict(phone=self.masked_phone, **detail))

    def _mac(self, code: str) -> str:
        return hmac.new(self.sess.secret, b"stepup:" + code.encode(), hashlib.sha256).hexdigest()

    # -- actions
    def send(self) -> StepUpResult:
        if not self.sess.can("unmask_gps"):
            return StepUpResult(False, "Your role cannot unlock Settings.")
        if not self.phone:
            self._log("SETTINGS_STEP_UP_NO_PHONE")
            return StepUpResult(False, "No registered phone number on file for this account, so Settings stay locked.")
        if self.lock_remaining():
            return StepUpResult(False, f"Step-up verification is locked for another {self.lock_remaining()} s.")
        code = f"{secrets.randbelow(1_000_000):06d}"
        self.s.update(otp_mac=self._mac(code), issued_at=self._clock())
        self._log("SETTINGS_STEP_UP_OTP_SENT", ttl_s=STEP_UP_TTL_S)
        return StepUpResult(True, "Code sent.", code)

    def verify(self, entered: str) -> StepUpResult:
        if not self.sess.can("unmask_gps"):
            return StepUpResult(False, "Your role cannot unlock Settings.")
        if self.lock_remaining():
            return StepUpResult(False, f"Too many wrong codes. Try again in {self.lock_remaining()} s.")
        entered = (entered or "").strip()
        if not re.fullmatch(r"[0-9]{6}", entered):
            return StepUpResult(False, "Enter the 6-digit code.")
        if not self.s.get("otp_mac"):
            return StepUpResult(False, "Send a code to your registered phone first.")
        if self._clock() - self.s.get("issued_at", 0) > STEP_UP_TTL_S:
            self.s.pop("otp_mac", None)
            self._log("SETTINGS_STEP_UP_EXPIRED")
            return StepUpResult(False, "That code has expired. Send a new one.")
        if hmac.compare_digest(self._mac(entered), self.s["otp_mac"]):
            for k in ("otp_mac", "issued_at", "attempts", "locked_until"):
                self.s.pop(k, None)
            self.s["unlocked"] = True
            self._log("SETTINGS_STEP_UP_UNLOCKED")
            return StepUpResult(True, "Settings unlocked for this session.")
        self.s["attempts"] = int(self.s.get("attempts", 0)) + 1
        if self.s["attempts"] >= STEP_UP_MAX_ATTEMPTS:
            self.s.update(locked_until=self._clock() + STEP_UP_LOCK_S, attempts=0)
            self.s.pop("otp_mac", None)                       # the code dies with the lockout
            self._log("SETTINGS_STEP_UP_LOCKOUT", alert=f"{STEP_UP_MAX_ATTEMPTS} wrong codes", lock_s=STEP_UP_LOCK_S)
            return StepUpResult(False, f"Security alert: {STEP_UP_MAX_ATTEMPTS} wrong codes. Step-up is locked for {STEP_UP_LOCK_S} s.")
        self._log("SETTINGS_STEP_UP_FAILED", attempts_left=self.attempts_left())
        return StepUpResult(False, f"Wrong code. {self.attempts_left()} attempt(s) left.")

    def demo_unlock(self, demo: bool) -> StepUpResult:
        """Presenter shortcut: unlocks Settings without a phone code. Only while CWS_DEMO_MODE is on and only for a role that
        could unlock it anyway. Always audited (`settings_demo_unlock`); a refused attempt is audited too."""
        if not self.sess.can("unmask_gps"):
            return StepUpResult(False, "Your role cannot unlock Settings.")
        if not demo:
            self._log("settings_demo_unlock_denied", reason="demo mode off")
            return StepUpResult(False, "Quick demo unlock is disabled (CWS_DEMO_MODE=0).")
        for k in ("otp_mac", "issued_at", "attempts", "locked_until"):
            self.s.pop(k, None)
        self.s["unlocked"] = True
        self._log("settings_demo_unlock", method="demo_quick")
        return StepUpResult(True, "Settings unlocked for this demo session.")

    def relock(self, reason: str = "user") -> None:
        was = self.s.get("unlocked")
        for k in ("unlocked", "otp_mac", "issued_at", "attempts"):
            self.s.pop(k, None)                               # a pending lockout timer is kept on purpose
        self.s["unlocked"] = False
        if was:
            self._log("SETTINGS_STEP_UP_RELOCKED", reason=reason)
