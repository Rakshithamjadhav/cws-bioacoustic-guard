"""CWS bioacoustics prototype UI.   Run:  streamlit run app.py

All logic lives in the tested `cws` package; this file only wires widgets to it.
Data (queue CSVs, saved clips, recordings) goes to ./data, or to $CWS_DATA_DIR if set.
"""
import html as _html
import json
import io
import os
import secrets
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cws import (AudioConfigError, Detection, QueueStore, find_movement_pairs, get_backend, load_audio,  # noqa: E402
                 render_leaflet_html, suggest_mode, to_wav_bytes)
from cws import species as spp  # noqa: E402
from cws import accuracy, autonomous, security, theme  # noqa: E402
from cws.vault import AudioVault, VaultError  # noqa: E402
from cws.audio_io import audible_factor  # noqa: E402
from cws.gis import format_coord, mask_frame, range_check, range_level, verdict_label, verdict_level  # noqa: E402
from cws.preprocess import fmt_duration  # noqa: E402
from cws.pipeline import run_pipeline  # noqa: E402
from cws.viz import before_after_figure, fig_png, pulse_figure  # noqa: E402

DATA = Path(os.environ.get("CWS_DATA_DIR", ROOT / "data"))
RAW = DATA / "raw"
STORE = QueueStore(DATA)
VAULT = AudioVault(DATA / "vault")
STATUS_ICON = theme.STATUS_ICON
AUDIO_EXT = ("*.wav", "*.mp3", "*.flac", "*.ogg")

st.set_page_config(page_title="CWS BioAcoustic Guard", page_icon="🦇", layout="wide")

@st.cache_resource
def _backend_future():
    """Starts building the bird classifier in a background thread, once per server process. The gate page calls this, so the model
    loads while the person is still typing their code; signing in never waits for it (and no audio is touched before sign-in)."""
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cws-warmup")

    def build():
        built = get_backend(manifest_path=DATA / "dataset_manifest.csv")
        if getattr(built[0], "native_windows", False):           # BirdNET: load the species model and run one silent clip now, so the
            try:                                                  # first real file does not pay for it
                import numpy as np
                built[0].predict(np.zeros(3 * 48_000, dtype=np.float32), 48_000)
            except Exception:
                pass                                              # a real problem will show up, with its message, on the first real file
        return built
    fut = ex.submit(build)
    ex.shutdown(wait=False)                                      # the worker exits once the job is done
    return fut


@st.cache_resource(show_spinner="Loading bird classifier (first start may build reference profiles)...")
def load_bird_backend():
    """Blocking: waits for the warm-up if it has not finished. Only used when an analysis actually needs the classifier."""
    return _backend_future().result()


def peek_bird_backend():
    """Non-blocking for the dashboard: (backend, message) if it is ready (or becomes ready within a short grace), else (None, "")."""
    from concurrent.futures import TimeoutError as _Timeout
    try:
        return _backend_future().result(timeout=float(os.environ.get("CWS_BACKEND_GRACE_S", "0.3")))
    except _Timeout:
        return None, ""


def read_bytes(path) -> bytes:
    try:
        return Path(path).read_bytes()
    except (OSError, TypeError):
        return b""


# ------------------------------------------------------------------------------ security: services, gate, badge
@st.cache_resource
def _make_services():
    audit = security.AuditLog(DATA / "security_audit_log.jsonl")
    return audit, security.Authenticator(audit), security.Waf(audit)


_RUN = {}


def security_services():
    """One (audit, authenticator, waf) trio per script run; the real objects are cached across reruns by Streamlit."""
    if "s" not in _RUN:
        _RUN["s"] = _make_services()
    return _RUN["s"]


def _sec():
    audit, auth, waf = security_services()
    return audit, auth, waf, st.session_state.get("cws_auth")


def sign_out():
    audit, _, _, sess = _sec()
    if sess:
        audit.append("logout", sess.email, sess.role, {"session": sess.fingerprint})
    for k in ("cws_auth", "coord_vault", "_gis_base", "_gis_editor_live", "gps_mask_effective", "stepup", "stepup_msg", "stepup_sms", "stepup_code", "mask_gps", "result", "_gps_unmasked", "waf_seen", "gate_code", "queue_error", "review_counts"):
        st.session_state.pop(k, None)


def waf_ok(field_name, value) -> bool:
    """True if `value` passes the input filter. Blocks are audited once per distinct value and shown to the user."""
    audit, _, waf, sess = _sec()
    r = waf.check(field_name, value, sess, st.session_state.setdefault("waf_seen", set()))
    return r.allowed


def reviewer_name() -> str:
    audit, _, waf, sess = _sec()
    raw = st.session_state.get("reviewer", "")
    r = waf.check("reviewer", raw, sess, st.session_state.setdefault("waf_seen", set()))
    return (r.clean if r.allowed else "") or (sess.email if sess else "")


def access_gate():
    """Shown instead of the workspace until a session exists."""
    audit, auth, _, _ = _sec()
    _backend_future()                                            # warm the classifier in the background while they sign in
    sid = st.session_state.setdefault("sid", secrets.token_urlsafe(12))
    device_key = st.session_state.setdefault("device_key", secrets.token_bytes(32))
    st.markdown(theme.build_css(st.session_state.get("display_mode", theme.ADAPTIVE)), unsafe_allow_html=True)
    res = None
    _, middle, _ = st.columns([1, 3, 1])                         # compact card
    with middle, card_container("gate"):
        email = st.text_input("Institutional e-mail", key="gate_email", placeholder="name@cwsindia.org")
        ok, e, why = security.check_email(email) if email else (False, "", "")
        if email and not ok:
            st.caption("Not an accepted address. Only @cwsindia.org and @wildlife-partner.org are allowed.")
        role = st.selectbox("Role", security.allowed_roles(e) if ok else security.ROLE_ORDER, key="gate_role")
        if ok and auth.demo:
            st.info(f"Demo mode: your simulated device-authenticator code is **{auth.demo_code(e)}** "
                    "(changes every 30 s). In production this appears only on the person's own device.")
        code = st.text_input("6-digit one-time code", key="gate_code", max_chars=8, type="password", autocomplete="one-time-code")
        c1, c2 = st.columns(2)
        if c1.button("Verify code & sign in", type="primary", key="gate_otp"):
            res = auth.login_otp(email, role, code, sid, device_key)
        if c2.button("Authenticate with Device Passkey (WebAuthn Biometric)", key="gate_passkey"):
            res = auth.passkey_login(email, role, sid, device_key)
        if auth.demo:
            if st.button("Quick Demo Login (Senior Conservation Lead)", key="gate_demo"):
                res = auth.quick_demo_login(sid, device_key)
    if res is not None:
        if res.ok:
            st.session_state["cws_auth"] = res.session
            st.rerun()
        else:
            st.error(("Security alert: " if "institutional" in res.message else "") + res.message)


def clearance_badge(sess):
    q = lambda s: _html.escape(str(s), quote=True)
    st.markdown('<div class="cws-badge"><div class="cws-badge-title">Security clearance</div>'
                f'<div class="cws-badge-row"><span>User</span><b>{q(sess.email)}</b></div>'
                f'<div class="cws-badge-row"><span>Role</span><b>{q(sess.role)}</b></div>'
                f'<div class="cws-badge-row"><span>Session</span><b>{q(sess.fingerprint)}</b></div></div>',
                unsafe_allow_html=True)
    st.button("Sign Out / Lock Session", key="sign_out", on_click=sign_out)


# ------------------------------------------------------------------------------ sidebar
def sidebar(backend, backend_msg) -> str:
    """Sidebar controls. Returns the chosen display mode."""
    with st.sidebar:
        mode = st.radio("Display Mode", theme.MODES, index=0, key="display_mode",
                        help="Task-Adaptive gives each tab its own palette. The other two apply one look everywhere.")
        clearance_badge(_sec()[3])
        st.text_input("Reviewer name", key="reviewer", help="Saved with every expert decision. Defaults to your e-mail.")
        if st.session_state.get("reviewer") and not security.inspect("reviewer", st.session_state["reviewer"]).allowed:
            reviewer_name()                                      # logs the block
            st.error("Reviewer name rejected by the input filter and ignored.")
        if backend is None:                                      # still loading in the background: show the dashboard now
            st.info("Bird classifier is loading in the background. It is only needed when you run the pipeline.")

            @st.fragment(run_every=2)
            def _until_ready():
                if _backend_future().done():
                    st.rerun()
            _until_ready()
        else:
            headline, _, why = backend_msg.partition(" Details: ")
            (st.success if getattr(backend, "can_identify", False) else st.info)(headline)
            if why:
                with st.expander("Why this fallback?"):
                    st.caption(why)
        if st.button("Reload bird classifier"):
            getattr(load_bird_backend, "clear", lambda: None)()
            getattr(_backend_future, "clear", lambda: None)()
            st.rerun()
        if _sec()[3].can("analyse"):
            with st.expander("BirdNET region"):
                st.number_input("Latitude of the recorder", value=accuracy.DEFAULT_LAT, format="%.4f", key="auto_raw_lat",
                                help="Position of your own recordings (uploads and data/raw). BirdNET uses it to favour species of that place, "
                                     "and the geofence checks ranges against it.")
                st.number_input("Longitude of the recorder", value=accuracy.DEFAULT_LON, format="%.4f", key="auto_raw_lon")
                st.date_input("Date for files without one", value=accuracy.DEFAULT_DATE, key="auto_raw_date",
                              help="Only written to the results, marked as assumed. A date in the file name, such as 20260315_054000.wav, is used "
                                   "instead. BirdNET looks for species of all seasons whatever the date.")
                st.toggle("350 Hz – 11 kHz band-pass before BirdNET", value=False, key="auto_bandpass",
                          help="Off by default: in tests with the real model on 12 short clips it found birds in fewer clips (7 instead of 10) and "
                               "named more wrong species (6 instead of 2).")
        c = STORE.counts()
        st.metric("Awaiting expert review", c["pending"])
        st.caption(f"Confirmed {c['confirmed']} · Relabelled {c['relabelled']} · Rejected {c['rejected']} · Auto-verified {c['auto']}"
                   f" · Spot-checked {c['spotchecked']}")
    return mode


# ------------------------------------------------------------------------------ tab 1: analyse
def with_raw(loader, raw):
    """Attach the original bytes to a loader, so the recording can be archived unchanged when it is analysed."""
    loader.raw = raw
    return loader


def default_mode(src) -> str:
    """Mode suggested by the file's own sample rate (header only): 96 kHz and above can hold ultrasound. The person can always change it."""
    try:
        import wave
        if hasattr(src, "seek"):
            src.seek(0)
        with wave.open(src if hasattr(src, "read") else str(src), "rb") as w:
            sr = w.getframerate()
    except Exception:                                             # not a plain WAV
        try:
            import soundfile as sf
            if hasattr(src, "seek"):
                src.seek(0)
            sr = sf.info(src if hasattr(src, "read") else str(src)).samplerate
        except Exception:
            sr = 0
    finally:
        if hasattr(src, "seek"):
            src.seek(0)
    return suggest_mode(sr)[0] if sr else "bird"


def choose_source():
    """Returns (loader, source_name, default_mode, default_te, description) or None. Real recordings only."""
    src = st.radio("Audio source", ["Downloaded recordings", "Upload a file"], horizontal=True)
    if src == "Downloaded recordings":
        files = raw_files()
        if not files:
            st.info("Nothing in data/raw yet. Upload a file, or fetch recordings with scripts/fetch_xenocanto.py.")
            return None
        f = st.selectbox("Recording", files, format_func=lambda p: f"{p.parent.name}/{p.name}")
        return (with_raw(lambda: load_audio(f), f.read_bytes), f.name, default_mode(f), 1, "MP3 needs `pip install soundfile`.")
    up = st.file_uploader("Audio file", type=["wav", "mp3", "flac", "ogg"])
    if up is None:
        return None
    if not waf_ok("filename", up.name):
        st.error("Security: this file name was blocked by the input filter (use letters, digits, spaces, _ . ( ) - and a .wav/.mp3/.flac/.ogg ending).")
        return None
    return (with_raw(lambda: load_audio(up), up.getvalue), up.name, default_mode(up), 1, "")


def region_prior() -> tuple:
    """(lat, lon, fallback date) from the sidebar: BirdNET's location model, and the position of recordings in data/raw."""
    ss = st.session_state
    return (ss.get("auto_raw_lat", accuracy.DEFAULT_LAT), ss.get("auto_raw_lon", accuracy.DEFAULT_LON),
            ss.get("auto_raw_date") or accuracy.DEFAULT_DATE)


def raw_files() -> list:
    return sorted(p for pat in AUDIO_EXT for p in RAW.rglob(pat)) if RAW.exists() else []


def watchdog_items(scope: str = "session", only=None) -> list:
    """What one watchdog run processes. scope="session" (the Start button): ONLY the files staged through the dropzone in this session, so old files sitting in data/raw are never silently re-processed. scope="raw" (the Scan button): every file in data/raw.
    `only` (a set of file names) restricts the run to those files, which is how fresh uploads are processed on their own."""
    items, staged = [], set(st.session_state.get("auto_staged", []))
    raw = [p for p in raw_files() if scope == "raw" or p.name in staged]
    lat, lon, season = region_prior()
    for p in raw:
        start, source = autonomous.start_from_name(p.name, season)      # the recording's own date when its name carries one
        items.append(dict(name=p.name, path=p, source="field recording", te=1, station=autonomous.Station("REC-RAW", lat, lon, start, source),
                          loader=(lambda p=p: load_audio(p))))
    return [it for it in items if only is None or it["name"] in only]


def clear_staged():
    """Delete the files this session staged through the dropzone (only those, only inside data/raw) and reset the uploader."""
    for name in st.session_state.get("auto_staged", []):
        p = (RAW / name).resolve()
        if p.parent == RAW.resolve() and p.is_file():
            p.unlink()
    for k in ("auto_staged", "auto_pending"):
        st.session_state[k] = []
    st.session_state["auto_seen"] = set()
    st.session_state["auto_rows"] = {}
    st.session_state["auto_drop_gen"] = st.session_state.get("auto_drop_gen", 0) + 1
    st.session_state.pop("auto_report", None)


def vault_store(data: bytes, name: str, source: str):
    """Archive one recording in the Protected Audio Vault; a new entry is written to the audit chain."""
    audit, _, _, sess = _sec()
    who = getattr(sess, "email", "")
    entry, new = VAULT.store(data, name, source=source, stored_by=who)
    if new:
        audit.append("vault_store", who, getattr(sess, "role", ""), {"file": entry["name"], "sha256": entry["sha256"], "bytes": entry["bytes"]})


def save_dropped(files) -> list:
    """Save newly dropped recordings into data/raw and return their paths. Every file is also put on the `auto_pending` list, which is only
    emptied when a batch has FINISHED: Streamlit restarts the script whenever another upload arrives, and a file that was merely marked
    "seen" before being processed would be lost. The file name goes through the WAF, only the base name is used, characters outside
    letters/digits/space/_.()- are replaced, and a clash with another recording gets a content-hash prefix so nothing is overwritten."""
    import hashlib, re
    seen, saved = st.session_state.setdefault("auto_seen", set()), []
    pending = st.session_state.setdefault("auto_pending", [])
    slug = lambda p: re.sub(r"\W+", "_", Path(p).stem).lower()
    for f in files or []:
        data = f.getvalue() if hasattr(f, "getvalue") else f.read()
        digest = hashlib.sha256(data).hexdigest()
        if (f.name, digest) in seen:
            continue
        if not waf_ok("filename", f.name):
            st.error(f"Security: the file name {f.name!r} was blocked by the input filter.")
            seen.add((f.name, digest))
            continue
        base = re.sub(r"[^\w .()-]", "_", Path(f.name).name)
        if Path(base).suffix.lower() not in (".wav", ".mp3", ".flac"):
            st.error(f"{base}: only .wav, .mp3 and .flac recordings are accepted.")
            seen.add((f.name, digest))
            continue
        RAW.mkdir(parents=True, exist_ok=True)
        dest = RAW / base
        clash = dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() != digest
        # "Audio 2.mp3" and "Audio_2.wav" would share clip ids (they are built from the stem), so the second one is prefixed too
        if clash or any(p.name != dest.name and slug(p) == slug(dest) for p in raw_files()):
            dest = RAW / f"{digest[:8]}_{base}"
        dest.write_bytes(data)
        saved.append(dest)
        st.session_state.setdefault("auto_staged", [])
        if dest.name not in st.session_state["auto_staged"]:
            st.session_state["auto_staged"].append(dest.name)
        if dest.name not in pending:
            pending.append(dest.name)
        seen.add((f.name, digest))                                 # last: an interruption before this line only repeats the save
    return saved


def autonomous_panel(backend):
    """Zero-human pipeline: ingest, denoise, classify, 4-layer gate, GIS, GPS masking, CSV + SHA-256 audit entries, no clicks per detection."""
    audit, _, _, sess = _sec()
    st.caption("Ingests, denoises, classifies (birds and ultrasonic bats), verifies with 4 automated layers, correlates GIS, masks GPS and writes "
               "the final CSV and the SHA-256 audit ledger on its own. Detections that fail any layer are quarantined, never published.")
    drops = st.file_uploader("Drop field recordings into Autonomous Watchdog (.wav, .mp3, .flac)", type=["wav", "mp3", "flac"],
                             accept_multiple_files=True, key=f"auto_drop_{st.session_state.get('auto_drop_gen', 0)}")
    save_dropped(drops)
    pending = st.session_state["auto_pending"]
    if not raw_files() and not pending:
        st.info("No field recordings yet. Drop your own recordings above.")
        return
    staged = st.session_state.get("auto_staged", [])
    older = [p for p in raw_files() if p.name not in staged]
    c1, c2, c3 = st.columns([3, 2, 2])
    with c1:
        go = st.button("Start Autonomous Watchdog (Process All Field Recordings)", type="primary", key="auto_go")
    with c2:
        scan = st.button("Scan entire data/raw folder", key="auto_scan", help="Also process every file already sitting in data/raw (older sessions, downloads).")
    with c3:
        if st.button("Clear staged raw files", key="auto_clear", help="Delete the recordings you dropped in this session from data/raw."):
            clear_staged()
            st.rerun()
    if staged:
        st.caption(f"Start covers the {len(staged)} file(s) you staged in this session.")
    if older:
        st.caption(f"{len(older)} older file(s) in data/raw are left alone unless you press Scan entire data/raw folder.")
    if go and not staged:
        st.info("No recordings are staged in this session. Drop files above, or press Scan entire data/raw folder.")
        go = False
    progress_area = st.container(key="auto_progress")               # above the placeholder, so the bar is in view without scrolling
    slot = st.empty()
    if go or scan or pending:                                     # dropped files are processed immediately, with no extra click
        slot.markdown(theme.skeleton_html("Autonomous watchdog running…"), unsafe_allow_html=True)
        with progress_area:
            bar = st.progress(0.0, text="Starting… 0%")

        def show_stage(i, n, name, frac):                 # live: several steps per file, so the bar also moves while one file is worked on
            done = min((i + frac) / max(n, 1), 0.99)       # 100% is only shown when the batch has really finished
            bar.progress(done, text=f"Processing file {i + 1} of {n} ({done:.0%}): {name}...")
        batch = list(pending)
        try:
            if backend is None:
                bar.progress(0.0, text="Loading the bird classifier… 0%")
                backend, _ = load_bird_backend()
            items = (watchdog_items("raw") if scan else watchdog_items("session") if go
                     else watchdog_items("session", only=set(batch)))
            rep = autonomous.run_watchdog(items, STORE, run_pipeline, bird_backend=backend, audit=audit,
                                          actor=getattr(sess, "email", "autonomous-watchdog"), role=getattr(sess, "role", "system"),
                                          progress=lambda i, n, name: show_stage(i, n, name, 0.0), stage=show_stage,
                                          bandpass=st.session_state.get("auto_bandpass") is True,
                                          archive=lambda it: vault_store(Path(it["path"]).read_bytes(), it["name"], it["source"]))
            bar.progress(1.0, text=f"Processed {len(rep.recordings)} of {len(items)} file(s) (100%)")
            st.session_state["auto_report"] = rep
            rows = st.session_state.setdefault("auto_rows", {})     # every file of this session keeps its row, whichever batch it was in
            for r in sorted(rep.recordings + rep.failed, key=lambda r: r["i"]):
                rows.pop(r["name"], None)
                rows[r["name"]] = r
        except Exception as e:
            st.session_state.pop("auto_report", None)
            st.error(f"{type(e).__name__}: {e}")
        # reached only when the batch ran to its end; a Streamlit restart leaves the list as it was and the files are taken up again
        st.session_state["auto_pending"] = [n for n in st.session_state["auto_pending"] if n not in batch]
    with slot.container():
        auto_results()


def ranked_table(df, conf: str):
    """Highest confidence first. The best row of every recording gets a Top Match badge and a Sage-Teal tint (readable in dark and light)."""
    d = df.assign(**{conf: pd.to_numeric(df[conf], errors="coerce")}).sort_values(conf, ascending=False, kind="stable", na_position="last")
    d = d.reset_index(drop=True)
    top = ~d.source_file.duplicated()                              # sorted, so the first row of a file is its best one
    d.insert(0, "Match", ["★ Top Match" if x else "" for x in top])
    tint = lambda row: ["background-color: rgba(46, 111, 101, 0.28); font-weight: 600" if top[row.name] else ""] * len(row)
    num = {c: "{:.2f}" for c in (conf, "snr_db") if c in d} | {c: "{:.1f}" for c in ("start_s", "end_s") if c in d}
    st.dataframe(d.style.apply(tint, axis=1).format(num, na_rep="-"), hide_index=True,
                 column_config={"Match": st.column_config.TextColumn("Match", width=115)})


def auto_results():
    rep = st.session_state.get("auto_report")
    if rep is None:
        st.caption("Nothing has been processed in this session yet. Press the button above.")
        return
    st.subheader("Autonomous Summary Strip")
    st.markdown(theme.auto_strip_html(autonomous.badges(rep, autonomous.load_benchmark(STORE.root))), unsafe_allow_html=True)
    if st.button("Re-run Benchmark", key="auto_bench", help="Measures the reference benchmark again on this computer (about a minute or more). "
                                                            "The badge otherwise shows the stored result."):
        with st.spinner("Re-running the reference benchmark…"):
            autonomous.save_benchmark(autonomous.run_benchmark(STORE.root, run_pipeline, force=True), STORE.root / "benchmark_result.json")
        st.rerun()
    st.caption(f"Published {len(rep.published)} · Auto-quarantined {len(rep.quarantined)} · {len(rep.recordings)} recording(s) processed"
               + (f" · {len(rep.errors)} problem(s)" if rep.errors else "")
               + f" · CSV SHA-256 {rep.csv_sha256[:16]}… (coordinates masked to 0.1°)")
    for e in rep.errors:
        st.warning(e)
    rows = list(st.session_state.get("auto_rows", {}).values())
    if rows:
        st.subheader("Processed recordings")
        st.caption(f"{len(rows)} file(s) processed in this session, including files with nothing published.")
        st.markdown(theme.domain_table_html(rows), unsafe_allow_html=True)
    pub, quar = STORE.load_verified(), STORE.load_quarantine()
    pub = pub[pub.action == "auto"]
    doms = STORE.load_domains()
    pub = pub.assign(Domain=pub.source_file.map(lambda s: f"Auto-Detected Domain: {doms[s]}" if s in doms else ""))
    st.subheader(f"Verified Conservation Dataset ({len(pub)})")
    if pub.empty:
        st.caption("Nothing passed all four gates yet.")
    else:
        ranked_table(pub[["source_file", "final_species", "original_confidence", "start_s", "end_s", "Domain", "engine", "clip_id"]], "original_confidence")
        n_ghats = int((rep.published["l2_rule"] == "ghats").sum()) if "l2_rule" in rep.published else 0
        if n_ghats:
            st.caption(f"{n_ghats} of this run's detections passed on the lower-confidence Ghats species rule (l2_rule = ghats in the CSV). "
                       "Listen to them before citing them.")
    st.subheader(f"Auto-Quarantined Noise ({len(quar)})")
    if quar.empty:
        st.caption("Nothing was quarantined.")
    else:
        ranked_table(quar[["source_file", "species", "confidence", "snr_db", "gates_failed", "reason", "clip_id"]], "confidence")
        st.caption("Here Top Match means the strongest rejected candidate of a recording. It is still unconfirmed.")
    if len(rep.pairs):
        st.caption("Cross-recorder flight-speed check: " + "; ".join(f"{r.species}: {r.verdict_label}" for r in rep.pairs.itertuples()))
    if _sec()[3].can("export"):
        st.download_button("Download published CSV (GPS masked)", rep.csv_bytes, file_name="autonomous_published.csv", mime="text/csv",
                           key="auto_dl", on_click=log_export, args=("autonomous_published.csv",))


def analyse_tab(backend):
    st.markdown(theme.tab_marker(theme.WORKBENCH), unsafe_allow_html=True)
    if not _sec()[3].can("analyse"):
        st.info("Your role (Taxonomist / Reviewer) cannot upload or analyse audio. Use the Expert queue tab.")
        return
    auto = st.toggle("Autonomous Mode (Zero-Human Pipeline)", value=True, key="auto_mode",
                     help="On: one button processes every field recording with no Accept / Validate / Reject step. Off: analyse one recording by hand.")
    if auto:
        autonomous_panel(backend)
    with (st.expander("Manual single-recording analysis (optional)") if auto else st.container()):
        manual_analysis(backend)


def manual_analysis(backend):
    chosen = choose_source()
    if chosen is None:
        return
    loader, name, mode0, te0, desc = chosen
    if desc:
        st.caption(desc)
    c1, c2, c3 = st.columns(3)
    te = c1.selectbox("Time-expansion factor", [1, 10], index=[1, 10].index(te0),
                      help="Use 10 for bat detectors that slow sound down 10x. The file header cannot tell us.")
    mode = c2.radio("Mode", ["bat", "bird"], index=["bat", "bird"].index(mode0), horizontal=True)
    min_conf = c3.slider("Minimum confidence (birds)", 0.05, 0.95, 0.25, 0.05)
    with st.expander("Recording location (optional)"):
        use_loc = st.checkbox("Check detections against each species' documented range (also feeds BirdNET's species filter)", value=False)
        lat = st.number_input("Latitude", value=accuracy.DEFAULT_LAT, format="%.4f", help="Default: Nilgiris, Western Ghats")
        lon = st.number_input("Longitude", value=accuracy.DEFAULT_LON, format="%.4f")
        day = st.date_input("Recording date", value=datetime(2026, 12, 19))
    with st.expander("Bird options"):
        restrict = st.checkbox("Only report species on the CWS starter list", value=False)
        use_gate = st.checkbox("Apply noise gate before classifying", value=True)

    run = st.button("Run pipeline", type="primary")
    slot = st.empty()                                     # holds the skeleton while the pipeline runs, then the results
    if run:
        slot.markdown(theme.skeleton_html("Running pipeline…"), unsafe_allow_html=True)
        try:
            if backend is None:                           # the classifier was still warming up when the page was drawn
                backend, _ = load_bird_backend()
            audio = loader()
            raw = getattr(loader, "raw", None)
            if raw is not None:
                vault_store(raw(), name, "manual analysis")
            audio.time_expansion = int(te)
            _, note = suggest_mode(audio.sr)
            result = run_pipeline(audio, name, mode, STORE, bird_backend=backend, min_conf=min_conf, restrict_to_list=restrict,
                                  use_gate=use_gate, lat=lat if use_loc else None, lon=lon if use_loc else None,
                                  date=day if use_loc else autonomous.start_from_name(name, region_prior()[2])[0].date(),
                                  prior_lat=region_prior()[0], prior_lon=region_prior()[1],
                                  bandpass=st.session_state.get("auto_bandpass") is True)
            st.session_state["result"] = dict(res=result, audio=audio, hint=note,
                                              fig=before_after_figure(audio.samples, audio.sr, result.gate, mode))
        except AudioConfigError as e:
            st.session_state.pop("result", None)
            st.error(str(e))
        except Exception as e:
            st.session_state.pop("result", None)
            st.error(f"{type(e).__name__}: {e}")
    with slot.container():
        show_result()


def show_result():
    state = st.session_state.get("result")
    if not state:
        return
    res, audio = state["res"], state["audio"]
    s = res.gate.summary
    st.success(s["banner"])
    st.caption(state["hint"])
    m = st.columns(4)
    m[0].metric("Raw audio", f"{s['raw_seconds']:.0f} s")
    m[1].metric("Noise removed", f"{s['removed_seconds']:.0f} s")
    m[2].metric("Active wildlife", f"{s['kept_seconds']:.0f} s")
    m[3].metric("Saved for experts", f"{s['reduction_pct']:.0f}%")
    st.image(fig_png(state["fig"]), width="stretch")
    slow = audible_factor(audio.sr) if res.mode == "bat" else 1
    st.caption("Original recording" + (f" (played {slow}x slower so ultrasound is audible)" if slow > 1 else ""))
    st.audio(to_wav_bytes(audio.samples[: int(60 * audio.sr)], audio.sr, slow_factor=slow), format="audio/wav")
    for n in res.notices:
        st.info(n)
    if res.backend_name:
        st.caption(f"Bird engine: {res.backend_name}")
    if len(res.pulses):
        st.subheader("Bat call features")
        st.image(fig_png(pulse_figure(res.pulses)), width="stretch")
        st.dataframe(res.pulses.round(2))
    if len(res.queue):
        st.subheader("Detections and triage")
        cols = ["start_s", "end_s", "species", "common_name", "confidence", "iucn_status", "tier", "reason", "detail"]
        show = res.queue[cols + (["range_note"] if "range_note" in res.queue else [])]
        st.dataframe(show.round(2))
        st.caption("Confidence is a heuristic score, not a calibrated probability. Review items appear in the Expert queue tab.")


# ------------------------------------------------------------------------------ tab 2: expert queue
def do_action(clip_id, action):
    audit, _, _, sess = _sec()
    if not (sess and sess.can("review")):
        audit.append("permission_denied", getattr(sess, "email", ""), getattr(sess, "role", ""), {"action": action})
        st.session_state["queue_error"] = "Your role cannot verify, relabel or reject detections."
        return
    final = ""
    if action == "relabel":
        final = st.session_state.get(f"relabel_txt_{clip_id}", "").strip() or st.session_state.get(f"relabel_sel_{clip_id}", "")
        if not waf_ok("species", final):
            st.session_state["queue_error"] = "Security: that species label was blocked by the input filter."
            return
    try:
        row = STORE.apply_action(clip_id, action, final, reviewer_name())
        st.session_state.pop("queue_error", None)
    except Exception as e:
        st.session_state["queue_error"] = f"{type(e).__name__}: {e}"
        return
    kind = {"confirm": "accepted", "relabel": "validated", "reject": "rejected"}[action]
    _bump(kind, +1)
    detail = dict(clip_id=str(clip_id), original_species=str(row.get("species", "")))
    if action == "relabel":
        detail["validated_species"] = str(row.get("final_species", ""))
    elif action == "reject":
        detail["outcome"] = "false_positive_artifact"
    audit.append({"confirm": "queue_accept", "relabel": "queue_validate", "reject": "queue_reject"}[action], sess.email, sess.role, detail)


REVIEW_KINDS = {"confirmed": "accepted", "relabelled": "validated", "rejected": "rejected"}


def _bump(kind, n):
    c = st.session_state.setdefault("review_counts", {"accepted": 0, "validated": 0, "rejected": 0})
    c[kind] = max(0, c.get(kind, 0) + n)


def do_undo(clip_id):
    audit, _, _, sess = _sec()
    try:
        q = STORE.load_queue()
        before = q.loc[q.clip_id == str(clip_id), "status"]
        STORE.undo(clip_id)
    except Exception as e:
        st.session_state["queue_error"] = f"{type(e).__name__}: {e}"
        return
    kind = REVIEW_KINDS.get(before.iloc[0]) if len(before) else None
    if kind:
        _bump(kind, -1)
        audit.append("queue_undo", sess.email, sess.role, dict(clip_id=str(clip_id), undone=kind))


def log_export(name):
    audit, _, _, sess = _sec()
    audit.append("csv_export", getattr(sess, "email", ""), getattr(sess, "role", ""), {"file": name})


def card_container(clip_id):
    """Bordered container with a stable CSS class (st-key-card_...) so the theme can style it. Older Streamlit versions
    reject key= on containers; fall back to a plain bordered container there."""
    try:
        return st.container(border=True, key=f"card_{clip_id}")
    except TypeError:
        return st.container(border=True)


def table_card(kind):
    """Container for one Verified & Reviewed table; the theme gives it a colour-coded border and hover glow (st-key-vrtable_...)."""
    try:
        return st.container(key=f"vrtable_{kind}")
    except TypeError:
        return st.container()


def review_card(r, names):
    with card_container(r.clip_id):
        left, right = st.columns([3, 2])
        with left:
            st.markdown(f"**{r.species}**" + (f" · {r.common_name}" if r.common_name else ""))
            st.progress(float(min(max(r.confidence, 0.0), 1.0)))
            st.caption(f"{STATUS_ICON.get(r.iucn_status, '⚪')} IUCN {r.iucn_status} · confidence {r.confidence:.0%} · {r.engine} · "
                       f"{r.source_file} @ {r.start_s:.1f}-{r.end_s:.1f} s")
            st.caption(f"{r.reason}" + (f" · {r.detail}" if r.detail else ""))
            if r.out_of_range:
                st.warning(r.range_note)
            elif r.range_note:
                st.caption(f"📍 {r.range_note}")
        with right:
            audio = read_bytes(r.audio_path)
            if audio:
                st.audio(audio, format="audio/wav")
                if r.audio_note:
                    st.caption(r.audio_note)
            else:
                st.caption("No audio clip saved.")
        left, right = st.columns([3, 1])
        locked = not _sec()[3].can("review")
        with left:
            st.selectbox("Correct species", names, key=f"relabel_sel_{r.clip_id}", label_visibility="collapsed",
                         format_func=lambda n: f"{spp.common_name(n)} ({n})" if spp.resolve(n) else n)
            st.text_input("or type another species", key=f"relabel_txt_{r.clip_id}", label_visibility="collapsed",
                          placeholder="or type another species")
        with right:
            st.button("✓ Accept", key=f"accept_{r.clip_id}", type="primary", on_click=do_action, args=(r.clip_id, "confirm"),
                      disabled=locked, width="stretch", help="Accept the predicted species as verified")
            st.button("↻ Validate", key=f"validate_{r.clip_id}", on_click=do_action, args=(r.clip_id, "relabel"), disabled=locked,
                      width="stretch", help="Confirm the species chosen on the left (both the prediction and your label are logged)")
            st.button("✕ Reject", key=f"reject_{r.clip_id}", on_click=do_action, args=(r.clip_id, "reject"), disabled=locked,
                      width="stretch", help="Mark as a false positive / acoustic artifact: leaves the queue and the verified dataset")


def queue_tab():
    st.markdown(theme.tab_marker(theme.QUEUE_DARK), unsafe_allow_html=True)
    q = STORE.load_queue()
    c = STORE.counts()
    cols = st.columns(5)
    for col, (label, key) in zip(cols, [("Pending", "pending"), ("Confirmed", "confirmed"), ("Relabelled", "relabelled"),
                                        ("Rejected", "rejected"), ("Auto-verified", "auto")]):
        col.metric(label, c[key])
    st.caption("Auto-verified detections and spot-checking now live in the Verified & Reviewed tab.")
    st.caption("Optional Post-Hoc Audit Overrides — 0 Human Action Required")
    rc = st.session_state.get("review_counts", {})
    st.caption(f"This session: Accepted {rc.get('accepted', 0) + rc.get('validated', 0)} "
               f"({rc.get('validated', 0)} validated with a species label) · Rejected {rc.get('rejected', 0)}")
    if st.session_state.get("queue_error"):
        st.error(st.session_state["queue_error"])
    pending = q[q.status == "pending"].sort_values(["threat_weight", "confidence"], ascending=[False, False])
    if pending.empty:
        st.info("Nothing waiting for review. Run the pipeline on a recording first.")
    else:
        names = spp.species_names()
        st.caption("Endangered and priority species first. Every click updates triage_queue.csv and verified_dataset.csv immediately.")
        for r in pending.head(10).itertuples():
            review_card(r, names)
        if len(pending) > 10:
            st.caption(f"Showing 10 of {len(pending)} pending items.")
    reviewed = q[q.status.isin(["confirmed", "relabelled", "rejected"])].sort_values("reviewed_at_utc", ascending=False)
    if len(reviewed):
        with st.expander(f"Recently reviewed ({len(reviewed)})"):
            for r in reviewed.head(10).itertuples():
                a, b = st.columns([5, 1])
                a.write(f"{r.status}: {r.species}" + (f" → {r.final_species}" if r.status == "relabelled" else "") + f" · {r.reviewer or 'anonymous'}")
                b.button("↩ Undo", key=f"undo_{r.clip_id}", on_click=do_undo, args=(r.clip_id,), disabled=not _sec()[3].can("review"))
    d1, d2 = st.columns(2)
    may_export = _sec()[3].can("export")
    for col, label, path in ((d1, "Download triage_queue.csv", STORE.queue_path), (d2, "Download verified_dataset.csv", STORE.verified_path)):
        if path.exists():
            # no data is handed to the widget at all when the role may not export
            col.download_button(label, read_bytes(path) if may_export else b"", file_name=path.name, mime="text/csv",
                                disabled=not may_export, on_click=log_export, args=(path.name,))
    if not may_export:
        st.caption("CSV export needs the Taxonomist / Reviewer or Senior Conservation Lead role.")


# ------------------------------------------------------------------------------ tab 3: verified & reviewed
def do_spot(clip_id):
    """on_change of a spot_check checkbox: ticking it verifies the auto-verified clip by hand."""
    audit, _, _, sess = _sec()
    if not st.session_state.get(f"spot_{clip_id}"):
        return
    if not (sess and sess.can("review")):
        audit.append("permission_denied", getattr(sess, "email", ""), getattr(sess, "role", ""), {"action": "spot_check"})
        st.session_state["verified_error"] = "Your role cannot spot-check detections."
        return
    try:
        row = STORE.spot_check(clip_id, reviewer_name())
        st.session_state.pop("verified_error", None)
    except Exception as e:
        st.session_state["verified_error"] = f"{type(e).__name__}: {e}"
        return
    audit.append("queue_spot_check", sess.email, sess.role, dict(clip_id=str(clip_id), species=str(row.get("species", ""))))


def do_unspot(sel_key):
    audit, _, _, sess = _sec()
    clip_id = st.session_state.get(sel_key)
    if not (sess and sess.can("review")) or not clip_id:
        return
    try:
        STORE.unspot_check(clip_id)
    except Exception as e:
        st.session_state["verified_error"] = f"{type(e).__name__}: {e}"
        return
    st.session_state.pop(f"spot_{clip_id}", None)
    audit.append("queue_spot_uncheck", sess.email, sess.role, dict(clip_id=str(clip_id)))


def do_move_back(sel_key):
    clip_id = st.session_state.get(sel_key)
    if clip_id:
        do_undo(clip_id)


def _table(title, df, cols, empty):
    st.subheader(f"{title} ({len(df)})")
    if df.empty:
        st.caption(empty)
        return
    shown = df[list(cols)].rename(columns=cols)
    st.dataframe(shown.round(2))


def _move_back_control(kind, ids, spot=False):
    if not len(ids):
        return
    locked = not _sec()[3].can("review")
    a, b = st.columns([3, 1])
    a.selectbox("Choose a detection", list(ids), key=f"vr_sel_{kind}", label_visibility="collapsed")
    if spot:
        b.button("↩ Remove spot-check", key=f"vr_undo_{kind}", on_click=do_unspot, args=(f"vr_sel_{kind}",), disabled=locked, width="stretch")
    else:
        b.button("↩ Move back to pending", key=f"vr_undo_{kind}", on_click=do_move_back, args=(f"vr_sel_{kind}",), disabled=locked, width="stretch")


def verified_tab():
    st.markdown(theme.tab_marker(theme.QUEUE_DARK), unsafe_allow_html=True)
    q = STORE.load_queue()
    c = STORE.counts()
    cols = st.columns(5)
    for col, (label, key) in zip(cols, [("Accepted", "confirmed"), ("Validated", "relabelled"), ("Rejected", "rejected"),
                                        ("Spot-Checked", "spotchecked"), ("Auto-Verified", "auto")]):
        col.metric(label, c[key])
    st.caption("Counts and tables update the moment you act in the Expert queue. Undo moves a detection back to pending, "
               "and the counters adjust. Auto-Verified are high-confidence pipeline detections not yet spot-checked.")
    if st.session_state.get("verified_error"):
        st.error(st.session_state["verified_error"])
    base = ["clip_id", "source_file", "start_s", "end_s"]
    who = ["reviewer", "reviewed_at_utc"]
    acc = q[q.status == "confirmed"].sort_values("reviewed_at_utc", ascending=False)
    with table_card("accepted"):
        _table("Accepted Detections", acc, {**{k: k for k in base}, "species": "species", "confidence": "confidence",
                                           "iucn_status": "iucn_status", **{k: k for k in who}}, "No accepted detections yet.")
        _move_back_control("accepted", acc.clip_id)
    val = q[q.status == "relabelled"].sort_values("reviewed_at_utc", ascending=False)
    with table_card("validated"):
        _table("Validated (Relabelled) Detections", val, {**{k: k for k in base}, "species": "predicted_species",
                                                          "final_species": "validated_species", "confidence": "confidence",
                                                          **{k: k for k in who}}, "No validated detections yet.")
        _move_back_control("validated", val.clip_id)
    rej = q[q.status == "rejected"].sort_values("reviewed_at_utc", ascending=False)
    with table_card("rejected"):
        _table("Rejected Detections", rej, {**{k: k for k in base}, "species": "rejected_prediction", "confidence": "confidence",
                                            **{k: k for k in who}}, "No rejected detections yet (false positives and acoustic artifacts land here).")
        _move_back_control("rejected", rej.clip_id)

    auto = q[(q.status == "auto") & ~q.spot_checked]
    done = q[(q.status == "auto") & q.spot_checked].sort_values("spot_checked_utc", ascending=False)
    locked = not _sec()[3].can("review")
    with table_card("spotchecked"):
        st.subheader(f"Spot-Checked Detections ({len(done)})")
        st.caption("Tick spot_check on an auto-verified detection to verify it by hand. It is logged in the audit trail and moves into the table below.")
        if auto.empty:
            st.caption("No auto-verified detections waiting for a spot-check.")
        else:
            h = st.columns([2, 3, 1, 1, 1, 1])
            for col, label in zip(h, ("clip_id", "species", "confidence", "IUCN", "flagged", "spot_check")):
                col.caption(label)
            for r in auto.sort_values(["spot_check", "confidence"], ascending=[False, True]).head(25).itertuples():
                row = st.columns([2, 3, 1, 1, 1, 1])
                row[0].write(r.clip_id)
                row[1].write(r.species)
                row[2].write(f"{r.confidence:.0%}")
                row[3].write(r.iucn_status)
                row[4].write("yes" if r.spot_check else "")
                row[5].checkbox("spot_check", value=False, key=f"spot_{r.clip_id}", on_change=do_spot, args=(r.clip_id,),
                                disabled=locked, label_visibility="collapsed")
            if len(auto) > 25:
                st.caption(f"Showing 25 of {len(auto)} auto-verified detections (flagged and lowest-confidence first).")
        if done.empty:
            st.caption("No spot-checked detections yet.")
        else:
            st.dataframe(done[["clip_id", "species", "confidence", "iucn_status", "source_file", "spot_checked_by", "spot_checked_utc"]]
                         .rename(columns={"spot_checked_by": "checked_by", "spot_checked_utc": "checked_at_utc"}).round(2))
            _move_back_control("spotchecked", done.clip_id, spot=True)


# ------------------------------------------------------------------------------ tab 3: GIS
def gis_tab():
    st.markdown(theme.tab_marker(theme.TELEMETRY), unsafe_allow_html=True)
    st.caption("Speed is a MINIMUM (distance / time). It can rule out a single animal but never prove one.")
    default = pd.DataFrame({
        "recorder_id": ["REC-A", "REC-B", "REC-A", "REC-B", "REC-C"],
        "latitude": [11.4000, 11.4030, 11.4000, 11.4030, 31.1000],
        "longitude": [76.7000, 76.7000, 76.7000, 76.7000, 77.1700],
        "timestamp": ["2026-12-19 05:40:00", "2026-12-19 05:40:45", "2026-12-19 05:43:20", "2026-12-19 05:43:24", "2026-12-19 06:10:00"],
        "species": ["Rhinolophus rouxii", "Rhinolophus rouxii", "Pipistrellus ceylonicus", "Pipistrellus ceylonicus", "Montecincla cachinnans"]})
    audit, _, _, sess = _sec()
    lead = sess.can("unmask_gps")
    mask = st.session_state.get("gps_mask_effective", True) or not lead     # set by the Settings tab; no clearance = always masked
    newly = lead and (not mask) != st.session_state.get("_gps_unmasked", False)
    if newly:
        st.session_state["_gps_unmasked"] = not mask
        if mask:
            audit.append("gps_remask", sess.email, sess.role, {"session": sess.fingerprint})
    vault = security.CoordVault(sess.secret)
    if lead and not mask:
        # Masking was explicitly turned off in Settings: only now is the editable exact-coordinate table rendered. It starts from
        # the last sealed rows so edits survive a mask/unmask cycle; the starting rows stay fixed while the editor is on screen.
        if not st.session_state.get("_gis_editor_live"):
            st.session_state["_gis_base"] = st.session_state.get("coord_vault")
            st.session_state["_gis_editor_live"] = True
        start = _frame_from_token(vault, st.session_state.get("_gis_base"), default)
        with st.expander("Recorder detections (editable; this table holds the exact coordinates)", expanded=True):
            edited = st.data_editor(start, num_rows="dynamic", key="gis_editor")
    elif lead:
        st.session_state["_gis_editor_live"] = False                # nothing with exact values is rendered while masked
        edited = _frame_from_token(vault, st.session_state.get("coord_vault"), default)
    else:
        edited = default                                          # built-in demo rows; exact values are never shown to this role
        st.caption(f"Exact coordinates are locked for the {sess.role} role.")

    # Input filter on recorder IDs and species, then the coordinates are sealed. From here on only ciphertext is kept in the
    # session; exact values are decrypted for the maths and, for a Senior Conservation Lead who unmasked, for display.
    rows, skipped, blocked = [], 0, 0
    for r in edited.itertuples():
        if not (waf_ok("recorder_id", r.recorder_id) and waf_ok("species", r.species)):
            blocked += 1
            continue
        ts = pd.to_datetime(r.timestamp, errors="coerce")
        try:
            if pd.isna(ts):
                raise ValueError("bad timestamp")
            rows.append(dict(rid=str(r.recorder_id), lat=float(r.latitude), lon=float(r.longitude), ts=ts.isoformat(), sp=str(r.species)))
        except (TypeError, ValueError):
            skipped += 1
    if blocked:
        st.error(f"Security: {blocked} row(s) blocked by the input filter (recorder ID or species contained disallowed characters).")
    st.session_state["coord_vault"] = token = vault.seal(rows)
    exact = vault.reveal(token, sess, audit, detail="map and table", log=newly and not mask) if not mask else vault.open(token)
    shown = pd.DataFrame([dict(recorder_id=x["rid"], latitude=x["lat"], longitude=x["lon"], timestamp=x["ts"], species=x["sp"]) for x in exact])
    if mask:
        st.caption("Coordinates are masked to 0.1° (about 11 km). Distances, times and speeds are still calculated from the exact values.")
        st.dataframe(mask_frame(shown))
    c1, c2 = st.columns(2)
    vmax = c1.slider("Max plausible flight speed (m/s)", 5.0, 40.0, 18.0, 1.0)
    tol = c2.number_input("Clock tolerance between recorders (s)", min_value=0.0, value=1.0)
    dets = [Detection(x["rid"], x["lat"], x["lon"], datetime.fromisoformat(x["ts"]), x["sp"]) for x in vault.open(token)]
    if skipped:
        st.warning(f"{skipped} row(s) skipped: each needs recorder, latitude, longitude, a valid timestamp (YYYY-MM-DD HH:MM:SS) and species.")

    st.subheader("Geographic range guardrail")
    st.caption("Each detection is checked against the region(s) documented for that species in config/species_config.json "
               "using coarse corridors (config/regions.json). This is not an IUCN range polygon check.")
    seen, warn_sites = set(), {}
    for d in dets:
        if (d.species, d.recorder_id) in seen:
            continue
        seen.add((d.species, d.recorder_id))
        chk = range_check(d.species, d.lat, d.lon, show_distance=not mask)     # the check itself always uses exact coordinates
        tone = "ab"[len(seen) % 2 - 1]                                          # blue, orange, blue, orange ...
        tag = RANGE_TAG.get(chk["status"], "Range unknown")
        st.markdown(f'<div class="cws-range cws-range-{tone}"><b>{_esc(d.species)}</b> at {_esc(d.recorder_id)}'
                    f'<span class="cws-range-tag">{tag}</span><div>{_esc(chk["message"])}</div></div>', unsafe_allow_html=True)
        if chk["status"] in ("within", "out_of_range") and chk["region_verified"] is False:
            st.caption("The documented region for this species is not yet verified (see region_verified in the config).")
        if chk["status"] == "out_of_range":
            far = f"{chk['km_outside']:.0f} km outside" if chk["km_outside"] is not None else "outside"
            warn_sites.setdefault(d.recorder_id, []).append(f"{d.species}: {far} {chk['region']}")

    st.subheader("Movement between recorders")
    pairs = find_movement_pairs(dets, max_speed_ms=vmax, clock_tolerance_s=tol)
    if pairs.empty:
        st.info("Enter the same species at two different recorders to compare.")
    for r in pairs.itertuples():
        getattr(st, verdict_level(r.verdict))(f"**{r.species}**: {r.from_recorder} → {r.to_recorder}: {verdict_label(r.verdict)}")
        st.caption(f"{r.distance_m:.0f} m in {r.dt_s:.0f} s · at least {r.min_speed_ms:.1f} m/s · bearing {r.bearing_deg:.0f}°")
    if len(pairs):
        st.dataframe(pairs[["species", "from_recorder", "to_recorder", "distance_m", "dt_s", "min_speed_ms", "bearing_deg", "verdict_label"]].round(1))
    if mask:
        st.info("Interactive map hidden while Anti-Poaching GPS Masking is active. Disable masking in Settings "
                "(Senior Conservation Lead only) to inspect exact locations.")
    elif dets:
        rec = pd.DataFrame([vars(d) for d in dets]).groupby("recorder_id")[["lat", "lon"]].mean().reset_index()
        recorders = [dict(id=r.recorder_id, lat=r.lat, lon=r.lon, status="warn" if r.recorder_id in warn_sites else "ok",
                          note="<br>".join(warn_sites.get(r.recorder_id, ["no range anomalies"]))) for r in rec.itertuples()]
        components.html(render_leaflet_html(recorders, pairs, mask_decimals=None), height=470)


def _esc(s) -> str:
    import html as _h
    return _h.escape(str(s), quote=True)


RANGE_TAG = {"within": "Within range", "out_of_range": "Out of range", "unknown_species": "Not in config", "no_location": "No location"}


def _frame_from_token(vault, token, default):
    """Rows previously sealed in the vault as an editable frame (falls back to the demo rows)."""
    try:
        rows = vault.open(token) if token else None
    except Exception:
        rows = None
    if not rows:
        return default
    return pd.DataFrame([dict(recorder_id=x["rid"], latitude=x["lat"], longitude=x["lon"], timestamp=x["ts"], species=x["sp"]) for x in rows])


# ------------------------------------------------------------------------------ settings
def _stepup():
    audit, _, _, sess = _sec()
    return security.StepUp(st.session_state.setdefault("stepup", {}), sess, audit)


def do_send_otp():
    res = _stepup().send()
    if res.ok:
        st.session_state["stepup_sms"] = (f"[Demo SMS Gateway → {_stepup().masked_phone}] "
                                          f"Your CWS step-up verification code is: {res.code}")
        st.session_state["stepup_msg"] = ("info", "A 6-digit code was sent. It expires in 5 minutes.")
    else:
        st.session_state["stepup_msg"] = ("error", res.message)


def do_verify_otp():
    res = _stepup().verify(st.session_state.get("stepup_code", ""))
    st.session_state["stepup_code"] = ""
    if res.ok:
        st.session_state.pop("stepup_sms", None)
        st.session_state.pop("stepup_msg", None)
    else:
        if "locked" in res.message or "alert" in res.message:
            st.session_state.pop("stepup_sms", None)
        st.session_state["stepup_msg"] = ("error", res.message)


def do_demo_unlock():
    audit, auth, _, sess = _sec()
    res = _stepup().demo_unlock(auth.demo)
    if res.ok:
        for k in ("stepup_sms", "stepup_msg"):
            st.session_state.pop(k, None)
    else:
        st.session_state["stepup_msg"] = ("error", res.message)


def do_relock():
    _stepup().relock("user")
    for k in ("stepup_sms", "stepup_msg"):
        st.session_state.pop(k, None)
    st.session_state.pop("vault_open", None)                  # the vault closes with the lock
    st.session_state["mask_gps"] = True                       # masking is switched back ON with the lock
    st.session_state["gps_mask_effective"] = True


VAULT_STATUS = "All ingested field audio recordings are stored in the firewalled Audio Vault and locked behind Step-Up OTP verification"


def vault_log(event, entry, **detail):
    audit, _, _, sess = _sec()
    audit.append(event, getattr(sess, "email", ""), getattr(sess, "role", ""), {"file": entry["name"], "sha256": entry["sha256"], **detail})


def vault_allowed() -> bool:
    """Checked again on the server for every read, not only when the table is drawn."""
    return _sec()[3].can("vault_access") and _stepup().unlocked


def vault_panel():
    """Table, playback and download of the archived originals. Only drawn after the step-up OTP; every open and download is audited."""
    st.subheader("Protected Audio Vault")
    entries = VAULT.entries()
    if not entries:
        st.caption("The vault is empty. Recordings are archived here automatically when they are analysed.")
        return
    st.caption(f"{len(entries)} recording(s), {sum(e['bytes'] for e in entries) / 1e6:.1f} MB. Opening or downloading one is written to Security & Audit.")
    doms = STORE.load_domains()
    st.dataframe(pd.DataFrame([dict(Recording=e["name"], Domain=doms.get(e["name"], ""), Source=e["source"], MB=round(e["bytes"] / 1e6, 2),
                                    Stored=e["stored_at_utc"], By=e["stored_by"], SHA256=e["sha256"]) for e in reversed(entries)]))
    newest = list(reversed(entries))
    pick = st.selectbox("Archived recording", newest, format_func=lambda e: f"{e['name']} · {e['sha256'][:12]}", key="vault_pick")
    if st.button("Open recording", key="vault_open_btn"):
        if vault_allowed():
            vault_log("vault_open", pick)
            st.session_state["vault_open"] = pick
        else:
            vault_log("vault_denied", pick)
    entry = st.session_state.get("vault_open")
    if not entry or entry["sha256"] != pick["sha256"] or not vault_allowed():
        return
    try:
        data = VAULT.read(entry["sha256"], entry["ext"])
    except VaultError as e:
        vault_log("vault_integrity_failed", entry, error=str(e))
        st.session_state.pop("vault_open", None)
        st.error(f"{entry['name']}: {e}")
        return
    st.caption(f"Checksum verified: {entry['sha256']}")
    try:
        a = load_audio(io.BytesIO(data))
        slow = audible_factor(a.sr)
        st.audio(to_wav_bytes(a.samples[: int(60 * a.sr)], a.sr, slow_factor=slow), format="audio/wav")
        st.caption("Playback: first 60 s" + (f", {slow}x slower so ultrasound is audible" if slow > 1 else "") + ". The download is the original file.")
    except Exception as e:
        st.info(f"This file cannot be played here ({type(e).__name__}). The original can still be downloaded.")
    st.download_button("Download original recording", data, file_name=entry["name"], key="vault_dl", on_click=vault_log, args=("vault_download", entry))


def stepup_card(su):
    """What a Senior Conservation Lead sees on Settings until the phone code has been verified."""
    with card_container("stepup"):
        st.subheader("Step-Up Security Verification")
        st.markdown("**LOCKED — Anti-Poaching Masking & Audio Vault Firewall Active**")
        st.caption(VAULT_STATUS)
        if su.phone:
            st.caption(f"Registered phone on file: {su.masked_phone}")
        else:
            st.caption("No registered phone number is on file for this account, so Settings cannot be unlocked.")
        wait = su.lock_remaining()
        st.button("Send 6-Digit SMS OTP to Registered Phone", key="stepup_send", type="primary", on_click=do_send_otp,
                  disabled=not su.phone)                       # lock timing is enforced server-side (the page only redraws on a click)
        if st.session_state.get("stepup_sms"):
            st.info(st.session_state["stepup_sms"])
        st.text_input("6-digit OTP", key="stepup_code", max_chars=6, placeholder="6-digit code", type="password",
                      autocomplete="one-time-code")
        st.button("Verify OTP & Unlock Settings", key="stepup_verify", on_click=do_verify_otp)
        if _sec()[1].demo:                                        # CWS_DEMO_MODE only; same look as Quick Demo Login on the gate
            st.button("Quick Demo Unlock (Senior Conservation Lead)", key="stepup_demo", on_click=do_demo_unlock)
        if wait:
            st.warning(f"Security alert: 3 wrong codes. Step-up verification is locked for {security.STEP_UP_LOCK_S} s "
                       f"({wait} s were left when this page was drawn). Try again after that.")
        elif st.session_state.get("stepup_msg"):
            level, msg = st.session_state["stepup_msg"]
            getattr(st, level)(msg)
        st.caption("Codes last 5 minutes. 3 wrong codes lock verification for 60 seconds. Every step is written to the audit log.")


def settings_tab():
    """Holds the anti-poaching switch behind a phone step-up. Runs before the GIS tab so that tab sees the current value."""
    sess = _sec()[3]
    lead = sess.can("unmask_gps")
    if lead:
        su = _stepup()
        if not su.unlocked:
            st.session_state["gps_mask_effective"] = True         # locked means masked, whatever the widget said earlier
            st.session_state["mask_gps"] = True
            stepup_card(su)
            return
    mask = st.checkbox("Mask exact GPS coordinates (anti-poaching protection)", value=True, key="mask_gps", disabled=not lead,
                       help="While ON, the Two-recorder GIS tab shows only coordinates rounded to 0.1° (about 11 km), hides the editable "
                            "coordinate table and hides the map. Distance, time and speed are still computed from the exact values. "
                            + ("Switching it OFF is audit-logged." if lead else "Locked ON for your role."))
    st.session_state["gps_mask_effective"] = bool(mask) or not lead
    st.caption("Locked ON: only a Senior Conservation Lead can switch masking off." if not lead else
               "Unlocked for this session by phone verification. Turning masking off reveals exact coordinates and the map in the "
               "Two-recorder GIS tab.")
    if lead:
        st.button("Re-Lock Settings", key="stepup_relock", on_click=do_relock)
        vault_panel()
    else:
        st.caption("Protected Audio Vault: locked. Only a Senior Conservation Lead can open it, after phone verification.")


# ------------------------------------------------------------------------------ KPI bar + main
def kpi_bar():
    """Four custom HTML cards (st.metric truncates long labels with an ellipsis and cannot carry a title tooltip)."""
    import html as _h
    k = STORE.kpis()
    cards = [("Raw Audio Scanned", fmt_duration(k["raw_seconds"]), f"{k['recordings']} recording(s) analysed",
              "Total length of raw audio analysed so far, before any noise was removed."),
             ("Noise & Rain Stripped (% Saved)", f"{k['pct_saved']:.0f}%", f"{fmt_duration(k['removed_seconds'])} that experts need not hear",
              "Share of the raw audio removed by the noise gate (rain, wind, insects, silence), so experts only hear active wildlife."),
             ("Auto-Verified", str(k["auto"]), f"{k['spot_checks']} flagged for spot-check",
              "Detections confident enough to be accepted without an expert; a sample is still flagged for spot-checking."),
             ("IUCN Priority Queue Pending", str(k["pending"]), f"{k['pending_priority']} threatened or priority species",
              "Detections waiting for expert review. Endangered, vulnerable and data-deficient species are reviewed first.")]
    q = lambda s: _h.escape(str(s), quote=True)
    st.markdown('<div class="cws-kpis">' + "".join(
        f'<div class="cws-kpi" title="{q(label)}: {q(tip)}"><div class="cws-kpi-label">{q(label)}</div>'
        f'<div class="cws-kpi-value">{q(value)}</div><div class="cws-kpi-sub">{q(sub)}</div></div>'
        for label, value, sub, tip in cards) + "</div>", unsafe_allow_html=True)


def security_tab():
    st.markdown(theme.tab_marker(theme.TELEMETRY), unsafe_allow_html=True)
    audit, _, _, sess = _sec()
    if not sess.can("view_audit"):
        st.info("The audit trail is visible to the Senior Conservation Lead role.")
        return
    ok, bad = audit.verify()
    if ok:
        st.success(f"Chain integrity verified: {len(audit.entries)} entries, head {audit.head[:16]}…")
    else:
        st.error(f"TAMPERING DETECTED: the hash chain breaks at entry #{bad}. Entries from there on cannot be trusted.")
    st.caption("Each entry stores the SHA-256 of the previous one, so editing or deleting history breaks the chain. "
               "It is tamper-evident, not tamper-proof: keep a copy of the head hash somewhere separate.")
    counts = pd.Series([e.get("event", "?") for e in audit.entries]).value_counts()
    if len(counts):
        st.caption(" · ".join(f"{k}: {v}" for k, v in counts.items()))
    category = st.radio("Event category", list(security.AUDIT_FILTERS), horizontal=True, key="audit_filter", label_visibility="collapsed")
    shown = security.filter_audit(audit.entries, category)               # a display filter only: the badge above covered the whole chain
    st.caption(f"Showing {len(shown)} of {len(audit.entries)} " + ("verified SHA-256 chain entries" if ok else "chain entries (chain NOT verified)"))
    if shown:                                                           # the custom matte table, 100 % from the real chain entries
        st.markdown(theme.audit_table_html(shown), unsafe_allow_html=True)
    elif audit.entries:
        st.info("No entries in this category yet.")
    st.download_button("Download security_audit_log.json", audit.to_json(), file_name="security_audit_log.json", mime="application/json",
                       on_click=log_export, args=("security_audit_log.json",))


def main():
    audit, auth, waf, sess = _sec()
    if sess is None:
        access_gate()
        return
    backend, backend_msg = peek_bird_backend()
    mode = sidebar(backend, backend_msg)
    st.markdown(theme.build_css(mode), unsafe_allow_html=True)
    st.markdown(theme.banner_html("CWS BioAcoustic Guard &mdash; Ultrasonic Bat &amp; Ghats Bird Triage"), unsafe_allow_html=True)
    kpi_slot = st.container()                       # sits above the tabs but is filled last, so it reflects this run
    tab_defs = [("Analyse audio", lambda: analyse_tab(backend)), ("Expert queue", queue_tab), ("Verified & Reviewed", verified_tab),
                ("Two-recorder GIS", gis_tab)]
    if sess.can("view_audit"):
        tab_defs.append(("Security & Audit", security_tab))
    tab_defs.append(("Settings", settings_tab))
    tabs = st.tabs([n for n, _ in tab_defs])
    # Settings renders first (its widgets still sit in the last tab) so the GIS tab sees the current masking switch
    order = sorted(range(len(tab_defs)), key=lambda i: tab_defs[i][0] != "Settings")
    for i in order:
        with tabs[i]:
            tab_defs[i][1]()
    with kpi_slot:
        kpi_bar()


main()
