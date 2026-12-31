"""Autonomous (zero-human) watchdog: ingest -> denoise -> classify -> 4-layer verification gate -> publish / quarantine.

UI-independent. A detection is PUBLISHED into the verified dataset only if it passes all four automated layers:
  L1  adaptive DSP gate     : measured band SNR and the share of the detection that lies in audio the rain/wind gate KEPT
  L2  multi-window consensus: birds - peak classifier score >= 0.55 across >= 2 overlapping windows, or one window >= 0.80;
                              bats  - most pulses vote for the same species AND the median call lies inside that species' CF/FM band
  L3  Ghats geofence        : strict allowlist (config/regional_birds.json). Any other species is rejected whatever its confidence, and a
                              recording whose strongest match is a foreign bird publishes no birds at all
  L4  cross-recorder check  : station metadata must be physically consistent (one position per recorder, valid coordinates and time)
                              and same-species detections at different recorders are tested with the flight-speed rule
Everything else is QUARANTINED (kept with the reasons, never shown as a finding). Nobody has to click anything.

HONEST LIMITS (also shown in the app):
  * "Precision" can only be measured against ground truth. It is measured on labelled recordings (the synthetic demo recordings and
    negative controls, whose contents are known) and reported with its n. For real unlabelled recordings the app reports how many
    detections passed the gates, not a precision.
  * The thresholds below were chosen with the synthetic samples in view, so the benchmark is a regression check, not an
    out-of-sample accuracy estimate. Real BirdNET accuracy on real recordings has to be measured with labelled field data.
  * Layer 4 cannot reject a real animal for being "too fast": two recorders hearing one species at once simply means two animals
    (reported as such). It rejects physically impossible metadata.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from functools import lru_cache
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import router
from . import species as spp
from .gis import Detection, find_movement_pairs, mask_value, range_check
from .queue_store import QUARANTINE_COLUMNS
from .triage import AUTO, BACKGROUND, TriageConfig

# ---- thresholds (precision first: when in doubt, quarantine) -----------------------------------------------------------------------
SNR_MIN_DB = 10.0                 # L1: integrated band SNR of the detected stretch
KEPT_MIN = 0.40                   # L1: at least this share of the detection lies in gate-kept (non rain/wind) audio
BIRD_MIN_WINDOWS = 2              # L2: windows that must agree...
BIRD_CONF = 0.55                  # ...with a peak raw classifier score of at least this
BIRD_PEAK_CONF = 0.80             # L2: or one window with a peak this high
# Ghats-list species only (config/regional_birds.json): lower bar, because BirdNET's own model under-predicts them. NOT for CR / EN / priority
# species. Evidence from this rule is weaker, so every row it lets in is tagged l2_rule = "ghats" (the strict rule is "standard").
# The 0.30 is compared with the peak confidence the tables SHOW (BirdNET score adjusted for SNR); at 40+ dB that equals a raw score of about 0.16.
GHATS_SNR_DB, GHATS_PEAK, GHATS_WINDOW = 15.0, 0.30, 0.25
BIRD_FLOOR = 0.10                 # weakest candidate that still counts as a window
BAT_MIN_PULSES = 5                # L2
BAT_MIN_AGREE = 0.75              # L2: share of pulses whose own best match is the window's species
BAT_MIN_CONF = 0.80
THREATENED_MIN_CONF = 0.90        # CR / EN / priority species: stricter, because nobody is there to double-check
THREATENED_MIN_WINDOWS = 3
LAT_RANGE, LON_RANGE = (6.0, 38.0), (68.0, 98.0)   # India: station coordinates outside this are physically implausible metadata
LAYERS = ("L1 DSP SNR + rain/wind gate", "L2 multi-window consensus", "L3 Western Ghats geofence", "L4 cross-recorder plausibility")

DEMO_DATE = datetime(2026, 12, 19, 5, 40, 0, tzinfo=timezone.utc)
# Demo field stations (Western Ghats); real deployments pass their own station for each recording.
DEMO_STATIONS = [("REC-A", 11.4000, 76.7000), ("REC-B", 11.4030, 76.7000), ("REC-C", 11.4100, 76.7150)]

# Ground truth for the synthetic recordings (what cws.synth put in them): (species, from_s, to_s). Used ONLY for measuring precision.
REFERENCE_TRUTH = {
    "ghats_bats_192k.wav": [("Rhinolophus rouxii", 3.8, 6.4), ("Pipistrellus ceylonicus", 17.0, 21.0), ("Scotophilus heathii", 31.0, 35.0)],
    "ghats_birds_32k.wav": [("Montecincla cachinnans", 5.2, 11.5), ("Montecincla cachinnans", 30.4, 36.5),
                            ("Ficedula nigrorufa", 13.0, 18.0), ("Ficedula nigrorufa", 22.9, 27.0), ("Ficedula nigrorufa", 41.0, 44.5)],
}


log = logging.getLogger("cws.autonomous")
PUBLISHED_COLUMNS = ["clip_id", "source_file", "domain", "engine", "species", "common_name", "confidence", "start_s", "end_s", "snr_db",
                     "iucn_status", "station", "lat", "lon", "timestamp", "gate_l1", "gate_l2", "gate_l3", "gate_l4", "tier", "reason"]


def concat_or_empty(dfs, columns) -> pd.DataFrame:
    """pd.concat that never raises "No objects to concatenate": an empty (or all-empty) list gives an empty frame with `columns`."""
    dfs = [d for d in (dfs or []) if d is not None and len(d)]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=list(columns))


# ================================================================================ layers 1-3 (per recording, inside run_pipeline)
@dataclass
class Station:
    recorder_id: str
    lat: float
    lon: float
    start: datetime = DEMO_DATE
    date_source: str = "station"      # where `start` came from: "station" (known), "file name", or "assumed" (the season setting)


_STAMP = re.compile(r"(?<!\d)(20\d{2})[-_]?(\d{2})[-_]?(\d{2})(?:[T_ -]?(\d{2})[-_]?(\d{2})[-_]?(\d{2}))?(?!\d)")


def start_from_name(name: str, fallback) -> tuple:
    """(start datetime UTC, date_source). Recorders such as AudioMoth name files 20260315_054000.WAV; without such a stamp the season date
    from the settings is used and marked "assumed"."""
    for m in _STAMP.finditer(Path(name).stem):
        try:
            return datetime(*(int(g or 0) for g in m.groups()), tzinfo=timezone.utc), "file name"
        except ValueError:
            continue
    return datetime(fallback.year, fallback.month, fallback.day, tzinfo=timezone.utc), "assumed"


L3_REJECT = "Rejected — species outside Western & Eastern Ghats of India"


def on_allowlist(species: str, engine: str = "bird") -> bool:
    """Strict L3 membership. Birds: config/regional_birds.json. Bats: the project's own bat species table (all of them Indian species)."""
    return spp.resolve(species) is not None if engine == "bat" else spp.on_ghats_list(species)


def foreign_dominance(df: pd.DataFrame) -> str:
    """"" or the reason why this recording's birds are rejected as a whole: its strongest acoustic match is a bird from outside the Ghats that
    outscores every Ghats candidate. Raw classifier scores are compared. Nothing is ever re-labelled as a Ghats species: the similar-sounding
    Ghats candidates of a foreign bird are exactly the false positives this is meant to stop."""
    b = df[df.engine == "bird"]
    if b.empty:
        return ""
    raw = b.max_confidence.astype(float).fillna(b.confidence.astype(float)) if "max_confidence" in b else b.confidence.astype(float)
    ghats = b.species.map(spp.on_ghats_list).astype(bool)
    foreign = ~ghats & ~b.species.map(lambda s: s == "Unidentified bird" or spp.is_non_bird(s)).astype(bool)
    if not foreign.any():
        return ""
    fi = raw[foreign].idxmax()
    if ghats.any():
        gi = raw[ghats].idxmax()
        if raw[fi] <= raw[gi]:
            return ""
        tail = f"outscores the best Ghats candidate, {b.species[gi]} ({raw[gi]:.2f})"
    else:
        tail = "is the strongest match and there is no Ghats candidate"
    return f"{L3_REJECT}: {b.species[fi]} (raw score {raw[fi]:.2f}) {tail}"


def _threatened(species: str, iucn: str) -> bool:
    return str(iucn) in ("CR", "EN") or species in spp.priority_species()


def layer_checks(r, station: Station) -> dict:
    """Layers 1-3 for one detection row. Returns {layer: (passed, reason)}; reasons are plain sentences for the quarantine table."""
    out = {}
    snr, kept = float(getattr(r, "snr_db", np.nan)), float(getattr(r, "kept_frac", np.nan))
    ok = bool(np.isfinite(snr) and snr >= SNR_MIN_DB and np.isfinite(kept) and kept >= KEPT_MIN)
    out[0] = (ok, "" if ok else f"SNR {snr:.1f} dB / {kept:.0%} in clean audio (needs >= {SNR_MIN_DB:.0f} dB and >= {KEPT_MIN:.0%})")

    sp, conf, eng = r.species, float(r.confidence), r.engine
    l2_rule = "standard"
    threatened = _threatened(sp, getattr(r, "iucn_status", ""))
    if sp == "Unidentified bird":
        ok, why = False, "species not identified"
    elif eng == "bat":
        n, agree = int(getattr(r, "n_events", 0) or 0), float(getattr(r, "agree_frac", 0.0))
        need = THREATENED_MIN_CONF if threatened else BAT_MIN_CONF
        ok = n >= BAT_MIN_PULSES and agree >= BAT_MIN_AGREE and bool(getattr(r, "bounds_ok", False)) and conf >= need
        why = "" if ok else (f"{n} pulses, {agree:.0%} agree on the species, call within species band: {bool(getattr(r, 'bounds_ok', False))}, "
                             f"confidence {conf:.2f} (needs >= {BAT_MIN_PULSES} pulses, >= {BAT_MIN_AGREE:.0%} agreement, in band, >= {need:.2f})")
    else:
        w = int(getattr(r, "n_windows", 1) or 1)
        peak = float(getattr(r, "max_confidence", np.nan))
        peak = peak if np.isfinite(peak) else conf                  # raw classifier score, not the SNR-fused one
        shown = max(peak, conf)                                      # peak over the event's windows, never a mean
        if threatened:
            ok = w >= THREATENED_MIN_WINDOWS and peak >= THREATENED_MIN_CONF
            rule = f">= {THREATENED_MIN_CONF:.2f} in >= {THREATENED_MIN_WINDOWS} windows for a threatened or priority species"
        else:
            ok = (w >= BIRD_MIN_WINDOWS and peak >= BIRD_CONF) or peak >= BIRD_PEAK_CONF
            if not ok and spp.is_ghats_target(sp) and np.isfinite(snr) and snr >= GHATS_SNR_DB:
                ok = shown >= GHATS_PEAK or int(getattr(r, "n_windows_025", 0) or 0) >= BIRD_MIN_WINDOWS
                l2_rule = "ghats" if ok else l2_rule
            rule = f">= {BIRD_CONF:.2f} in >= {BIRD_MIN_WINDOWS} windows, or a single-window peak >= {BIRD_PEAK_CONF:.2f}"
            if spp.is_ghats_target(sp):
                rule += f"; Ghats species: peak confidence >= {GHATS_PEAK:.2f}, or raw >= {GHATS_WINDOW:.2f} in 2 windows, with SNR >= {GHATS_SNR_DB:.0f} dB"
        why = "" if ok else f"peak confidence {shown:.2f} (raw score {peak:.2f}) in {w} window(s), SNR {snr:.0f} dB (needs raw {rule})"
        if ok and l2_rule == "ghats":
            why = f"L2: Ghats species rule, peak confidence {shown:.2f} (raw score {peak:.2f}), SNR {snr:.0f} dB"
    out[1] = (ok, why)
    out["l2_rule"] = l2_rule

    # L3, strict: only species on the Ghats allowlist, whatever the confidence; those with a range corridor must also be inside it.
    if sp == "Unidentified bird":
        out[2] = (False, "species not identified")
    elif not on_allowlist(sp, eng):
        out[2] = (False, L3_REJECT)
    else:
        rc = range_check(sp, station.lat, station.lon)
        ok = rc["status"] in ("within", "unknown_species")                 # unknown_species: on the allowlist, no corridor on file
        out[2] = (ok, "" if ok else f"geofence: {rc['status'].replace('_', ' ')}" + (f" ({rc['message']})" if rc.get("message") else ""))
    return out


def make_decider(station: Station):
    """A drop-in replacement for cws.triage.triage: layers 1-3 decide PUBLISH (AUTO_VERIFIED) or QUARANTINE (BACKGROUND); there is no
    EXPERT_REVIEW tier, so nothing is ever left waiting for a person. Layer 4 is applied afterwards across all recordings."""
    def decide(dets: pd.DataFrame, cfg: TriageConfig = None) -> pd.DataFrame:
        df = dets.copy()
        flags, reasons, all_res = [], [], []
        for r in df.itertuples():
            res = layer_checks(r, station)
            all_res.append(res)
            flags.append([res[i][0] for i in range(3)])
            reasons.append("; ".join(f"{LAYERS[i].split(' ')[0]}: {res[i][1]}" for i in range(3) if not res[i][0]))
        f = np.array(flags, dtype=bool).reshape(-1, 3)
        df["gate_l1"], df["gate_l2"], df["gate_l3"] = f[:, 0], f[:, 1], f[:, 2]
        veto = foreign_dominance(df)                                 # one decision for all bird rows of the recording; bats are unaffected
        df["l3_file"] = ""
        if veto:
            for k, (eng, own_ok) in enumerate(zip(df.engine, f[:, 2])):
                if eng == "bird":
                    if own_ok:
                        reasons[k] = (reasons[k] + "; " if reasons[k] else "") + "L3: " + veto
                    f[k, 2] = False
                    df.iloc[k, df.columns.get_loc("l3_file")] = "L3: " + veto
            df["gate_l3"] = f[:, 2]
        df["gate_l4"] = True
        passed = f.all(axis=1)
        df["tier"] = np.where(passed, AUTO, BACKGROUND)
        notes = ["; ".join(res_[k][1] for k in (1, 2) if res_[k][0] and res_[k][1]) for res_ in all_res]
        df["l2_rule"] = [res_["l2_rule"] for res_ in all_res]
        df["reason"] = [("passed all 4 automated layers" + (f" ({n})" if n else "")) if p else why for p, n, why in zip(passed, notes, reasons)]
        df["spot_check"] = False
        df["threat_weight"] = [1.0 if _threatened(s, i) else 0.0 for s, i in zip(df.species, df.iucn_status)]
        df["station"], df["lat"], df["lon"], df["date_source"] = station.recorder_id, station.lat, station.lon, station.date_source
        df["timestamp"] = [(station.start + timedelta(seconds=float(s))).isoformat(timespec="seconds") for s in df.start_s]
        return df.sort_values("start_s").reset_index(drop=True)
    return decide


# ================================================================================ layer 4 (across recorders)
def cross_recorder_check(published: pd.DataFrame) -> tuple:
    """Layer 4 over the detections that passed layers 1-3. Returns (ok_by_clip: dict clip_id -> reason or "", pairs DataFrame).
    Rejects: coordinates outside India, a recorder that reports two different positions, unparsable timestamps.
    Same-species detections at different recorders go through the flight-speed rule (gis.find_movement_pairs); the verdicts are
    returned for the report (they separate individuals, they do not discard animals)."""
    bad = {}
    if published.empty:
        return bad, pd.DataFrame()
    pos = published.groupby("station")[["lat", "lon"]].nunique()
    conflicted = set(pos.index[(pos.lat > 1) | (pos.lon > 1)])
    dets = []
    for r in published.itertuples():
        t = pd.to_datetime(r.timestamp, errors="coerce", utc=True)
        if r.station in conflicted:
            bad[r.clip_id] = f"recorder {r.station} reports more than one position"
        elif not (LAT_RANGE[0] <= r.lat <= LAT_RANGE[1] and LON_RANGE[0] <= r.lon <= LON_RANGE[1]):
            bad[r.clip_id] = "station coordinates outside India"
        elif pd.isna(t):
            bad[r.clip_id] = "unreadable timestamp"
        else:
            dets.append(Detection(r.station, float(r.lat), float(r.lon), t.to_pydatetime(), r.species))
    pairs = find_movement_pairs(dets) if len(dets) > 1 else pd.DataFrame()
    return bad, pairs


# ================================================================================ the watchdog
@dataclass
class WatchdogReport:
    published: pd.DataFrame = field(default_factory=pd.DataFrame)
    quarantined: pd.DataFrame = field(default_factory=pd.DataFrame)
    pairs: pd.DataFrame = field(default_factory=pd.DataFrame)
    recordings: list = field(default_factory=list)          # [{name, mode, station, n_published, n_quarantined, notices}]
    failed: list = field(default_factory=list)              # rows for files that could not be processed, same shape as `recordings`
    errors: list = field(default_factory=list)
    csv_bytes: bytes = b""
    csv_sha256: str = ""
    labelled_published: int = 0
    labelled_false_positives: int = 0
    human_actions_required: int = 0

    @property
    def precision(self):
        return None if self.labelled_published == 0 else 1 - self.labelled_false_positives / self.labelled_published


def is_true_positive(row, truth: list) -> bool:
    """A published detection is correct if the same species is truly present in an overlapping stretch of the recording."""
    return any(row.species == sp and row.start_s < b and row.end_s > a for sp, a, b in truth)


def masked_csv(published: pd.DataFrame, decimals: int = 1) -> bytes:
    """The final output file. Station coordinates are ALWAYS rounded (default ~11 km): the autonomous run never writes exact positions."""
    cols = ["clip_id", "source_file", "domain", "engine", "species", "common_name", "confidence", "max_confidence",
            "mean_top3_confidence", "n_windows", "start_s", "end_s", "snr_db", "iucn_status", "station", "lat", "lon", "timestamp", "date_source",
            "gates_passed", "l2_rule"]
    df = published.copy()
    if df.empty:
        return pd.DataFrame(columns=cols).to_csv(index=False).encode()
    df["gates_passed"] = "L1+L2+L3+L4"
    df["lat"], df["lon"] = df.lat.map(lambda v: mask_value(v, decimals)), df.lon.map(lambda v: mask_value(v, decimals))
    for c in cols:
        if c not in df:
            df[c] = ""
    return df[cols].round({"confidence": 3, "max_confidence": 3, "mean_top3_confidence": 3, "snr_db": 1, "start_s": 1, "end_s": 1}).to_csv(index=False).encode()


def run_watchdog(items: list, store, pipeline_run, *, bird_backend=None, min_conf: float = BIRD_FLOOR, audit=None, actor="autonomous-watchdog",
                 role="system", progress=None, bandpass: bool = False,
                 stage=None, archive=None) -> WatchdogReport:
    """Process every item with no human step.
    items: dicts {name, loader (callable -> Audio), te (time expansion), station (Station)}. The acoustic domain (bird / bat / dual) is
    ALWAYS decided by cws.router from the audio itself; an item's "mode" key, if present, is ignored.
    pipeline_run: cws.pipeline.run_pipeline (injected to avoid an import cycle).
    stage(i, n, name, fraction_of_this_file): optional finer progress. archive(item): optional, called before a file is opened, so even an
    unreadable recording is kept."""
    rep = WatchdogReport()
    alog = (lambda ev, d: audit.append(ev, actor, role, d)) if audit is not None else (lambda ev, d: None)
    alog("auto_watchdog_start", {"recordings": len(items), "layers": 4, "human_actions_required": 0})
    pub_parts, quar_parts, results = [], [], []

    def step(i, name, frac):
        if stage:
            try:
                stage(i, len(items), name, frac)
            except Exception:
                pass

    for i, it in enumerate(items):
        it = dict(it, _i=i)
        if progress:
            try:
                progress(i, len(items), it["name"])
            except Exception:                                        # a display problem never stops the batch
                pass
        if archive:
            try:
                archive(it)
            except Exception as e:                                   # the analysis still runs, but the gap in the archive is reported
                log.warning("could not archive %s: %s: %s", it["name"], type(e).__name__, e)
                rep.errors.append(f"{it['name']}: not archived in the Audio Vault ({type(e).__name__}: {e})")
        try:
            step(i, it["name"], 0.05)
            audio = it["loader"]()
            audio.time_expansion = int(it.get("te", 1))
            step(i, it["name"], 0.25)
            rt = router.route(audio.samples, audio.sr)
            step(i, it["name"], 0.40)
            runs = [pipeline_run(audio, it["name"], eng, store, bird_backend=bird_backend, min_conf=min_conf, lat=it["station"].lat,
                                 lon=it["station"].lon, date=it["station"].start.date(), ingest=False, decider=make_decider(it["station"]),
                                 **({"bandpass": True} if bandpass else {}))
                    for eng in rt.engines]                               # Dual runs both engines on the same file
        except Exception as e:                                       # one bad file never stops the watchdog
            log.warning("watchdog skipped %s: %s: %s", it["name"], type(e).__name__, e)
            rep.errors.append(f"{it['name']}: {type(e).__name__}: {e}")
            rep.failed.append(dict(i=i, name=it["name"], mode="-", domain="Not processed", station=it["station"].recorder_id, why="-",
                                   outcome=f"Could not be processed: {type(e).__name__}: {str(e)[:160]}"))
            continue
        step(i, it["name"], 0.95)
        notices = []
        for eng, res in zip(rt.engines, runs):
            q = res.queue if res.queue is not None else pd.DataFrame()
            if len(q):
                q = q.assign(domain=rt.domain)
            results.append((it, res, q))
            notices += list(res.notices)
        store.log_run(it["name"], "+".join(rt.engines), runs[0].gate.summary["raw_seconds"], runs[0].gate.summary["kept_seconds"])  # KPI bar: one row per file
        rep.recordings.append(dict(i=i, name=it["name"], mode="+".join(rt.engines), domain=rt.domain, why=rt.why, station=it["station"].recorder_id,
                                   raw_s=runs[0].gate.summary["raw_seconds"], kept_s=runs[0].gate.summary["kept_seconds"], notices=notices))
    # layer 4 over everything that passed layers 1-3
    cand = concat_or_empty([q[q.tier == AUTO].assign(_src=it["name"]) for it, _, q in results if len(q)], PUBLISHED_COLUMNS)
    try:
        bad, rep.pairs = cross_recorder_check(cand) if len(cand) else ({}, pd.DataFrame())
    except Exception as e:                                           # layer 4 failing closed: publish nothing rather than unchecked rows
        log.warning("layer 4 failed: %s: %s", type(e).__name__, e)
        rep.errors.append(f"layer 4 cross-recorder check: {type(e).__name__}: {e}")
        bad, rep.pairs = {c: "layer 4 could not run" for c in cand.clip_id}, pd.DataFrame()
    done = set()
    for it, res, q in results:
        if it["_i"] not in done:                                     # a re-analysed file: its earlier automatic rows give way to this result
            done.add(it["_i"])
            store.supersede_auto(it["name"], concat_or_empty([p for i2, _, p in results if i2["_i"] == it["_i"]], ["species"]))
        if not len(q):
            continue
        try:
            _publish_one(it, q, bad, store, rep, pub_parts, quar_parts)
        except Exception as e:                                       # a failed write for one file never stops the others
            log.warning("watchdog could not store %s: %s: %s", it["name"], type(e).__name__, e)
            rep.errors.append(f"{it['name']}: could not store results ({type(e).__name__}: {e})")
    for rr in rep.recordings:
        rr["outcome"] = _outcome(rr, [q for it, _, q in results if it["_i"] == rr["i"]], bad)
    rep.published = concat_or_empty(pub_parts, PUBLISHED_COLUMNS)
    rep.quarantined = concat_or_empty(quar_parts, QUARANTINE_COLUMNS)
    store.add_domains({rr["name"]: rr["domain"] for rr in rep.recordings})
    rep.csv_bytes = masked_csv(rep.published)
    rep.csv_sha256 = hashlib.sha256(rep.csv_bytes).hexdigest()
    (Path(store.root) / "autonomous_published.csv").write_bytes(rep.csv_bytes)
    alog("auto_publish", {"detections": len(rep.published), "csv_sha256": rep.csv_sha256, "coordinates": "masked 0.1 deg"})
    alog("auto_quarantine", {"detections": len(rep.quarantined)})
    alog("auto_watchdog_done", {"recordings": len(results), "errors": len(rep.errors), "human_actions_required": rep.human_actions_required})
    return rep


def _outcome(rr: dict, queues: list, bad: dict) -> str:
    """One plain line per file: what was published, or the strongest candidate and why it was held back, or that nothing was heard."""
    q = concat_or_empty(queues, ["species"])
    if q.empty:
        return "No detections. " + (rr["notices"][0] if rr.get("notices") else "Nothing was heard above the detection floor.")
    peak = q["max_confidence"] if "max_confidence" in q else pd.Series(np.nan, index=q.index)
    q = q.assign(_peak=np.fmax(peak.astype(float), q.confidence.astype(float))).sort_values("_peak", ascending=False)
    ok = q[(q.tier == AUTO) & ~q.clip_id.isin(bad)]
    if len(ok):
        best = ok.drop_duplicates("species")
        return "Published: " + ", ".join(f"{s} ({p:.2f})" for s, p in zip(best.species, best["_peak"]))
    if "l3_file" in q and (q.l3_file.astype(str) != "").any():
        return "0 published. " + next(v for v in q.l3_file.astype(str) if v)
    r = q.iloc[0]
    why = "L4: " + bad[r.clip_id] if r.clip_id in bad else r.reason
    return f"0 published. Best candidate {r.species} ({r['_peak']:.2f}): {why}"


def _publish_one(it, q, bad, store, rep, pub_parts, quar_parts):
    q = q.copy()
    for i in q.index[q.clip_id.isin(bad)]:
        q.at[i, "gate_l4"], q.at[i, "tier"] = False, BACKGROUND
        q.at[i, "reason"] = "L4: " + bad[q.at[i, "clip_id"]]
    pub, quar = q[q.tier == AUTO], q[q.tier == BACKGROUND]
    if len(pub):
        store.ingest(pub.assign(tier=AUTO), it["name"])           # -> triage_queue.csv (status auto) and verified_dataset.csv (action auto)
        pub_parts.append(pub.assign(source_file=it["name"]))
    if len(quar):
        qrows = quar.assign(source_file=it["name"], gates_failed=[", ".join(LAYERS[j].split(" ")[0] for j, c in
                                                                          enumerate(("gate_l1", "gate_l2", "gate_l3", "gate_l4")) if not r[c])
                                                                  for _, r in quar.iterrows()])
        store.add_quarantine(qrows)
        quar_parts.append(qrows)
    for rr in rep.recordings:
        if rr["i"] == it["_i"]:
            rr["n_published"], rr["n_quarantined"] = rr.get("n_published", 0) + len(pub), rr.get("n_quarantined", 0) + len(quar)
    truth = REFERENCE_TRUTH.get(Path(it["name"]).name)
    if truth is not None and len(pub):
        rep.labelled_published += len(pub)
        rep.labelled_false_positives += int(sum(not is_true_positive(r, truth) for r in pub.itertuples()))


# ================================================================================ reference benchmark + negative controls
@dataclass
class Benchmark:
    n_clips: int
    n_correct: int
    n_controls: int
    controls_published: int
    detail: list
    measured_at: str = ""
    current: bool = True              # False: measured with a different version of the code or config than the one running now

    @property
    def accuracy(self) -> float:
        return self.n_correct / self.n_clips if self.n_clips else float("nan")


_BENCH = {}


def _audio(x, sr):
    from .audio_io import Audio
    return Audio(np.asarray(x, dtype=np.float32), sr, 1)


BENCH_SHIPPED = Path(__file__).resolve().parent.parent / "config" / "benchmark_result.json"


@lru_cache(maxsize=1)
def code_fingerprint() -> str:
    """SHA-256 over every file that can change the benchmark, so a stored result is never passed off as describing different code."""
    root = Path(__file__).resolve().parent.parent
    files = [root / "cws" / f"{m}.py" for m in ("accuracy", "audio_io", "autonomous", "bat", "bird", "gis", "pipeline", "preprocess", "species", "synth",
                                                 "triage")]
    files += [root / "config" / f for f in ("regional_birds.json", "regions.json", "species_config.json")] + [root / "data" / "bat_reference.csv"]
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + b"\0" + (f.read_bytes().replace(b"\r\n", b"\n") if f.exists() else b"missing") + b"\0")
    return h.hexdigest()


def save_benchmark(b: Benchmark, path) -> None:
    Path(path).write_text(json.dumps(dict(n_clips=b.n_clips, n_correct=b.n_correct, n_controls=b.n_controls, controls_published=b.controls_published,
                                          detail=b.detail, measured_at=b.measured_at, fingerprint=code_fingerprint()), indent=1) + "\n", encoding="utf-8")


def load_benchmark(store_root=None):
    """The last stored result, instantly: this installation's own re-run if it has one for the current code, else the one shipped with
    the app. Runs nothing. None if there is no readable result."""
    found = []
    for p in ([Path(store_root) / "benchmark_result.json"] if store_root else []) + [BENCH_SHIPPED]:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            fp = d.pop("fingerprint", "")
            found.append(Benchmark(**d, current=fp == code_fingerprint()))
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return next((b for b in found if b.current), found[0] if found else None)


def run_benchmark(store_root, pipeline_run, seeds=(201, 202, 203), force: bool = False) -> Benchmark:
    """Clean reference calls (never the samples used to build the demo matcher: seeds differ) through the SAME pipeline and the
    SAME 4 layers. A clip counts as correct only if the species it was built from is published. Negative controls (rain / wind / insect
    noise only, no animal) must publish nothing. Memoised per process."""
    key = (str(store_root), tuple(seeds))
    if key in _BENCH and not force:
        return _BENCH[key]
    from .pipeline import clear_cache
    clear_cache()                                                    # measure the code, not remembered results
    from .queue_store import QueueStore
    from . import synth
    store = QueueStore(Path(store_root) / "_benchmark")
    stn = Station("BENCH", 11.4, 76.7)
    detail, correct, n = [], 0, 0

    def published_species(audio, name, mode):
        r = pipeline_run(audio, name, mode, store, bird_backend=None, lat=stn.lat, lon=stn.lon, ingest=False, decider=make_decider(stn))
        q = r.queue if r.queue is not None else pd.DataFrame()
        return set(q.loc[q.tier == AUTO, "species"]) if len(q) else set()

    for sp, fn in (("Rhinolophus rouxii", synth.rhinolophus_cf_fm), ("Pipistrellus ceylonicus", synth.pipistrellus_fm_qcf),
                   ("Scotophilus heathii", synth.scotophilus_qcf)):
        for s in seeds:
            rng = np.random.default_rng(s)
            x = synth.forest_noise(14.0, 192_000, rng, rain=0.008, wind=0.015, drops_per_s=2, drop_amp=0.05)
            synth._train(x, 192_000, 2.0, 11.0, 0.10, fn, rng)
            got = published_species(_audio(x, 192_000), f"bench_{sp}_{s}.wav", "bat")
            ok = sp in got and len(got) == 1
            n += 1; correct += int(ok); detail.append((sp, s, ok))
    for sp in synth.DEMO_BIRD_SPECIES:
        for s in seeds:
            x, sr = synth.species_reference(sp, seed=s)
            got = published_species(_audio(x, sr), synth.DEMO_BIRD_FILES[0], "bird")
            ok = sp in got and len(got) == 1
            n += 1; correct += int(ok); detail.append((sp, s, ok))
    controls, leaked = 0, 0
    for mode, sr, name in (("bat", 192_000, "control_noise_bat.wav"), ("bird", 32_000, synth.DEMO_BIRD_FILES[0])):
        for s in (301, 302):
            x = synth.forest_noise(20.0, sr, np.random.default_rng(s), rain=0.02, wind=0.05, drone_hz=3800 if mode == "bird" else None,
                                   drops_per_s=3, drop_amp=0.1)
            controls += 1
            leaked += len(published_species(_audio(x, sr), name, mode))
    b = _BENCH[key] = Benchmark(n, correct, controls, leaked, detail,
                                measured_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    return b


# ================================================================================ the three badges
def badges(rep: WatchdogReport, bench: Benchmark | None) -> list:
    """[(label, value, note, ok)] for the Autonomous Summary Strip. Every number is computed; nothing is typed in."""
    if rep.precision is None:
        n = len(rep.published)
        p = ("Published Dataset Precision", "not measurable",
             f"{n} published, each passed all 4 gates. Precision needs ground-truth labels; none exist for these recordings.", False)
    else:
        pct = rep.precision * 100
        p = ("Published Dataset Precision", f"{pct:.0f}% ({rep.labelled_false_positives} False Positives Passed Gate)",
             f"measured on {rep.labelled_published} published detections with known ground truth", rep.labelled_false_positives == 0)
    if bench is None:
        b = ("Reference Benchmark Accuracy", "not run", "", False)
    else:
        extra = f"{bench.n_correct}/{bench.n_clips} clean Western Ghats bird and bat reference calls; {bench.controls_published} false " \
                f"detections published from {bench.n_controls} noise-only controls. Synthetic references: a regression check, not real-world accuracy."
        if bench.measured_at:
            extra += f" Stored result, measured {bench.measured_at}."
        if not bench.current:
            extra += " The code or config has changed since: press Re-run Benchmark."
        b = ("Reference Benchmark Accuracy", f"{bench.accuracy * 100:.0f}%", extra,
             bench.current and bench.n_correct == bench.n_clips and bench.controls_published == 0)
    h = ("Human Interventions Required", f"{rep.human_actions_required}", "no Accept / Validate / Reject step exists in this run", rep.human_actions_required == 0)
    return [p, b, h]
