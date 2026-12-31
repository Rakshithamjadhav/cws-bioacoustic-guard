"""End-to-end analysis used by the app and by tests: gate -> engine (bat | bird) -> triage -> clips -> queue."""
import collections
import copy
import hashlib
import os
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import species as spp
from .accuracy import band_snr, nms_intervals, overlap_seconds, sliding_windows
from .audio_io import Audio, audible_factor, to_wav_bytes
from .bat import SEQUENCE_GAP_MS, analyze_bat_audio, load_reference, match_species, summarize_pulses
from .bird import BIRDNET_OVERLAP_S, UNIDENTIFIED, merge_detections
from .gis import range_check
from .preprocess import gate_recording
from .queue_store import QueueStore
from .synth import DEMO_BIRD_FILES, DemoBirdMatcher
from .triage import TriageConfig, triage


@dataclass
class PipelineResult:
    source: str
    mode: str
    gate: object
    pulses: pd.DataFrame = field(default_factory=pd.DataFrame)
    detections: pd.DataFrame = field(default_factory=pd.DataFrame)
    queue: pd.DataFrame = field(default_factory=pd.DataFrame)
    notices: list = field(default_factory=list)
    backend_name: str = ""
    cache_hit: bool = False                  # True when the gate + detections came from the SHA-256 keyed cache


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_")


def _save_clip(store: QueueStore, clip_id: str, samples, sr: int, mode: str):
    """Write an audible copy of the clip. Ultrasonic clips are slowed 10x (time-expanded) so a person can hear them."""
    slow = audible_factor(sr) if mode == "bat" else 1
    store.clip_dir.mkdir(parents=True, exist_ok=True)
    path = store.clip_dir / f"{clip_id}.wav"
    path.write_bytes(to_wav_bytes(samples, sr, slow_factor=slow))
    return str(path), (f"played {slow}x slower so ultrasound is audible" if slow > 1 else "")


_DEMO = {}


def _demo_matcher():
    if "m" not in _DEMO:
        _DEMO["m"] = DemoBirdMatcher.build()
    return _DEMO["m"]


WINDOW_S, OVERLAP = 5.0, 0.5            # analysis windows: 5 s, 50% overlap. (The gate keeps its own non-overlapping 5 s accounting.)
MIN_KEPT_OVERLAP_S = 0.5                # an analysis window is used if at least this much of it lies in gate-kept audio


def _analysis_windows(duration_s: float, gate, use_gate: bool) -> list:
    """50%-overlapping windows over the recording, restricted to those that touch audio the gate kept."""
    wins = sliding_windows(duration_s, WINDOW_S, OVERLAP)
    if not use_gate:
        return wins
    kept = [(w.start_s, w.end_s) for w in gate.windows.itertuples() if w.keep]
    return [(a, b) for a, b in wins if overlap_seconds(kept, a, b) >= min(MIN_KEPT_OVERLAP_S, b - a)]


def _kept_stretches(duration_s: float, gate, use_gate: bool) -> list:
    """Contiguous stretches of gate-kept audio, for a classifier that slides its own chunks (BirdNET). Cutting them into 5 s windows first
    would split phrases again and restart the 1 s chunk grid in every window."""
    if not use_gate:
        return [(0.0, float(duration_s))] if duration_s > 0 else []
    out = []
    for w in gate.windows.itertuples():
        if not w.keep:
            continue
        if out and w.start_s <= out[-1][1] + 1e-6:
            out[-1][1] = max(out[-1][1], float(w.end_s))
        else:
            out.append([float(w.start_s), float(w.end_s)])
    return [(a, b) for a, b in out]


def bat_pulses_overlapped(x, sr: int, gate) -> pd.DataFrame:
    """Measure bat pulses in 50%-overlapping windows, then remove duplicates (non-maximum suppression: when two windows
    saw the same pulse, keep the copy with the highest integrated SNR). A pulse that straddles the edge of one window is
    complete in its neighbour, so it is measured whole instead of clipped. Times are absolute; IPI is recomputed over the
    merged train."""
    frames = []
    for a, b in _analysis_windows(len(x) / sr, gate, True):
        df = analyze_bat_audio(x[int(a * sr):int(b * sr)], sr)
        if not df.empty:
            df = df.drop(columns=["pulse_id", "ipi_ms"])
            df[["t_start_s", "t_end_s"]] += a
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    allp = nms_intervals(pd.concat(frames, ignore_index=True), "t_start_s", "t_end_s", score="event_snr_db", tie="snr_db", iou=0.25)
    ipi = np.append(np.diff(allp.t_start_s.values) * 1000.0, np.nan)
    ipi[ipi > SEQUENCE_GAP_MS] = np.nan
    allp["ipi_ms"] = ipi
    allp.insert(0, "pulse_id", np.arange(len(allp)))
    return allp


# ----------------------------------------------------------------------------- memoised analysis
_CACHE_MAX = 6                                   # recent recordings kept (each holds its gated clips, so keep it small)
_cache, _cache_lock = collections.OrderedDict(), threading.Lock()
_cache_stats = {"hits": 0, "misses": 0}


def cache_enabled() -> bool:
    return os.environ.get("CWS_RESULT_CACHE", "1").strip().lower() not in ("0", "false", "off", "no")


def clear_cache():
    with _cache_lock:
        _cache.clear()
        _cache_stats.update(hits=0, misses=0)


def cache_info() -> dict:
    with _cache_lock:
        return dict(_cache_stats, size=len(_cache), maxsize=_CACHE_MAX)


def _audio_sha256(x) -> str:
    a = np.ascontiguousarray(x)
    return hashlib.sha256(memoryview(a).cast("B")).hexdigest()


def _backend_token(b) -> str:
    """Identity of the classifier: a rebuilt backend (e.g. after 'Reload bird classifier') never reuses another one's results."""
    if b is None:
        return "none"
    tok = getattr(b, "_cws_cache_token", None)
    if tok is None:
        tok = uuid.uuid4().hex
        try:
            b._cws_cache_token = tok
        except Exception:
            tok = f"id{id(b)}"
    return f"{getattr(b, 'name', type(b).__name__)}:{tok}"


def _cache_key(x, sr, time_expansion, mode, backend, is_demo, lat, lon, date, min_conf, restrict_to_list, use_gate, bandpass=False, keep_outside=False) -> tuple:
    # Beyond (audio hash, mode, confidence, overlap, time-expansion) the result also depends on the location prior, the noise-gate
    # switch, the species-list filter and the classifier itself, so all of those are part of the key (leaving them out would return
    # another setting's detections).
    return (_audio_sha256(x), int(sr), int(time_expansion), mode, float(min_conf), float(OVERLAP), float(WINDOW_S), float(BIRDNET_OVERLAP_S), bool(bandpass), bool(keep_outside),
            _backend_token(backend), bool(is_demo), lat, lon, str(date), bool(restrict_to_list), bool(use_gate))


def _analyse_cached(key, *args):
    """(gate, rows, pulses, notices, backend_name, cache_hit). Hits are deep copies, so callers can never alter a cached entry."""
    if cache_enabled():
        with _cache_lock:
            entry = _cache.get(key)
            if entry is not None:
                _cache.move_to_end(key)
                _cache_stats["hits"] += 1
        if entry is not None:
            return (*copy.deepcopy(entry), True)
    out = _analyse(*args)
    if cache_enabled():
        stored = copy.deepcopy(out)
        with _cache_lock:
            _cache[key] = stored
            _cache_stats["misses"] += 1
            while len(_cache) > _CACHE_MAX:
                _cache.popitem(last=False)
    return (*out, False)


def _bat_evidence(pulses: pd.DataFrame, summ: dict, species: str) -> tuple:
    """(agree_frac, bounds_ok) for one bat window.
    agree_frac: share of this window's pulses whose OWN best reference match is the window's species (pulse-level consensus).
    bounds_ok: the window's median peak frequency lies inside the species' reference band (+-5%) and its call type is compatible
    with the reference call type (FM and quasi-constant-frequency sweeps count as compatible, a CF call is not an FM call)."""
    votes = 0
    for i in range(len(pulses)):
        one = summarize_pulses(pulses.iloc[[i]])
        m = match_species(one)
        votes += int(len(m) > 0 and m.iloc[0].species == species)
    agree = votes / max(len(pulses), 1)
    ref = load_reference()
    r = ref[ref.species == species]
    if r.empty:
        return agree, False
    r = r.iloc[0]
    f0, ctype = summ["median_fmaxe_khz"], summ["dominant_call_type"]
    in_band = r.fmaxe_khz_min * 0.95 <= f0 <= r.fmaxe_khz_max * 1.05
    sweeps = {"FM", "QCF"}
    compatible = ctype == r.call_type or (ctype in sweeps and r.call_type in sweeps)
    return agree, bool(in_band and compatible)


def _analyse(x, sr, mode, bird_backend, lat, lon, date, min_conf, restrict_to_list, use_gate, bandpass=False, keep_outside=False):
    """The expensive, side-effect-free part: noise gate, then bat pulse measurement or BirdNET windows. Unchanged logic."""
    gate = gate_recording(x, sr, mode=mode)
    notices, rows, pulses, backend_name = [], [], pd.DataFrame(), ""

    if mode == "bat":
        allp = bat_pulses_overlapped(x, sr, gate)
        kept = [(s, s + len(c) / sr, c) for s, c in gate.clips]            # the gate's kept windows (band-filtered audio)
        if len(allp) and kept:
            mid = 0.5 * (allp.t_start_s + allp.t_end_s).values
            # each pulse belongs to the gate window holding its centre (the nearest one if it falls in a removed gap)
            owner = np.array([min(range(len(kept)), key=lambda i: max(kept[i][0] - m, m - kept[i][1], 0.0)) for m in mid])
            for i, (s0, e0, clip) in enumerate(kept):
                df = allp[owner == i]
                if df.empty:
                    continue
                summ = summarize_pulses(df)
                best = match_species(summ).iloc[0]
                agree, bounds = _bat_evidence(df, summ, best.species)
                rows.append(dict(start_s=s0, end_s=e0, species=best.species, common_name=spp.common_name(best.species),
                                 confidence=round(float(best.confidence), 3), engine="bat", n_events=summ["n_pulses"],
                                 detail=f"{summ['n_pulses']} pulses, FMAXE {summ['median_fmaxe_khz']:.1f} kHz, {summ['dominant_call_type']}",
                                 # structured evidence for cws.autonomous (extra columns; the triage and the queue ignore them)
                                 n_windows=1, snr_db=float(df.event_snr_db.median()), kept_frac=1.0, agree_frac=agree, bounds_ok=bounds,
                                 _audio=clip))
        pulses = allp
        if not rows:
            notices.append("No bat pulses were found in the windows the noise gate kept.")
    else:
        if bird_backend is None:
            notices.append("No bird classifier was supplied, so only the noise-gate results are shown.")
        else:
            backend_name = bird_backend.name
            if not getattr(bird_backend, "can_identify", True):
                notices.append("No species reference is available, so calls are reported as 'Unidentified bird' with measured "
                                   "features and queued for expert labelling. Add reference audio (Step 1) or install birdnetlib for species names.")
            fuse = getattr(bird_backend, "supports_snr_fusion", False)
            native = getattr(bird_backend, "native_windows", False)
            parts, dropped = [], []
            for s0, e0 in (_kept_stretches if native else _analysis_windows)(len(x) / sr, gate, use_gate):    # only audio the gate kept
                seg = x[int(s0 * sr):int(e0 * sr)]              # raw audio: BirdNET wants the full band
                d = bird_backend.predict(seg, sr, lat=lat, lon=lon, date=date, min_conf=min_conf, **({"fuse_snr": True} if fuse else {}),
                                         **({"bandpass": True} if native and bandpass else {}),
                                         **({"keep_outside": True} if native and keep_outside else {}))
                if d.attrs.get("dropped"):
                    dropped.append(d.attrs["dropped"])
                if len(d):
                    d = d.copy()
                    d.attrs = {}
                    d[["start_s", "end_s"]] += s0
                    # rank duplicates by the integrated SNR of the detected stretch (falls back to the whole window)
                    snr = [band_snr(x[int(r.start_s * sr):int(r.end_s * sr)] if r.end_s - r.start_s >= 0.25 else seg, sr)
                           for r in d.itertuples()]
                    d["energy_db"] = [q["energy_db"] for q in snr]
                    if "snr_db" not in d:
                        d["snr_db"] = [q["snr_db"] for q in snr]
                    parts.append(d)
            if parts:                                            # one canonical name per species, whatever the backend returns
                allp = pd.concat(parts, ignore_index=True)
                allp["species"] = allp.species.map(spp.canonical_name)
                # the same species heard in two overlapping windows: keep the window that heard it best, then merge neighbours
                # (BirdNET's chunks lie on one grid, so none is a duplicate: every one counts as a window)
                if not native:
                    allp = nms_intervals(allp, "start_s", "end_s", score="energy_db", tie="confidence", iou=0.5, group="species")
                dets = merge_detections(allp)
                outside = set(allp.species[allp.geo_prior == "outside"]) if "geo_prior" in allp else set()
                if outside:                                      # of the foreign birds only the strongest event is needed as evidence
                    o = dets[dets.species.isin(outside)]
                    dets = dets.drop(index=[i for i in o.index if i != o.max_confidence.idxmax()]).reset_index(drop=True)
            else:
                dets = pd.DataFrame()
            if restrict_to_list and len(dets):
                dets = dets[[spp.resolve(s) is not None or s == UNIDENTIFIED for s in dets.species]]
            kept_iv = [(w.start_s, w.end_s) for w in gate.windows.itertuples() if w.keep]
            for d in dets.itertuples():
                a, b = max(0.0, d.start_s - 0.5), min(len(x) / sr, d.end_s + 0.5)
                span = x[int(d.start_s * sr):int(d.end_s * sr)]
                snr = band_snr(span if len(span) >= int(0.25 * sr) else x[int(a * sr):int(b * sr)], sr)["snr_db"]
                kept = overlap_seconds(kept_iv, d.start_s, d.end_s) / max(d.end_s - d.start_s, 1e-9)
                rows.append(dict(start_s=d.start_s, end_s=d.end_s, species=d.species, common_name=d.common_name or spp.common_name(d.species),
                                 confidence=round(float(d.confidence), 3), engine="bird",
                                 detail=f"{d.n_windows} window(s)" + (f" · {d.detail}" if isinstance(d.detail, str) and d.detail else ""),
                                 n_windows=int(d.n_windows), n_windows_025=int(d.n_windows_025), max_confidence=round(float(d.max_confidence), 3),
                                 mean_top3_confidence=round(float(d.mean_top3_confidence), 3), snr_db=float(snr), kept_frac=float(min(kept, 1.0)), agree_frac=float("nan"),
                                 bounds_ok=True, _audio=x[int(a * sr):int(b * sr)]))
            if not rows and dropped:
                sp, c = max(dropped, key=lambda v: v[1])
                notices.append(f"BirdNET's strongest match was {sp} ({c:.2f}), dropped because it is not expected at this place.")
            elif not rows:
                notices.append("No bird detections above the confidence threshold.")

    return gate, rows, pulses, notices, backend_name


def run_pipeline(audio: Audio, source_name: str, mode: str, store: QueueStore, *, bird_backend=None,
                 lat=None, lon=None, date=None, min_conf: float = 0.25, restrict_to_list: bool = False,
                 use_gate: bool = True, triage_cfg: TriageConfig = None, ingest: bool = True, decider=None, prior_lat=None, prior_lon=None,
                 bandpass: bool = False) -> PipelineResult:
    sr, x = audio.sr, audio.samples
    # tests and the benchmark only (they pass no classifier): the app always passes one, so an upload can never reach the synthetic matcher
    is_demo = mode == "bird" and bird_backend is None and Path(source_name).name in DEMO_BIRD_FILES
    if is_demo:
        bird_backend = _demo_matcher()
    # the heavy part (noise gate + bat DSP or BirdNET inference) is memoised on the audio's SHA-256 and every setting that affects it
    # prior_lat / prior_lon only feed BirdNET's species model; lat / lon (when given) also switch on the range check below
    blat, blon = (lat, lon) if lat is not None and lon is not None else (prior_lat, prior_lon)
    key = _cache_key(x, sr, getattr(audio, "time_expansion", 1), mode, bird_backend, is_demo, blat, blon, date, min_conf, restrict_to_list, use_gate, bandpass, decider is not None)
    gate, rows, pulses, notices, backend_name, hit = _analyse_cached(key, x, sr, mode, bird_backend, blat, blon, date, min_conf,
                                                                    restrict_to_list, use_gate, bandpass, decider is not None)
    res = PipelineResult(source=source_name, mode=mode, gate=gate, pulses=pulses, notices=notices, backend_name=backend_name, cache_hit=hit)
    if ingest:
        store.log_run(source_name, mode, gate.summary["raw_seconds"], gate.summary["kept_seconds"])
    stem = _slug(Path(source_name).stem)

    if rows:
        det = pd.DataFrame(rows)
        det["iucn_status"] = [spp.iucn_status(s) for s in det.species]
        if lat is not None and lon is not None:                  # geographic range guardrail (coarse corridors, see config/regions.json)
            checks = [range_check(sp, lat, lon) for sp in det.species]
            det["out_of_range"] = [c["status"] == "out_of_range" for c in checks]
            det["range_note"] = [c["message"] if c["status"] in ("within", "out_of_range") else "" for c in checks]
        det["clip_id"] = [f"{stem}__{r.start_s:07.1f}s__{_slug(r.species)}" for r in det.itertuples()]
        cfg = triage_cfg or TriageConfig(priority_species=spp.priority_species())
        queue = (decider or triage)(det.drop(columns="_audio"), cfg)      # `decider` (cws.autonomous) replaces the expert-queue triage
        audio_by_id = dict(zip(det.clip_id, det._audio))
        paths, notes = [], []
        for r in queue.itertuples():
            if r.tier == "BACKGROUND":
                paths.append(""); notes.append(""); continue
            p, n = _save_clip(store, r.clip_id, audio_by_id[r.clip_id], sr, mode)
            paths.append(p); notes.append(n)
        queue["audio_path"], queue["audio_note"] = paths, notes
        res.detections, res.queue = det.drop(columns="_audio"), queue
        if ingest:
            store.ingest(queue, source_name)
    return res
