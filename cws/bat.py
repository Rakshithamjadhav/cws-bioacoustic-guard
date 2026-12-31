"""Bat echolocation pulse detection and feature extraction.

Features per pulse: FMAXE / Fpeak (frequency of maximum energy), Fstart, Fend, bandwidth, duration, slope, sweep
bandwidth (Fstart - Fend), sweep rate (kHz/ms), CF-tail energy ratio, integrated SNR, inter-pulse interval (IPI) and a
CF/QCF/FM label. Per pulse train: IPI consistency. Species scoring combines the peak frequency with these morphology
features (see MORPH_PRIORS). All thresholds and priors are heuristics: the morphology ranges are qualitative and
UNVERIFIED, and need calibrating against labelled Indian bat recordings.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, signal

from .preprocess import bandpass, peak_stats

REF_PATH = Path(__file__).resolve().parent.parent / "data" / "bat_reference.csv"
SEQUENCE_GAP_MS = 500.0
CF_TAIL_BAND_KHZ = 1.5
FREQ_TOL, FREQ_TOL_FLOOR_KHZ = 0.05, 1.0      # morphology path: how far outside its documented FMAXE range a call may sit (5% of mid)
SHARPEN = 2.0                                  # the likelihood is a product of soft terms and so flatter than a posterior; squared


def _spectrogram(x, sr):
    nperseg = int(np.clip(2 ** np.round(np.log2(0.0013 * sr)), 128, 512))
    hop = nperseg // 4
    f, t, S = signal.spectrogram(x, fs=sr, window="hann", nperseg=nperseg,
                                 noverlap=nperseg - hop, mode="psd")
    return f, t, S, hop


def _peak_freq(col, f, lo_i, hi_i):
    k = lo_i + int(np.argmax(col[lo_i:hi_i + 1]))
    if 0 < k < len(col) - 1 and col[k - 1] > 0 and col[k + 1] > 0 and col[k] > 0:
        y0, y1, y2 = np.log(col[k - 1]), np.log(col[k]), np.log(col[k + 1])
        denom = y0 - 2 * y1 + y2
        if denom != 0:
            return f[k] + 0.5 * (y0 - y2) / denom * (f[1] - f[0])
    return f[k]


def classify_call(bandwidth_khz: float, duration_ms: float) -> str:
    """Heuristic call shape: CF (long & narrow), FM (broad sweep), otherwise QCF."""
    if bandwidth_khz <= 5 and duration_ms >= 8:
        return "CF"
    if bandwidth_khz >= 10:
        return "FM"
    return "QCF"


def analyze_bat_audio(x: np.ndarray, sr: int, band=(10_000.0, None), threshold_db: float = 18.0,
                      tonality_db: float = 10.0, max_breadth: float = 0.5, merge_gap_ms: float = 2.0,
                      min_event_ms: float = 2.0) -> pd.DataFrame:
    """Detect pulses and measure them. Returns one row per pulse (empty frame if none).

    Detection uses per-bin SNR + tonality + breadth (see preprocess.peak_stats). Pulse timing and
    duration come from the detected frame run, which stays accurate at low SNR (an amplitude-envelope
    threshold shrinks the measured duration as noise rises).
    Known limits: duration has about +/- one hop (0.7 ms) uncertainty; start/end frequency of very
    fast sweeps (<~4 ms) are biased inwards by the analysis window; ultra-broadband sweeps covering more
    than `max_breadth` of the band in a single frame are rejected as clicks.
    """
    lo = band[0]
    hi = min(band[1] or 0.48 * sr, 0.48 * sr)
    xf = bandpass(x, sr, lo, hi)
    f, t, S, hop = _spectrogram(xf, sr)
    hop_s, hop_ms = hop / sr, 1000.0 * hop / sr
    lo_i, hi_i = int(np.searchsorted(f, lo)), int(np.searchsorted(f, hi)) - 1
    peak_db, tonality, breadth = peak_stats(S[lo_i:hi_i + 1])
    mask = (peak_db > threshold_db) & (tonality > tonality_db) & (breadth < max_breadth)
    gap = max(1, int(round(merge_gap_ms / hop_ms)))
    mask = ndimage.binary_closing(mask, structure=np.ones(gap))
    labels, n = ndimage.label(mask)
    min_frames = max(1, int(round(min_event_ms / hop_ms)))

    rows = []
    for lab in range(1, n + 1):
        idx = np.flatnonzero(labels == lab)
        if len(idx) < min_frames:
            continue
        t_on, t_off = t[idx[0]] - 0.5 * hop_s, t[idx[-1]] + 0.5 * hop_s
        dur_ms = 1000.0 * (t_off - t_on)
        cols = idx[np.argsort(S[lo_i:hi_i + 1, idx].sum(axis=0))[::-1]]
        ce = S[lo_i:hi_i + 1, idx].sum(axis=0)
        cols = idx[ce >= ce.max() * 10 ** (-1.5)]                  # drop weak edge frames
        contour = np.array([_peak_freq(S[:, c], f, lo_i, hi_i) for c in cols]) / 1000.0
        fmaxe = _peak_freq(S[:, cols].sum(axis=1), f, lo_i, hi_i) / 1000.0
        k = max(1, int(np.ceil(0.25 * len(contour))))
        start_khz, end_khz = float(np.median(contour[:k])), float(np.median(contour[-k:]))
        bw = float(np.percentile(contour, 90) - np.percentile(contour, 10))
        # CF tail: how much of the second half of the pulse sits in one narrow band (about 1 for a horseshoe-bat CF
        # pulse, small for a FM sweep that keeps moving)
        e_all = S[lo_i:hi_i + 1, idx].sum(axis=0)
        p_all = np.array([_peak_freq(S[:, c], f, lo_i, hi_i) for c in idx]) / 1000.0
        h = max(1, len(idx) // 2)
        tail_f, e_t, p_t = float(np.median(p_all[-h:])), e_all[-h:], p_all[-h:]
        cf_tail = float(e_t[np.abs(p_t - tail_f) <= CF_TAIL_BAND_KHZ].sum() / max(e_t.sum(), 1e-30))
        sweep_bw = start_khz - end_khz
        rows.append(dict(t_start_s=t_on, t_end_s=t_off, duration_ms=dur_ms, fmaxe_khz=fmaxe,
                         start_khz=start_khz, end_khz=end_khz, bandwidth_khz=bw,
                         slope_khz_ms=(end_khz - start_khz) / dur_ms,
                         fpeak_khz=fmaxe, fstart_khz=start_khz, fend_khz=end_khz, sweep_bw_khz=sweep_bw,
                         sweep_rate_khz_ms=abs(sweep_bw) / dur_ms, cf_tail_ratio=cf_tail,
                         snr_db=float(peak_db[idx].max()),
                         event_snr_db=float(10 * np.log10(np.sum(10 ** (peak_db[idx] / 10)))),
                         call_type=classify_call(bw, dur_ms)))

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("t_start_s").reset_index(drop=True)
    ipi = np.append(np.diff(df.t_start_s.values) * 1000.0, np.nan)
    ipi[ipi > SEQUENCE_GAP_MS] = np.nan
    df["ipi_ms"] = ipi
    df.insert(0, "pulse_id", np.arange(len(df)))
    return df


def ipi_stats(ipi_ms) -> tuple:
    """(coefficient of variation, consistency 0-1) of inter-pulse intervals within a train. A steady echolocating bat
    gives a low CV (consistency near 1); scattered noise clicks give a high one. (None, None) with fewer than 3 intervals."""
    v = np.asarray([x for x in ipi_ms if x == x], dtype=float)
    if len(v) < 3 or v.mean() <= 0:
        return None, None
    cv = float(v.std() / v.mean())
    return cv, float(1.0 / (1.0 + (cv / 0.25) ** 2))


def summarize_pulses(df: pd.DataFrame) -> dict:
    if df.empty:
        return dict(n_pulses=0)
    out = dict(
        n_pulses=int(len(df)),
        median_fmaxe_khz=float(df.fmaxe_khz.median()),
        median_duration_ms=float(df.duration_ms.median()),
        median_ipi_ms=float(df.ipi_ms.median()) if df.ipi_ms.notna().any() else None,
        dominant_call_type=str(df.call_type.mode().iloc[0]),
    )
    if "cf_tail_ratio" in df:                                   # morphology features (absent in frames from older code)
        cv, cons = ipi_stats(df.ipi_ms)
        out.update(median_fstart_khz=float(df.fstart_khz.median()), median_fend_khz=float(df.fend_khz.median()),
                   median_sweep_bw_khz=float(df.sweep_bw_khz.median()), median_sweep_rate_khz_ms=float(df.sweep_rate_khz_ms.median()),
                   median_cf_tail_ratio=float(df.cf_tail_ratio.median()), ipi_cv=cv, ipi_consistency=cons)
    return out


def load_reference(path=None) -> pd.DataFrame:
    return pd.read_csv(path or REF_PATH)


# Morphology priors: (low, high) of the range in which a feature is fully "typical" for the group. Outside it the fit decays
# smoothly (a Gaussian whose width is a quarter of the range, at least `floor`). Family rows apply to any species without its
# own row. These are QUALITATIVE descriptions of call shape (horseshoe bats: long narrowband CF; pipistrelles: short FM ending
# in a flat QCF tail; Miniopterus: short steep FM; Scotophilus: longer, shallower, QCF-like; free-tailed bats: low QCF)
# and every number is approximate and unverified. Calibrate on labelled recordings before relying on them.
MORPH_FEATURES = {"cf_tail": ("median_cf_tail_ratio", 1.0, 0.15), "bw": ("median_sweep_bw_khz", 1.0, 2.0),
                  "dur": ("median_duration_ms", 0.7, 2.0), "rate": ("median_sweep_rate_khz_ms", 0.7, 0.3)}
MORPH_PRIORS = {
    "CF":  dict(cf_tail=(0.65, 1.0), bw=(-3, 8), dur=(8, 80), rate=(0.0, 0.8)),
    "FM":  dict(cf_tail=(0.0, 0.6), bw=(8, 60), dur=(1, 12), rate=(1.0, 30)),
    "QCF": dict(cf_tail=(0.4, 1.0), bw=(0, 12), dur=(5, 30), rate=(0.0, 2.5)),
    "Rhinolophus rouxii":      dict(cf_tail=(0.7, 1.0), bw=(-3, 8), dur=(10, 80), rate=(0.0, 0.8)),
    "Hipposideros pomona":     dict(cf_tail=(0.7, 1.0), bw=(-3, 8), dur=(3, 20), rate=(0.0, 1.2)),
    "Pipistrellus ceylonicus": dict(cf_tail=(0.2, 0.85), bw=(8, 30), dur=(3, 12), rate=(0.8, 6)),
    "Scotophilus heathii":     dict(cf_tail=(0.3, 1.0), bw=(2, 16), dur=(6, 22), rate=(0.1, 2.0)),
    "Miniopterus fuliginosus": dict(cf_tail=(0.0, 0.5), bw=(15, 60), dur=(1.5, 6), rate=(3, 30)),
    "Otomops wroughtoni":      dict(cf_tail=(0.4, 1.0), bw=(0, 10), dur=(8, 30), rate=(0.0, 1.5)),
}


def _range_fit(x: float, lo: float, hi: float, floor: float) -> float:
    d = max(lo - x, x - hi, 0.0)
    return float(np.exp(-0.5 * (d / max(0.25 * (hi - lo), floor)) ** 2))


def morphology_fit(summary: dict, species: str, call_type: str) -> float:
    """0-1 agreement between a pulse train's measured shape and the prior for `species` (or its call-type family).
    Returns None if the summary carries no morphology features (older callers), so the caller can fall back."""
    prior = MORPH_PRIORS.get(species) or MORPH_PRIORS.get(call_type)
    if prior is None or any(summary.get(v[0]) is None for v in MORPH_FEATURES.values()):
        return None
    logs, wsum = 0.0, 0.0
    for name, (key, w, floor) in MORPH_FEATURES.items():
        logs += w * np.log(max(_range_fit(summary[key], *prior[name], floor), 1e-6))
        wsum += w
    return float(np.exp(logs / wsum))


def reliability(summary: dict) -> float:
    """How much to trust a pulse train at all: more pulses and a steady inter-pulse interval give a value near 1; a
    single pulse or an erratic train is discounted."""
    n = summary.get("n_pulses", 0)
    n_factor = 1.0 - 0.5 * np.exp(-(n - 1) / 4.0)
    cons = summary.get("ipi_consistency")
    return float(n_factor * (0.9 if cons is None else 0.8 + 0.2 * cons))


def match_species(summary: dict, ref: pd.DataFrame = None, top_k: int = 3) -> pd.DataFrame:
    """Rank reference species by peak-frequency fit and call-morphology fit.

    With morphology features in `summary` (Fstart/Fend sweep, duration, sweep rate, CF-tail ratio, IPI consistency) each
    species' likelihood is  freq_fit x morphology_fit  and
        confidence = (likelihood^2 / sum of likelihood^2) x sqrt(likelihood) x reliability.
    A clean call that fits one species and no other therefore scores high, while a call that fits several equally is
    still not reported as certain, and a poor absolute fit or a short or erratic pulse train is discounted.
    Without morphology features (older callers) it falls back to the original rule:
        score = freq_fit x call-type agreement,  confidence = score x score / total.
    `score` and `confidence` are heuristics, not calibrated probabilities: calibrate on labelled recordings.
    """
    ref = load_reference() if ref is None else ref
    if summary.get("n_pulses", 0) == 0:
        return pd.DataFrame(columns=["species", "common_name", "score", "confidence", "iucn_status", "verified"])
    f0, ctype = summary["median_fmaxe_khz"], summary["dominant_call_type"]
    out, morph_used = [], True
    for r in ref.itertuples():
        mid = 0.5 * (r.fmaxe_khz_min + r.fmaxe_khz_max)
        d = max(r.fmaxe_khz_min - f0, f0 - r.fmaxe_khz_max, 0.0)
        m = morphology_fit(summary, r.species, r.call_type)
        tol = 0.08 * mid if m is None else max(FREQ_TOL * mid, FREQ_TOL_FLOOR_KHZ)
        freq_score = float(np.exp(-0.5 * (d / tol) ** 2))
        if m is None:
            morph_used = False
            if ctype == r.call_type:
                type_score = 1.0
            elif "QCF" in (ctype, r.call_type):
                type_score = 0.5
            else:
                type_score = 0.1
        else:
            type_score = m
        out.append(dict(species=r.species, common_name=r.common_name, score=freq_score * type_score,
                        iucn_status=r.iucn_status, verified=r.verified))
    res = pd.DataFrame(out)
    total = res.score.sum()
    if morph_used:
        sharp = res.score ** SHARPEN
        share = sharp / sharp.sum() if sharp.sum() > 0 else 0.0
        res["confidence"] = share * np.sqrt(res.score) * reliability(summary)
    else:
        res["confidence"] = res.score * (res.score / total if total > 0 else 0.0)
    return res.sort_values("confidence", ascending=False).head(top_k).reset_index(drop=True)
