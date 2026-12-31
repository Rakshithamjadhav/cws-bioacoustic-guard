"""Accuracy helpers shared by the bird and bat paths: overlapping windows, non-maximum suppression, band SNR quality
and confidence fusion. Pure numpy/scipy.

Everything here is a heuristic. The constants (SNR midpoint, logit limits, NMS overlap) are starting values chosen so the
behaviour is sensible and bounded; they have NOT been fitted to labelled field recordings.
"""
from datetime import date

import numpy as np
import pandas as pd
from scipy import signal

DEFAULT_LAT, DEFAULT_LON = 11.403, 76.695   # Nilgiris / Western Ghats: used for BirdNET's species model when no location is given
DEFAULT_DATE = date(2026, 3, 15)             # date written for a recording that carries none (marked "assumed"); BirdNET does not use it
YEAR_ROUND = -1                              # birdnetlib week_48=-1: species expected at the place in ANY season, so migrants are not lost
BIRDNET_MIN_CONF = 0.10                      # ask BirdNET for weak candidates; our own rules are applied afterwards
BIRDNET_OVERLAP_S = 2.5                      # 3 s chunks overlapping by 2.5 s: a new chunk starts every 0.5 s
BANDPASS_HZ = (350.0, 11_000.0)              # optional filter before BirdNET, OFF by default. Real V2.4 model, 12 short clips: plausible birds in
                                             # 10 clips without it and 7 with it; species that do not occur there 2 without, 6 with.
                                             # scripts/check_birdnet_real.py repeats the comparison on your own recordings
RMS_LEVEL = 0.1                              # loudness handed to BirdNET (-20 dBFS RMS)...
PEAK = 0.95                                  # ...unless that would push the peak above this


# ----------------------------------------------------------------------------- pre-conditioning
def precondition(samples, sr: int, band=None) -> np.ndarray:
    """Optional zero-phase Butterworth band-pass (band=(low, high) Hz), then RMS loudness normalisation with a peak limit. Silence and very
    short clips pass through safely. Levelling makes faint clips louder; it scales noise and call alike, so it does not change the SNR."""
    x = np.nan_to_num(np.asarray(samples, dtype=np.float64))
    if band and len(x) > 64 and band[0] < 0.5 * sr:
        lo, hi = band
        sos = (signal.butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos") if hi < 0.49 * sr
               else signal.butter(4, lo, btype="highpass", fs=sr, output="sos"))
        x = signal.sosfiltfilt(sos, x)
    rms, peak = (float(np.sqrt(np.mean(x ** 2))), float(np.max(np.abs(x)))) if len(x) else (0.0, 0.0)
    if peak <= 1e-9:
        return x.astype(np.float32)
    return (x * min(RMS_LEVEL / rms, PEAK / peak)).astype(np.float32)


# ----------------------------------------------------------------------------- overlapping windows
def sliding_windows(duration_s: float, window_s: float = 5.0, overlap: float = 0.5) -> list:
    """[(start, end), ...] covering the recording with `overlap` (0.5 = 50%) between neighbours. The last window is
    moved back so it ends exactly at the end of the recording and is never a short stub. A recording shorter than one
    window gives a single window."""
    if duration_s <= 0:
        return []
    if duration_s <= window_s:
        return [(0.0, float(duration_s))]
    step = window_s * (1.0 - overlap)
    starts = list(np.arange(0.0, duration_s - window_s + 1e-9, step))
    if starts[-1] + window_s < duration_s - 1e-6:
        starts.append(duration_s - window_s)
    return [(float(s), float(s + window_s)) for s in starts]


def overlap_seconds(intervals, a: float, b: float) -> float:
    """Total length of [a, b] covered by `intervals` (assumed non-overlapping)."""
    return float(sum(max(0.0, min(b, e) - max(a, s)) for s, e in intervals))


# ----------------------------------------------------------------------------- non-maximum suppression
def interval_iou(a0, a1, b0, b1) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = (a1 - a0) + (b1 - b0) - inter
    return inter / union if union > 0 else 0.0


def nms_intervals(df: pd.DataFrame, start="start_s", end="end_s", score="energy_db", tie="confidence",
                  iou: float = 0.5, group=None) -> pd.DataFrame:
    """Temporal non-maximum suppression. Walk the rows from best to worst (by `score`, then `tie`); keep a row unless it
    overlaps an already kept row (same `group` value, e.g. the same species) by more than `iou`. Returns the kept rows in
    time order. One acoustic event seen by two overlapping windows therefore leaves one row: the window that heard it best."""
    if df.empty:
        return df
    order = df.sort_values([score] + ([tie] if tie in df else []), ascending=False, kind="mergesort")
    kept = []
    for i, r in order.iterrows():
        g = r[group] if group else None
        if any((not group or k[2] == g) and interval_iou(r[start], r[end], k[0], k[1]) > iou for k in kept):
            continue
        kept.append((r[start], r[end], g, i))
    return df.loc[[k[3] for k in kept]].sort_values(start).reset_index(drop=True)


# ----------------------------------------------------------------------------- band SNR and confidence fusion
def band_snr(samples, sr: int, lo: float = 300.0, hi: float = 12_000.0) -> dict:
    """Spectral-band quality of a clip, from its own noise floor (25th percentile of each frequency bin over time).
    snr_db     : mean of the strongest 10% of frames' peak-bin level above floor (how clear the clearest calls are)
    energy_db  : the same, summed over every call-like frame (a window holding the whole phrase scores higher than one
                 that holds half of it: this is what non-maximum suppression ranks by)
    Pure noise gives about 12-14 dB; a clear call 30 dB or more."""
    x = np.asarray(samples, dtype=np.float64)
    if len(x) < 512:
        return dict(snr_db=0.0, energy_db=0.0)
    nper = int(np.clip(2 ** np.round(np.log2(0.02 * sr)), 128, 2048))
    hop = nper // 4
    f, _, S = signal.spectrogram(x, fs=sr, window="hann", nperseg=nper, noverlap=nper - hop, mode="psd")
    S = S[(f >= lo) & (f <= min(hi, 0.48 * sr))]
    if S.shape[0] == 0 or S.shape[1] < 4:
        return dict(snr_db=0.0, energy_db=0.0)
    z = 10 * np.log10(S / (np.percentile(S, 25, axis=1, keepdims=True) + 1e-20) + 1e-20)
    peak = z.max(axis=0)
    k = max(1, int(round(0.1 * len(peak))))
    snr = float(np.sort(peak)[-k:].mean())
    ev = peak > 18.0
    energy = float(10 * np.log10(np.sum(10 ** (peak[ev] / 10)))) if ev.any() else float(snr - 10.0)
    return dict(snr_db=snr, energy_db=energy)


def snr_quality(snr_db: float, mid: float = 20.0, scale: float = 5.0) -> float:
    """0..1 quality score: about 0.2 for noise-only clips, above 0.95 for clear calls."""
    return float(1.0 / (1.0 + np.exp(-(snr_db - mid) / scale)))


def fuse_confidence(conf, snr_db, mid: float = 22.0, scale: float = 10.0, lo: float = -1.2, hi: float = 0.8):
    """Combine a classifier confidence with band SNR in logit space. The SNR term is bounded (-1.2 .. +0.8 logits) so
    it can pull down a detection from a faint, noisy clip or lift one from a clear clip, but can never turn a weak
    score into a certain one. Accepts scalars or arrays. NOT a calibrated probability."""
    c = np.clip(np.asarray(conf, dtype=float), 1e-4, 1 - 1e-4)
    adj = np.clip((np.asarray(snr_db, dtype=float) - mid) / scale, lo, hi)
    out = 1.0 / (1.0 + np.exp(-(np.log(c / (1 - c)) + adj)))
    return float(out) if np.ndim(out) == 0 else out
