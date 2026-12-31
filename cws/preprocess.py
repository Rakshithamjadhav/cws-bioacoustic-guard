"""Indian-forest noise gate.

Rain, wind and insect drone are *stationary*; animal calls are *transient*.
So instead of a fixed energy threshold we estimate a slowly-varying noise floor
(low percentile of band energy over ~30 s blocks) and flag frames that exceed it
by a margin. A 5 s window is kept only if it contains enough such events.
That adapts to a heavy monsoon downpour and to a quiet night alike.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage, signal

MODE_DEFAULTS = {
    # band (Hz), peak SNR needed (dB), tonality needed (dB), min event length (ms), min events/window, frame (s)
    "bird": dict(band=(300.0, 12_000.0), threshold_db=18.0, tonality_db=10.0, min_event_ms=30.0, min_runs=1, frame_s=0.012),
    "bat": dict(band=(10_000.0, 200_000.0), threshold_db=18.0, tonality_db=10.0, min_event_ms=3.0, min_runs=2, frame_s=0.0015),
}


class AudioConfigError(ValueError):
    """The audio and the chosen mode/time-expansion cannot work together; message says how to fix it."""


def bandpass(x: np.ndarray, sr: int, lo: float, hi: float, order: int = 4) -> np.ndarray:
    nyq = sr / 2.0
    hi = min(hi, 0.95 * nyq)
    if not (0 < lo < hi):
        raise ValueError(f"Invalid band {lo}-{hi} Hz for sample rate {sr}")
    sos = signal.butter(order, [lo / nyq, hi / nyq], btype="band", output="sos")
    return signal.sosfiltfilt(sos, x).astype(np.float32)


def _frame_params(sr: int, frame_s: float):
    nperseg = int(2 ** np.round(np.log2(max(64, frame_s * sr))))
    return nperseg, nperseg // 2


def peak_stats(S_band: np.ndarray, breadth_db: float = 10.0):
    """Per-frame detection statistics from a (freq x time) power spectrogram.

    Each frequency bin is normalised by its own noise floor (25th percentile over time), so
    stationary rain, wind and insect drone (even a narrowband drone) sit near 0 dB.
      peak_db     : strongest bin's SNR in the frame
      tonality_db : peak minus the frame's median bin SNR. Calls are narrowband at any instant
                    (high tonality); rain drops and twig snaps are broadband (low tonality).
      breadth     : fraction of bins more than `breadth_db` above their floor. A rain click lifts
                    most bins at once (breadth ~0.5+); a call occupies a narrow ridge.
    """
    floor = np.percentile(S_band, 25, axis=1, keepdims=True) + 1e-20
    z = 10.0 * np.log10(S_band / floor + 1e-20)
    peak = z.max(axis=0)
    return peak, peak - np.median(z, axis=0), (z > breadth_db).mean(axis=0)


def frame_stats(x: np.ndarray, sr: int, lo: float, hi: float, frame_s: float, frames_per_chunk: int = 8192):
    """peak_db / tonality_db per frame, computed in chunks (memory bounded, floors adapt per chunk)."""
    nperseg, hop = _frame_params(sr, frame_s)
    n_frames = max(0, (len(x) - nperseg) // hop + 1)
    bounds = list(range(0, n_frames, frames_per_chunk)) + [n_frames]
    if len(bounds) > 2 and bounds[-1] - bounds[-2] < 2048:      # avoid a poorly-estimated tiny tail chunk
        del bounds[-2]
    peaks, tons, brs = [], [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = x[a * hop:(b - 1) * hop + nperseg]
        f, _, S = signal.spectrogram(seg, fs=sr, window="hann", nperseg=nperseg, noverlap=nperseg - hop)
        sel = (f >= lo) & (f <= hi)
        pk, tn, bd = peak_stats(S[sel])
        peaks.append(pk); tons.append(tn); brs.append(bd)
    peak = np.concatenate(peaks) if peaks else np.zeros(0)
    ton = np.concatenate(tons) if tons else np.zeros(0)
    br = np.concatenate(brs) if brs else np.zeros(0)
    t = (np.arange(len(peak)) * hop + nperseg / 2) / sr
    return peak, ton, br, t, hop / sr


def fmt_duration(seconds: float) -> str:
    if seconds >= 3600:
        return f"{seconds / 3600:.1f} h"
    if seconds >= 60:
        return f"{seconds / 60:.1f} min"
    return f"{seconds:.0f} s"


@dataclass
class GateResult:
    sr: int
    mode: str
    windows: pd.DataFrame
    clips: list              # [(start_s, np.ndarray), ...] of kept windows (band-filtered)
    filtered: np.ndarray     # full band-filtered signal
    summary: dict


def gate_recording(samples: np.ndarray, sr: int, mode: str = "bird", window_s: float = 5.0,
                   threshold_db=None, tonality_db=None, max_breadth: float = 0.5,
                   min_event_ms=None, min_runs=None) -> GateResult:
    """Split a recording into windows and keep only those with transient (call-like) events."""
    if mode not in MODE_DEFAULTS:
        raise ValueError(f"mode must be one of {list(MODE_DEFAULTS)}")
    d = MODE_DEFAULTS[mode]
    lo, hi = d["band"]
    hi = min(hi, 0.95 * sr / 2)
    if hi - lo < 3_000:
        raise AudioConfigError(
            f"Effective sample rate {sr / 1000:.1f} kHz is too low for {mode} mode (it only covers up to {sr / 2000:.1f} kHz). "
            + ("If this is a time-expanded bat recording, set the time-expansion factor (usually 10) so the true ultrasonic "
               "frequencies are restored; otherwise use bird mode." if mode == "bat" else "Use a recording with a higher sample rate."))
    threshold_db = d["threshold_db"] if threshold_db is None else threshold_db
    tonality_db = d["tonality_db"] if tonality_db is None else tonality_db
    min_event_ms = d["min_event_ms"] if min_event_ms is None else min_event_ms
    min_runs = d["min_runs"] if min_runs is None else min_runs

    filt = bandpass(samples, sr, lo, hi)
    peak_db, tonality, breadth, t, hop_s = frame_stats(filt, sr, lo, hi, d["frame_s"])

    mask = (peak_db > threshold_db) & (tonality > tonality_db) & (breadth < max_breadth)
    min_frames = max(1, int(round(min_event_ms / 1000.0 / hop_s)))
    if min_frames > 1:
        mask = ndimage.binary_opening(mask, structure=np.ones(min_frames))

    duration = len(samples) / sr
    n_win = int(np.ceil(duration / window_s))
    win_of_frame = np.minimum((t // window_s).astype(int), n_win - 1)
    m = mask.astype(np.int8)
    run_starts = np.flatnonzero(np.diff(np.concatenate([[0], m])) == 1)
    n_events = np.bincount(win_of_frame[run_starts], minlength=n_win)
    frames_in_win = np.maximum(np.bincount(win_of_frame, minlength=n_win), 1)
    active_frac = np.bincount(win_of_frame, weights=m, minlength=n_win) / frames_in_win

    rows, clips = [], []
    for w in range(n_win):
        s, e = w * window_s, min((w + 1) * window_s, duration)
        sel = win_of_frame == w
        snr = float(peak_db[sel].max()) if sel.any() else 0.0
        keep = bool(n_events[w] >= min_runs)
        rows.append(dict(window=w, start_s=s, end_s=e, n_events=int(n_events[w]),
                         active_frac=float(active_frac[w]), snr_db=snr, keep=keep))
        if keep:
            clips.append((s, filt[int(s * sr):int(e * sr)]))
    windows = pd.DataFrame(rows)

    kept_s = float((windows.end_s - windows.start_s)[windows.keep].sum())
    removed_s = duration - kept_s
    summary = dict(
        mode=mode, sr=sr, raw_seconds=duration, kept_seconds=kept_s, removed_seconds=removed_s,
        windows_total=int(n_win), windows_kept=int(windows.keep.sum()),
        reduction_pct=100.0 * removed_s / duration if duration else 0.0,
        banner=(f"Processed {fmt_duration(duration)} of raw audio -> removed {fmt_duration(removed_s)} "
                f"of rain/wind/silence -> {fmt_duration(kept_s)} of active events isolated "
                f"({100.0 * removed_s / duration if duration else 0:.0f}% reduction)"),
    )
    return GateResult(sr=sr, mode=mode, windows=windows, clips=clips, filtered=filt, summary=summary)
