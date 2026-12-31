"""Bird species detection with graceful degradation.

Backends, tried in this order by `get_backend()` (it never fails and never returns None):
  1. BirdNETBackend   : wraps `birdnetlib` (BirdNET, ~6,000 species). Best accuracy. Needs
                        `pip install birdnetlib` plus its TensorFlow/librosa requirements (see its README).
  2. BaselineBackend  : small scikit-learn model trained on YOUR downloaded Xeno-canto clips for the CWS
                        species list (`scripts/train_bird_baseline.py`). Works fully offline once trained, but is a
                        weak baseline: clip-level log-mel statistics, no deep network.
  3. AcousticMatcher  : spectral template matcher (pitch, spectral centroid/bandwidth, 13 MFCCs over the call frames). Its
                        reference profiles are built automatically from the Xeno-canto audio in data/raw (no training
                        step) and cached in models/bird_profiles.json. Coarse: 17 numbers cannot separate similar species.
  4. FeatureOnly      : no reference audio at all. It still finds every call and reports its measured features as
                        "Unidentified bird" for an expert to label. It never invents a species name.

Neither backend is a trained EfficientNet; training a proper CNN needs a GPU and real labelled data.
All outputs use the same columns: start_s, end_s, species, common_name, confidence.
Confidences are NOT calibrated probabilities.
"""
import gc
import os
import tempfile
import threading
from datetime import date as _date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, signal
from scipy.io import wavfile

from .accuracy import (BIRDNET_MIN_CONF, BANDPASS_HZ, BIRDNET_OVERLAP_S, DEFAULT_LAT, DEFAULT_LON, PEAK, YEAR_ROUND, band_snr,
                       fuse_confidence, precondition)
from .species import canonical_name, is_non_bird, on_ghats_list

COLUMNS = ["start_s", "end_s", "species", "common_name", "confidence"]
UNIDENTIFIED = "Unidentified bird"
PROFILES_PATH = Path(__file__).resolve().parent.parent / "models" / "bird_profiles.json"
FEATURE_NAMES = ["centroid_khz", "bandwidth_khz", "pitch_khz", "pitch_std_khz"] + [f"mfcc{i}" for i in range(1, 14)]
BASELINE_SR = 32_000
BASELINE_PATH = Path(__file__).resolve().parent.parent / "models" / "bird_baseline.joblib"
WINDOW_S = 5.0


class BirdBackendError(RuntimeError):
    pass


def empty_detections() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS)


# ----------------------------------------------------------------------------- shared post-processing
def merge_detections(df: pd.DataFrame, gap_s: float = 1.0) -> pd.DataFrame:
    """Merge consecutive/overlapping detections of the same species into one event (max confidence).
    Each event also carries the evidence the autonomous gate uses: n_windows, max_confidence and mean_top3_confidence. Those two use the
    classifier's RAW score when there is one (`raw_confidence`), not the SNR-fused score, so clear audio cannot inflate them."""
    if df.empty:
        return df
    rows, scores = [], []
    raw = lambda r: float(getattr(r, "raw_confidence", r.confidence))
    for sp, g in df.sort_values("start_s").groupby("species", sort=False):
        cur = None
        for r in g.itertuples():
            if cur and r.start_s <= cur["end_s"] + gap_s:
                cur["end_s"] = max(cur["end_s"], r.end_s)
                if r.confidence >= cur["confidence"]:
                    cur["detail"] = getattr(r, "detail", cur.get("detail", ""))
                cur["confidence"] = max(cur["confidence"], r.confidence)
                cur["n_windows"] += 1
                scores[-1].append(raw(r))
            else:
                if cur:
                    rows.append(cur)
                scores.append([raw(r)])
                cur = dict(start_s=r.start_s, end_s=r.end_s, species=sp, common_name=r.common_name,
                           confidence=r.confidence, n_windows=1, detail=getattr(r, "detail", ""))
        rows.append(cur)
    for r, s in zip(rows, scores):
        r["n_windows_025"] = sum(v >= 0.25 for v in s)
        r["max_confidence"], r["mean_top3_confidence"] = max(s), float(np.mean(sorted(s, reverse=True)[:3]))
    return pd.DataFrame(rows).sort_values("start_s").reset_index(drop=True)


def _pad_min(samples: np.ndarray, sr: int, min_s: float = 3.0) -> np.ndarray:
    need = int(min_s * sr) - len(samples)
    return np.pad(samples, (0, need)) if need > 0 else samples


# ----------------------------------------------------------------------------- 1. BirdNET
_ANALYZERS, _ANALYZER_LOCK = {}, threading.Lock()
# ONE lock for every BirdNET / TFLite call in the process. A TFLite interpreter is not re-entrant: two Streamlit reruns (or two threads)
# inside invoke() at once, or a numpy view still pointing at tensor memory, give "There is at least 1 reference to internal data in
# the interpreter". Re-entrant so a retry inside the same thread cannot deadlock.
_TFLITE_LOCK = threading.RLock()
_REF_ERROR = "reference to internal data"
BIRDNET_SR = 48_000


def shared_analyzer(analyzer_cls):
    """One BirdNET Analyzer per process: the TensorFlow weights and species lists are loaded once and reused by every backend
    object (the app also caches the backend itself with st.cache_resource). Keyed by class so test doubles stay separate; a
    constructor that raises is not cached, so a later retry (e.g. once the model download works) really retries."""
    with _ANALYZER_LOCK:
        a = _ANALYZERS.get(analyzer_cls)
        if a is None:
            with _TFLITE_LOCK:
                a = _ANALYZERS[analyzer_cls] = analyzer_cls()
                gc.collect()                                   # drop construction-time temporaries (no dangling tensor views after warm-up)
        return a


def fresh_analyzer(analyzer_cls):
    """Throw the cached Analyzer away and build a new one (used once, after a TFLite 'reference to internal data' error)."""
    with _ANALYZER_LOCK:
        _ANALYZERS.pop(analyzer_cls, None)
    gc.collect()
    return shared_analyzer(analyzer_cls)


class BirdNETBackend:
    name = "BirdNET (birdnetlib)"
    can_identify = True

    def __init__(self):
        try:
            from birdnetlib.analyzer import Analyzer
        except ImportError as e:
            raise BirdBackendError("birdnetlib is not installed. Run: pip install birdnetlib "
                                   "(it also needs TensorFlow or tflite-runtime, librosa and resampy; "
                                   "see the birdnetlib README for your Python version)") from e
        try:
            self._analyzer_cls = Analyzer
            self._analyzer = shared_analyzer(Analyzer)          # loads (and, if needed, fetches) the BirdNET model once per process
        except Exception as e:
            raise BirdBackendError(f"BirdNET model could not be loaded ({type(e).__name__}: {e}). "
                                   "The first run needs internet; afterwards it works offline.") from e

    supports_snr_fusion = True           # run_pipeline asks for fuse_snr=True; see predict()
    native_windows = True                # slides its own 3 s chunks, so run_pipeline hands it whole gate-kept stretches (one clean 1 s grid)

    def predict(self, samples, sr, *, lat=None, lon=None, date=None, min_conf=0.25, fuse_snr=False, bandpass=False, keep_outside=False) -> pd.DataFrame:
        """Species candidates for one clip.

        Location prior: BirdNET's species model (built from eBird occurrence data) always gets lat and lon (default: the Nilgiris, 11.403 N,
        76.695 E) and week_48=-1, i.e. every species expected there in ANY season; `date` is accepted for the common interface but not used,
        because a single week drops migrants. Used as a hard filter that model would still delete the birds this project is about (it leaves
        out Ficedula nigrorufa, Eumyias albicaudatus and both Sholicola species in every season), so we ask for all candidates and keep
        those it predicts for the place OR that are on the Ghats list (config/regional_birds.json); the rest is dropped. `geo_prior` says
        which rule let a row in.
        Input: RMS-levelled audio (bandpass=True adds the 350 Hz - 11 kHz filter; see accuracy.BANDPASS_HZ for why it is off), 3 s chunks
        starting every 0.5 s, scores from 0.10. `min_conf` is then applied by us: to BirdNET's raw score, or with fuse_snr=True to the score
        fused with the spectral-band SNR of that chunk (raw score kept in `raw_confidence`).
        keep_outside=True also returns birds from outside the region (geo_prior "outside"), so the autonomous gate can see a foreign bird
        that outscores the Ghats candidates instead of being left with the look-alikes."""
        from birdnetlib import Recording
        x = _pad_min(precondition(samples, sr, BANDPASS_HZ if bandpass else None), sr)
        wsr = int(sr)                                              # rate of the temp file handed to BirdNET (`sr` stays the clip's own rate)
        if os.environ.get("CWS_BIRDNET_RESAMPLE", "soxr_hq").strip().lower() == "soxr_hq" and int(sr) != BIRDNET_SR:
            # default ON (set CWS_BIRDNET_RESAMPLE=off to disable): hand BirdNET a 48 kHz file resampled with soxr_hq so birdnetlib's own
            # slow kaiser_fast pass is skipped. Without the `soxr` package this quietly falls back to birdnetlib's own resampling.
            try:
                import soxr
                x, wsr = soxr.resample(x, int(sr), BIRDNET_SR, quality="HQ").astype(np.float32), BIRDNET_SR
            except ImportError:
                pass
        m = float(np.max(np.abs(x))) or 1.0
        lat = DEFAULT_LAT if lat is None else lat
        lon = DEFAULT_LON if lon is None else lon
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "clip.wav")
            wavfile.write(path, wsr, (x * min(1.0, PEAK / m) * 32767).astype(np.int16))
            kw = dict(min_conf=BIRDNET_MIN_CONF, lat=lat, lon=lon, overlap=BIRDNET_OVERLAP_S, week_48=YEAR_ROUND,
                      return_all_detections=True)
            dets = None
            for attempt in (0, 1):
                with _TFLITE_LOCK:                              # one inference at a time, the whole Recording lifecycle
                    try:
                        rec = Recording(self._analyzer, path, **kw)
                        rec.analyze()
                        dets = [dict(d) for d in rec.detections]    # plain copies, nothing keeps pointing at interpreter memory
                        del rec
                        break
                    except Exception as e:
                        cls = getattr(self, "_analyzer_cls", None)
                        if attempt == 0 and _REF_ERROR in str(e) and cls is not None:
                            self._analyzer = fresh_analyzer(cls)    # one clean retry with a freshly built Analyzer
                            continue
                        raise BirdBackendError(f"BirdNET analysis failed: {type(e).__name__}: {e}") from e
        predicted = [bool(d.get("is_predicted_for_location_and_date", True)) for d in dets]
        keep = [(d, "place" if p else "Ghats list" if on_ghats_list(d["scientific_name"]) else "outside") for d, p in zip(dets, predicted)
                if p or on_ghats_list(d["scientific_name"]) or (keep_outside and not is_non_bird(d["scientific_name"]))]
        out = [d for d, p in zip(dets, predicted) if not p and not on_ghats_list(d["scientific_name"])]
        best_out = max(out, key=lambda d: d["confidence"], default=None)
        # carried along so the app can say WHY nothing was reported (a clear bird that does not belong here, or silence)
        dropped = (best_out["scientific_name"], round(float(best_out["confidence"]), 2)) if best_out else None
        if not keep:
            e = empty_detections()
            e.attrs["dropped"] = dropped
            return e
        dets = [d for d, _ in keep]
        df = pd.DataFrame([dict(start_s=d["start_time"], end_s=d["end_time"],
                                species=canonical_name(d["scientific_name"]), common_name=d.get("common_name", ""),
                                confidence=float(d["confidence"])) for d in dets])[COLUMNS]
        df["geo_prior"] = [g for _, g in keep]
        if fuse_snr:
            s = np.asarray(samples, dtype=np.float32)
            snr = {(a, b): band_snr(s[int(a * sr):int(b * sr)], sr)["snr_db"] for a, b in set(zip(df.start_s, df.end_s))}
            df["raw_confidence"] = df.confidence
            df["snr_db"] = [snr[k] for k in zip(df.start_s, df.end_s)]
            df["confidence"] = fuse_confidence(df.raw_confidence.values, df.snr_db.values)
        if min_conf <= BIRDNET_MIN_CONF:                     # the autonomous gate judges raw score and SNR itself: keep all BirdNET returned
            return df.reset_index(drop=True)
        return df[df.confidence >= min_conf].reset_index(drop=True)


# ----------------------------------------------------------------------------- 2. trainable baseline
def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(bins)))
    for i in range(n_mels):
        lo, ce, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.maximum(0, np.minimum((bins - lo) / (ce - lo), (hi - bins) / (hi - ce)))
    return fb


def window_features(samples: np.ndarray, sr: int, n_mels: int = 64, fmin: float = 300.0, fmax: float = 12_000.0):
    """Noise-robust clip descriptor: log-mel with each band's median removed (cancels stationary rain/wind/drone),
    summarised by mean, std and 90th percentile over time -> 3 * n_mels numbers."""
    x = np.asarray(samples, dtype=np.float64)
    if sr != BASELINE_SR:
        g = np.gcd(int(sr), BASELINE_SR)
        x = signal.resample_poly(x, BASELINE_SR // g, int(sr) // g)
    n_fft, hop = 1024, 320
    _, _, S = signal.spectrogram(x, fs=BASELINE_SR, window="hann", nperseg=n_fft, noverlap=n_fft - hop, mode="psd")
    fb = mel_filterbank(BASELINE_SR, n_fft, n_mels, fmin, min(fmax, BASELINE_SR / 2 - 100))
    db = 10 * np.log10(fb @ S[: fb.shape[1]] + 1e-12)
    db = db - np.median(db, axis=1, keepdims=True)
    return np.concatenate([db.mean(axis=1), db.std(axis=1), np.percentile(db, 90, axis=1)])


def split_windows(samples: np.ndarray, sr: int, window_s: float = WINDOW_S):
    n = int(window_s * sr)
    for i, s in enumerate(range(0, len(samples), n)):
        seg = samples[s:s + n]
        if len(seg) >= n // 2:
            yield i * window_s, seg


def train_baseline(items, out_path=BASELINE_PATH, loader=None, background_per_file: int = 2,
                   n_synthetic_background: int = 30, background_files=(), seed: int = 0) -> dict:
    """Train from [(audio_path, scientific_name), ...]. Windows the noise gate marks active get the species label;
    inactive windows become 'background' (all-zero label) so the model can say 'nothing here'.
    `loader(path) -> (samples, sr)` defaults to cws.audio_io.load_audio (needs soundfile/librosa for MP3).

    Focal recordings are almost all bird, so real background windows are scarce and a model trained without
    them reports a species in pure rain. Features subtract each band's median (removing stationary level and
    colour), so Gaussian-noise windows are a faithful stand-in for stationary background: `n_synthetic_background`
    of them are added. For better results pass real field recordings without target calls in `background_files`."""
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from .audio_io import load_audio
    from .preprocess import gate_recording

    loader = loader or (lambda p: (lambda a: (a.samples, a.sr))(load_audio(p)))
    X, labels, skipped = [], [], []
    for path, species in items:
        try:
            samples, sr = loader(path)
            gate = gate_recording(samples, sr, mode="bird", window_s=WINDOW_S)
        except Exception as e:
            skipped.append(f"{path}: {e}")
            continue
        bg = 0
        for _, w in gate.windows.iterrows():
            seg = samples[int(w.start_s * sr):int(w.end_s * sr)]
            if len(seg) < sr * WINDOW_S / 2:
                continue
            if w.keep:
                X.append(window_features(seg, sr)); labels.append(canonical_name(species))
            elif bg < background_per_file:
                X.append(window_features(seg, sr)); labels.append(None); bg += 1
    rng = np.random.default_rng(seed)
    for _ in range(n_synthetic_background):
        X.append(window_features(rng.standard_normal(int(WINDOW_S * BASELINE_SR)), BASELINE_SR)); labels.append(None)
    for path in background_files:
        try:
            samples, sr = loader(path)
        except Exception as e:
            skipped.append(f"{path}: {e}")
            continue
        for _, seg in split_windows(np.asarray(samples, dtype=np.float32), sr):
            X.append(window_features(seg, sr)); labels.append(None)
    classes = sorted({l for l in labels if l})
    if len(classes) < 2:
        raise BirdBackendError(f"need at least 2 species with usable audio to train (got {classes}); skipped: {skipped[:3]}")
    Y = np.array([[1 if l == c else 0 for c in classes] for l in labels])
    model = make_pipeline(StandardScaler(), OneVsRestClassifier(LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced")))
    model.fit(np.array(X), Y)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(model=model, classes=classes, version=1, n_windows=len(X)), out_path)
    return dict(path=str(out_path), classes=classes, windows=len(X), skipped=skipped)


def train_from_manifest(manifest_csv, out_path=BASELINE_PATH, max_files_per_species=30, background_dir=None, **kw) -> dict:
    """Train from the Step 1 dataset_manifest.csv (columns scientific_name, local_path; bird rows only)."""
    m = pd.read_csv(manifest_csv)
    if "group" in m:
        m = m[m.group == "birds"]
    m = m[[Path(str(p)).exists() for p in m.local_path]]
    items = [(r.local_path, r.scientific_name) for _, g in m.groupby("scientific_name") for r in g.head(max_files_per_species).itertuples()]
    bg = sorted(str(p) for p in Path(background_dir).glob("*")) if background_dir else []
    return train_baseline(items, out_path, background_files=bg, **kw)


class BaselineBackend:
    name = "Baseline (scikit-learn, trained on local Xeno-canto data)"
    can_identify = True

    def __init__(self, path=BASELINE_PATH):
        import joblib
        if not Path(path).exists():
            raise BirdBackendError(f"no trained baseline at {path}. Run scripts/train_bird_baseline.py after downloading data.")
        bundle = joblib.load(path)
        self._model, self._classes = bundle["model"], bundle["classes"]

    def predict(self, samples, sr, *, lat=None, lon=None, date=None, min_conf=0.25) -> pd.DataFrame:
        from .species import common_name
        rows = []
        for t0, seg in split_windows(np.asarray(samples, dtype=np.float32), sr):
            p = self._model.predict_proba(window_features(seg, sr)[None])[0]
            for c, conf in zip(self._classes, p):
                if conf >= min_conf:
                    rows.append(dict(start_s=t0, end_s=t0 + len(seg) / sr, species=c, common_name=common_name(c), confidence=float(conf)))
        return pd.DataFrame(rows, columns=COLUMNS) if rows else empty_detections()


# ----------------------------------------------------------------------------- 3 + 4. spectral template matcher
def event_features(samples, sr: int, n_mels: int = 40):
    """Describe the call frames of one window: [centroid, bandwidth, pitch, pitch spread (kHz), 13 MFCCs].
    Call frames = tonal, narrowband frames well above each bin's own noise floor (same idea as the noise gate), so rain,
    wind and insect drone do not dilute the numbers. Returns (vector, n_event_frames) or (None, 0) if there is no call.
    Pure numpy/scipy: equivalent to librosa's centroid/bandwidth/MFCC without the dependency."""
    from scipy.fft import dct
    x = np.asarray(samples, dtype=np.float64)
    if sr != BASELINE_SR:
        g = np.gcd(int(sr), BASELINE_SR)
        x = signal.resample_poly(x, BASELINE_SR // g, int(sr) // g)
    n_fft, hop = 1024, 320
    f, _, S = signal.spectrogram(x, fs=BASELINE_SR, window="hann", nperseg=n_fft, noverlap=n_fft - hop, mode="psd")
    sel = (f >= 300) & (f <= 12_000)
    f, S = f[sel], S[sel]
    if S.shape[1] < 5:
        return None, 0
    floor = np.percentile(S, 25, axis=1, keepdims=True) + 1e-20
    z = 10 * np.log10(S / floor + 1e-20)
    peak = z.max(axis=0)
    ev = (peak > 18) & ((peak - np.median(z, axis=0)) > 10) & ((z > 10).mean(axis=0) < 0.5)   # same settings as the noise gate
    ev = ndimage.binary_opening(ev, structure=np.ones(3))                                       # >= ~30 ms: ignores clicks
    if ev.sum() < 3:
        return None, int(ev.sum())
    Se = S[:, ev]
    tot = Se.sum(axis=0) + 1e-20
    cen = (f[:, None] * Se).sum(axis=0) / tot
    bw = np.sqrt((((f[:, None] - cen) ** 2) * Se).sum(axis=0) / tot)
    pitch = f[np.argmax(Se, axis=0)]
    fb = mel_filterbank(BASELINE_SR, n_fft, n_mels, 300.0, 12_000.0)[:, : len(sel)][:, sel]
    mfcc = dct(10 * np.log10(fb @ Se + 1e-12), type=2, axis=0, norm="ortho")[1:14].mean(axis=1)
    vec = np.concatenate([[cen.mean() / 1000, bw.mean() / 1000, pitch.mean() / 1000, pitch.std() / 1000], mfcc])
    return vec, int(ev.sum())


def describe(vec) -> str:
    return f"pitch {vec[2]:.1f} kHz · centroid {vec[0]:.1f} kHz · bandwidth {vec[1]:.1f} kHz"


def build_profiles(items, loader=None, min_windows: int = 3) -> dict:
    """items: [(audio_path, scientific_name)]. Returns {"profiles": {species: {mean, std, n}}, "gstd": [...], "skipped": [...]}"""
    from .audio_io import load_audio
    loader = loader or (lambda p: (lambda a: (a.samples, a.sr))(load_audio(p)))
    per, skipped = {}, []
    for path, species in items:
        try:
            samples, sr = loader(path)
        except Exception as e:
            skipped.append(f"{path}: {e}")
            continue
        for _, seg in split_windows(np.asarray(samples, dtype=np.float32), sr):
            v, _ = event_features(seg, sr)
            if v is not None:
                per.setdefault(canonical_name(species), []).append(v)
    per = {k: np.array(v) for k, v in per.items() if len(v) >= min_windows}
    if len(per) < 2:
        raise BirdBackendError(f"need >=2 species with {min_windows}+ usable call windows (got {sorted(per)}); skipped: {skipped[:2]}")
    gstd = np.concatenate(list(per.values())).std(axis=0) + 1e-6
    return dict(profiles={k: dict(mean=v.mean(axis=0).tolist(), std=v.std(axis=0).tolist(), n=len(v)) for k, v in per.items()},
                gstd=gstd.tolist(), skipped=skipped)


class AcousticMatcherBackend:
    name = "Spectral template matcher (pitch, centroid, bandwidth, MFCC)"
    can_identify = True

    def __init__(self, bundle: dict):
        from .species import common_name
        self._names = sorted(bundle["profiles"])
        self._mean = np.array([bundle["profiles"][n]["mean"] for n in self._names])
        self._std = np.array([bundle["profiles"][n]["std"] for n in self._names])
        self._gstd = np.array(bundle["gstd"])
        self._common = common_name

    @classmethod
    def load(cls, path=PROFILES_PATH):
        if not Path(path).exists():
            raise BirdBackendError(f"no reference profiles at {path}")
        import json
        return cls(json.loads(Path(path).read_text()))

    def score(self, vec):
        """Similarity in (0, 1] to each species: exp(-0.5 * mean squared z-distance), std floored at half the global spread."""
        sd = np.maximum(self._std, 0.5 * self._gstd)
        d = (((vec - self._mean) / sd) ** 2).mean(axis=1)
        return np.exp(-0.5 * d)

    def predict(self, samples, sr, *, lat=None, lon=None, date=None, min_conf=0.25) -> pd.DataFrame:
        rows = []
        for t0, seg in split_windows(np.asarray(samples, dtype=np.float32), sr):
            vec, _ = event_features(seg, sr)
            if vec is None:
                continue
            sim = self.score(vec)
            sq = sim ** 2
            conf = sq / max(sq.sum(), 1e-12) * np.sqrt(sim)  # a call that fits several species equally is not "certain"; a poor absolute fit is discounted
            hit = [i for i in np.argsort(-conf) if conf[i] >= min_conf]
            end = t0 + len(seg) / sr
            for i in hit:
                rows.append(dict(start_s=t0, end_s=end, species=self._names[i], common_name=self._common(self._names[i]),
                                 confidence=float(conf[i]), detail=describe(vec) + " · spectral match"))
            if not hit:                                      # a real call that matches nothing is never silently dropped
                rows.append(dict(start_s=t0, end_s=end, species=UNIDENTIFIED, common_name="", confidence=0.0,
                                 detail=describe(vec) + " · no species profile matches"))
        return pd.DataFrame(rows) if rows else empty_detections()


class FeatureOnlyBackend:
    name = "Acoustic features only (no species reference available)"
    can_identify = False

    def predict(self, samples, sr, *, lat=None, lon=None, date=None, min_conf=0.25) -> pd.DataFrame:
        rows = []
        for t0, seg in split_windows(np.asarray(samples, dtype=np.float32), sr):
            vec, _ = event_features(seg, sr)
            if vec is not None:
                rows.append(dict(start_s=t0, end_s=t0 + len(seg) / sr, species=UNIDENTIFIED, common_name="", confidence=0.0,
                                 detail=describe(vec)))
        return pd.DataFrame(rows) if rows else empty_detections()


def _manifest_items(manifest_csv, per_species: int):
    m = pd.read_csv(manifest_csv)
    if "group" in m:
        m = m[m.group == "birds"]
    m = m[[Path(str(p)).exists() for p in m.local_path]]
    return [(r.local_path, r.scientific_name) for _, g in m.groupby("scientific_name") for r in g.head(per_species).itertuples()]


def matcher_from_manifest(manifest_csv, profiles_path=PROFILES_PATH, per_species: int = 12):
    """Load cached profiles, rebuilding them when the Step 1 manifest is newer. Raises BirdBackendError if impossible."""
    import json
    manifest_csv, profiles_path = Path(manifest_csv), Path(profiles_path)
    fresh = profiles_path.exists() and (not manifest_csv.exists() or profiles_path.stat().st_mtime >= manifest_csv.stat().st_mtime)
    if fresh:
        return AcousticMatcherBackend.load(profiles_path)
    if not manifest_csv.exists():
        raise BirdBackendError("no reference audio yet (data/dataset_manifest.csv not found)")
    items = _manifest_items(manifest_csv, per_species)
    if not items:
        raise BirdBackendError("the manifest lists no downloaded bird recordings")
    bundle = build_profiles(items)
    profiles_path.parent.mkdir(parents=True, exist_ok=True)
    profiles_path.write_text(json.dumps(bundle))
    return AcousticMatcherBackend(bundle)


# ----------------------------------------------------------------------------- selection
def get_backend(prefer: str = "auto", baseline_path=BASELINE_PATH, manifest_path=None, profiles_path=PROFILES_PATH):
    """Return (backend, status message). Never raises and never returns None: the worst case is FeatureOnlyBackend,
    which finds calls and measures them but does not guess species."""
    problems = []
    if prefer in ("auto", "birdnet"):
        try:
            b = BirdNETBackend()
            return b, f"Using {b.name}"
        except BirdBackendError as e:
            problems.append(str(e))
    if prefer in ("auto", "baseline"):
        try:
            b = BaselineBackend(baseline_path)
            return b, f"Using {b.name}"
        except BirdBackendError as e:
            problems.append(str(e))
        except Exception as e:
            problems.append(f"baseline model could not be loaded: {e}")
    if prefer in ("auto", "matcher"):
        try:
            manifest = Path(manifest_path) if manifest_path else Path(__file__).resolve().parent.parent / "data" / "dataset_manifest.csv"
            b = matcher_from_manifest(manifest, profiles_path)
            return b, f"Using {b.name} built from {len(b._names)} species of reference audio. Coarse: expert confirmation recommended."
        except BirdBackendError as e:
            problems.append(str(e))
        except Exception as e:
            problems.append(f"spectral profiles could not be built: {e}")
    b = FeatureOnlyBackend()
    return b, ("Species ID needs reference audio: run scripts/fetch_xenocanto.py (one command) or pip install birdnetlib. "
               "Until then every call is detected, measured and queued as 'Unidentified bird' for an expert. "
               + (" Details: " + " | ".join(problems) if problems else ""))
