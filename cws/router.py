"""Automatic acoustic domain router: Bird (Avian), Bat (Ultrasonic) or Dual, decided from the audio itself (no mode switch).

Evidence (computed on at most ~30 s sampled from the start, middle and end of the file, at the EFFECTIVE sample rate, i.e. after any
time-expansion factor):
  * ultrasonic: the sample rate can hold ultrasound (>= 96 kHz) AND the bat pulse detector (cws.bat.analyze_bat_audio, which rejects rain-drop
    clicks) finds >= MIN_PULSES pulses, or, failing that, most of the energy above 10 kHz sits above 18 kHz;
  * avian: tonal events in the 1-12 kHz band (a spectral peak standing >= TONAL_DB above the band median in >= MIN_TONAL_FRAMES frames).
Rules: sr < 96 kHz -> Bird. sr >= 96 kHz -> Bat, plus Bird when avian events are also present (Dual). A file that shows neither kind of
evidence is tagged by its sample rate alone. Limits: a time-expanded recording whose factor is not given looks like a low-rate file and is
tagged Bird; an audible bat (e.g. Otomops, 14-17 kHz) recorded at 48 kHz is also tagged Bird. Both are why the factor is a setting.
"""
from dataclasses import dataclass

import numpy as np
from scipy.signal import spectrogram

from .bat import analyze_bat_audio

BAT_SR_MIN = 96_000
MIN_PULSES = 5
ULTRA_HZ = 18_000.0
BIRD_BAND = (1_000.0, 12_000.0)
TONAL_DB = 18.0
MIN_TONAL_FRAMES = 12
SAMPLE_S = 10.0

BIRD, BAT, DUAL = "Bird (Avian)", "Bat (Ultrasonic)", "Dual Avian + Ultrasonic"
ENGINES = {BIRD: ("bird",), BAT: ("bat",), DUAL: ("bat", "bird")}


@dataclass
class Route:
    domain: str
    engines: tuple
    sr: int
    pulses: int
    ultra_share: float
    tonal_frames: int
    why: str

    @property
    def badge(self) -> str:
        return f"Auto-Detected Domain: {self.domain}"


def _segments(x, sr):
    n, k = len(x), int(SAMPLE_S * sr)
    if n <= 3 * k:
        return [x]
    return [x[:k], x[(n - k) // 2:(n + k) // 2], x[-k:]]


def _tonal_frames(seg, sr) -> int:
    f, _, S = spectrogram(seg, fs=sr, nperseg=2048 if sr <= 48_000 else 4096, noverlap=0, mode="psd")
    b = (f >= BIRD_BAND[0]) & (f <= BIRD_BAND[1])
    if not b.any() or S.shape[1] == 0:
        return 0
    P = 10 * np.log10(S[b] + 1e-20)
    return int(((P.max(axis=0) - np.median(P, axis=0)) >= TONAL_DB).sum())


def _ultra_share(seg, sr) -> float:
    f, _, S = spectrogram(seg, fs=sr, nperseg=4096, noverlap=0, mode="psd")
    hi, tot = S[f >= ULTRA_HZ].sum(), S[f >= 10_000.0].sum()
    return float(hi / tot) if tot > 0 else 0.0


def route(samples, sr: int) -> Route:
    """Decide the acoustic domain of one recording (samples: mono float array at the effective rate `sr`)."""
    x = np.asarray(samples, dtype=np.float32)
    segs = _segments(x, sr)
    tonal = sum(_tonal_frames(s, sr) for s in segs) if len(x) else 0
    bird_ev = tonal >= MIN_TONAL_FRAMES
    if sr < BAT_SR_MIN:
        return Route(BIRD, ENGINES[BIRD], sr, 0, 0.0, tonal, f"{sr / 1000:.1f} kHz cannot hold ultrasound, so it is treated as an avian recording")
    pulses = sum(len(analyze_bat_audio(s, sr)) for s in segs)
    share = float(np.mean([_ultra_share(s, sr) for s in segs])) if len(x) else 0.0
    bat_ev = pulses >= MIN_PULSES or share > 0.5
    if bat_ev and bird_ev:
        return Route(DUAL, ENGINES[DUAL], sr, pulses, share, tonal, f"{pulses} ultrasonic pulses and avian tonal events in 1-12 kHz")
    if bat_ev:
        return Route(BAT, ENGINES[BAT], sr, pulses, share, tonal, f"{pulses} ultrasonic pulses; ultrasonic energy share {share:.0%}")
    if bird_ev:
        return Route(BIRD, ENGINES[BIRD], sr, pulses, share, tonal, f"avian tonal events in 1-12 kHz, no ultrasonic pulses (rate {sr / 1000:.0f} kHz)")
    return Route(BAT, ENGINES[BAT], sr, pulses, share, tonal, f"no clear events; rate {sr / 1000:.0f} kHz can hold ultrasound")
