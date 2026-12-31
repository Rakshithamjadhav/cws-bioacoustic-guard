"""Synthetic forest recordings for testing and demos (no real data needed)."""
import numpy as np
from scipy import signal


def _place(x, sr, t0, p):
    i = int(t0 * sr)
    if i + len(p) <= len(x):
        x[i:i + len(p)] += p.astype(x.dtype)


def add_cf_pulse(x, sr, t0, f0, dur_s, amp):
    n = int(dur_s * sr); t = np.arange(n) / sr
    _place(x, sr, t0, amp * np.sin(2 * np.pi * f0 * t) * signal.windows.tukey(n, 0.25))


def add_fm_pulse(x, sr, t0, f_start, f_end, dur_s, amp):
    n = int(dur_s * sr); t = np.arange(n) / sr
    p = signal.chirp(t, f0=f_start, t1=dur_s, f1=f_end, method="linear")
    _place(x, sr, t0, amp * p * signal.windows.tukey(n, 0.25))


def add_bird_note(x, sr, t0, f0=4000.0, dur_s=0.25, amp=0.2, vibrato_hz=30.0, depth_hz=300.0):
    n = int(dur_s * sr); t = np.arange(n) / sr
    phase = 2 * np.pi * (f0 * t + depth_hz / (2 * np.pi * vibrato_hz) * (1 - np.cos(2 * np.pi * vibrato_hz * t)))
    _place(x, sr, t0, amp * np.sin(phase) * signal.windows.tukey(n, 0.3))


def forest_noise(duration_s, sr, rng, rain=0.02, wind=0.05, drone_hz=None, drone_amp=0.03, drops_per_s=0.0, drop_amp=0.0):
    """Stationary background: broadband rain + low-frequency wind (+ optional cicada-like drone)."""
    n = int(duration_s * sr)
    x = rain * rng.standard_normal(n).astype(np.float32)
    sos = signal.butter(2, 150 / (sr / 2), output="sos")
    x += wind * signal.sosfilt(sos, rng.standard_normal(n)).astype(np.float32) * 5
    if drops_per_s > 0:          # broadband rain-drop clicks (~0.3 ms), random times
        for t0 in rng.uniform(0, duration_s - 0.01, int(drops_per_s * duration_s)):
            m = int(0.0003 * sr)
            _place(x, sr, t0, drop_amp * rng.standard_normal(m) * np.hanning(m))
    if drone_hz:
        t = np.arange(n) / sr
        x += drone_amp * np.sin(2 * np.pi * drone_hz * t) * (1 + 0.5 * np.sin(2 * np.pi * 100 * t))
    return x.astype(np.float32)


def make_bat_recording(duration_s=60.0, sr=192_000, seed=0):
    """CF bat (80 kHz) passes at 12-17 s, FM bat (60->30 kHz) at 31-36 s. Rain throughout."""
    rng = np.random.default_rng(seed)
    x = forest_noise(duration_s, sr, rng, rain=0.01, wind=0.02)
    truth = []
    for t0 in np.arange(12.0, 17.0, 0.09):
        add_cf_pulse(x, sr, t0, 80_000, 0.025, 0.08)
    truth.append(dict(kind="CF", fmaxe_khz=80.0, duration_ms=25.0, ipi_ms=90.0, span=(12.0, 17.0)))
    for t0 in np.arange(31.0, 36.0, 0.10):
        add_fm_pulse(x, sr, t0, 60_000, 30_000, 0.004, 0.10)
    truth.append(dict(kind="FM", start_khz=60.0, end_khz=30.0, duration_ms=4.0, ipi_ms=100.0, span=(31.0, 36.0)))
    return x.astype(np.float32), truth


def make_bird_recording(duration_s=60.0, sr=32_000, seed=0):
    """Two bird bouts (7-9 s and 41-43 s) over rain, wind and a continuous 3.8 kHz insect drone."""
    rng = np.random.default_rng(seed)
    x = forest_noise(duration_s, sr, rng, rain=0.02, wind=0.05, drone_hz=3800)
    for t0 in (7.0, 8.2, 41.0, 42.4):
        add_bird_note(x, sr, t0, f0=4300, dur_s=0.35, amp=0.25)
    return x.astype(np.float32)


def _bout(x, sr, start, stop, ipi_s, fn):
    for t0 in np.arange(start, stop, ipi_s):
        fn(x, sr, t0)


def make_bat_mix(duration_s=40.0, sr=192_000, seed=11):
    """Three bat 'species' in rain with clicks: CF 80 kHz (6-9 s), FM 60->30 kHz (21-24 s), slow FM 38->28 kHz (36-39 s)."""
    x = forest_noise(duration_s, sr, np.random.default_rng(seed), rain=0.01, wind=0.02, drops_per_s=4, drop_amp=0.1)
    _bout(x, sr, 6, 9, 0.09, lambda x, sr, t: add_cf_pulse(x, sr, t, 80_000, 0.025, 0.05))
    _bout(x, sr, 21, 24, 0.10, lambda x, sr, t: add_fm_pulse(x, sr, t, 60_000, 30_000, 0.004, 0.06))
    _bout(x, sr, 36, 39, 0.12, lambda x, sr, t: add_fm_pulse(x, sr, t, 38_000, 28_000, 0.008, 0.06))
    return x.astype(np.float32)


def make_te_recording(real_duration_s=15.0, sr=192_000, seed=12):
    """What a 10x time-expansion detector stores: samples captured at 192 kHz, written with a 19.2 kHz header."""
    x = forest_noise(real_duration_s, sr, np.random.default_rng(seed), rain=0.01, wind=0.02, drops_per_s=3, drop_amp=0.1)
    _bout(x, sr, 1.0, 3.5, 0.09, lambda x, sr, t: add_cf_pulse(x, sr, t, 85_000, 0.022, 0.05))
    _bout(x, sr, 7.0, 9.5, 0.10, lambda x, sr, t: add_fm_pulse(x, sr, t, 55_000, 32_000, 0.004, 0.06))
    return x.astype(np.float32)


def make_bird_sample(duration_s=60.0, sr=32_000, seed=13):
    """Rain + wind + insect drone with three tonal song bouts (synthetic tones: NOT real species songs)."""
    x = forest_noise(duration_s, sr, np.random.default_rng(seed), rain=0.02, wind=0.05, drone_hz=3800, drops_per_s=3, drop_amp=0.2)
    for t0 in (7.0, 8.2, 9.1):
        add_bird_note(x, sr, t0, f0=4300, dur_s=0.35, amp=0.25)
    for t0 in (27.0, 27.6, 28.2, 28.8):
        add_bird_note(x, sr, t0, f0=6200, dur_s=0.2, amp=0.2, vibrato_hz=40, depth_hz=600)
    for t0 in (46.0, 47.5):
        add_bird_note(x, sr, t0, f0=2600, dur_s=0.6, amp=0.25, vibrato_hz=6, depth_hz=150)
    return x.astype(np.float32)


# ============================================================================= realistic Ghats samples
# Stylised renditions of four Indian species, built from published QUALITATIVE descriptions of their calls (pitch range,
# contour shape, harmonics). They are not transcriptions of real recordings, so a species match on them shows the pipeline
# works end to end, NOT how accurate it is on real animals.
DEMO_BIRD_FILES = ("ghats_birds_32k.wav",)       # the only files the built-in demo matcher is ever applied to
DEMO_BIRD_SPECIES = ("Montecincla cachinnans", "Ficedula nigrorufa")


def contour(points, n):
    """Smooth frequency track through (fraction_of_duration, Hz) points, sampled at n points (cosine easing)."""
    pts = sorted(points)
    u = np.linspace(0, 1, n)
    out = np.empty(n)
    for i, ui in enumerate(u):
        for (u0, f0), (u1, f1) in zip(pts[:-1], pts[1:]):
            if ui <= u1 or (u1, f1) == pts[-1]:
                w = 0.5 - 0.5 * np.cos(np.pi * np.clip((ui - u0) / max(u1 - u0, 1e-9), 0, 1))
                out[i] = f0 + (f1 - f0) * w
                break
    return out


def add_tracked_call(x, sr, t0, points, dur_s, amp, harmonics=(1.0,), rng=None, jitter=0.01, am_hz=0.0, attack=0.12, release=0.25):
    """One call following a frequency contour, with harmonic overtones (relative amplitudes), small random frequency
    jitter, optional amplitude modulation and a natural attack/decay envelope. Harmonics above 0.45 * sr are dropped."""
    rng = rng or np.random.default_rng(0)
    n = int(dur_s * sr)
    if n < 8:
        return
    t = np.arange(n) / sr
    f = contour(points, n) * (1 + jitter * rng.standard_normal() + 0.3 * jitter * np.cumsum(rng.standard_normal(n)) / np.sqrt(n))
    phase = 2 * np.pi * np.cumsum(f) / sr
    env = np.ones(n)
    a, r = max(2, int(attack * n)), max(2, int(release * n))
    env[:a] = np.sin(0.5 * np.pi * np.arange(a) / a) ** 2
    env[-r:] = np.cos(0.5 * np.pi * np.arange(r) / r) ** 2
    if am_hz:
        env = env * (1 - 0.25 + 0.25 * np.sin(2 * np.pi * am_hz * t + rng.uniform(0, 6.28)))
    y = np.zeros(n)
    for k, h in enumerate(harmonics, start=1):
        if f.max() * k < 0.45 * sr:
            y += h * np.sin(k * phase + rng.uniform(0, 6.28))
    _place(x, sr, t0, amp * env * y / max(sum(harmonics), 1e-9))


# ---- birds ------------------------------------------------------------------
def montecincla_duet(x, sr, t0, rng, amp=0.30):
    """Nilgiri laughingthrush (Montecincla cachinnans): loud antiphonal duet. A lower bird gives rapid downslurred
    notes (about 3.4 -> 2.4 kHz) and its partner answers on a higher, shorter pattern (about 4.1 -> 3.0 kHz)."""
    t = t0
    for _ in range(4):                                         # bird A
        add_tracked_call(x, sr, t, [(0, 3400), (0.35, 3300), (1, 2400)], 0.15, amp, (1.0, 0.55, 0.2), rng, am_hz=22)
        t += 0.21
    t += 0.12
    for _ in range(3):                                         # bird B answers
        add_tracked_call(x, sr, t, [(0, 4100), (0.3, 4000), (1, 3000)], 0.12, amp * 0.85, (1.0, 0.5, 0.15), rng, am_hz=26)
        t += 0.17
    return t


def ficedula_phrase(x, sr, t0, rng, amp=0.22):
    """Black-and-orange flycatcher (Ficedula nigrorufa): thin, high whistled phrase: a rising whistle, two short level
    notes, then a long descending whistle (about 5.2 -> 6.7 kHz, 6.5 kHz x2, 6.9 -> 5.0 kHz), weak second harmonic."""
    add_tracked_call(x, sr, t0, [(0, 5200), (0.5, 6000), (1, 6700)], 0.32, amp, (1.0, 0.12), rng)
    for dt in (0.42, 0.56):
        add_tracked_call(x, sr, t0 + dt, [(0, 6500), (1, 6450)], 0.08, amp * 0.9, (1.0, 0.1), rng)
    add_tracked_call(x, sr, t0 + 0.72, [(0, 6900), (0.4, 6500), (1, 5000)], 0.42, amp, (1.0, 0.15), rng, release=0.4)
    return t0 + 1.14


def make_ghats_bird_chorus(duration_s=50.0, sr=32_000, seed=21):
    """Nilgiri laughingthrush duets (6-10 s and 31-35 s) and flycatcher phrases (14-17 s, and 23.9 s which straddles the
    25 s window edge on purpose) over light rain, wind and a faint insect drone."""
    rng = np.random.default_rng(seed)
    x = forest_noise(duration_s, sr, rng, rain=0.012, wind=0.03, drone_hz=3300, drone_amp=0.01)
    for t0 in (6.2, 31.4):
        montecincla_duet(x, sr, t0, rng)
    for t0 in (14.0, 15.8, 23.9, 42.0):
        ficedula_phrase(x, sr, t0, rng)
    return x.astype(np.float32)


def species_reference(species: str, seed: int, sr=32_000, duration_s=30.0):
    """A clean 30 s reference rendition for the demo matcher (several calls, light noise, per-call jitter)."""
    rng = np.random.default_rng(seed)
    x = forest_noise(duration_s, sr, rng, rain=0.008, wind=0.02)
    fn = montecincla_duet if species == "Montecincla cachinnans" else ficedula_phrase
    for t0 in np.arange(2.0, duration_s - 5, 6.5):
        fn(x, sr, t0 + rng.uniform(0, 1.5), rng, amp=rng.uniform(0.2, 0.32))
    return x.astype(np.float32), sr


# ---- bats -------------------------------------------------------------------
def rhinolophus_cf_fm(x, sr, t0, rng, f_cf=80_000, amp=0.07):
    """Rufous horseshoe bat (Rhinolophus rouxii): CF-FM pulse. Brief upsweep into a long constant-frequency stretch near
    80 kHz, then a terminal downward FM sweep."""
    cf = f_cf * (1 + 0.004 * rng.standard_normal())
    add_tracked_call(x, sr, t0, [(0, cf - 6000), (0.08, cf), (0.88, cf), (1, cf - 9000)], 0.024, amp, (1.0,), rng, jitter=0.0005, attack=0.1, release=0.1)


def pipistrellus_fm_qcf(x, sr, t0, rng, amp=0.08):
    """Kelaart's pipistrelle (Pipistrellus ceylonicus): FM-QCF. A fast downward sweep (about 60 -> 45 kHz) that flattens
    into a quasi-constant tail near 43 kHz, with a second harmonic."""
    add_tracked_call(x, sr, t0, [(0, 60_000), (0.45, 47_000), (0.6, 44_000), (1, 43_000)], 0.0075, amp, (1.0, 0.22), rng, jitter=0.004, attack=0.1, release=0.2)


def scotophilus_qcf(x, sr, t0, rng, amp=0.08):
    """Greater Asiatic yellow house bat (Scotophilus heathii): longer, shallow FM-QCF (about 36 -> 29.5 kHz over ~11 ms)."""
    add_tracked_call(x, sr, t0, [(0, 36_000), (0.5, 31_500), (1, 29_500)], 0.011, amp, (1.0, 0.18), rng, jitter=0.004, attack=0.1, release=0.2)


def _train(x, sr, start, stop, ipi_s, fn, rng, ipi_jitter=0.03):
    t = start
    while t < stop:
        fn(x, sr, t, rng)
        t += ipi_s * (1 + ipi_jitter * rng.standard_normal())


def make_ghats_bat_recording(duration_s=40.0, sr=192_000, seed=22):
    """Rhinolophus rouxii (3.8-6.4 s: the train straddles the 5 s window edge), Pipistrellus ceylonicus (17-21 s) and
    Scotophilus heathii (31-35 s), each with natural 3% inter-pulse-interval jitter, in rain with a few drop clicks."""
    rng = np.random.default_rng(seed)
    x = forest_noise(duration_s, sr, rng, rain=0.008, wind=0.015, drops_per_s=2, drop_amp=0.05)
    _train(x, sr, 3.8, 6.4, 0.090, rhinolophus_cf_fm, rng)
    _train(x, sr, 17.0, 21.0, 0.100, pipistrellus_fm_qcf, rng)
    _train(x, sr, 31.0, 35.0, 0.120, scotophilus_qcf, rng)
    return x.astype(np.float32)


class DemoBirdMatcher:
    """Template matcher for the two synthetic demo birds ONLY. Built from renditions made by cws.synth, so it can name
    those and nothing else; run_pipeline applies it only to files in DEMO_BIRD_FILES."""
    @staticmethod
    def build():
        from .bird import AcousticMatcherBackend, build_profiles
        items = [((sp, s), sp) for sp in DEMO_BIRD_SPECIES for s in range(6)]
        bundle = build_profiles(items, loader=lambda key: species_reference(key[0], seed=100 + key[1]))
        be = AcousticMatcherBackend(bundle)
        be.name = "Demo template matcher (synthetic demo recordings only)"
        return be
