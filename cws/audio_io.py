"""WAV loading with time-expansion awareness.

Key idea: everything downstream works in the *true* domain. A file recorded at
`file_sr` and time-expanded by factor TE is treated as if sampled at
`file_sr * TE`, so frequencies (kHz) and durations (ms) come out as the real
animal values without any special-casing later.
"""
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile


@dataclass
class Audio:
    samples: np.ndarray          # mono float32 in [-1, 1]
    file_sr: int                 # sample rate stored in the file header
    time_expansion: int = 1      # 1 = full-spectrum; 10 = 10x time-expanded

    @property
    def sr(self) -> int:
        """Effective (true) sample rate."""
        return int(self.file_sr * self.time_expansion)

    @property
    def duration_s(self) -> float:
        """Real-world duration in seconds."""
        return len(self.samples) / self.sr


def _to_float32(x: np.ndarray) -> np.ndarray:
    if x.dtype == np.uint8:
        return ((x.astype(np.float32) - 128.0) / 128.0)
    if np.issubdtype(x.dtype, np.integer):
        return x.astype(np.float32) / float(np.iinfo(x.dtype).max + 1)
    return x.astype(np.float32)


def load_wav(path, time_expansion: int = 1) -> Audio:
    """Load a WAV file (any channel count -> mono). Set time_expansion=10 for TE recordings."""
    if time_expansion < 1:
        raise ValueError("time_expansion must be >= 1")
    sr, data = wavfile.read(str(Path(path)))
    data = _to_float32(data)
    if data.ndim == 2:
        data = data.mean(axis=1)
    return Audio(samples=data, file_sr=int(sr), time_expansion=int(time_expansion))


def suggest_mode(sr: int):
    """Suggest 'bat' or 'bird' from the effective sample rate, with a human-readable note.

    This is only a hint: audible bats (e.g. Otomops wroughtoni, 14-17 kHz) can be
    recorded at 48 kHz, so the user's explicit choice always wins.
    """
    if sr >= 96_000:
        return "bat", f"Effective rate {sr/1000:.0f} kHz can hold ultrasound (up to {sr/2000:.0f} kHz): bat mode suggested."
    if sr <= 48_000:
        return "bird", (f"Effective rate {sr/1000:.1f} kHz only covers up to {sr/2000:.1f} kHz: bird mode suggested. "
                        "Ultrasonic bat calls would be invisible. If this is time-expanded, set the expansion factor.")
    return "bird", f"Effective rate {sr/1000:.0f} kHz is ambiguous: please choose the mode explicitly."


def load_audio(src, time_expansion: int = 1) -> Audio:
    """Load WAV (scipy) or, when that fails, MP3/FLAC/OGG via soundfile or librosa if installed.

    `src` may be a path or a file-like object (e.g. a Streamlit upload).
    Xeno-canto downloads are usually MP3, so decoding them needs `pip install soundfile` (libsndfile >= 1.1)
    or librosa.
    """
    if time_expansion < 1:
        raise ValueError("time_expansion must be >= 1")
    raw = src.read() if hasattr(src, "read") else None
    errors = []
    try:
        sr, data = wavfile.read(io.BytesIO(raw) if raw is not None else str(src))
        return _finish(_to_float32(data), sr, time_expansion)
    except Exception as e:                      # not a plain WAV: try the optional decoders
        errors.append(f"scipy: {e}")
    try:
        import soundfile as sf
        data, sr = sf.read(io.BytesIO(raw) if raw is not None else str(src), dtype="float32", always_2d=False)
        return _finish(data, sr, time_expansion)
    except Exception as e:
        errors.append(f"soundfile: {e}")
    if raw is None:
        try:
            import librosa
            data, sr = librosa.load(str(src), sr=None, mono=True, res_type="soxr_hq")   # sr=None keeps the file's own rate (no resampling happens); soxr_hq is pinned for any future resample
            return _finish(data.astype(np.float32), sr, time_expansion)
        except Exception as e:
            errors.append(f"librosa: {e}")
    raise ValueError("Could not decode audio. For MP3/FLAC install soundfile or librosa. Details: " + " | ".join(errors))


def _finish(data, sr, time_expansion) -> Audio:
    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    return Audio(samples=data, file_sr=int(sr), time_expansion=int(time_expansion))


def audible_factor(sr: int) -> int:
    """Ultrasound is inaudible; play such clips 10x slower (i.e. time-expanded) so a human can hear them."""
    return 10 if sr >= 96_000 else 1


def to_wav_bytes(samples: np.ndarray, sr: int, slow_factor: int = 1, peak: float = 0.9) -> bytes:
    """16-bit WAV bytes for st.audio. slow_factor=10 writes the header at sr/10 (time-expanded playback)."""
    x = np.asarray(samples, dtype=np.float32)
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    if m > 0:
        x = x * (peak / m)
    buf = io.BytesIO()
    wavfile.write(buf, max(1, int(sr // slow_factor)), (np.clip(x, -1, 1) * 32767).astype(np.int16))
    return buf.getvalue()
