"""CWS bioacoustics prototype: noise gating, bat call features, expert triage, GIS checks."""
from .audio_io import Audio, load_wav, load_audio, suggest_mode, to_wav_bytes
from .preprocess import gate_recording, bandpass, AudioConfigError
from .bird import get_backend, BirdBackendError
from .bat import analyze_bat_audio, match_species, load_reference
from .triage import TriageConfig, triage
from .species import iucn_status, priority_species, resolve
from .queue_store import QueueStore
from .gis import range_check, range_level, Detection, haversine_m, assess_movement, find_movement_pairs, render_leaflet_html

__all__ = [
    "range_check", "range_level",
    "get_backend", "BirdBackendError",
    "AudioConfigError", "load_audio", "to_wav_bytes", "iucn_status", "priority_species", "resolve", "QueueStore",
    "Audio", "load_wav", "suggest_mode", "gate_recording", "bandpass",
    "analyze_bat_audio", "match_species", "load_reference",
    "TriageConfig", "triage",
    "Detection", "haversine_m", "assess_movement", "find_movement_pairs", "render_leaflet_html",
]
