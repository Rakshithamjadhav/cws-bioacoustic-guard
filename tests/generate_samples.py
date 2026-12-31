#!/usr/bin/env python3
"""TEST AUDIO ONLY, not reachable from the app. Writes synthetic recordings to a folder plus samples_manifest.json: the three basic noise-gate demos, and
two realistic Western Ghats recordings (harmonics, natural contours, jitter) of four Indian species.

    python tests/generate_samples.py --out FOLDER

The recordings are SYNTHETIC (tones/sweeps over rain, wind, insect drone and rain-drop clicks). They exercise the
noise gate, bat feature extraction, time-expansion handling and the expert queue. They are not real animal sounds,
so BirdNET will not name a species in the bird file: use real Xeno-canto downloads (data/raw/) for that.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cws.synth import (DEMO_BIRD_FILES, make_bat_mix, make_bird_sample, make_ghats_bat_recording,  # noqa: E402
                       make_ghats_bird_chorus, make_te_recording)


def _write(path: Path, x: np.ndarray, header_sr: int):
    wavfile.write(path, header_sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))


def generate_all(out_dir) -> list:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = [
        dict(id="bat_mix_1x", file="bat_mix_192k_1x.wav", title="Bat mix, full-spectrum 192 kHz (1x)", mode="bat", time_expansion=1,
             header_sr=192_000, maker=make_bat_mix, expected_windows_kept=[1, 4, 7],
             description="40 s in rain. CF 80 kHz bout (6-9 s), FM 60->30 kHz bout (21-24 s), slow FM 38->28 kHz bout (36-39 s). "
                         "Expect 3 of 8 windows kept and CF to match Rhinolophus rouxii."),
        dict(id="bat_te_10x", file="bat_te_10x_192k_captured.wav", title="Bat recording, 10x time-expanded", mode="bat", time_expansion=10,
             header_sr=19_200, maker=make_te_recording, expected_windows_kept=[0, 1],
             description="Stored as a 19.2 kHz file; real content is 192 kHz. Set time expansion = 10 (the app does this for you). "
                         "With 1x the calls would appear at 8-9 kHz and be missed."),
        dict(id="bird_forest_noisy", file="bird_noisy_forest_32k.wav", title="Noisy forest with tonal bird-like songs (synthetic)", mode="bird",
             time_expansion=1, header_sr=32_000, maker=make_bird_sample, expected_windows_kept=[1, 5, 9],
             description="60 s of rain, wind, insect drone and rain-drop clicks with three synthetic song bouts. Tests the noise gate; "
                         "BirdNET will not recognise these tones as species."),
    ]
    manifest = []
    for s in specs:
        x = s["maker"]()
        _write(out / s["file"], x, s["header_sr"])
        manifest.append({k: v for k, v in s.items() if k != "maker"} | {"synthetic": True,
                         "effective_sr": s["header_sr"] * s["time_expansion"], "real_duration_s": round(len(x) / (s["header_sr"] * s["time_expansion"]), 1)})
    (out / "samples_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def generate_realistic(out_dir) -> list:
    """Two realistic recordings (appended to samples_manifest.json). The calls are stylised renditions built from qualitative
    descriptions of the species, NOT recordings of real animals: a species match on them shows the pipeline works end to end,
    not how accurate it is on real animals."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = [
        dict(id="ghats_bats", file="ghats_bats_192k.wav", title="Western Ghats bats: R. rouxii, P. ceylonicus, S. heathii (synthetic, realistic)",
             mode="bat", time_expansion=1, header_sr=192_000, maker=make_ghats_bat_recording,
             description="40 s, 192 kHz. Rhinolophus rouxii CF-FM pulses (3.8-6.4 s, straddling the 5 s window edge), Pipistrellus ceylonicus "
                         "FM-QCF sweeps (17-21 s) and Scotophilus heathii shallow FM-QCF (31-35 s), with harmonics and natural interval jitter. "
                         "Expect each to match its species with high confidence."),
        dict(id="ghats_birds", file=DEMO_BIRD_FILES[0], title="Western Ghats birds: Nilgiri laughingthrush duet, Black-and-orange flycatcher (synthetic, realistic)",
             mode="bird", time_expansion=1, header_sr=32_000, maker=make_ghats_bird_chorus,
             description="50 s, 32 kHz. Montecincla cachinnans antiphonal duets (6 s, 31 s) and Ficedula nigrorufa whistled phrases (14, 16, 24 and 42 s; "
                         "the 24 s one straddles a window edge). Identified by a demo template matcher that only runs on this file."),
    ]
    new = []
    for s in specs:
        x = s["maker"]()
        _write(out / s["file"], x, s["header_sr"])
        new.append({k: v for k, v in s.items() if k != "maker"} | {"synthetic": True, "effective_sr": s["header_sr"],
                   "real_duration_s": round(len(x) / s["header_sr"], 1)})
    mp = out / "samples_manifest.json"
    have = json.loads(mp.read_text()) if mp.exists() else []
    ids = {m["id"] for m in new}
    mp.write_text(json.dumps([m for m in have if m["id"] not in ids] + new, indent=2))
    return new


def generate_everything(out_dir) -> list:
    return generate_all(out_dir) + generate_realistic(out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data" / "samples"))
    for m in generate_everything(ap.parse_args().out):
        print(f"wrote {m['file']}: {m['title']}")
