#!/usr/bin/env python3
"""Train the offline bird baseline from the Step 1 download (data/dataset_manifest.csv).

    python scripts/train_bird_baseline.py [--background-dir path/to/rain_and_forest_noise]

Needs an MP3 decoder for Xeno-canto files: `pip install soundfile` (libsndfile >= 1.1) or `pip install librosa`.
Writes models/bird_baseline.joblib, which cws.bird.get_backend() picks up automatically when BirdNET is unavailable.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cws.bird import BASELINE_PATH, train_from_manifest  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(ROOT / "data" / "dataset_manifest.csv"))
    ap.add_argument("--out", default=str(BASELINE_PATH))
    ap.add_argument("--max-files-per-species", type=int, default=30)
    ap.add_argument("--background-dir", help="folder of real field noise (wav/mp3) with no target calls")
    a = ap.parse_args()
    info = train_from_manifest(a.manifest, a.out, a.max_files_per_species, a.background_dir)
    print(f"trained on {info['windows']} windows, {len(info['classes'])} species -> {info['path']}")
    for s in info["skipped"][:5]:
        print("skipped:", s)
