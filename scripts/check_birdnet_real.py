"""Run the REAL BirdNET model on your own recordings, with and without the 350 Hz - 11 kHz band-pass, and print what the gate's L2 rule passes.
Usage: python scripts/check_birdnet_real.py FILE [FILE ...] [--lat 11.403 --lon 76.695 --date 2026-03-15]
There are no labels here: listen to the clips to decide which list is right."""
import argparse, contextlib, io, sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cws import accuracy, autonomous as A, bird
from cws.audio_io import load_audio

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--lat", type=float, default=accuracy.DEFAULT_LAT)
    ap.add_argument("--lon", type=float, default=accuracy.DEFAULT_LON)
    ap.add_argument("--date", type=date.fromisoformat, default=accuracy.DEFAULT_DATE)
    a = ap.parse_args()
    with contextlib.redirect_stdout(io.StringIO()):
        be = bird.BirdNETBackend()
    for f in a.files:
        au = load_audio(Path(f))
        for hp in (False, True):
            with contextlib.redirect_stdout(io.StringIO()):
                d = be.predict(au.samples, au.sr, lat=a.lat, lon=a.lon, date=a.date, min_conf=A.BIRD_FLOOR, bandpass=hp)
            m = bird.merge_detections(d)
            if len(m):
                m = m[((m.n_windows >= A.BIRD_MIN_WINDOWS) & (m.max_confidence >= A.BIRD_CONF)) | (m.max_confidence >= A.BIRD_PEAK_CONF)]
            print(f"\n{f} | band-pass {'on' if hp else 'off'} | {len(d)} candidate windows, {len(m)} events pass L2")
            if len(m):
                print(m[["start_s", "end_s", "species", "common_name", "max_confidence", "mean_top3_confidence", "n_windows"]].round(2).to_string(index=False))
