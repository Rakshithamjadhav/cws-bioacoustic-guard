"""Watchdog robustness: no 'No objects to concatenate', one bad file never aborts the batch, live progress, analyzer loaded once."""
import io, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from cws import autonomous as A
from cws import bird
from cws.audio_io import load_audio
from cws.pipeline import run_pipeline
from cws.queue_store import QueueStore
import test_app_smoke as _T
from test_app_smoke import run_app

STN = A.Station("REC-A", 11.4, 76.7)


def write_wav(path, x, sr):
    wavfile.write(str(path), sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))


class Concat(unittest.TestCase):
    def test_empty_lists_give_empty_frames_with_columns(self):
        for dfs in ([], None, [pd.DataFrame()], [pd.DataFrame(), None]):
            out = A.concat_or_empty(dfs, ["a", "b"])
            self.assertEqual(list(out.columns), ["a", "b"])
            self.assertEqual(len(out), 0)

    def test_non_empty_frames_are_joined(self):
        out = A.concat_or_empty([pd.DataFrame({"a": [1]}), pd.DataFrame(), pd.DataFrame({"a": [2]})], ["a"])
        self.assertEqual(list(out.a), [1, 2])


class Batch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(3)
        write_wav(cls.tmp / "silent.wav", np.zeros(32_000 * 6), 32_000)                         # a silent file
        write_wav(cls.tmp / "noise.wav", 0.01 * rng.standard_normal(32_000 * 8), 32_000)       # nothing but noise
        (cls.tmp / "broken.wav").write_bytes(b"RIFF this is not audio")                          # unreadable
        cls.items = [dict(name=n, te=1, station=STN, loader=(lambda n=n: load_audio(cls.tmp / n)))
                     for n in ("broken.wav", "silent.wav", "noise.wav")]

    def run_it(self, items, **kw):
        return A.run_watchdog(items, QueueStore(Path(tempfile.mkdtemp())), run_pipeline, **kw)

    def test_nothing_published_does_not_raise_and_other_files_still_run(self):
        calls = []
        rep = self.run_it(self.items, progress=lambda i, n, name: calls.append((i, n, name)))
        self.assertEqual(len(rep.published), 0)
        self.assertEqual(len(rep.quarantined), 0)
        self.assertIn("clip_id", rep.published.columns)
        self.assertEqual(len(rep.errors), 1)
        self.assertIn("broken.wav", rep.errors[0])
        self.assertEqual({r["name"] for r in rep.recordings}, {"silent.wav", "noise.wav"})
        self.assertTrue(rep.csv_bytes.startswith(b"clip_id"))

    def test_progress_called_live_once_per_file_in_order(self):
        calls = []
        self.run_it(self.items, progress=lambda i, n, name: calls.append((i, n, name)))
        self.assertEqual(calls, [(0, 3, "broken.wav"), (1, 3, "silent.wav"), (2, 3, "noise.wav")])

    def test_a_crashing_progress_callback_never_stops_the_batch(self):
        def boom(*a):
            raise RuntimeError("ui gone")
        rep = self.run_it(self.items, progress=boom)
        self.assertEqual(len(rep.recordings), 2)

    def test_a_pipeline_crash_on_one_file_is_logged_and_skipped(self):
        def flaky(audio, name, *a, **k):
            if name == "silent.wav":
                raise MemoryError("boom")
            return run_pipeline(audio, name, *a, **k)
        with self.assertLogs("cws.autonomous", level="WARNING"):
            rep = A.run_watchdog(self.items[1:], QueueStore(Path(tempfile.mkdtemp())), flaky)
        self.assertEqual([r["name"] for r in rep.recordings], ["noise.wav"])
        self.assertTrue(any("silent.wav" in e for e in rep.errors))

    def test_storage_failure_for_one_file_does_not_abort_others(self):
        class Store(QueueStore):
            def ingest(self, *a, **k):
                raise OSError("disk full")
        from generate_samples import generate_everything
        generate_everything(self.tmp / "samples")
        its = [dict(name=n, te=1, station=STN, loader=(lambda n=n: load_audio(self.tmp / "samples" / n)))
               for n in ("ghats_bats_192k.wav", "ghats_birds_32k.wav")]
        rep = A.run_watchdog(its, Store(Path(tempfile.mkdtemp())), run_pipeline)
        self.assertTrue(any("could not store" in e for e in rep.errors))
        self.assertEqual(len(rep.recordings), 2)


class AnalyzerOnce(unittest.TestCase):
    def test_one_analyzer_serves_every_backend_and_file(self):
        made = []

        class A_:
            def __init__(self):
                made.append(1)
        self.assertIs(bird.shared_analyzer(A_), bird.shared_analyzer(A_))
        self.assertEqual(len(made), 1)

    def test_app_loads_the_classifier_once_per_batch(self):
        src = (ROOT / "app.py").read_text()
        self.assertIn("@st.cache_resource(show_spinner=\"Loading bird classifier", src)      # the backend (and its Analyzer) is built once
        panel = src[src.index("def autonomous_panel"):src.index("def auto_results")]
        self.assertEqual(panel.count("load_bird_backend()"), 1)                               # once per batch, never inside the file loop


class ProgressInApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _T.AppSmoke.setUpClass.__func__(_T.AppSmoke)

    def test_progress_bar_text_names_file_and_position(self):
        st = run_app(press=["Scan entire data/raw folder"])
        self.assertFalse(st.error.called)
        self.assertTrue(st.progress.called)
        bar = st.progress.return_value
        texts = [c.kwargs.get("text", "") for c in bar.progress.call_args_list]
        self.assertTrue(any(t.startswith("Processing file 1 of ") and ": " in t and t.endswith("...") for t in texts), texts)


if __name__ == "__main__":
    unittest.main()
