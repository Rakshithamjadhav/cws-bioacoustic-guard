"""Measure the reference benchmark and store it as the result shipped with the app (config/benchmark_result.json).
Run this after changing any file listed in cws.autonomous.code_fingerprint; a test fails while the stored result is out of date."""
import sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cws import autonomous as A
from cws.pipeline import run_pipeline

if __name__ == "__main__":
    b = A.run_benchmark(tempfile.mkdtemp(), run_pipeline, force=True)
    A.save_benchmark(b, A.BENCH_SHIPPED)
    print(f"{b.n_correct}/{b.n_clips} correct, {b.controls_published} published from {b.n_controls} noise controls -> {A.BENCH_SHIPPED}")
