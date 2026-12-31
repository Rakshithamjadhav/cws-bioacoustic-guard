"""Loaded first by `python -m unittest discover`: sends every temporary folder of the suite to one place that is deleted at the end.
(Each full run writes several GB of test audio, which used to stay in the system's temp folder.)"""
import atexit, shutil, tempfile, unittest

_DIR = tempfile.mkdtemp(prefix="cws_tests_")
tempfile.tempdir = _DIR
atexit.register(shutil.rmtree, _DIR, ignore_errors=True)


class TempDir(unittest.TestCase):
    def test_suite_uses_its_own_temporary_folder(self):
        self.assertTrue(tempfile.mkdtemp().startswith(_DIR))
