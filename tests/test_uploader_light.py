"""File-uploader dropzone is never black in Field Logbook Light; dark modes are left as they were."""
import sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cws import theme


class UploaderLight(unittest.TestCase):
    def test_light_dropzone_and_button_tokens(self):
        css = theme.build_css(theme.LOGBOOK_LIGHT)
        self.assertIn("stFileUploaderDropzone", css)
        for tok in ("#F8FAFC", "1.5px dashed #2E6F65", "#334155", "#0F172A", "#FFFFFF", "#1E293B", "1px solid #2E6F65", "#E6F2EF"):
            self.assertIn(tok, css)

    def test_dark_modes_carry_no_uploader_rules(self):
        for m in (theme.ADAPTIVE, theme.STATION_DARK):
            self.assertNotIn("stFileUploaderDropzone", theme.build_css(m))


if __name__ == "__main__":
    unittest.main()
