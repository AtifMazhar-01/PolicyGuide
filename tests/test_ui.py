import os
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path
import unittest
from streamlit.testing.v1 import AppTest


class UI(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"POLICYGUIDE_HOME": tmp}))
        self.enterContext(patch("config.GEMINI_API_KEY", ""))

    def test_navigation(self):
        a = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60
        ).run()
        if a.toggle[0].value:
            a.toggle[0].set_value(False).run()
        a.button[1].click().run()
        self.assertTrue(len(a.expander) > 0)
        a.radio[0].set_value("Compare two").run()
        a.button[1].click().run()
        self.assertEqual(len(a.subheader), 2)
        self.assertEqual(len(a.dataframe), 1)
        self.assertFalse(a.exception)
        a.radio[0].set_value("Library").run()
        self.assertEqual(len(a.subheader), 5)
        self.assertFalse(a.exception)

    def test_upload_and_search(self):
        a = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=90
        ).run()
        a.radio[0].set_value("Library").run()
        for name in ("One", "Two"):
            a.file_uploader[0].upload(
                name + ".txt",
                f"Policy name: {name}\nCataract treatment is covered up to INR 30000 per eye for cataract surgery.".encode(),
                "text/plain",
            )
        a.run()
        next(b for b in a.button if b.label == "Index selected files").click().run()
        self.assertFalse(a.exception)
        self.assertEqual(len(a.subheader), 7)
        a.radio[0].set_value("Search all").run()
        next(b for b in a.button if "cataract" in b.label).click().run()
        self.assertFalse(a.exception)
        for name in ("One", "Two"):
            self.assertTrue(any(h.value.startswith(name + " ·") for h in a.subheader))
