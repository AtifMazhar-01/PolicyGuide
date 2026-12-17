import unittest
from io import BytesIO
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from zipfile import ZipFile
from pypdf import PdfWriter, PdfReader
import config
from src.indexing import catalog
from src.library import Library, import_batch, prepare, extract_metadata
from src.rag_pipeline import search_library

TEXT = b"Insurer: Example Insurance\nPolicy Name: Example Plan\nVersion: 2.0\nCataract treatment is covered up to INR 30000 per eye for cataract surgery."


class LibraryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.lib = Library(tmp.name)

    def test_batch_restart_edit_delete(self):
        rows = import_batch(
            [
                ("a.txt", TEXT),
                ("bad.txt", b""),
                ("alias.txt", TEXT),
                ("a.txt", TEXT + b" Other benefits."),
            ],
            self.lib,
            {},
        )
        self.assertEqual(
            [r["Result"].split()[0] for r in rows],
            ["Saved", "Skipped", "Duplicate", "Saved"],
        )
        new = Library(self.lib.folder)
        self.assertEqual(len(new.entries()), 2)
        key = next(k for k in new.entries() if new.original(k) == TEXT)
        self.assertEqual(new.entries()[key]["version"], "2.0")
        new.update(key, {"name": "Revised"})
        with patch("src.library.predict", side_effect=AssertionError):
            self.assertEqual(new.load(key).meta["name"], "Revised")
        new.delete(key)
        self.assertNotIn(key, self.lib.entries())

    def test_session_docx(self):
        buf = BytesIO()
        with ZipFile(buf, "w") as z:
            z.writestr(
                "word/document.xml",
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Policy name: My Plan</w:t></w:r></w:p></w:body></w:document>',
            )
        temp = {}
        file = ("demo.docx", buf.getvalue())
        import_batch([file], self.lib, temp, True)
        self.assertFalse(self.lib.entries())
        self.assertEqual(next(iter(temp.values()))[0].meta["name"], "My Plan")
        import_batch([file], self.lib, temp)
        self.assertFalse(temp)
        self.assertEqual(len(self.lib.entries()), 1)

    def test_pdf_metadata(self):
        path = config.DOCS / catalog()["OptimaSecure"]["filename"]
        writer = PdfWriter()
        writer.add_page(PdfReader(path).pages[0])
        buf = BytesIO()
        writer.write(buf)
        meta = prepare("sample.pdf", buf.getvalue()).meta
        self.assertIn("Optima Secure", meta["name"])
        self.assertIn("HDFC ERGO", meta["insurer"])
        self.assertEqual(meta["version"], "V08 (from UIN)")
        self.assertEqual(
            extract_metadata("Unknown", "policy.txt")["insurer"], "Unverified"
        )
        self.assertEqual(
            import_batch([("copy.pdf", path.read_bytes())], self.lib, {})[0]["Result"],
            "Duplicate skipped",
        )

    def test_search_and_citation_ownership(self):
        import_batch(
            [("a.txt", TEXT), ("b.txt", TEXT.replace(b"30000", b"20000"))], self.lib, {}
        )
        keys = list(self.lib.entries()) + ["missing"]
        client = Mock()

        def ask(ids):
            client.ask.return_value = {"findings": [{"text": "Sample", "sources": ids}]}
            return search_library(
                keys,
                self.lib.load,
                "What are the limits on cataract treatment?",
                client,
                expand=False,
            )

        result = ask([1])
        self.assertEqual(len(result["matches"]), 2)
        self.assertEqual(result["failures"][0][0], "missing")
        self.assertEqual(result["matches"][0]["finding"]["sources"], [1])
        self.assertEqual(result["matches"][1]["refs"][0]["id"], 2)
        bad = ask([1, 2])
        self.assertTrue(bad["warnings"])
        self.assertFalse(any("finding" in m for m in bad["matches"]))
