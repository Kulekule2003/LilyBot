import contextlib
import io
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rag
import ui


class FakeEmbedder:
    def embed(self, texts):
        for _ in texts:
            yield np.array([1.0, 0.0], dtype=np.float32)


class MemoryResponse(io.BytesIO):
    def __init__(self, content, length=None):
        super().__init__(content)
        self.headers = {"Content-Length": str(length if length is not None else len(content))}


class ProjectIndexTests(unittest.TestCase):
    def test_ingest_writes_project_index_and_reports_vectorization(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            documents = root / "docs"
            documents.mkdir()
            (documents / "notes.txt").write_text("word " * 220, encoding="utf-8")
            events = []

            with patch.object(rag, "get_embedder", return_value=FakeEmbedder()):
                rag.ingest(
                    str(documents),
                    index_dir=root / "project-index",
                    progress_callback=lambda *event: events.append(event),
                )

            vectors, chunks = rag.load_index(root / "project-index")
            self.assertEqual(len(chunks), 2)
            self.assertEqual(vectors.shape, (2, 2))
            self.assertTrue(any(event[0] == "Vectorizing documents" for event in events))


class PdfWarningTests(unittest.TestCase):
    def test_only_recoverable_odd_hex_messages_are_summarized(self):
        logger = logging.getLogger("pypdf._cmap")

        class FakePage:
            def extract_text(self):
                logger.error("Got invalid hex string: Odd-length string (b'abc')")
                logger.error("Skipping broken line b'01c2': Odd-length string")
                logger.error("Other PDF extraction problem")
                logger.error("Skipping broken line b'01c2': Unexpected token")
                return "extracted text"

        class FakeReader:
            pages = [FakePage()]

        output = io.StringIO()
        with patch("pypdf.PdfReader", return_value=FakeReader()):
            with self.assertLogs("pypdf._cmap", level="ERROR") as captured:
                with contextlib.redirect_stdout(output):
                    text = rag.read_file(Path("sample.pdf"))

        self.assertEqual(text, "extracted text")
        self.assertEqual(
            [record.getMessage() for record in captured.records],
            [
                "Other PDF extraction problem",
                "Skipping broken line b'01c2': Unexpected token",
            ],
        )
        self.assertIn("2 malformed character-map entries", output.getvalue())


class ModelDownloadTests(unittest.TestCase):
    def test_download_reports_progress_and_moves_completed_file(self):
        content = b"model data"
        progress = []

        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / "model.gguf"
            with patch("ui.urllib.request.urlopen", return_value=MemoryResponse(content)):
                ui._download_model_file(
                    "repo/model", "model.gguf", destination,
                    lambda current, total: progress.append((current, total)),
                )

            self.assertEqual(destination.read_bytes(), content)
            self.assertEqual(progress[-1], (len(content), len(content)))
            self.assertFalse(destination.with_name("model.gguf.part").exists())

    def test_incomplete_download_does_not_leave_partial_file(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / "model.gguf"
            response = MemoryResponse(b"partial", length=100)
            with patch("ui.urllib.request.urlopen", return_value=response):
                with self.assertRaises(OSError):
                    ui._download_model_file("repo/model", "model.gguf", destination, lambda *_: None)

            self.assertFalse(destination.exists())
            self.assertFalse(destination.with_name("model.gguf.part").exists())


if __name__ == "__main__":
    unittest.main()
