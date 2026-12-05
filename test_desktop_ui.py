import csv
import contextlib
import io
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import performance
import qt_ui
import rag
import ui


class FakeEmbedder:
    def embed(self, texts):
        for _ in texts:
            yield np.array([1.0, 0.0], dtype=np.float32)


class FakeLlm:
    def create_chat_completion(self, **kwargs):
        yield {"choices": [{"delta": {"content": "answer"}}]}

    def tokenize(self, text, add_bos=True):
        return list(text)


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


class PerformanceLoggingTests(unittest.TestCase):
    def test_existing_performance_csv_is_migrated_with_build_column(self):
        with tempfile.TemporaryDirectory() as temp:
            performance_file = Path(temp) / "performance.csv"
            previous_fields = [
                field for field in performance.PERFORMANCE_FIELDS if field != "build"
            ]
            with performance_file.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=previous_fields)
                writer.writeheader()
                writer.writerow({"timestamp_utc": "old-run", "model_id": "qwen-3b"})

            record = performance.QuestionPerformance(
                "qwen-3b", "vulkan", True, True
            ).record("completed")
            with patch.object(performance, "PERFORMANCE_CSV", performance_file):
                performance.append_performance_record(record)

            with performance_file.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["timestamp_utc"], "old-run")
        self.assertEqual(rows[0]["build"], "")
        self.assertEqual(rows[1]["build"], "vulkan")

    def test_answer_worker_writes_stage_timings_to_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            performance_file = Path(temp) / "performance.csv"
            worker = qt_ui.AnswerWorker(
                "question",
                np.array([[1.0, 0.0]], dtype=np.float32),
                [{"source": "notes.pdf", "text": "relevant text"}],
                "qwen-3b",
                [],
                embedder=FakeEmbedder(),
                llm=FakeLlm(),
            )
            with patch.object(performance, "PERFORMANCE_CSV", performance_file):
                with patch.object(
                    rag,
                    "retrieve",
                    return_value=[
                        ({"source": "notes.pdf", "text": "relevant text"}, 0.9)
                    ],
                ):
                    with patch.object(
                        rag,
                        "build_chat_messages",
                        return_value=[{"role": "user", "content": "question"}],
                    ):
                        with patch.object(rag, "count_chat_tokens", return_value=4):
                            worker.run()

            with performance_file.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "completed")
        self.assertEqual(rows[0]["build"], "cpu")
        self.assertEqual(rows[0]["model_id"], "qwen-3b")
        self.assertEqual(rows[0]["prompt_tokens"], "4")
        self.assertEqual(rows[0]["output_tokens"], str(len("answer")))
        self.assertEqual(rows[0]["embedding_model_reused"], "True")
        self.assertEqual(rows[0]["language_model_reused"], "True")
        self.assertTrue(float(rows[0]["retrieval_seconds"]) >= 0)
        self.assertTrue(float(rows[0]["generation_seconds"]) >= 0)
        self.assertTrue(float(rows[0]["time_to_first_token_seconds"]) >= 0)
        self.assertTrue(float(rows[0]["generation_tokens_per_second"]) > 0)
        self.assertTrue(float(rows[0]["total_seconds"]) >= 0)

    def test_vulkan_build_requests_gpu_layer_offload(self):
        with tempfile.TemporaryDirectory() as temp:
            worker = qt_ui.AnswerWorker(
                "question",
                np.array([[1.0, 0.0]], dtype=np.float32),
                [{"source": "notes.pdf", "text": "relevant text"}],
                "qwen-3b",
                [],
                embedder=FakeEmbedder(),
                build_id="vulkan",
            )
            with patch.object(performance, "PERFORMANCE_CSV", Path(temp) / "performance.csv"):
                with patch.object(
                    rag,
                    "get_llm",
                    return_value=FakeLlm(),
                ) as get_llm:
                    with patch.object(
                        rag,
                        "retrieve",
                        return_value=[
                            ({"source": "notes.pdf", "text": "relevant text"}, 0.9)
                        ],
                    ):
                        with patch.object(
                            rag,
                            "build_chat_messages",
                            return_value=[{"role": "user", "content": "question"}],
                        ):
                            with patch.object(rag, "count_chat_tokens", return_value=4):
                                worker.run()

            self.assertEqual(get_llm.call_args.kwargs["n_gpu_layers"], -1)


if __name__ == "__main__":
    unittest.main()
