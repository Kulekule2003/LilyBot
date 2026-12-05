"""Per-question timing and CSV logging for the desktop chat."""
import csv
import os
import time
from datetime import datetime, timezone
from pathlib import Path


PERFORMANCE_CSV = Path(__file__).resolve().parent / "performance.csv"
PERFORMANCE_FIELDS = (
    "timestamp_utc",
    "build",
    "model_id",
    "status",
    "error",
    "embedding_model_reused",
    "embedding_model_load_seconds",
    "language_model_reused",
    "language_model_load_seconds",
    "retrieval_seconds",
    "context_assembly_seconds",
    "prompt_build_seconds",
    "prompt_tokenization_seconds",
    "prompt_tokens",
    "generation_seconds",
    "time_to_first_token_seconds",
    "completion_token_count_seconds",
    "output_tokens",
    "generation_tokens_per_second",
    "total_seconds",
)


class PerformanceLogError(Exception):
    """Raised when a performance record cannot be written."""


class QuestionPerformance:
    def __init__(self, model_id, build, embedding_model_reused, language_model_reused):
        self.model_id = model_id
        self.build = build
        self._started = time.perf_counter()
        self._timers = {}
        self._values = {
            "embedding_model_reused": embedding_model_reused,
            "embedding_model_load_seconds": "",
            "language_model_reused": language_model_reused,
            "language_model_load_seconds": "",
            "retrieval_seconds": "",
            "context_assembly_seconds": "",
            "prompt_build_seconds": "",
            "prompt_tokenization_seconds": "",
            "prompt_tokens": "",
            "generation_seconds": "",
            "time_to_first_token_seconds": "",
            "completion_token_count_seconds": "",
            "output_tokens": "",
            "generation_tokens_per_second": "",
        }

    def start(self, stage):
        if stage in self._timers:
            raise RuntimeError(f"Timer already running for stage: {stage}")
        self._timers[stage] = time.perf_counter()

    def stop(self, stage):
        try:
            started = self._timers.pop(stage)
        except KeyError as exc:
            raise RuntimeError(f"No running timer for stage: {stage}") from exc
        self._values[f"{stage}_seconds"] = time.perf_counter() - started

    def mark_first_token(self):
        if "generation" not in self._timers:
            raise RuntimeError("Generation timer is not running")
        if self._values["time_to_first_token_seconds"] == "":
            self._values["time_to_first_token_seconds"] = (
                time.perf_counter() - self._timers["generation"]
            )

    def set_value(self, name, value):
        if name not in self._values:
            raise KeyError(f"Unknown performance value: {name}")
        self._values[name] = value

    def record(self, status, error=""):
        generation_seconds = self._values["generation_seconds"]
        output_tokens = self._values["output_tokens"]
        if generation_seconds != "" and generation_seconds > 0 and output_tokens != "":
            self._values["generation_tokens_per_second"] = (
                output_tokens / generation_seconds
            )
        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "build": self.build,
            "model_id": self.model_id,
            "status": status,
            "error": error,
            **self._values,
            "total_seconds": time.perf_counter() - self._started,
        }


def append_performance_record(record):
    try:
        if PERFORMANCE_CSV.is_file() and PERFORMANCE_CSV.stat().st_size:
            with PERFORMANCE_CSV.open("r", newline="", encoding="utf-8") as source:
                reader = csv.DictReader(source)
                if reader.fieldnames != list(PERFORMANCE_FIELDS):
                    rows = [
                        {field: row.get(field, "") for field in PERFORMANCE_FIELDS}
                        for row in reader
                    ]
                else:
                    rows = None
            if rows is not None:
                temporary = PERFORMANCE_CSV.with_name(PERFORMANCE_CSV.name + ".tmp")
                with temporary.open("w", newline="", encoding="utf-8") as output:
                    writer = csv.DictWriter(output, fieldnames=PERFORMANCE_FIELDS)
                    writer.writeheader()
                    writer.writerows(rows)
                os.replace(temporary, PERFORMANCE_CSV)

        with PERFORMANCE_CSV.open("a", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=PERFORMANCE_FIELDS)
            if os.fstat(output.fileno()).st_size == 0:
                writer.writeheader()
            writer.writerow(record)
    except (OSError, csv.Error, UnicodeError) as exc:
        raise PerformanceLogError(str(exc)) from exc
