#!/usr/bin/env python3
"""PySide6 / Qt Quick desktop interface for Lily."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

from PySide6.QtCore import QObject, Property, QThread, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtWidgets import QApplication, QMessageBox

import rag
from performance import PerformanceLogError, QuestionPerformance, append_performance_record


APP_DIR = Path(__file__).resolve().parent
BUILDS_DIR = APP_DIR / "builds"
BUILD_NAMES = {"cpu": "CPU", "vulkan": "Vulkan"}
ACTIVE_BUILD_ID = "cpu"
CONFIG_DIR = Path.home() / ".lilyagent"
CONFIG_FILE = CONFIG_DIR / "config.json"
if "RAG_MODELS_DIR" not in os.environ:
    rag.MODELS_DIR = APP_DIR / "models"

MODEL_CATALOG = {
    "qwen-0.5b": {
        "name": "Qwen 2.5 0.5B Instruct (Q4_K_M)",
        "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "file": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "download": 400_000_000,
        "ram": "2 GB",
        "context": 8192,
    },
    "qwen-1.5b": {
        "name": "Qwen 2.5 1.5B Instruct (Q4_K_M)",
        "repo": rag.LLM_REPO,
        "file": rag.LLM_FILE,
        "download": 1_100_000_000,
        "ram": "4 GB",
        "context": 8192,
    },
    "qwen-3b": {
        "name": "Qwen 2.5 3B Instruct (Q4_K_M)",
        "repo": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "file": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "download": 2_000_000_000,
        "ram": "6 GB",
        "context": 32768,
    },
}
EMBEDDING_DOWNLOAD = 130_000_000
SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}


def _build_python(build_id):
    return BUILDS_DIR / build_id / ".venv" / "Scripts" / "python.exe"


def _available_builds():
    builds = [{"id": "cpu", "name": BUILD_NAMES["cpu"]}]
    if _vulkan_build_ready():
        builds.append({"id": "vulkan", "name": BUILD_NAMES["vulkan"]})
    return builds


def _vulkan_build_ready():
    return (
        _build_python("vulkan").is_file()
        and (BUILDS_DIR / "vulkan" / ".ready").is_file()
    )


def _selected_build_python(build_id, config):
    if build_id == "vulkan":
        return _build_python(build_id) if _vulkan_build_ready() else None
    if build_id == "cpu":
        saved_python = config.get("cpu_python")
        if saved_python and Path(saved_python).is_file():
            return Path(saved_python)
        if "builds\\vulkan\\.venv" not in str(Path(sys.executable)).lower():
            return Path(sys.executable)
    return None


def _download_model_file(repo, filename, destination, progress):
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}?download=true"
    request = urllib.request.Request(url, headers={"User-Agent": "LilyAgent/1.0"})
    partial = destination.with_name(destination.name + ".part")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            total = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            with partial.open("wb") as output:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
                    downloaded += len(block)
                    progress(downloaded, total)
        if total and downloaded != total:
            raise OSError(f"Incomplete model download: expected {total} bytes, got {downloaded}.")
        os.replace(partial, destination)
    finally:
        if partial.exists():
            partial.unlink()


def _read_config():
    try:
        return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def _save_config(config):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(config, indent=2), encoding="utf-8")


class ModelDownloadWorker(QThread):
    statusChanged = Signal(str)
    progressChanged = Signal(float)
    completed = Signal(str)

    def __init__(self, selected_ids):
        super().__init__()
        self.selected_ids = selected_ids

    def run(self):
        previous_offline = os.environ.get("HF_HUB_OFFLINE")
        os.environ["HF_HUB_OFFLINE"] = "0"
        try:
            self.statusChanged.emit("Preparing the document search model…")
            rag.get_embedder(local_files_only=False)
            total = EMBEDDING_DOWNLOAD + sum(
                MODEL_CATALOG[model_id]["download"] for model_id in self.selected_ids
            )
            completed = EMBEDDING_DOWNLOAD
            self.progressChanged.emit(completed / total * 100)
            for model_id in self.selected_ids:
                model = MODEL_CATALOG[model_id]
                destination = rag.MODELS_DIR / "llm" / model["file"]
                if destination.is_file():
                    completed += model["download"]
                    self.progressChanged.emit(completed / total * 100)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                self.statusChanged.emit(f"Downloading {model['name']}…")

                def report(current, file_size, base=completed, entry=model):
                    denominator = file_size or entry["download"]
                    percent = (base + entry["download"] * min(1.0, current / denominator)) / total * 100
                    self.progressChanged.emit(percent)

                _download_model_file(model["repo"], model["file"], destination, report)
                completed += model["download"]
            self.completed.emit("")
        except (Exception, SystemExit) as exc:
            self.completed.emit(str(exc))
        finally:
            if previous_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = previous_offline


class IndexWorker(QThread):
    progressChanged = Signal(str, int, int)
    completed = Signal(str)

    def __init__(self, documents_dir, index_dir):
        super().__init__()
        self.documents_dir = Path(documents_dir)
        self.index_dir = Path(index_dir)

    def run(self):
        try:
            rag.ingest(
                str(self.documents_dir), index_dir=self.index_dir,
                progress_callback=lambda stage, current, total: self.progressChanged.emit(
                    stage, current, total
                ),
            )
            self.completed.emit("")
        except (Exception, SystemExit) as exc:
            self.completed.emit(str(exc))


class AnswerWorker(QThread):
    stageChanged = Signal(str)
    deltaReady = Signal(str)
    sourcesReady = Signal(object)
    contextReady = Signal(int, int)
    engineReady = Signal(object, object)
    performanceLogFailed = Signal(str)
    completed = Signal(int, int)
    failed = Signal(str, str)

    def __init__(
        self, question, index, chunks, model_id, history, embedder=None, llm=None,
        build_id="cpu",
    ):
        super().__init__()
        self.question = question
        self.index = index
        self.chunks = chunks
        self.model_id = model_id
        self.history = history
        self.embedder = embedder
        self.llm = llm
        self.build_id = build_id

    def run(self):
        stage = "preparing the answer"
        performance = QuestionPerformance(
            self.model_id,
            self.build_id,
            embedding_model_reused=self.embedder is not None,
            language_model_reused=self.llm is not None,
        )
        failure = None
        used = None
        capacity = MODEL_CATALOG[self.model_id]["context"]
        try:
            if self.embedder is None:
                stage = "loading the document search model"
                self.stageChanged.emit("Loading document search…")
                performance.start("embedding_model_load")
                self.embedder = rag.get_embedder()
                performance.stop("embedding_model_load")
            if self.llm is None:
                stage = "loading the language model"
                self.stageChanged.emit("Loading language model…")
                model = MODEL_CATALOG[self.model_id]
                performance.start("language_model_load")
                self.llm = rag.get_llm(
                    model_file=model["file"],
                    context_size=model["context"],
                    n_gpu_layers=-1 if self.build_id == "vulkan" else 0,
                )
                performance.stop("language_model_load")
            self.engineReady.emit(self.embedder, self.llm)

            stage = "searching the project documents"
            self.stageChanged.emit("Searching project documents…")
            performance.start("retrieval")
            hits = rag.retrieve(self.question, self.embedder, self.index, self.chunks)
            performance.stop("retrieval")

            performance.start("context_assembly")
            context = "\n\n".join(
                f"[{number}] (source: {chunk['source']})\n{chunk['text']}"
                for number, (chunk, _) in enumerate(hits, start=1)
            )
            sources = [
                {
                    "name": Path(chunk["source"]).name,
                    "path": str(Path(chunk["source"]).resolve()),
                    "score": score,
                    "snippet": chunk["text"][:240],
                }
                for chunk, score in hits
            ]
            self.sourcesReady.emit(sources)
            performance.stop("context_assembly")

            performance.start("prompt_build")
            messages = rag.build_chat_messages(
                self.question, context, self.history, self.llm, capacity
            )
            performance.stop("prompt_build")
            stage = "counting prompt tokens"
            performance.start("prompt_tokenization")
            prompt_tokens = rag.count_chat_tokens(self.llm, messages)
            performance.stop("prompt_tokenization")
            performance.set_value("prompt_tokens", prompt_tokens)
            self.contextReady.emit(prompt_tokens, capacity)

            stage = "generating the answer"
            self.stageChanged.emit("Generating answer…")
            answer_parts = []
            first_token_seen = False
            performance.start("generation")
            for part in self.llm.create_chat_completion(
                messages=messages, temperature=0.2, max_tokens=rag.MAX_NEW_TOKENS, stream=True
            ):
                delta = part["choices"][0]["delta"].get("content")
                if delta:
                    if not first_token_seen:
                        performance.mark_first_token()
                        first_token_seen = True
                    answer_parts.append(delta)
                    self.deltaReady.emit(delta)
            performance.stop("generation")

            performance.start("completion_token_count")
            answer_text = "".join(answer_parts)
            output_tokens = len(self.llm.tokenize(answer_text.encode("utf-8"), add_bos=False))
            used = rag.count_chat_tokens(
                self.llm, messages + [{"role": "assistant", "content": answer_text}]
            )
            performance.stop("completion_token_count")
            performance.set_value("output_tokens", output_tokens)
        except (Exception, SystemExit) as exc:
            failure = exc

        record = performance.record(
            status="failed" if failure else "completed",
            error=str(failure) if failure else "",
        )
        try:
            append_performance_record(record)
        except PerformanceLogError as exc:
            if failure:
                failure = RuntimeError(f"{failure}; performance CSV could not be written: {exc}")
            else:
                self.completed.emit(used, capacity)
                self.performanceLogFailed.emit(str(exc))
                return

        if failure:
            self.failed.emit(stage, str(failure))
        else:
            self.completed.emit(used, capacity)


class LilyBackend(QObject):
    screenChanged = Signal()
    projectChanged = Signal()
    statusChanged = Signal()
    progressChanged = Signal()
    busyChanged = Signal()
    messagesChanged = Signal()
    modelsChanged = Signal()
    modelChanged = Signal()
    buildChanged = Signal()
    contextChanged = Signal()
    selectedFilesChanged = Signal()

    def __init__(self):
        super().__init__()
        self.config = _read_config()
        self._build_id = ACTIVE_BUILD_ID
        self._screen = "models"
        self._return_screen = "project"
        self._project_path = ""
        self._project_parent = str(APP_DIR / "projects")
        self._project_name = "My Project"
        self._selected_files = []
        self._index = None
        self._chunks = None
        self._messages = []
        self._status = ""
        self._progress = 0.0
        self._busy = False
        self._context_used = 0
        self._context_capacity = 0
        self._embedder = None
        self._llm = None
        self._active_model_id = self.config.get("active_model", "qwen-1.5b")
        if self._active_model_id not in MODEL_CATALOG:
            self._active_model_id = "qwen-1.5b"
        self._context_capacity = MODEL_CATALOG[self._active_model_id]["context"]
        self._installed = self._installed_model_ids()
        if self._installed and self._active_model_id not in self._installed:
            self._active_model_id = self._installed[0]
            self._context_capacity = MODEL_CATALOG[self._active_model_id]["context"]
        self._model_worker = None
        self._index_worker = None
        self._answer_worker = None
        project = Path(self.config.get("project", ""))
        if self._installed and project.is_dir() and (project / "rag_index" / "embeddings.npy").is_file():
            try:
                self._load_project(project)
                self._screen = "chat"
            except (OSError, ValueError, SystemExit) as exc:
                self._status = f"Could not open project: {exc}"
                self._screen = "project"
        elif self._installed:
            self._screen = "project"
        else:
            self._screen = "models"

    def _model_path(self, model_id):
        return rag.MODELS_DIR / "llm" / MODEL_CATALOG[model_id]["file"]

    def _installed_model_ids(self):
        return [model_id for model_id in MODEL_CATALOG if self._model_path(model_id).is_file()]

    def _load_project(self, project):
        self._project_path = str(Path(project).resolve())
        self._index, self._chunks = rag.load_index(Path(self._project_path) / "rag_index")
        self.projectChanged.emit()

    def _set_status(self, text):
        self._status = text
        self.statusChanged.emit()

    def _set_busy(self, busy):
        self._busy = busy
        self.busyChanged.emit()

    @Property(str, notify=screenChanged)
    def screen(self):
        return self._screen

    @Property(str, notify=projectChanged)
    def projectName(self):
        return Path(self._project_path).name if self._project_path else ""

    @Property(str, notify=projectChanged)
    def projectParent(self):
        return self._project_parent

    @Property(str, notify=projectChanged)
    def projectFolderName(self):
        return self._project_name

    @Property("QVariantList", notify=selectedFilesChanged)
    def selectedFiles(self):
        return list(self._selected_files)

    @Property(str, notify=statusChanged)
    def status(self):
        return self._status

    @Property(float, notify=progressChanged)
    def progress(self):
        return self._progress

    @Property(bool, notify=busyChanged)
    def isBusy(self):
        return self._busy

    @Property("QVariantList", notify=messagesChanged)
    def messages(self):
        return list(self._messages)

    @Property("QVariantList", notify=modelsChanged)
    def installedModels(self):
        return [
            {"id": model_id, "name": MODEL_CATALOG[model_id]["name"]}
            for model_id in self._installed
        ]

    @Property("QVariantList", notify=modelsChanged)
    def availableModels(self):
        return [
            {
                "id": model_id,
                "name": model["name"],
                "download": model["download"],
                "ram": model["ram"],
                "context": model["context"],
                "installed": model_id in self._installed,
            }
            for model_id, model in MODEL_CATALOG.items()
        ]

    @Property(str, notify=modelChanged)
    def activeModelId(self):
        return self._active_model_id

    @Property("QVariantList", notify=buildChanged)
    def availableBuilds(self):
        return _available_builds()

    @Property(str, notify=buildChanged)
    def activeBuildId(self):
        return self._build_id

    @Property(int, notify=contextChanged)
    def contextUsed(self):
        return self._context_used

    @Property(int, notify=contextChanged)
    def contextCapacity(self):
        return self._context_capacity

    @Property(int, notify=contextChanged)
    def passageCount(self):
        return len(self._chunks or [])

    @Slot()
    def openNewProject(self):
        self._selected_files = []
        self._project_name = "My Project"
        self.selectedFilesChanged.emit()
        self.projectChanged.emit()
        self._screen = "project"
        self.screenChanged.emit()

    @Slot()
    def manageModels(self):
        self._return_screen = self._screen
        self._screen = "models"
        self.screenChanged.emit()

    @Slot(str)
    def setProjectParent(self, folder):
        self._project_parent = QUrl(folder).toLocalFile() if folder.startswith("file:") else folder
        self.projectChanged.emit()

    @Slot(str)
    def setProjectName(self, name):
        self._project_name = name
        self.projectChanged.emit()

    @Slot("QVariantList")
    def addDocuments(self, files):
        for entry in files:
            url = QUrl(entry) if isinstance(entry, str) else entry
            path = url.toLocalFile() if isinstance(url, QUrl) else str(entry)
            if Path(path).suffix.lower() in SUPPORTED_SUFFIXES and path not in self._selected_files:
                self._selected_files.append(path)
        self.selectedFilesChanged.emit()

    @Slot(int)
    def removeDocument(self, index):
        if 0 <= index < len(self._selected_files):
            self._selected_files.pop(index)
            self.selectedFilesChanged.emit()

    @Slot("QVariantList")
    def downloadModels(self, selected_ids):
        if self._busy:
            return
        selected_ids = [str(model_id) for model_id in selected_ids if str(model_id) in MODEL_CATALOG]
        if not selected_ids:
            self._set_status("Select at least one language model.")
            return
        self._set_busy(True)
        self._progress = 0.0
        self.progressChanged.emit()
        self._model_worker = ModelDownloadWorker(selected_ids)
        self._model_worker.statusChanged.connect(self._set_status)
        self._model_worker.progressChanged.connect(self._set_model_progress)
        self._model_worker.completed.connect(self._model_setup_finished)
        self._model_worker.start()

    @Slot(float)
    def _set_model_progress(self, percent):
        self._progress = min(100.0, percent)
        self.progressChanged.emit()

    @Slot(str)
    def _model_setup_finished(self, error):
        self._set_busy(False)
        if error:
            self._set_status(f"Model setup failed: {error}")
            return
        self._installed = self._installed_model_ids()
        if self._active_model_id not in self._installed:
            self._active_model_id = self._installed[0] if self._installed else "qwen-1.5b"
        self._context_capacity = MODEL_CATALOG[self._active_model_id]["context"]
        self.config["active_model"] = self._active_model_id
        _save_config(self.config)
        self.modelsChanged.emit()
        self.modelChanged.emit()
        self.contextChanged.emit()
        if self._return_screen == "chat" and self._project_path:
            self._screen = "chat"
        else:
            self._screen = "project"
        self._set_status("Models are ready.")
        self.screenChanged.emit()

    @Slot()
    def startIndexing(self):
        name = self._project_name.strip()
        parent = Path(self._project_parent).expanduser()
        if not name or Path(name).name != name or name in {".", ".."}:
            self._set_status("Enter a simple project folder name.")
            return
        if not self._selected_files:
            self._set_status("Add at least one PDF, Markdown, or text document.")
            return
        project = parent / name
        documents = project / "docs"
        try:
            documents.mkdir(parents=True, exist_ok=True)
            for source in self._selected_files:
                destination = documents / Path(source).name
                if destination.exists() and destination.resolve() != Path(source).resolve():
                    raise FileExistsError(f"A file named {destination.name} is already in this project.")
                if destination.resolve() != Path(source).resolve():
                    shutil.copy2(source, destination)
        except OSError as exc:
            self._set_status(f"Could not create project: {exc}")
            return

        self._set_busy(True)
        self._progress = 0.0
        self.progressChanged.emit()
        self._set_status("Preparing the search index…")
        self._index_worker = IndexWorker(documents, project / "rag_index")
        self._index_worker.progressChanged.connect(self._index_progress)
        self._index_worker.completed.connect(lambda error: self._indexing_finished(project, error))
        self._index_worker.start()

    @Slot(str, int, int)
    def _index_progress(self, stage, current, total):
        self._progress = current / total * 100 if total else 0.0
        self.progressChanged.emit()
        self._set_status(f"{stage} · {current}/{total}")

    def _indexing_finished(self, project, error):
        self._set_busy(False)
        if error:
            self._set_status(f"Indexing failed: {error}")
            return
        try:
            self._load_project(project)
        except (OSError, ValueError, SystemExit) as exc:
            self._set_status(f"Could not open the new project: {exc}")
            return
        self._messages = []
        self.messagesChanged.emit()
        self.config["project"] = self._project_path
        _save_config(self.config)
        self._screen = "chat"
        self._set_status("Your documents are indexed.")
        self.screenChanged.emit()

    @Slot(str)
    def setModel(self, model_id):
        if model_id not in self._installed:
            return
        if model_id != self._active_model_id:
            self._active_model_id = model_id
            self._llm = None
            self._context_used = 0
            self._context_capacity = MODEL_CATALOG[model_id]["context"]
            self.config["active_model"] = model_id
            _save_config(self.config)
            self.modelChanged.emit()
            self.contextChanged.emit()

    @Slot(str)
    def setBuild(self, build_id):
        if build_id not in BUILD_NAMES or build_id == self._build_id or self._busy:
            return
        target_python = _selected_build_python(build_id, self.config)
        if target_python is None:
            self._set_status("That build is not installed. Run builds\\setup.ps1 first.")
            return

        self.config["build"] = build_id
        if build_id == "cpu":
            self.config["cpu_python"] = str(target_python)
        _save_config(self.config)
        try:
            subprocess.Popen(
                [
                    str(target_python),
                    str(APP_DIR / "qt_ui.py"),
                    "--build",
                    build_id,
                ],
                cwd=str(APP_DIR),
            )
        except OSError as exc:
            self.config["build"] = self._build_id
            _save_config(self.config)
            self._set_status(f"Could not start the {BUILD_NAMES[build_id]} build: {exc}")
            return
        QApplication.instance().quit()

    @Slot(str)
    def ask(self, question):
        question = question.strip()
        if not question or self._busy or self._index is None or self._chunks is None:
            return
        self._messages.extend([
            {"role": "user", "text": question, "sources": []},
            {"role": "assistant", "text": "", "sources": []},
        ])
        self.messagesChanged.emit()
        self._context_used = 0
        model = MODEL_CATALOG[self._active_model_id]
        self._context_capacity = model["context"]
        self.contextChanged.emit()
        self._set_busy(True)
        self._set_status("Loading document search…")
        history = [
            {"role": item["role"], "content": item["text"]}
            for item in self._messages[:-2]
        ]
        self._answer_worker = AnswerWorker(
            question, self._index, self._chunks, self._active_model_id, history,
            self._embedder, self._llm, self._build_id,
        )
        self._answer_worker.stageChanged.connect(self._set_status)
        self._answer_worker.engineReady.connect(self._save_engine)
        self._answer_worker.performanceLogFailed.connect(self._performance_log_failed)
        self._answer_worker.deltaReady.connect(self._append_delta)
        self._answer_worker.sourcesReady.connect(self._set_sources)
        self._answer_worker.contextReady.connect(self._set_context)
        self._answer_worker.completed.connect(self._answer_finished)
        self._answer_worker.failed.connect(self._answer_failed)
        self._answer_worker.start()

    @Slot(object, object)
    def _save_engine(self, embedder, llm):
        self._embedder, self._llm = embedder, llm

    @Slot(str)
    def _append_delta(self, delta):
        self._messages[-1]["text"] += delta
        self.messagesChanged.emit()

    @Slot(object)
    def _set_sources(self, sources):
        self._messages[-1]["sources"] = sources
        self.messagesChanged.emit()

    @Slot(int, int)
    def _set_context(self, used, capacity):
        self._context_used = used
        self._context_capacity = capacity
        self.contextChanged.emit()

    @Slot(int, int)
    def _answer_finished(self, used, capacity):
        self._set_context(used, capacity)
        self._set_busy(False)
        self._set_status(f"Finished · approximately {used:,} of {capacity:,} context tokens")

    @Slot(str)
    def _performance_log_failed(self, error):
        self._set_status(f"Answer finished, but performance CSV could not be saved: {error}")

    @Slot(str, str)
    def _answer_failed(self, stage, error):
        self._messages[-1]["text"] = f"Could not answer while {stage}:\n{error}"
        self.messagesChanged.emit()
        self._set_busy(False)
        self._set_status("There was a problem. Check the answer details.")

    @Slot(str)
    def openSource(self, path):
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))


def main():
    global ACTIVE_BUILD_ID

    parser = argparse.ArgumentParser(description="Lily local document assistant")
    parser.add_argument("--build", choices=tuple(BUILD_NAMES))
    args = parser.parse_args()
    config = _read_config()
    build_id = args.build or config.get("build", "cpu")
    if build_id not in BUILD_NAMES:
        build_id = "cpu"
    target_python = _selected_build_python(build_id, config)
    if target_python is None:
        app = QApplication(sys.argv)
        QMessageBox.critical(
            None,
            "Lily build unavailable",
            "The selected build is not installed. Run builds\\setup.ps1 first.",
        )
        return 2

    if build_id == "cpu":
        config["cpu_python"] = str(target_python)
    config["build"] = build_id
    _save_config(config)

    if target_python.resolve() != Path(sys.executable).resolve():
        try:
            subprocess.Popen(
                [
                    str(target_python),
                    str(APP_DIR / "qt_ui.py"),
                    "--build",
                    build_id,
                ],
                cwd=str(APP_DIR),
            )
        except OSError as exc:
            app = QApplication(sys.argv)
            QMessageBox.critical(None, "Could not start Lily", str(exc))
            return 1
        return 0

    ACTIVE_BUILD_ID = build_id
    app = QApplication(sys.argv)
    app.setApplicationName("Lily")
    backend = LilyBackend()
    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("backend", backend)
    engine.load(QUrl.fromLocalFile(str(APP_DIR / "qml" / "Main.qml")))
    if not engine.rootObjects():
        return 1
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
