#!/usr/bin/env python3
"""Tkinter desktop interface for the local Lily RAG assistant."""
import json
import os
import shutil
import sys
import threading
import urllib.request
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import rag


APP_DIR = Path(__file__).resolve().parent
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
PAPER = "#ffffff"
INK = "#202124"
MUTED = "#6b7075"
ACCENT = "#2563eb"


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


def _format_size(byte_count):
    if byte_count >= 1_000_000_000:
        return f"~{byte_count / 1_000_000_000:.1f} GB"
    return f"~{byte_count / 1_000_000:.0f} MB"


class LilyApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Lily — Local Document Assistant")
        self.geometry("1080x760")
        self.minsize(820, 620)
        self.configure(background=PAPER)
        self.option_add("*Font", "TkDefaultFont")
        self.style = ttk.Style(self)
        self.style.configure("TFrame", background=PAPER)
        self.style.configure("TLabel", background=PAPER, foreground=INK)
        self.style.configure("TButton", padding=(12, 7))
        self.style.configure("Accent.TButton", background=ACCENT, foreground="white")
        self.style.configure("Horizontal.TProgressbar", troughcolor="#e5e2d9")

        self.config = self._read_config()
        self.project_path = None
        self.project_files = []
        self.index = None
        self.chunks = None
        self.embedder = None
        self.llm = None
        self.active_model_id = self.config.get("active_model", "qwen-1.5b")
        self.model_vars = {}
        self.chat_history = []

        installed = self._installed_models()
        if not installed:
            self.show_model_setup()
        else:
            project = Path(self.config.get("project", ""))
            if project.is_dir() and (project / "rag_index" / "embeddings.npy").is_file():
                self.open_project(project)
            else:
                self.show_project_setup()

    def _read_config(self):
        try:
            return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (json.JSONDecodeError, OSError) as exc:
            messagebox.showwarning("Settings", f"Could not read saved settings:\n{exc}")
            return {}

    def _save_config(self):
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        self.config["active_model"] = self.active_model_id
        CONFIG_FILE.write_text(json.dumps(self.config, indent=2), encoding="utf-8")

    def _model_path(self, model_id):
        return rag.MODELS_DIR / "llm" / MODEL_CATALOG[model_id]["file"]

    def _installed_models(self):
        return [model_id for model_id in MODEL_CATALOG if self._model_path(model_id).is_file()]

    def _clear(self):
        self.unbind_all("<MouseWheel>")
        for child in self.winfo_children():
            child.destroy()

    def _header(self, eyebrow, title, description):
        frame = ttk.Frame(self, padding=(34, 24, 34, 18))
        frame.pack(fill="x")
        ttk.Label(frame, text=f"L I L Y   /   {eyebrow}",
                  foreground=ACCENT, font=("Segoe UI", 9, "bold")).pack(anchor="w")
        ttk.Label(frame, text=title, font=("Segoe UI", 23, "bold")).pack(anchor="w", pady=(14, 4))
        ttk.Label(frame, text=description, foreground=MUTED, wraplength=800).pack(anchor="w")

    def show_model_setup(self, return_to_chat=False):
        self._clear()
        self.model_setup_return_to_chat = return_to_chat
        self.model_vars = {}
        self._header("SETUP", "Choose your language models",
                     "Choose which models to keep on this computer. The embedding model is also downloaded for document search.")
        panel = ttk.Frame(self, padding=(34, 10, 34, 18))
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="GENERATION MODELS", foreground=MUTED,
                  font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 8))

        installed = set(self._installed_models())
        for model_id, model in MODEL_CATALOG.items():
            row = ttk.Frame(panel, padding=(12, 12))
            row.pack(fill="x", pady=4)
            is_installed = model_id in installed
            selected = is_installed or (not installed and model_id == "qwen-1.5b")
            var = tk.BooleanVar(value=selected)
            self.model_vars[model_id] = var
            ttk.Checkbutton(row, variable=var).pack(side="left", padx=(0, 10))
            details = ttk.Frame(row)
            details.pack(side="left", fill="x", expand=True)
            state = "  ·  downloaded" if is_installed else ""
            ttk.Label(details, text=model["name"] + state,
                      font=("Segoe UI", 11, "bold")).pack(anchor="w")
            ttk.Label(details,
                      text=f"{_format_size(model['download'])} download  ·  approx. {model['ram']} RAM  ·  {model['context']:,}-token context",
                      foreground=MUTED).pack(anchor="w", pady=(3, 0))

        ttk.Label(panel, text=f"Embedding model: {_format_size(EMBEDDING_DOWNLOAD)} (downloaded once)",
                  foreground=MUTED).pack(anchor="w", pady=(12, 0))
        self.setup_status = ttk.Label(panel, text="", foreground=MUTED)
        self.setup_status.pack(anchor="w", pady=(18, 5))
        self.setup_progress = ttk.Progressbar(panel, mode="determinate", maximum=100)
        self.setup_progress.pack(fill="x")

        footer = ttk.Frame(self, padding=(34, 14, 34, 24))
        footer.pack(fill="x")
        ttk.Button(footer, text="Download selected models  →",
                   style="Accent.TButton", command=self._start_model_setup).pack(side="right")

    def _start_model_setup(self):
        selected = [model_id for model_id, var in self.model_vars.items() if var.get()]
        if not selected:
            messagebox.showinfo("Select a model", "Select at least one generation model to continue.")
            return
        self._set_setup_busy(True)

        def worker():
            previous_offline = os.environ.get("HF_HUB_OFFLINE")
            os.environ["HF_HUB_OFFLINE"] = "0"
            try:
                self._ui(self._setup_message, "Preparing the embedding model…", True)
                rag.get_embedder(local_files_only=False)
                completed = EMBEDDING_DOWNLOAD
                total = EMBEDDING_DOWNLOAD + sum(MODEL_CATALOG[mid]["download"] for mid in selected)
                self._ui(self._setup_progress_update, completed / total * 100,
                         "Embedding model ready")
                for model_id in selected:
                    model = MODEL_CATALOG[model_id]
                    destination = self._model_path(model_id)
                    if destination.is_file():
                        completed += model["download"]
                        self._ui(self._setup_progress_update, completed / total * 100,
                                 f"{model['name']} is already downloaded")
                        continue

                    self._ui(self._setup_message, f"Downloading {model['name']}…", False)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    def download_progress(current, file_size):
                        if file_size:
                            pct = (completed + model["download"] *
                                   min(1.0, current / file_size)) / total * 100
                            self._ui(self._setup_progress_update, pct,
                                     f"Downloading {model['name']}…")
                        else:
                            message = f"Downloading {model['name']}… ({current / 1_000_000:.0f} MB)"
                            self._ui(self._setup_download_message, message)

                    _download_model_file(
                        model["repo"], model["file"], destination, download_progress
                    )
                    completed += model["download"]

                self._ui(self._model_setup_finished, None)
            except (Exception, SystemExit) as exc:
                self._ui(self._model_setup_finished, exc)
            finally:
                if previous_offline is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = previous_offline

        threading.Thread(target=worker, daemon=True).start()

    def _ui(self, callback, *args):
        self.after(0, callback, *args)

    def _set_setup_busy(self, busy):
        self.setup_button_state = "disabled" if busy else "normal"
        for child in self.winfo_children():
            if isinstance(child, ttk.Frame):
                for widget in child.winfo_children():
                    if isinstance(widget, ttk.Button):
                        widget.configure(state=self.setup_button_state)

    def _setup_message(self, message, indeterminate=False):
        self.setup_status.configure(text=message)
        if indeterminate:
            self.setup_progress.configure(mode="indeterminate")
            self.setup_progress.start(12)
        else:
            self.setup_progress.stop()
            self.setup_progress.configure(mode="determinate")

    def _setup_progress_update(self, percent, message):
        self.setup_progress.stop()
        self.setup_progress.configure(mode="determinate", value=min(100, percent))
        self.setup_status.configure(text=f"{message}  ·  {percent:.0f}%")

    def _setup_download_message(self, message):
        self.setup_status.configure(text=message)

    def _model_setup_finished(self, error):
        self.setup_progress.stop()
        self._set_setup_busy(False)
        if error:
            messagebox.showerror("Model setup failed", str(error))
            self.setup_status.configure(text="Setup did not finish. Check your connection and try again.")
            return
        selected = [model_id for model_id, var in self.model_vars.items() if var.get()]
        if self.active_model_id not in selected:
            self.active_model_id = selected[0] if selected else "qwen-1.5b"
        self.config["active_model"] = self.active_model_id
        self._save_config()
        if self.model_setup_return_to_chat and self.project_path:
            self.open_project(self.project_path)
        else:
            self.show_project_setup()

    def show_project_setup(self):
        self._clear()
        self.chat_history = []
        self.project_files = []
        self.project_parent = tk.StringVar(value=str(APP_DIR / "projects"))
        self.project_name = tk.StringVar(value="My Project")
        self._header("NEW PROJECT", "Bring your documents",
                     "Create a project folder, add PDF, Markdown, or text files, then build its local search index.")
        panel = ttk.Frame(self, padding=(34, 10, 34, 18))
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="PROJECT FOLDER", foreground=MUTED,
                  font=("Segoe UI", 9, "bold")).pack(anchor="w")
        folder_row = ttk.Frame(panel)
        folder_row.pack(fill="x", pady=(7, 14))
        ttk.Entry(folder_row, textvariable=self.project_parent).pack(side="left", fill="x", expand=True)
        ttk.Button(folder_row, text="Browse…", command=self._choose_project_parent).pack(side="left", padx=(8, 0))

        ttk.Label(panel, text="PROJECT NAME", foreground=MUTED,
                  font=("Segoe UI", 9, "bold")).pack(anchor="w")
        ttk.Entry(panel, textvariable=self.project_name).pack(fill="x", pady=(7, 14))
        ttk.Label(panel, text="DOCUMENTS", foreground=MUTED,
                  font=("Segoe UI", 9, "bold")).pack(anchor="w")
        ttk.Button(panel, text="+  Add documents", command=self._add_project_files).pack(anchor="w", pady=(7, 8))
        self.files_box = tk.Listbox(panel, height=8, borderwidth=0, highlightthickness=1,
                                    highlightbackground="#ddd9cf", background="#fffefa",
                                    foreground=INK, selectbackground="#dcebe6")
        self.files_box.pack(fill="both", expand=True)
        self.project_status = ttk.Label(panel, text="", foreground=MUTED)
        self.project_status.pack(anchor="w", pady=(12, 5))
        self.project_progress = ttk.Progressbar(panel, mode="determinate", maximum=100)
        self.project_progress.pack(fill="x")

        footer = ttk.Frame(self, padding=(34, 14, 34, 24))
        footer.pack(fill="x")
        ttk.Button(footer, text="Manage models",
                   command=self.show_model_setup).pack(side="left")
        ttk.Button(footer, text="Next: build search index  →",
                   style="Accent.TButton", command=self._start_indexing).pack(side="right")

    def _choose_project_parent(self):
        folder = filedialog.askdirectory(initialdir=self.project_parent.get() or str(APP_DIR))
        if folder:
            self.project_parent.set(folder)

    def _add_project_files(self):
        paths = filedialog.askopenfilenames(
            filetypes=[("Supported documents", "*.pdf *.md *.txt"),
                       ("All files", "*.*")],
        )
        known = {str(Path(path).resolve()) for path in self.project_files}
        for path in paths:
            resolved = str(Path(path).resolve())
            if resolved not in known and Path(path).suffix.lower() in {".pdf", ".md", ".txt"}:
                self.project_files.append(resolved)
                self.files_box.insert("end", Path(path).name)
                known.add(resolved)

    def _start_indexing(self):
        name = self.project_name.get().strip()
        parent = Path(self.project_parent.get()).expanduser()
        if not name or Path(name).name != name or name in {".", ".."}:
            messagebox.showerror("Project name", "Enter a simple project folder name.")
            return
        if not self.project_files:
            messagebox.showinfo("Add documents", "Add at least one PDF, Markdown, or text document.")
            return
        project = parent / name
        docs = project / "docs"
        try:
            docs.mkdir(parents=True, exist_ok=True)
            for source in self.project_files:
                destination = docs / Path(source).name
                if destination.exists() and destination.resolve() != Path(source).resolve():
                    raise FileExistsError(f"A file named {destination.name} is already in this project.")
                if destination.resolve() != Path(source).resolve():
                    shutil.copy2(source, destination)
        except (OSError, FileExistsError) as exc:
            messagebox.showerror("Could not create project", str(exc))
            return

        self._set_project_busy(True)
        index_dir = project / "rag_index"

        def progress(stage, current, total):
            percent = current / total * 100 if total else 0
            self._ui(self._project_progress_update, percent, f"{stage} ({current}/{total})")

        def worker():
            try:
                rag.ingest(str(docs), index_dir=index_dir, progress_callback=progress)
                self._ui(self._indexing_finished, project, None)
            except (Exception, SystemExit) as exc:
                self._ui(self._indexing_finished, project, exc)

        threading.Thread(target=worker, daemon=True).start()

    def _set_project_busy(self, busy):
        for child in self.winfo_children():
            if isinstance(child, ttk.Frame):
                for widget in child.winfo_children():
                    if isinstance(widget, ttk.Button):
                        widget.configure(state="disabled" if busy else "normal")

    def _project_progress_update(self, percent, message):
        self.project_progress.configure(value=percent)
        self.project_status.configure(text=message)

    def _indexing_finished(self, project, error):
        self._set_project_busy(False)
        if error:
            messagebox.showerror("Indexing failed", str(error))
            self.project_status.configure(text="Indexing did not finish.")
            return
        self.project_path = project
        self.config["project"] = str(project)
        self._save_config()
        self.open_project(project)

    def open_project(self, project):
        self.project_path = Path(project)
        try:
            self.index, self.chunks = rag.load_index(self.project_path / "rag_index")
        except (OSError, ValueError, SystemExit) as exc:
            messagebox.showerror("Could not open project", str(exc))
            self.show_project_setup()
            return
        self.show_chat()

    def show_chat(self):
        self._clear()
        if self.project_path is None or self.chunks is None:
            messagebox.showerror("Could not open project", "The project index is not loaded.")
            self.show_project_setup()
            return
        installed = self._installed_models()
        if not installed:
            self.show_model_setup()
            return
        if self.active_model_id not in installed:
            self.active_model_id = installed[0]
        self.embedder = None
        self.llm = None

        self.configure(background=PAPER)
        top = tk.Frame(self, bg=PAPER, padx=22, pady=10)
        top.pack(fill="x")
        tk.Label(top, text="Lily", bg=PAPER, fg=INK,
                 font=("Segoe UI", 15, "bold")).pack(side="left")
        tk.Label(top, text=self.project_path.name, bg=PAPER, fg=MUTED,
                 font=("Segoe UI", 10)).pack(side="left", padx=(14, 0), pady=(3, 0))
        actions = tk.Frame(top, bg=PAPER)
        actions.pack(side="right")
        new_project_button = ttk.Button(actions, text="New project", command=self.show_project_setup)
        new_project_button.pack(side="left", padx=(0, 6))
        models_button = ttk.Button(
            actions, text="Models",
            command=lambda: self.show_model_setup(return_to_chat=True),
        )
        models_button.pack(side="left")
        self.navigation_buttons = [new_project_button, models_button]

        model_row = tk.Frame(self, bg=PAPER, padx=22)
        model_row.pack(fill="x", pady=(0, 8))
        tk.Label(model_row, text="Model", bg=PAPER, fg=MUTED,
                 font=("Segoe UI", 9)).pack(side="left", padx=(0, 8))
        self.model_choice = tk.StringVar(value=MODEL_CATALOG[self.active_model_id]["name"])
        self.model_combo = ttk.Combobox(
            model_row, state="readonly", width=34, textvariable=self.model_choice,
            values=[MODEL_CATALOG[model_id]["name"] for model_id in installed],
        )
        self.model_combo.pack(side="left")
        self.model_combo.bind("<<ComboboxSelected>>", self._change_model)
        self.context_label = tk.Label(model_row, text="Context: —", bg=PAPER, fg=MUTED,
                                      font=("Segoe UI", 9))
        self.context_label.pack(side="right")
        self.context_canvas = tk.Canvas(model_row, width=58, height=58, background=PAPER,
                                        highlightthickness=0)
        self.context_canvas.pack(side="right", padx=(8, 4))
        self._draw_context(0, MODEL_CATALOG[self.active_model_id]["context"])

        conversation = tk.Frame(self, bg=PAPER)
        conversation.pack(fill="both", expand=True, padx=0, pady=0)
        self.chat_canvas = tk.Canvas(conversation, bg=PAPER, highlightthickness=0, bd=0)
        scrollbar = ttk.Scrollbar(conversation, orient="vertical", command=self.chat_canvas.yview)
        self.chat_canvas.configure(yscrollcommand=scrollbar.set)
        self.chat_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.chat_body = tk.Frame(self.chat_canvas, bg=PAPER, padx=28, pady=10)
        self.chat_window = self.chat_canvas.create_window((0, 0), window=self.chat_body, anchor="nw")
        self.chat_body.bind("<Configure>", self._chat_body_configured)
        self.chat_canvas.bind("<Configure>", self._chat_canvas_configured)
        self.chat_canvas.bind_all("<MouseWheel>", self._chat_mousewheel)
        self._render_chat()

        composer = tk.Frame(self, bg="#f7f7f8", padx=18, pady=12,
                            highlightthickness=1, highlightbackground="#e4e5e7")
        composer.pack(fill="x", padx=22, pady=(8, 8))
        self.question = tk.Text(composer, height=3, wrap="word", undo=True,
                                font=("Segoe UI", 11), background="#f7f7f8",
                                foreground=INK, insertbackground=INK,
                                borderwidth=0, padx=4, pady=4,
                                highlightthickness=0)
        self.question.pack(side="left", fill="both", expand=True, padx=(0, 12))
        self.question.bind("<Control-Return>", self._ask_event)
        self.ask_button = ttk.Button(composer, text="Send", style="Accent.TButton", command=self.ask)
        self.ask_button.pack(side="right", anchor="s")
        self.status = tk.Label(self, text=f"{len(self.chunks)} passages · Ctrl + Enter to send",
                               bg=PAPER, fg=MUTED, font=("Segoe UI", 9), anchor="w")
        self.status.pack(fill="x", padx=24, pady=(0, 10))

    def _chat_body_configured(self, _event=None):
        self.chat_canvas.configure(scrollregion=self.chat_canvas.bbox("all"))

    def _chat_canvas_configured(self, event):
        self.chat_canvas.itemconfigure(self.chat_window, width=event.width)

    def _chat_mousewheel(self, event):
        if getattr(self, "chat_canvas", None) and self.chat_canvas.winfo_exists():
            self.chat_canvas.yview_scroll(int(-event.delta / 120), "units")

    def _render_chat(self):
        for child in self.chat_body.winfo_children():
            child.destroy()
        self._message_labels = []
        if not self.chat_history:
            welcome = tk.Label(
                self.chat_body, text="What would you like to know?\nAsk a question about this project’s documents.",
                bg=PAPER, fg=MUTED, justify="center", font=("Segoe UI", 14),
                padx=20, pady=70,
            )
            welcome.pack(fill="x", pady=(60, 0))
            return
        for item in self.chat_history:
            role, text = item["role"], item["text"]
            row = tk.Frame(self.chat_body, bg=PAPER)
            row.pack(fill="x", pady=9)
            is_user = role == "user"
            bubble = tk.Frame(row, bg="#f1f3f4" if is_user else PAPER,
                              padx=14 if is_user else 0, pady=10 if is_user else 2)
            bubble.pack(side="right" if is_user else "left", anchor="e" if is_user else "w",
                        padx=(90, 0) if is_user else (0, 90))
            tk.Label(bubble, text="You" if is_user else "Lily", bg=bubble["bg"],
                     fg=MUTED if is_user else ACCENT,
                     font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 3))
            label = tk.Label(bubble, text=text, bg=bubble["bg"], fg=INK,
                             justify="left", anchor="w", wraplength=700,
                             font=("Segoe UI", 11), padx=0, pady=0)
            label.pack(anchor="w")
            self._message_labels.append(label)
        self.after_idle(self._scroll_chat_bottom)

    def _scroll_chat_bottom(self):
        if hasattr(self, "chat_canvas") and self.chat_canvas.winfo_exists():
            self.chat_canvas.yview_moveto(1.0)

    def _change_model(self, _event=None):
        self.active_model_id = next(
            model_id for model_id, model in MODEL_CATALOG.items()
            if model["name"] == self.model_choice.get()
        )
        self.llm = None
        self.config["active_model"] = self.active_model_id
        self._save_config()
        self._draw_context(0, MODEL_CATALOG[self.active_model_id]["context"])

    def _draw_context(self, used, capacity):
        canvas = self.context_canvas
        canvas.delete("all")
        canvas.create_oval(7, 7, 51, 51, outline="#e2dfd6", width=4)
        ratio = min(1.0, used / capacity) if capacity else 0
        canvas.create_arc(7, 7, 51, 51, start=90, extent=-360 * ratio,
                          style="arc", outline=ACCENT, width=4)
        self.context_label.configure(text=f"Context: {used:,} / {capacity:,}")

    def _ask_event(self, _event=None):
        self.ask()
        return "break"

    def ask(self):
        question = self.question.get("1.0", "end").strip()
        if not question:
            return
        self.chat_history.append({"role": "user", "text": question})
        self.chat_history.append({"role": "assistant", "text": ""})
        self._current_assistant_index = len(self.chat_history) - 1
        self._render_chat()
        self.question.configure(state="normal")
        self.question.delete("1.0", "end")
        self.ask_button.configure(state="disabled")
        self.model_combo.configure(state="disabled")
        for button in self.navigation_buttons:
            button.configure(state="disabled")
        self.status.configure(text="Searching your documents…")
        self._draw_context(0, MODEL_CATALOG[self.active_model_id]["context"])
        history = [
            {
                "role": item["role"],
                "content": item["text"].split("\n\nSources:\n", 1)[0],
            }
            for item in self.chat_history[:-2]
        ]
        threading.Thread(target=self._answer_worker, args=(question, history), daemon=True).start()

    def _answer_worker(self, question, history):
        stage = "preparing the answer"
        try:
            index, chunks = self.index, self.chunks
            if index is None or chunks is None:
                raise RuntimeError("The project index is not loaded.")
            if self.embedder is None:
                stage = "loading the document search model"
                self.embedder = rag.get_embedder()
            if self.llm is None:
                stage = "loading the language model"
                model = MODEL_CATALOG[self.active_model_id]
                self.llm = rag.get_llm(model_file=model["file"], context_size=model["context"])
            model = MODEL_CATALOG[self.active_model_id]
            stage = "searching the project documents"
            hits = rag.retrieve(question, self.embedder, index, chunks)
            context = "\n\n".join(
                f"[{number}] (source: {chunk['source']})\n{chunk['text']}"
                for number, (chunk, _) in enumerate(hits, start=1)
            )
            messages = rag.build_chat_messages(
                question, context, history, self.llm, model["context"]
            )
            stage = "counting prompt tokens"
            prompt_tokens = rag.count_chat_tokens(self.llm, messages)
            self._ui(self._draw_context, prompt_tokens, model["context"])
            self._ui(self._append_output, "")
            answer_parts = []
            stage = "generating the answer"
            for part in self.llm.create_chat_completion(
                messages=messages, temperature=0.2, max_tokens=rag.MAX_NEW_TOKENS, stream=True
            ):
                delta = part["choices"][0]["delta"].get("content")
                if delta:
                    answer_parts.append(delta)
                    self._ui(self._append_output, delta)
            sources = "\n\nSources:\n" + "\n".join(
                f"[{number}] {chunk['source']}  (score {score:.2f})"
                for number, (chunk, score) in enumerate(hits, start=1)
            )
            self._ui(self._append_output, sources)
            used = rag.count_chat_tokens(
                self.llm, messages + [{"role": "assistant", "content": "".join(answer_parts)}]
            )
            self._ui(self._draw_context, used, model["context"])
            self._ui(self._ask_finished, f"Done · approx. {used:,} of {model['context']:,} context tokens")
        except (Exception, SystemExit) as exc:
            version = sys.version.split()[0]
            self._ui(self._append_output,
                     f"Could not answer while {stage} (Python {version}):\n{exc}")
            self._ui(self._ask_finished, "There was a problem. See the answer panel for details.")

    def _append_output(self, text):
        if not hasattr(self, "_current_assistant_index"):
            return
        item = self.chat_history[self._current_assistant_index]
        item["text"] += text
        if self._current_assistant_index < len(self._message_labels):
            self._message_labels[self._current_assistant_index].configure(text=item["text"])
        self.after_idle(self._scroll_chat_bottom)

    def _ask_finished(self, status):
        self.ask_button.configure(state="normal")
        self.question.configure(state="normal")
        self.model_combo.configure(state="readonly")
        for button in self.navigation_buttons:
            button.configure(state="normal")
        self.status.configure(text=status)


if __name__ == "__main__":
    LilyApp().mainloop()
