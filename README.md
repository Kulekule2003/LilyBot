# Lily(Local Intelligence LibrarY)Bot

Lily is a local document assistant. It indexes PDF, Markdown, and text files, then answers questions using those documents and a local language model.

## Desktop app

Install the Python dependencies into the Python 3.9 environment, then launch the new Qt Quick desktop UI:

```powershell
py -3.9 -m pip install -r requirements.txt
py -3.9 qt_ui.py
```

The earlier Tkinter interface is still available with `python ui.py` while the Qt interface is being refined.

On first launch, select one or more generation models and choose **Download selected models**. Lily downloads the embedding model and selected GGUF files into `models/`; an internet connection is needed for this step. The listed file sizes and RAM needs are estimates. Later launches reuse downloaded models.

Create a project, add `.pdf`, `.md`, or `.txt` documents, and select **Next: build search index**. Lily copies the documents into that project's `docs/` folder and saves its index in `rag_index/`. Project files stay on this computer.

Repeated recoverable PDF character-map warnings are summarized per file; other PDF parser warnings and read errors remain visible.

The Qt chat keeps recent conversation turns in the current session, streams answers, shows cited sources in expandable lists, displays an elapsed response timer, and estimates context-window usage for the selected model. Older turns are trimmed when the model's context budget gets tight.

Each Qt chat question appends detailed stage timings, token counts, and generation speed to `performance.csv` in the repository root.

## Command line

The existing command-line workflows remain available:

```powershell
python rag.py ingest .\docs
python rag.py ask "What does the document say?"
python rag.py chat
python agent.py "What does the document say?"
```

`python fetch_models.py` can also pre-download the default models on an internet-connected machine for transfer to an offline computer.

# LilyBot
