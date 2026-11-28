#!/usr/bin/env python3
"""
Run ONCE on a machine with internet. Downloads everything into ./models,
which you then copy to the offline machine (USB, internal mirror, etc.).

  python fetch_models.py
"""
import os

os.environ["HF_HUB_OFFLINE"] = "0"  # must be set before importing rag / hf libs

from pathlib import Path

from fastembed import TextEmbedding
from huggingface_hub import hf_hub_download

import rag  # reuses the model names so downloads and runtime never drift apart

models = rag.MODELS_DIR
(models / "llm").mkdir(parents=True, exist_ok=True)

print(f"[1/2] Embedding model: {rag.EMBED_MODEL}")
TextEmbedding(model_name=rag.EMBED_MODEL, cache_dir=str(models / "fastembed"))

print(f"[2/2] LLM: {rag.LLM_REPO}/{rag.LLM_FILE}")
hf_hub_download(repo_id=rag.LLM_REPO, filename=rag.LLM_FILE, local_dir=str(models / "llm"))

total = sum(f.stat().st_size for f in Path(models).rglob("*") if f.is_file())
print(f"\nDone. {models}/ is {total / 1e9:.2f} GB - copy it next to rag.py on the offline machine.")
