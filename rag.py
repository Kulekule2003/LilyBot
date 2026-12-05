#!/usr/bin/env python3
"""
Local, CPU-only RAG pipeline.

  Embeddings : fastembed (ONNX Runtime) + BAAI/bge-small-en-v1.5   (~130 MB)
  Generator  : llama.cpp via llama-cpp-python + Qwen2.5-1.5B-Instruct Q4_K_M (~1 GB)
  Both load from ./models (see fetch_models.py); no network at runtime.
  Vector store: plain NumPy matrix on disk (fine up to ~100k chunks)

Usage:
  python rag.py ingest ./docs            # index .txt / .md / .pdf files
  python rag.py ask "What does X say about Y?"
  python rag.py chat                     # interactive loop
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Hard offline: never touch the network at runtime. (fetch_models.py sets this to "0".)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

# ----------------------------- configuration ------------------------------
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
LLM_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
LLM_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"

MODELS_DIR = Path(os.environ.get("RAG_MODELS_DIR", "models"))
INDEX_DIR = Path("rag_index")
CHUNK_WORDS = 200   # words per chunk
OVERLAP_WORDS = 40  # overlap between consecutive chunks
TOP_K = 4           # chunks passed to the LLM
N_CTX = 4096        # LLM context window
MAX_NEW_TOKENS = 512

SYSTEM_PROMPT = (
    "You are an assistant helping students revise for their papers. Use conversation history to resolve follow-up questions and references. "
    "For factual claims, the numbered document passages in the current message, never earlier assistant replies. Cite passages like [1] or [2]. "
    "If the passages do not contain the answer then give a suitable response but indicate that the provided sources dont mention that"
    "If the passages do not contain the answer, say you don't know. For greetings and ordinary small talk, answer naturally even when no passage is relevant."
    "If the passages are not relevant to the question , if the question is from another field not in our provided resources also give an answer but indicate that the sources dont mention it "
)


def _messages_for_counting(messages):
    return "\n".join(f"<{message['role']}>\n{message['content']}" for message in messages)


def count_chat_tokens(llm, messages):
    """Estimate chat tokens from serialized roles and content."""
    return len(llm.tokenize(_messages_for_counting(messages).encode("utf-8")))


def build_chat_messages(question, context, history, llm, context_size=N_CTX):
    """Include the newest complete conversation turns that fit the model context."""
    system = {"role": "system", "content": SYSTEM_PROMPT}
    current = {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
    normalized = []
    for item in history or []:
        if item.get("role") in {"user", "assistant"}:
            normalized.append({
                "role": item.get("role"),
                "content": item.get("content", item.get("text", "")),
            })
    turns = []
    for index in range(0, len(normalized) - 1, 2):
        user, assistant = normalized[index:index + 2]
        if (user["role"] == "user" and assistant["role"] == "assistant" and
                user["content"].strip() and assistant["content"].strip() and
                not assistant["content"].startswith("Could not answer while ")):
            turns.append((user, assistant))

    selected = []
    available = max(0, context_size - MAX_NEW_TOKENS - 256)
    for turn in reversed(turns):
        candidate = [system] + [message for pair in [turn] + selected for message in pair] + [current]
        if count_chat_tokens(llm, candidate) > available:
            break
        selected = [turn] + selected

    return [system] + [message for pair in selected for message in pair] + [current]


# ------------------------------ ingestion ---------------------------------
class _RecoverablePdfWarningFilter(logging.Filter):
    _INVALID_HEX_PREFIX = "Got invalid hex string: Odd-length string"
    _BROKEN_CMAP_PREFIX = "Skipping broken line "

    def __init__(self):
        super().__init__()
        self.suppressed_count = 0

    def filter(self, record):
        message = record.getMessage()
        malformed_hex = message.startswith(self._INVALID_HEX_PREFIX)
        malformed_cmap_line = (
            message.startswith(self._BROKEN_CMAP_PREFIX)
            and message.endswith("Odd-length string")
        )
        if record.name == "pypdf._cmap" and (malformed_hex or malformed_cmap_line):
            self.suppressed_count += 1
            return False
        return True


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        cmap_logger = logging.getLogger("pypdf._cmap")
        warning_filter = _RecoverablePdfWarningFilter()
        cmap_logger.addFilter(warning_filter)
        try:
            text = "\n".join(
                (page.extract_text() or "") for page in PdfReader(str(path)).pages
            )
        finally:
            cmap_logger.removeFilter(warning_filter)
        if warning_filter.suppressed_count:
            print(
                f"  PDF parser recovered from {warning_filter.suppressed_count} "
                f"malformed character-map entries in {path.name}; some characters may be missing."
            )
        return text
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS):
    words = text.split()
    step = max(1, size - overlap)
    chunks = []
    for i in range(0, len(words), step):
        piece = words[i:i + size]
        if piece:
            chunks.append(" ".join(piece))
        if i + size >= len(words):
            break
    return chunks


def get_embedder(local_files_only=True):
    from fastembed import TextEmbedding
    return TextEmbedding(
        model_name=EMBED_MODEL,
        cache_dir=str(MODELS_DIR / "fastembed"),
        threads=os.cpu_count(),
        local_files_only=local_files_only,
    )


def normalize(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=-1, keepdims=True), 1e-12, None)


def ingest(folder: str, index_dir=INDEX_DIR, progress_callback=None):
    root = Path(folder)
    files = [p for p in root.rglob("*") if p.suffix.lower() in {".txt", ".md", ".pdf"}]
    if not files:
        sys.exit(f"No .txt/.md/.pdf files found in {root}")

    chunks = []
    for file_number, f in enumerate(files, start=1):
        try:
            text = read_file(f)
        except Exception as e:  # keep going if one file is broken
            print(f"  skipped {f}: {e}")
            continue
        for c in chunk_text(text):
            chunks.append({"source": str(f), "text": c})
        print(f"  read {f}")
        if progress_callback:
            progress_callback("Reading documents", file_number, len(files))
    if not chunks:
        sys.exit(f"No readable text found in documents under {root}")

    print(f"Embedding {len(chunks)} chunks...")
    embedder = get_embedder()
    vectors_list = []
    texts = [c["text"] for c in chunks]
    for number, vector in enumerate(embedder.embed(texts), start=1):
        vectors_list.append(vector)
        if progress_callback:
            progress_callback("Vectorizing documents", number, len(texts))
    vectors = np.array(vectors_list, dtype=np.float32)

    index_path = Path(index_dir)
    index_path.mkdir(parents=True, exist_ok=True)
    np.save(index_path / "embeddings.npy", normalize(vectors))
    (index_path / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    print(f"Saved index to {index_path}/")


# ------------------------------ retrieval ---------------------------------
def load_index(index_dir=INDEX_DIR):
    index_path = Path(index_dir)
    if not (index_path / "embeddings.npy").exists():
        sys.exit("No index found. Run: python rag.py ingest <folder>")
    embs = np.load(index_path / "embeddings.npy")
    chunks = json.loads((index_path / "chunks.json").read_text(encoding="utf-8"))
    return embs, chunks


def retrieve(question, embedder, embs, chunks, k=TOP_K):
    q = np.array(list(embedder.query_embed([question]))[0], dtype=np.float32)
    q = normalize(q)
    scores = embs @ q
    top = np.argsort(-scores)[:k]
    return [(chunks[i], float(scores[i])) for i in top]


# ------------------------------ generation --------------------------------
def get_llm(threads=None, model_file=LLM_FILE, context_size=N_CTX, n_gpu_layers=0):
    from llama_cpp import Llama
    model_path = MODELS_DIR / "llm" / model_file
    if not model_path.exists():
        sys.exit(f"Model not found at {model_path}. Run fetch_models.py on a connected machine.")
    return Llama(
        model_path=str(model_path),
        n_ctx=context_size,
        n_threads=threads or max(1, (os.cpu_count() or 2) // 2),  # ~physical cores
        n_gpu_layers=n_gpu_layers,
        verbose=False,
    )


def answer(question, llm, embedder, embs, chunks, k=TOP_K, history=None):
    hits = retrieve(question, embedder, embs, chunks, k)
    context = "\n\n".join(
        f"[{i + 1}] (source: {h['source']})\n{h['text']}" for i, (h, _) in enumerate(hits)
    )
    messages = build_chat_messages(question, context, history, llm)
    stream = llm.create_chat_completion(
        messages=messages, temperature=0.2, max_tokens=MAX_NEW_TOKENS, stream=True
    )
    answer_parts = []
    for part in stream:
        delta = part["choices"][0]["delta"].get("content")
        if delta:
            answer_parts.append(delta)
            print(delta, end="", flush=True)
    print("\n\nSources:")
    for i, (h, s) in enumerate(hits):
        print(f"  [{i + 1}] {h['source']}  (score {s:.2f})")
    if history is not None:
        history.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": "".join(answer_parts)},
        ])


# --------------------------------- CLI ------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Local CPU RAG")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="index a folder of documents")
    p.add_argument("folder")

    p = sub.add_parser("ask", help="ask a single question")
    p.add_argument("question")
    p.add_argument("--threads", type=int)
    p.add_argument("-k", type=int, default=TOP_K)

    p = sub.add_parser("chat", help="interactive question loop")
    p.add_argument("--threads", type=int)
    p.add_argument("-k", type=int, default=TOP_K)

    args = ap.parse_args()

    if args.cmd == "ingest":
        ingest(args.folder)
        return

    embs, chunks = load_index()
    embedder = get_embedder()
    llm = get_llm(args.threads)

    if args.cmd == "ask":
        answer(args.question, llm, embedder, embs, chunks, args.k)
    else:
        history = []
        print("Ask a question (Ctrl-C or empty line to quit).")
        while True:
            try:
                q = input("\n> ").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if not q:
                break
            answer(q, llm, embedder, embs, chunks, args.k, history)


if __name__ == "__main__":
    main()
