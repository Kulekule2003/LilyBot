#!/usr/bin/env python3
"""
Offline agent loop on top of rag.py.

Design for small CPU models:
  * Step 0 is a forced search with the user's question (saves one LLM call).
  * Each later step is ONE short, schema-constrained JSON decision
    (llama.cpp grammar guarantees valid JSON and a valid tool name).
  * Hard step cap, duplicate-query guard, truncated observations.
  * The final answer is a separate streamed free-text call over the evidence.

Usage:
  python agent.py "question"       # one-shot
  python agent.py                  # interactive
  python agent.py -v "question"    # show the agent's steps
"""
import argparse
import ast
import json
import operator
import sys

import rag

MAX_STEPS = 3          # extra decision rounds after the forced first search
OBS_CHARS = 1500       # per-observation cap to protect the context window
EVIDENCE_LIMIT = 6     # passages handed to the final answer call

ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "action": {"type": "string", "enum": ["search", "calculate", "answer"]},
        "input": {"type": "string"},
    },
    "required": ["thought", "action", "input"],
}

AGENT_PROMPT = """You are a research agent working over a private document set.
Decide the single next action. Reply with JSON only: {"thought", "action", "input"}.

Actions:
- search: input is a NEW, more specific search query (not one already tried).
- calculate: input is an arithmetic expression, e.g. "1250 * 0.18".
- answer: the evidence so far is enough (or searching again won't help). input may be empty.

Keep "thought" to one short sentence."""

# --------------------------------- tools ----------------------------------
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv, ast.USub: operator.neg,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def calculate(expr: str) -> str:
    try:
        return str(_eval(ast.parse(expr, mode="eval").body))
    except Exception as e:
        return f"error: {e}"


class Agent:
    def __init__(self, threads=None, verbose=False):
        self.embs, self.chunks = rag.load_index()
        self.embedder = rag.get_embedder()
        self.llm = rag.get_llm(threads)
        self.verbose = verbose
        self.history = []

    def log(self, msg):
        if self.verbose:
            print(msg, file=sys.stderr)

    def search(self, query, evidence, k=3):
        hits = rag.retrieve(query, self.embedder, self.embs, self.chunks, k)
        lines = []
        for chunk, score in hits:
            key = hash(chunk["text"])
            if key not in evidence or evidence[key][1] < score:
                evidence[key] = (chunk, score)
            lines.append(f"- ({chunk['source']}) {chunk['text']}")
        return "\n".join(lines)[:OBS_CHARS]

    def decide(self, question, notes):
        prior = "\n\n".join(
            f"{message['role'].title()}: {message['content'][-600:]}"
            for message in self.history[-4:]
        )
        messages = [
            {"role": "system", "content": AGENT_PROMPT},
            {"role": "user", "content":
             f"Previous conversation:\n{prior or '(none)'}\n\nQuestion: {question}\n\n"
             "Steps so far:\n\n" + "\n\n".join(notes)},
        ]
        out = self.llm.create_chat_completion(
            messages=messages,
            temperature=0,
            max_tokens=200,
            response_format={"type": "json_object", "schema": ACTION_SCHEMA},
        )
        return json.loads(out["choices"][0]["message"]["content"])

    def run(self, question):
        evidence = {}   # hash(text) -> (chunk, best_score)
        calcs = []
        tried = {question.strip().lower()}

        # Resolve a follow-up with the latest exchange before the forced first retrieval.
        search_query = question
        if len(self.history) >= 2:
            previous = self.history[-2:]
            search_query = (
                f"{previous[0]['content']}\n{previous[1]['content'][-1200:]}\n"
                f"Follow-up question: {question}"
            )
        notes = [f"Action: search({search_query!r})\nObservation:\n{self.search(search_query, evidence)}"]

        for step in range(1, MAX_STEPS + 1):
            try:
                d = self.decide(question, notes)
            except Exception as e:  # truncated/invalid JSON -> just answer
                self.log(f"[step {step}] decision failed ({e}); answering")
                break
            self.log(f"[step {step}] {d['action']}: {d['input']!r}  # {d['thought']}")

            if d["action"] == "answer":
                break
            if d["action"] == "calculate":
                result = calculate(d["input"])
                calcs.append(f"{d['input']} = {result}")
                notes.append(f"Action: calculate({d['input']!r})\nObservation: {result}")
            elif d["action"] == "search":
                q = d["input"].strip().lower()
                if not q or q in tried:
                    self.log("  duplicate/empty query -> stop searching")
                    break
                tried.add(q)
                notes.append(f"Action: search({d['input']!r})\nObservation:\n{self.search(d['input'], evidence)}")

        answer = self.finish(question, evidence, calcs)
        self.history.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ])

    def finish(self, question, evidence, calcs):
        top = sorted(evidence.values(), key=lambda x: -x[1])[:EVIDENCE_LIMIT]
        context = "\n\n".join(f"[{i + 1}] (source: {c['source']})\n{c['text']}" for i, (c, _) in enumerate(top))
        if calcs:
            context += "\n\nCalculator results:\n" + "\n".join(calcs)
        messages = rag.build_chat_messages(question, context, self.history, self.llm)
        answer_parts = []
        for part in self.llm.create_chat_completion(
            messages=messages, temperature=0.2, max_tokens=rag.MAX_NEW_TOKENS, stream=True
        ):
            delta = part["choices"][0]["delta"].get("content")
            if delta:
                answer_parts.append(delta)
                print(delta, end="", flush=True)
        print("\n\nSources:")
        for i, (c, s) in enumerate(top):
            print(f"  [{i + 1}] {c['source']}  (score {s:.2f})")
        return "".join(answer_parts)


def main():
    ap = argparse.ArgumentParser(description="Offline RAG agent")
    ap.add_argument("question", nargs="?")
    ap.add_argument("--threads", type=int)
    ap.add_argument("-v", "--verbose", action="store_true", help="print agent steps to stderr")
    args = ap.parse_args()

    agent = Agent(args.threads, args.verbose)
    if args.question:
        agent.run(args.question)
        return
    print("Ask a question (empty line to quit).")
    while True:
        try:
            q = input("\n> ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not q:
            break
        agent.run(q)


if __name__ == "__main__":
    main()
