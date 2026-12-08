# /// script
# requires-python = ">=3.11"
# dependencies = ["pyarrow>=17", "huggingface_hub>=0.30"]
# ///
"""Build the Phase 0 routing-trace corpus.

Writes one UTF-8 text file per document plus manifest.tsv ("id<TAB>domain<TAB>path").
Every document is rendered in Qwen ChatML (<|im_start|>role ... <|im_end|>), so the
trace tool sees the same control tokens a chat session would.

Domains and approximate token budgets (chars/4 heuristic; the trace tool reports
real counts):
  chat   ultrachat_200k test_sft, multi-turn conversations
  tools  hermes-function-calling-v1, tool definitions + calls + tool responses
  code   source files from a local repository, as code-review requests
  long   wikitext-103 test articles, as long summarization requests
  multi  aya_dataset test, non-English prompt/answer pairs
The "self" domain (the model's own reasoning output) is produced separately by
gen_self.py, because it needs the model running.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

CHARS_PER_TOKEN = 4.0


def turn(role: str, content: str) -> str:
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"


class Writer:
    def __init__(self, out: Path) -> None:
        self.out = out
        (out / "docs").mkdir(parents=True, exist_ok=True)
        self.rows: list[tuple[str, str, Path]] = []
        self.chars: dict[str, int] = {}

    def add(self, domain: str, text: str) -> None:
        doc_id = f"{domain}-{sum(1 for r in self.rows if r[1] == domain):04d}"
        path = self.out / "docs" / f"{doc_id}.txt"
        path.write_text(text, encoding="utf-8")
        self.rows.append((doc_id, domain, path))
        self.chars[domain] = self.chars.get(domain, 0) + len(text)

    def tokens(self, domain: str) -> float:
        return self.chars.get(domain, 0) / CHARS_PER_TOKEN

    def finish(self) -> None:
        with (self.out / "manifest.tsv").open("w", encoding="utf-8") as f:
            for doc_id, domain, path in self.rows:
                f.write(f"{doc_id}\t{domain}\t{path.resolve()}\n")


def ds_file(repo: str, filename: str) -> str:
    return hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset")


def build_chat(w: Writer, budget: int, rng: random.Random) -> None:
    table = pq.read_table(ds_file("HuggingFaceH4/ultrachat_200k", "data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet"))
    rows = table.column("messages").to_pylist()
    rng.shuffle(rows)
    for messages in rows:
        if w.tokens("chat") >= budget:
            break
        text = turn("system", "You are a helpful assistant.")
        for m in messages:
            text += turn(m["role"], m["content"])
        w.add("chat", text)


def build_tools(w: Writer, budget: int, rng: random.Random) -> None:
    data = json.loads(Path(ds_file("NousResearch/hermes-function-calling-v1", "func-calling.json")).read_text())
    rng.shuffle(data)
    role_map = {"system": "system", "human": "user", "gpt": "assistant", "tool": "user"}
    for item in data:
        if w.tokens("tools") >= budget:
            break
        text = ""
        for m in item["conversations"]:
            role = role_map.get(m["from"])
            if role is None:
                continue
            content = m["value"]
            if m["from"] == "tool" and "<tool_response>" not in content:
                content = f"<tool_response>\n{content}\n</tool_response>"
            text += turn(role, content)
        if text:
            w.add("tools", text)


def build_code(w: Writer, budget: int, root: Path, rng: random.Random) -> None:
    files = [p for ext in ("*.py", "*.rs", "*.ts", "*.c", "*.cpp") for p in root.rglob(ext)]
    files = [p for p in files if 2_000 <= p.stat().st_size <= 60_000 and "/." not in str(p) and "node_modules" not in str(p) and "/target/" not in str(p)]
    rng.shuffle(files)
    asks = [
        "Review this file. Point out bugs and suggest concrete fixes.",
        "Explain what this code does and how it could be simplified.",
        "Add error handling where it is missing in this file.",
    ]
    for p in files:
        if w.tokens("code") >= budget:
            break
        try:
            src = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        lang = p.suffix.lstrip(".")
        text = turn("system", "You are an expert software engineer.")
        text += turn("user", f"{rng.choice(asks)}\n\n`{p.name}`:\n```{lang}\n{src}\n```")
        w.add("code", text)


def build_long(w: Writer, budget: int, doc_tokens: int) -> None:
    table = pq.read_table(ds_file("Salesforce/wikitext", "wikitext-103-raw-v1/test-00000-of-00001.parquet"))
    body = "".join(table.column("text").to_pylist())
    chunk = int(doc_tokens * CHARS_PER_TOKEN)
    pos = 0
    while w.tokens("long") < budget and pos + chunk <= len(body):
        article = body[pos : pos + chunk]
        pos += chunk
        text = turn("system", "You are a helpful assistant.")
        text += turn("user", "Summarize the following text, then list its key facts.\n\n" + article)
        w.add("long", text)


def build_multi(w: Writer, budget: int, rng: random.Random) -> None:
    table = pq.read_table(ds_file("CohereLabs/aya_dataset", "data/test-00000-of-00001.parquet"))
    rows = [r for r in table.to_pylist() if r.get("language") not in ("English", None)]
    rng.shuffle(rows)
    batch: list[dict] = []
    for r in rows:
        if w.tokens("multi") >= budget:
            break
        batch.append(r)
        if len(batch) == 6:
            text = turn("system", "You are a helpful assistant.")
            for b in batch:
                text += turn("user", b["inputs"]) + turn("assistant", b["targets"])
            w.add("multi", text)
            batch = []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--code-root", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--chat", type=int, default=60_000)
    ap.add_argument("--tools", type=int, default=30_000)
    ap.add_argument("--code", type=int, default=40_000)
    ap.add_argument("--long", type=int, default=32_000)
    ap.add_argument("--long-doc", type=int, default=16_000)
    ap.add_argument("--multi", type=int, default=25_000)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    w = Writer(args.out)
    build_chat(w, args.chat, rng)
    build_tools(w, args.tools, rng)
    build_code(w, args.code, args.code_root, rng)
    build_long(w, args.long, args.long_doc)
    build_multi(w, args.multi, rng)
    w.finish()
    for domain in ("chat", "tools", "code", "long", "multi"):
        n = sum(1 for r in w.rows if r[1] == domain)
        print(f"{domain:6s} docs={n:4d} ~tokens={w.tokens(domain):9.0f}")


if __name__ == "__main__":
    main()
