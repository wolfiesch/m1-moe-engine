# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Generate the "self" domain: the model's own reasoning and answers.

Decode-time routing on a real machine is dominated by tokens the model writes itself
(thinking plus answer), so the corpus needs some. Sends prompts to a running
llama-server (OpenAI-compatible, --jinja) and writes each finished conversation as a
ChatML document, appending rows to the corpus manifest.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import urllib.request
from pathlib import Path

PROMPTS = [
    "Write a Python function that merges overlapping intervals, with tests. Explain the complexity.",
    "My Rust program deadlocks when two threads lock two mutexes. Explain why and show a fix.",
    "Plan a 3-day trip to Kyoto in autumn on a moderate budget.",
    "Prove that the square root of 2 is irrational, then generalize to the square root of any non-square integer.",
    "A store sells pens at 3 for $4 and notebooks at 2 for $5. I spend exactly $33 on 15 items. How many of each did I buy?",
    "Explain how a B-tree differs from a binary search tree and why databases use B-trees.",
    "Write a SQL query that returns each customer's second most recent order, and explain edge cases.",
    "Refactor this JavaScript to use async/await: fetch(url).then(r => r.json()).then(d => render(d)).catch(e => log(e))",
    "Summarize the causes of the 2008 financial crisis for a high school student.",
    "Design a rate limiter for an API gateway that handles 50k requests per second. Discuss trade-offs.",
    "Translate into German and French, then explain any idioms: 'It is raining cats and dogs, so let's call it a day.'",
    "You have tools: get_weather(city), search_flights(from, to, date). A user asks: 'Find me a flight from Boston to Denver next Friday and tell me if I need a jacket.' Show the tool calls you would make and the final reply.",
]


def chat(server: str, prompt: str, max_tokens: int) -> dict:
    body = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.95,
    }).encode()
    req = urllib.request.Request(f"{server}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        return json.loads(r.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:18080")
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--parallel", type=int, default=4)
    args = ap.parse_args()

    docs = args.corpus / "docs"
    manifest = args.corpus / "manifest_self.tsv"
    rows = []
    with cf.ThreadPoolExecutor(args.parallel) as pool:
        futs = {pool.submit(chat, args.server, p, args.max_tokens): i for i, p in enumerate(PROMPTS)}
        for fut in cf.as_completed(futs):
            i = futs[fut]
            resp = fut.result()
            msg = resp["choices"][0]["message"]
            think = msg.get("reasoning_content") or ""
            answer = msg.get("content") or ""
            text = f"<|im_start|>user\n{PROMPTS[i]}<|im_end|>\n<|im_start|>assistant\n<think>\n{think}\n</think>\n\n{answer}<|im_end|>\n"
            doc_id = f"self-{i:04d}"
            path = docs / f"{doc_id}.txt"
            path.write_text(text, encoding="utf-8")
            rows.append(f"{doc_id}\tself\t{path.resolve()}\n")
            usage = resp.get("usage", {})
            timings = resp.get("timings", {})
            print(f"{doc_id}: {usage.get('completion_tokens')} tokens, {timings.get('predicted_per_second', 0):.1f} tok/s", flush=True)
    manifest.write_text("".join(sorted(rows)), encoding="utf-8")


if __name__ == "__main__":
    main()
