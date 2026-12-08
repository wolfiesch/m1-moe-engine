"""Cross-check the C renderer's ids for the chat case against the pinned Python Qwen4ChatEncoder; records the verdict in receipt.json.
Run via make_case.sh (uv run --with tiktoken,numpy,tokenizers,jinja2 python3 reference_check.py DIR)."""
import json
import sys
from pathlib import Path

here = Path(sys.argv[1]).resolve()
root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "phase2/tests/tok"))
import common  # noqa: E402

rec = json.loads((here / "receipt.json").read_text())
enc = common.py_encoder()
segs = enc.encode(rec["messages"], None, add_generation_prompt=True, enable_thinking=None, reasoning_effort=None, preserve_thinking=True)
ids, _ = enc.to_tokens_and_labels(segs)
text = "".join(s.text for s in segs)
ok = ids == rec["input_ids"] and text == rec["rendered_text"]
rec["reference_check"] = {"reference": "phase2/fixtures/common/tokenizer/encoding_qwen4.py Qwen4ChatEncoder over phase1 Qwen4Tokenizer (tiktoken)",
                          "ids_equal": ids == rec["input_ids"], "text_equal": text == rec["rendered_text"], "n_tokens": len(ids)}
(here / "receipt.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
print("reference_check:", "ids and rendered text identical to the Python reference" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
