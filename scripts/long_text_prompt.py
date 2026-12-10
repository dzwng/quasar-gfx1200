#!/usr/bin/env python3
"""long_text_prompt.py N OUT : N-token plain-text prompt of real, distinct text (no repetition) for the
long-context benches: the model directory's text files (license, README, HF processing/tokenization sources,
as scripts/long_prompt.sh), then the Python standard library sources (English docstrings + code) in sorted
file order, each preceded by a '# ---- file: NAME' line. Pieces are tokenised separately and concatenated."""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tok  # noqa: E402

n, out = int(sys.argv[1]), sys.argv[2]
model = tok.MODEL
files = [os.path.join(model, f) for f in ("LICENSE.upstream", "README.md", "processing_qwen4.py", "tokenization_qwen4.py",
                                           "encoding_qwen4.py")]
stdlib = sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py")))
ids = []
used = 0
for i, f in enumerate(files + stdlib):
    try:
        text = open(f, encoding="utf-8").read()
    except (UnicodeDecodeError, OSError):
        continue
    head = "" if i == 0 else f"\n\n# ---- file: {os.path.basename(f)}\n"
    ids += tok.encode(head + text)
    used += 1
    if len(ids) >= n:
        break
if len(ids) < n:
    sys.exit(f"only {len(ids)} tokens available")
open(out, "w").write(" ".join(map(str, ids[:n])) + "\n")
print(f"[long_text_prompt] {n} tokens from {used} files -> {out}")
