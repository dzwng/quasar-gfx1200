#!/usr/bin/env python3
"""needle_prompt.py N OUTDIR [--depths 5,35,65,95] : long-context needle-in-a-haystack prompts (Phase 5).

Context: ~N tokens of real, distinct text (scripts/long_text_prompt.py sources: the model directory's text files,
then the Python standard library sources, each file once), with one distinct fact ("needle") inserted at each depth
(percent of the context), at a line boundary. The prompt is one chat turn (compat template, reasoning off):

    [template head] "Read the documents below ..." [CONTEXT with needles] "\\n\\nQuestion: ..." [template tail]

Outputs (token ids, whitespace separated):
    OUTDIR/prefix.ids   template head + intro + context  (the prefix-bank checkpoint: shared by every question)
    OUTDIR/q{i}.ids     prefix + question i + template tail
    OUTDIR/needles.tsv  i, depth %, token position, key answer string, question
The prefix length is printed and written to OUTDIR/prefix.len."""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tok  # noqa: E402

NEEDLES = [
    ("4817-QX", "Remember this fact: the access code for the Saturn archive is 4817-QX.",
     "What is the access code for the Saturn archive?"),
    ("Marisol Okonkwo", "Remember this fact: the chief engineer of Project Bluefin is named Marisol Okonkwo.",
     "What is the name of the chief engineer of Project Bluefin?"),
    ("147.525", "Remember this fact: the emergency radio frequency of Station Kepler is 147.525 MHz.",
     "What is the emergency radio frequency of Station Kepler?"),
    ("turquoise", "Remember this fact: the lighthouse on Vellmar Island is painted turquoise.",
     "What color is the lighthouse on Vellmar Island painted?"),
    ("Thursday", "Remember this fact: the Lisbon partner meeting was moved to Thursday at 3:45 pm.",
     "To which day was the Lisbon partner meeting moved?"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("out")
    ap.add_argument("--depths", default="5,35,65,95")
    a = ap.parse_args()
    depths = [float(x) for x in a.depths.split(",")]
    os.makedirs(a.out, exist_ok=True)
    t = tok.tokenizer()
    # template head / tail around the user message
    mark = "@@@USER_MESSAGE@@@"
    text = t.apply_chat_template([{"role": "system", "content": "Reasoning effort is set to off."},
                                  {"role": "user", "content": mark}], add_generation_prompt=True, tokenize=False,
                                 reasoning_effort="off")
    head_txt, tail_txt = text.split(mark)
    check = tok.chat("hello", "Reasoning effort is set to off.", "off")
    assert tok.encode(head_txt + "hello" + tail_txt) == check, "template encoding mismatch"
    head = tok.encode(head_txt)
    intro = tok.encode("Read the documents below carefully. Somewhere in them a few facts are stated; you will be "
                       "asked about one of them.\n\n")
    tail = tok.encode(tail_txt)
    # context pieces (file by file) until n tokens
    model = tok.MODEL
    files = [os.path.join(model, f) for f in ("LICENSE.upstream", "README.md", "processing_qwen4.py",
                                              "tokenization_qwen4.py", "encoding_qwen4.py")]
    stdlib_dir = os.path.dirname(os.__file__)
    stdlib = sorted(glob.glob(os.path.join(stdlib_dir, "*.py"))) + sorted(glob.glob(os.path.join(stdlib_dir, "*", "*.py")))
    budget = a.n - len(head) - len(intro) - 64 * len(depths)
    ctx = []
    for i, f in enumerate(files + stdlib):
        try:
            txt = open(f, encoding="utf-8").read()
        except (UnicodeDecodeError, OSError):
            continue
        h = "" if i == 0 else f"\n\n# ---- file: {os.path.basename(f)}\n"
        ctx += tok.encode(h + txt)
        if len(ctx) >= budget:
            break
    if len(ctx) < budget:
        sys.exit(f"only {len(ctx)} context tokens available")
    ctx = ctx[:budget]
    # needles at line boundaries near each depth (shallowest first; later insertions are deeper, so the recorded
    # positions of earlier needles stay valid)
    orig = len(ctx)
    rows = []
    added = 0
    for k, d in sorted(enumerate(depths), key=lambda x: x[1]):
        p = int(orig * d / 100.0) + added
        while p < len(ctx) - 1 and "\n" not in t.decode([ctx[p]]):
            p += 1
        p += 1  # after the newline token
        key, fact, q = NEEDLES[k]
        ids = tok.encode("\n" + fact + "\n")
        ctx[p:p] = ids
        added += len(ids)
        rows.append((k, d, p, key, q))
    prefix = head + intro + ctx
    rows.sort()
    with open(os.path.join(a.out, "prefix.ids"), "w") as f:
        f.write(" ".join(map(str, prefix)) + "\n")
    with open(os.path.join(a.out, "prefix.len"), "w") as f:
        f.write(f"{len(prefix)}\n")
    with open(os.path.join(a.out, "needles.tsv"), "w") as f:
        for k, d, p, key, q in rows:
            qi = tok.encode("\n\nQuestion: " + q + " Answer briefly, using only the documents above.") + tail
            with open(os.path.join(a.out, f"q{k}.ids"), "w") as g:
                g.write(" ".join(map(str, prefix + qi)) + "\n")
            f.write(f"{k}\t{d}\t{len(head) + len(intro) + p}\t{key}\t{q}\t{len(prefix) + len(qi)}\n")
    print(f"[needle_prompt] prefix {len(prefix)} tokens; needles at " +
          ", ".join(f"{d:.0f}% (pos {len(head) + len(intro) + p})" for k, d, p, key, q in rows) + f" -> {a.out}")


if __name__ == "__main__":
    main()
