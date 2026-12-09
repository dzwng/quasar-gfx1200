#!/usr/bin/env python3
"""Tokenizer helper for quasar (the C++ engine works on token ids only).

Uses $MODEL/tokenizer-compat/tokenizer.json (HF `tokenizers` backend) and the compat chat template
(tokenizer-compat/chat_template.jinja, rendered by transformers' chat-template machinery because it uses
the `{% generation %}` extension). Special tokens (verified): <|endoftext|>=248044 (BOS/EOS),
<|im_start|>=248045, <|im_end|>=248046, <think>=248068, </think>=248069. Generation stops on 248046 / 248044.
The generation prompt is '<|im_start|>assistant\\n<think>' (+ '</think>' when reasoning effort is 'off').

CLI:
  tok.py encode "text" [--out FILE]               raw text -> ids (no special tokens added)
  tok.py chat "user message" [--system S] [--effort off|low|high|xhigh] [--out FILE]
  tok.py decode FILE|ids...                         ids -> text
Token files are whitespace-separated decimal ids.
"""
import argparse
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

MODEL = os.environ.get("MODEL", "/home/zwng/Documents/Models/qwen4-35b-a3b/uncens--dealignai--nvfp4")
EOS_IDS = (248046, 248044)

_TOK = None


def tokenizer():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer

        _TOK = AutoTokenizer.from_pretrained(os.path.join(MODEL, "tokenizer-compat"))
    return _TOK


def encode(text: str) -> list[int]:
    return list(tokenizer().encode(text, add_special_tokens=False))


def decode(ids, skip_special=False) -> str:
    return tokenizer().decode(list(ids), skip_special_tokens=skip_special)


def chat(user: str, system: str | None = None, effort: str = "off") -> list[int]:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    text = tokenizer().apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, reasoning_effort=effort)
    return encode(text)


def read_ids(path: str) -> list[int]:
    with open(path) as f:
        return [int(t) for t in f.read().split()]


def write_ids(path: str, ids) -> None:
    with open(path, "w") as f:
        f.write(" ".join(str(int(i)) for i in ids) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("text")
    e.add_argument("--out")
    c = sub.add_parser("chat")
    c.add_argument("text")
    c.add_argument("--system")
    c.add_argument("--effort", default="off", choices=["off", "low", "high", "xhigh"])
    c.add_argument("--out")
    d = sub.add_parser("decode")
    d.add_argument("ids", nargs="+")
    a = ap.parse_args()
    if a.cmd == "decode":
        ids = read_ids(a.ids[0]) if len(a.ids) == 1 and os.path.exists(a.ids[0]) else [int(x) for x in a.ids]
        sys.stdout.write(decode(ids) + "\n")
        return
    ids = encode(a.text) if a.cmd == "encode" else chat(a.text, a.system, a.effort)
    if a.out:
        write_ids(a.out, ids)
        print(f"{len(ids)} tokens -> {a.out}")
    else:
        print(" ".join(map(str, ids)))


if __name__ == "__main__":
    main()
