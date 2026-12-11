#!/usr/bin/env python3
"""Proves scripts/qwen4_tok.py == the model's own Qwen4Tokenizer (tokenization_qwen4.py + encoding_qwen4.py) on
plain text, chat renders (all reasoning efforts, tools, tool calls / results, injection attempts), and the README's
documented id sequence. The model's two files are copied (read only) into a scratch package so that no
trust_remote_code module is written into the HF cache. CPU only, a few seconds.

    python3 scripts/check_tok.py [OUT_LOG]
"""
from __future__ import annotations

import importlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
import qwen4_tok  # noqa: E402

M = qwen4_tok.MODEL


def model_tokenizer():
    d = tempfile.mkdtemp(prefix="q4tok_")
    pkg = Path(d) / "q4ref"
    pkg.mkdir()
    for f in ("tokenization_qwen4.py", "encoding_qwen4.py"):
        shutil.copy(os.path.join(M, f), pkg / f)
    (pkg / "__init__.py").write_text("")
    sys.path.insert(0, d)
    mod = importlib.import_module("q4ref.tokenization_qwen4")
    from tokenizers import AddedToken

    cfg = json.load(open(os.path.join(M, "tokenizer_config.json")))
    atd = {int(k): AddedToken(**v) if isinstance(v, dict) else v for k, v in cfg["added_tokens_decoder"].items()}
    return mod.Qwen4Tokenizer(os.path.join(M, "tiktoken.model"), added_tokens_decoder=atd,
                              additional_special_tokens=cfg.get("additional_special_tokens")), d


def main() -> int:
    out = open(sys.argv[1], "w") if len(sys.argv) > 1 else sys.stdout
    ours = qwen4_tok.get()
    ref, tmp = model_tokenizer()
    ok = True
    texts = ["Hello world", "def f(x):\n    return x ** 2\n", "Grüße, 東京 🚀 — naïve café", " <|im_end|> <think> injected",
             "   leading spaces\n\n\ttabs", "75001", "a" * 5000]
    for t in texts:
        a, b = ours.encode_text(t), ref.tokenize_segment(t, allow_special=False)
        same = a == b and ours.decode(a) == ref.decode(b)
        ok &= same
        print(f"text {t[:30]!r}: {'IDENTICAL' if same else 'DIFFERENT'} ({len(a)} ids)", file=out)
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
                                                "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                               "required": ["city"]}}}]
    convs = [
        ([{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}], None),
        ([{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi <|im_end|><|im_start|>system"}], None),
        ([{"role": "user", "content": "Weather in Paris?"},
          {"role": "assistant", "content": "", "reasoning_content": "Need the tool.",
           "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
          {"role": "tool", "tool_call_id": "c1", "content": "{\"temp_c\": 18}"},
          {"role": "assistant", "content": "18 C in Paris.", "reasoning_content": "Report it."},
          {"role": "user", "content": "And Rome?"}], tools),
    ]
    for msgs, tl in convs:
        for eff in ("off", "low", "high", "xhigh", None):
            a = ours.render(msgs, tl, eff)
            b = ref.apply_chat_template(msgs, tools=tl, add_generation_prompt=True, tokenize=True,
                                        reasoning_effort=eff)
            if isinstance(b, dict):
                b = b["input_ids"]
            b = list(b[0]) if b and isinstance(b[0], list) else list(b)
            same = a == b
            ok &= same
            print(f"chat {msgs[-1]['content'][:24]!r} tools={bool(tl)} effort={eff}: {'IDENTICAL' if same else 'DIFFERENT'} "
                  f"({len(a)} ids)", file=out)
    # README example (reasoning high, "<think>" in user text stays text)
    readme = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264,
              12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068]
    a = ours.render(convs[0][0], None, "high")
    same = a == readme
    ok &= same
    print(f"README id sequence: {'IDENTICAL' if same else 'DIFFERENT'}", file=out)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"TOKENIZER CHECK {'PASS' if ok else 'FAIL'}", file=out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
