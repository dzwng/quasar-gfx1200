#!/usr/bin/env python3
"""Exact Qwen4 tokenizer + chat encoder for the server (no transformers, no torch: small RSS, ~1 s start).

* Tokenizer: the model's own `tokenization_qwen4.Qwen4Tokenizer` BPE (tiktoken over $MODEL/tiktoken.model, the same
  pre-tokenisation regex, special ids from tokenizer_config.json, vocabulary 248,320). Re-stated here in ~30 lines so
  that no `trust_remote_code` module has to be copied into the HF cache; `scripts/check_tok.py` proves it produces
  the same ids as the model's class (and as the README examples).
* Chat encoder: the model's own `encoding_qwen4.py` (`Qwen4ChatEncoder`), imported from the model directory (read
  only). It renders segments with `allow_special` flags: protocol delimiters become control tokens, message text never
  does (anti-injection), exactly the ids the model was trained on. The compat Jinja template is NOT used (its README
  says re-tokenising the rendered string does not reproduce the encoder's ids).
* Response parsing: control token ids (<think> </think> <tool_call> </tool_call> <|im_end|>), as
  `encoding_qwen4.parse_assistant_response_ids` does, but incremental (streaming).
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

MODEL = os.environ.get("MODEL", "/home/zwng/Documents/Models/qwen4-35b-a3b/uncens--dealignai--nvfp4")

PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
NUM_RESERVED = 276


def _load_encoding_module(model: str):
    spec = importlib.util.spec_from_file_location("encoding_qwen4", os.path.join(model, "encoding_qwen4.py"))
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["encoding_qwen4"] = mod  # dataclasses resolve the module by name
    spec.loader.exec_module(mod)  # stdlib-only module (json, re, dataclasses)
    return mod


class Qwen4Tok:
    def __init__(self, model: str = MODEL):
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe

        cfg = json.load(open(os.path.join(model, "tokenizer_config.json")))
        known = {int(k): (v["content"] if isinstance(v, dict) else str(v))
                 for k, v in (cfg.get("added_tokens_decoder") or {}).items()}
        ranks = load_tiktoken_bpe(os.path.join(model, "tiktoken.model"))
        first = len(ranks)
        self.special = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(first, first + NUM_RESERVED)}
        self.enc = tiktoken.Encoding(name="tiktoken.model", pat_str=PAT_STR, mergeable_ranks=ranks,
                                     special_tokens=self.special)
        if self.enc.n_vocab != 248320:
            raise ValueError(f"unexpected Qwen4 vocabulary size {self.enc.n_vocab}")
        self.id_of = self.special
        self.name_of = {v: k for k, v in self.special.items()}
        self.mod = _load_encoding_module(model)
        self.chat = self.mod.Qwen4ChatEncoder(self)

    # ---- TokenizerProtocol of encoding_qwen4
    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special:
            return self.enc.encode(text, allowed_special="all")
        return self.enc.encode(text, disallowed_special=())

    def decode(self, ids, **_kw) -> str:
        ids = [ids] if isinstance(ids, int) else list(ids)
        return self.enc.decode(ids)

    def decode_bytes(self, ids) -> bytes:
        return self.enc.decode_bytes(list(ids))

    def encode_text(self, text: str) -> list[int]:
        """Plain data text (control-token strings stay text)."""
        return self.tokenize_segment(text, allow_special=False)

    def encode_with_specials(self, text: str) -> list[int]:
        return self.tokenize_segment(text, allow_special=True)

    def render(self, messages: list[dict], tools: list | None, effort: str | None) -> list[int]:
        return self.chat.render_tokens(messages, tools or None, add_generation_prompt=True, reasoning_effort=effort)

    def render_segments(self, messages: list[dict], tools: list | None, effort: str | None):
        return self.chat.encode(messages, tools or None, add_generation_prompt=True, reasoning_effort=effort)


_TOK: Qwen4Tok | None = None


def get() -> Qwen4Tok:
    global _TOK
    if _TOK is None:
        _TOK = Qwen4Tok()
    return _TOK


if __name__ == "__main__":
    import sys

    t = get()
    ids = t.render([{"role": "user", "content": " ".join(sys.argv[1:]) or "Hello"}], None, "high")
    print(ids)
    print(repr(t.decode(ids)))
