#!/usr/bin/env python3
"""Host-heap soak of the running server (scripts/serve.sh): many requests (multi-turn chats exercising live reuse,
checkpoint branches, regenerations, every spec mode, temperatures, cancels) until >= TOKENS completion tokens; the
engine's STATS (RSS, anonymous RSS, MemAvailable, VRAM) and the server's RSS are sampled every few requests.
Drift = last sample - first sample after warm-up (request 10).

    python3 scripts/soak_server.py [--base http://127.0.0.1:8080] [--tokens 20000] [--out logs/p6/soak]
"""
import argparse
import json
import random
import time
import urllib.request
from pathlib import Path

TOPICS = ["the history of the printing press", "how a B-tree index works", "a short poem about rain on a tin roof",
          "the difference between TCP and UDP", "how to make a sourdough starter", "the causes of the 1929 crash",
          "a Rust function that reverses a linked list", "why the sky is blue", "the plot of a heist story set on Mars",
          "how public-key cryptography works", "a SQL query for the top 5 customers by revenue", "how vaccines train "
          "the immune system", "an explanation of the CAP theorem", "a bash one-liner to find large files"]


def post(base, body, timeout=900):
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def stream_cancel(base, body, n_chunks):
    body = dict(body, stream=True)
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=900)
    got = 0
    for ln in r:
        if ln.startswith(b"data: {") and b'"delta"' in ln:
            got += 1
            if got >= n_chunks:
                break
    r.close()  # disconnect -> the server cancels the request
    return got


def stats(base):
    with urllib.request.urlopen(base + "/stats", timeout=600) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--tokens", type=int, default=20000)
    ap.add_argument("--out", default="logs/p6/soak")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "soak.log", "w")
    rng = random.Random(7)
    total, nreq, ncancel, samples, t0 = 0, 0, 0, [], time.time()
    chat = []
    specs = ["default", "off", "pld", "default", "default"]

    def sample():
        s = stats(a.base)
        s.update(req=nreq, tokens=total, t=round(time.time() - t0, 1))
        samples.append(s)
        print(json.dumps({k: s.get(k) for k in ("req", "tokens", "t", "rss_gib", "rss_anon_mib", "hwm_gib", "memavail_gib",
                                                 "vram_gib", "ctx", "server_rss_mib")}), file=log, flush=True)

    sample()
    while total < a.tokens:
        r = rng.random()
        if not chat or r < 0.25 or len(chat) > 8:
            chat = [{"role": "user", "content": f"Tell me about {rng.choice(TOPICS)}."}]
        body = {"messages": chat, "max_tokens": rng.choice([128, 256, 400]), "spec": rng.choice(specs),
                "temperature": rng.choice([0, 0.7, 1.0]), "seed": rng.randrange(1 << 30),
                "reasoning_effort": rng.choice(["off", "off", "low"])}
        if rng.random() < 0.06:
            ncancel += 1
            stream_cancel(a.base, body, rng.randint(3, 30))
            nreq += 1
            continue
        res = post(a.base, body)
        nreq += 1
        u = res["usage"]
        total += u["completion_tokens"]
        msg = res["choices"][0]["message"]
        print(f"req {nreq}: prompt {u['prompt_tokens']} cached {u['prompt_tokens_details']['cached_tokens']} gen "
              f"{u['completion_tokens']} {res['timings']['predicted_per_second']} tok/s spec {res['timings']['spec']} "
              f"finish {res['choices'][0]['finish_reason']}", file=log, flush=True)
        if rng.random() < 0.15:
            continue  # regenerate the same turn next time (checkpoint hit)
        chat = chat + [{"role": "assistant", "content": msg.get("content") or ""},
                       {"role": "user", "content": rng.choice(["Go on.", "Summarise that in one line.",
                                                               "Give an example.", "Why?"])}]
        if nreq % 10 == 0:
            sample()
    sample()
    base = next((s for s in samples if s["req"] >= 10), samples[0])
    last = samples[-1]
    res = {"requests": nreq, "cancelled": ncancel, "completion_tokens": total, "wall_s": round(time.time() - t0, 1),
           "rss_gib_first": base["rss_gib"], "rss_gib_last": last["rss_gib"],
           "rss_drift_mib": round((last["rss_gib"] - base["rss_gib"]) * 1024, 1),
           "anon_drift_mib": round(last["rss_anon_mib"] - base["rss_anon_mib"], 1),
           "server_rss_mib_first": base["server_rss_mib"], "server_rss_mib_last": last["server_rss_mib"],
           "memavail_min_gib": min(s["memavail_gib"] for s in samples), "vram_gib_max": max(s["vram_gib"] for s in samples)}
    print("SOAK " + json.dumps(res), file=log, flush=True)
    print("SOAK " + json.dumps(res))


if __name__ == "__main__":
    main()
