#!/usr/bin/env bash
# Measures whether the CPU vision sidecar fits next to the running (idle) engine: starts the server with --vision,
# sends one image request (data: URL) and one text follow-up, samples MemAvailable / swap every second, stops the
# server. Output: logs/p6/final/vision/summary.log
#   IMG=logs/p5/vision/shapes.png  MAXCTX=32768
set -uo pipefail
cd "$(dirname "$0")/.."
D=logs/p6/final/vision; mkdir -p "$D"; SUM="$D/summary.log"; : > "$SUM"
IMG="${IMG:-logs/p5/vision/shapes.png}"
say() { echo "$*" | tee -a "$SUM"; }
scripts/serve.sh --vision --max-ctx "${MAXCTX:-32768}" --port 8080 --engine-log "$D/engine.log" > "$D/server.log" 2>&1 &
for _ in $(seq 120); do curl -s -m 2 127.0.0.1:8080/health | grep -q '"ok"' && break; sleep 2; done
say "server: $(curl -s 127.0.0.1:8080/health | jq -c '{status,server_rss_mib,engine}')"
say "MemAvailable idle with engine loaded: $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB, swap used $(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo) MiB"
( m=999999; while [ ! -f "$D/done" ]; do a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); [ "$a" -lt "$m" ] && m=$a && echo "$m" > "$D/memmin"; sleep 1; done ) &
rm -f "$D/done"
vmstat -S M 2 > "$D/vmstat.log" & VM=$!
B64=$(base64 -w0 "$IMG")
jq -n --arg u "data:image/png;base64,$B64" '{messages:[{role:"user",content:[{type:"image_url",image_url:{url:$u}},
  {type:"text",text:"Describe this image in two sentences."}]}],temperature:0,max_tokens:200,reasoning_effort:"off"}' > "$D/req.json"
t0=$(date +%s.%N)
curl -s -m 1200 -H 'Content-Type: application/json' -d @"$D/req.json" 127.0.0.1:8080/v1/chat/completions > "$D/resp.json"
t1=$(date +%s.%N)
say "image request: $(printf '%.1f' "$(echo "$t1 - $t0" | bc -l)") s; prompt $(jq .usage.prompt_tokens "$D/resp.json") tokens, $(jq -r .timings.spec "$D/resp.json"), finish $(jq -r '.choices[0].finish_reason' "$D/resp.json")"
say "answer: $(jq -r '.choices[0].message.content // .error.message' "$D/resp.json" | tr '\n' ' ' | cut -c1-400)"
jq -n '{messages:[{role:"user",content:"Say hello in French."}],temperature:0,max_tokens:30,reasoning_effort:"off"}' > "$D/req2.json"
say "text request after it: $(curl -s -m 600 -H 'Content-Type: application/json' -d @"$D/req2.json" 127.0.0.1:8080/v1/chat/completions | jq -c '{c:.choices[0].message.content,cached:.usage.prompt_tokens_details.cached_tokens}')"
touch "$D/done"; sleep 2; kill $VM 2>/dev/null
say "MemAvailable minimum during the sidecar run (1 s sampler): $(cat "$D/memmin") MiB"
python3 - "$D/vmstat.log" <<'PY' | tee -a "$SUM"
import sys
rows = [l.split() for l in open(sys.argv[1]) if l.split() and l.split()[0].isdigit()]
si = [int(r[6]) for r in rows]; so = [int(r[7]) for r in rows]
print(f"vmstat 2 s: {len(rows)} samples, swap-in max {max(si, default=0)}, swap-out max {max(so, default=0)} MiB/s")
PY
grep -h "sidecar\|memguard" "$D/server.log" "$D/engine.log" 2>/dev/null | tail -5 | tee -a "$SUM"
say "STATS: $(curl -s 127.0.0.1:8080/stats | jq -c '{rss_gib,memavail_gib,vram_gib}')"
pkill -INT -f "scripts/quasar_server.py"; for _ in $(seq 60); do pgrep -x quasar >/dev/null || break; sleep 1; done
say "server stopped"
