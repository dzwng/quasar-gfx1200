#!/usr/bin/env bash
# Phase 6 final suite on the final binary (build/quasar). Sections run strictly one after another (one GPU process at
# a time; the CPU reference only inside run_all_gates' own sequential steps). Summary: logs/p6/final/summary.log
#   SECTIONS="tok spec prefix p3 sampler serve bench bench64 vision server needle256 gates onem"   (default: all; onem
#   only collects the result of scripts/run_1m_p6.sh)
#   tok       tokenizer equivalence (scripts/check_tok.py) + server text-layer unit tests (pytest, CPU)
#   spec      spec == spec-off bit-exactness, 256 tokens, every drafter mode (scripts/run_spec_gate.sh)
#   prefix    prefix-bank restore == fresh (scripts/run_prefix_gate.sh)
#   p3        Phase-3 identity (scripts/run_p3_identity.sh; logs/p3/identity)
#   sampler   spec == off at T=1.0 / pure temperature / tight nucleus / hot sampler (scripts/run_sampler_gate.sh)
#   vision    --vision server: sidecar next to the idle engine, MemAvailable minimum (scripts/vision_server_test.sh)
#   serve     serve-mode exactness gate: 16 serve requests (live / checkpoint / bank reuse, cancel, every spec mode,
#             T=0 and T=0.7) == fresh CLI runs, tokens and full final state (scripts/serve_gate.py)
#   bench     short-context decode tok/s: spec off vs drafters on prose, code, cyber (256 tokens, T=0)
#   bench64   64K context: fresh prefill + 128 decode tokens, spec off vs mtp+pld (tokens compared)
#   needle256 256K needle + bank save with the DEFAULT warm-tier sizing (B5.6 regression: dflash2 + bank save buffers
#             + page cache), vmstat swap traffic, 2 questions restored; then restored decode spec off vs mtp+pld
#   server    HTTP server (scripts/serve.sh): e2e curl test, refusal check, >= 20k-token soak (RSS drift)
#   gates     scripts/run_all_gates.sh (kernel tests, chunked prefill, paged == contiguous, bench, replay parity vs
#             the Python reference (cos / KLD), decision audit, gen) -> logs/p2
#   onem      collect logs/p6/final/onem/summary.log (scripts/run_1m_p6.sh, run separately: ~2-3 h)
set -uo pipefail
cd "$(dirname "$0")/.."
F="${F:-logs/p6/final}"; mkdir -p "$F"   # F=logs/... writes the run elsewhere
SUM="$F/summary.log"
SECTIONS="${SECTIONS:-tok spec prefix p3 sampler serve bench bench64 vision server needle256 gates onem}"
BIN=build/quasar
say() { echo "$*" | tee -a "$SUM"; }
gpu_temp() { rocm-smi -d 0 --showtemp --json 2>/dev/null \
  | jq -r '[.. | objects | to_entries[] | select(.key | test("Temperature.*\\(C\\)")) | (.value | tonumber?)] | max // 0' | cut -d. -f1; }
cool() { for _ in $(seq 60); do [ "$(gpu_temp)" -lt "${COOL_C:-72}" ] && break; sleep 10; done; }
noengine() { while pgrep -x quasar >/dev/null; do sleep 2; done; }
say "######## Phase 6 final suite $(date) sections: $SECTIONS"
say "binary $(md5sum $BIN | cut -c1-32) ($(stat -c %y $BIN | cut -c1-19)); MemAvailable $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB"

for s in $SECTIONS; do
  noengine; t0=$(date +%s)
  say ""; say "==== $s ($(date +%T))"
  case $s in
  tok)
    python3 scripts/check_tok.py "$F/check_tok.log" > /dev/null 2>&1
    say "  $(tail -1 "$F/check_tok.log") ($(grep -c IDENTICAL "$F/check_tok.log") comparisons IDENTICAL, $(grep -c DIFFERENT "$F/check_tok.log") DIFFERENT)"
    python3 -m pytest -q tests/test_server_cpu.py > "$F/pytest.log" 2>&1
    say "  server text-layer tests: $(tail -1 "$F/pytest.log")"
    ;;
  spec)
    cool; D=$F/spec_gate BIN=$BIN GEN=256 scripts/run_spec_gate.sh > "$F/spec_gate.out" 2>&1
    grep -h "GATE\|DIFFER\|IDENTICAL" "$F/spec_gate/summary.log" | tail -n 30 | sed 's/^/  /' | tee -a "$SUM"
    ;;
  prefix)
    cool; D=$F/prefix_gate BIN=$BIN scripts/run_prefix_gate.sh > "$F/prefix_gate.out" 2>&1
    grep -h "GATE" "$F/prefix_gate/summary.log" | sed 's/^/  /' | tee -a "$SUM"
    rm -rf "$F/prefix_gate/bank" "$F/prefix_gate/cold"
    ;;
  p3)
    cool; scripts/run_p3_identity.sh > "$F/p3_identity.out" 2>&1
    tail -n 3 logs/p3/identity/summary.log | sed 's/^/  /' | tee -a "$SUM"
    ;;
  sampler)
    cool; scripts/run_sampler_gate.sh > "$F/sampler_gate.out" 2>&1
    tail -n 1 "$F/sampler_gate/summary.log" | sed 's/^/  /' | tee -a "$SUM"
    ;;
  vision)
    cool; scripts/vision_server_test.sh > "$F/vision.out" 2>&1
    sed 's/^/  /' "$F/vision/summary.log" | cut -c1-400 | tee -a "$SUM"
    ;;
  serve)
    cool; python3 scripts/serve_gate.py --bin $BIN --dir "$F/serve_gate" > "$F/serve_gate.out" 2>&1
    grep -h "READY\|STATS\|DIFFERENT\|PASS\|FAIL" "$F/serve_gate.out" | cut -c1-400 | sed 's/^/  /' | tee -a "$SUM"
    say "  $(grep -c 'tokens IDENTICAL .*final state IDENTICAL' "$F/serve_gate.out") cases tokens + final state IDENTICAL"
    ;;
  bench)
    cool; D=$F/bench BIN=$BIN GEN=256 PROMPTS="prose code cyber" MODES="off dflash2 mtp dflash2+pld mtp+pld" \
      scripts/run_spec_bench.sh > "$F/bench.out" 2>&1
    grep -v "^    " "$F/bench/summary.log" | sed 's/^/  /' | tee -a "$SUM"
    ;;
  bench64)
    D=$F/bench64; mkdir -p "$D"
    [ -f "$D/ctx64k.ids" ] || cp logs/p3/bench/ctx_65280.ids "$D/ctx64k.ids"
    for m in off mtp+pld; do
      cool
      SAFE_TIMEOUT=3600 scripts/safe_run.sh $BIN --tokens "$D/ctx64k.ids" --gen 128 --no-stop --max-ctx 65536 \
        --spec "$m" --out-tokens "$D/$m.tok" > "$D/$m.log" 2>&1
      say "  64K $m rc=$? $(grep -o 'prompt_tok=[0-9]* prefill_s=[0-9.]* prefill_tps=[0-9.]* gen_tok=[0-9]* gen_s=[0-9.]* decode_tps=[0-9.]*\|vram_peak_gib=[0-9.]* rss_gib=[0-9.]*\|memavail_min_gib=[0-9.]*' "$D/$m.log" | tr '\n' ' ')"
      grep -h "^\[host\]\|mean emitted" "$D/$m.log" | cut -c1-300 | sed 's/^/    /' | tee -a "$SUM"
    done
    cmp -s "$D/off.tok" "$D/mtp+pld.tok" && say "  64K: mtp+pld tokens == spec off" || say "  64K: mtp+pld TOKENS DIFFER from spec off"
    ;;
  needle256)
    D=$F/needle256k; mkdir -p "$D"
    for f in prefix.ids prefix.len needles.tsv q0.ids q1.ids q2.ids q3.ids; do [ -f "$D/$f" ] || cp "logs/p5/needle256k/$f" "$D/"; done
    ( while pgrep -x quasar >/dev/null || [ ! -f "$D/vm.done" ]; do [ -f "$D/vm.done" ] && break; vmstat -S M 5 2 | tail -1; done ) > "$D/vmstat.log" 2>&1 &
    VM=$!; rm -f "$D/vm.done"
    cool
    # DEFAULT warm-tier sizing (no --kv-warm-mib): the B5.6 configuration that thrashed in Phase 5
    DIR=$D SPEC=dflash2 GEN=48 QS="1 2" BANK=prefix_bank/p6_needle256k BIN=$BIN SAFE_TIMEOUT=7200 \
      scripts/run_needle.sh > "$F/needle256k.out" 2>&1
    touch "$D/vm.done"; wait $VM 2>/dev/null
    sed 's/^/  /' "$D/summary.log" | cut -c1-600 | tee -a "$SUM"
    grep -h "^\[host\]" "$D/q0_fresh.log" | cut -c1-400 | sed 's/^/  /' | tee -a "$SUM"
    python3 - "$D/vmstat.log" <<'PY' | tee -a "$SUM"
import sys
rows = [l.split() for l in open(sys.argv[1]) if l.split() and l.split()[0].isdigit()]
si = [int(r[6]) for r in rows]; so = [int(r[7]) for r in rows]
big = sum(1 for a, b in zip(si, so) if a + b > 20)
print(f"  vmstat (5 s samples, MiB/s): {len(rows)} samples, swap-in max {max(si, default=0)} mean {sum(si)/max(1,len(si)):.1f}, "
      f"swap-out max {max(so, default=0)} mean {sum(so)/max(1,len(so)):.1f}, samples with si+so > 20 MiB/s: {big}")
PY
    # 256K decode: restore the banked prefix, question 0, 128 tokens --no-stop, spec off vs mtp+pld
    for m in off mtp+pld; do
      cool
      SAFE_TIMEOUT=3600 scripts/safe_run.sh $BIN --tokens "$D/q0.ids" --gen 128 --no-stop --max-ctx 262144 --spec "$m" \
        --prefix-bank prefix_bank/p6_needle256k --prefix-readonly --out-tokens "$D/dec_$m.tok" > "$D/dec_$m.log" 2>&1
      say "  256K decode $m rc=$? $(grep -o 'prefix bank: [0-9]* prompt tokens restored ([0-9.]* s)\|gen_tok=[0-9]* gen_s=[0-9.]* decode_tps=[0-9.]*\|vram_peak_gib=[0-9.]* rss_gib=[0-9.]*' "$D/dec_$m.log" | tr '\n' ' ')"
    done
    cmp -s "$D/dec_off.tok" "$D/dec_mtp+pld.tok" && say "  256K: mtp+pld tokens == spec off (128)" || say "  256K: mtp+pld TOKENS DIFFER from spec off"
    rm -rf prefix_bank/p6_needle256k
    ;;
  server)
    D=$F/server; mkdir -p "$D"
    cool
    scripts/serve.sh --port 8080 --engine-log "$D/engine.log" > "$D/server.log" 2>&1 &
    for _ in $(seq 120); do curl -s -m 2 127.0.0.1:8080/health | grep -q '"ok"' && break; sleep 2; done
    say "  server up: $(curl -s 127.0.0.1:8080/health | jq -c '{status,server_rss_mib,engine}')"
    OUT=$D/e2e scripts/e2e_server.sh > "$D/e2e.out" 2>&1
    grep -h "FAIL\|^e2e:\|TTFT\|tok/s\|STATS" "$D/e2e/summary.log" | sed 's/^/  /' | tee -a "$SUM"
    python3 scripts/refusal_check.py --out "$F/refusal.log" > /dev/null 2>&1
    say "  $(tail -1 "$F/refusal.log")"
    python3 scripts/soak_server.py --tokens "${SOAK_TOKENS:-20000}" --out "$D/soak" > "$D/soak.out" 2>&1
    say "  $(grep '^SOAK' "$D/soak/soak.log")"
    pkill -INT -f "scripts/quasar_server.py"; for _ in $(seq 60); do pgrep -x quasar >/dev/null || break; sleep 1; done
    say "  server stopped; engine exited: $(pgrep -x quasar >/dev/null && echo NO || echo yes)"
    ;;
  gates)
    cool; scripts/run_all_gates.sh > "$F/all_gates.out" 2>&1
    grep "#####" "$F/all_gates.out" | sed 's/^/  /' | tee -a "$SUM"
    { grep -h "^kernel_tests:" logs/p2/kernel_tests.log
      grep -h "GATE\|IDENTICAL" logs/p2/run_chunked_prefill.out logs/p2/run_paged.out 2>/dev/null
      grep -h "logits: min cos\|min layer cosine over all\|top-1 agreement\|GATE\|AUDIT\|>= tol" logs/p2/run_replay_parity.out
      grep -h "rollback bit-exact\|GATE\|FAIL" logs/p2/run_gen.out | sort | uniq -c
    } | sed 's/^/  /' | tee -a "$SUM"
    ;;
  onem)
    [ -f "$F/onem/summary.log" ] && sed 's/^/  /' "$F/onem/summary.log" | cut -c1-600 | tee -a "$SUM" || say "  (scripts/run_1m_p6.sh not run)"
    ;;
  esac
  say "---- $s done in $(( $(date +%s) - t0 )) s"
done
say "######## suite end $(date)"
