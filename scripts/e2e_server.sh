#!/usr/bin/env bash
# End-to-end test of the running OpenAI-compatible server (scripts/serve.sh) with curl + jq:
#   health / models; non-stream; stream (+usage); every reasoning effort (and aliases); tool-call round trip
#   (tool_calls emitted -> role tool result -> final answer), streamed tool-call deltas; stop strings; seed
#   determinism (same seed twice, spec on vs off -> identical text); cancel mid-stream (then the engine is idle and
#   serves the next request); over-context request rejected (400 context_length_exceeded); prefix reuse on a
#   follow-up turn: TTFT with reuse vs prefix_reuse=false.
#   scripts/e2e_server.sh [BASE_URL]      (default http://127.0.0.1:8080)   OUT=logs/p6/e2e (default)
set -uo pipefail
cd "$(dirname "$0")/.."
BASE="${1:-http://127.0.0.1:8080}"
OUT="${OUT:-logs/p6/e2e}"; mkdir -p "$OUT"; T="$OUT/tmp"; rm -rf "$T"; mkdir -p "$T"
SUM="$OUT/summary.log"; : > "$SUM"
now() { echo "$EPOCHREALTIME"; }
ok=0; bad=0
say() { echo "$*" | tee -a "$SUM"; }
check() { if [ "$2" = 1 ] || [ "$2" = true ]; then say "  [ OK ] $1"; ok=$((ok+1)); else say "  [FAIL] $1"; bad=$((bad+1)); fi; }
post() { curl -s -m "${MAXT:-900}" -H 'Content-Type: application/json' -d @"$1" "$BASE/v1/chat/completions"; }
code_of() { curl -s -o "$2" -w '%{http_code}' -m 900 -H 'Content-Type: application/json' -d @"$1" "$BASE/v1/chat/completions"; }
sse() {  # file -> $T/<name>.sse ; prints "ttft total"
  local f=$1 n=$2 s first="" l
  s=$(now); : > "$T/$n.sse"
  while IFS= read -r l; do
    echo "$l" >> "$T/$n.sse"
    if [ -z "$first" ] && [[ "$l" =~ \"(reasoning_)?content\":\ ?\"[^\"] ]]; then first=$(now); fi
  done < <(curl -sN -m 900 -H 'Content-Type: application/json' -d @"$f" "$BASE/v1/chat/completions")
  printf '%.3f %.3f\n' "$(echo "${first:-$(now)} - $s" | bc -l)" "$(echo "$(now) - $s" | bc -l)"
}
sse_text() { grep '^data: {' "$T/$1.sse" | sed 's/^data: //' | jq -rj ".choices[0]?.delta.$2 // empty"; }
MODEL=$(curl -s "$BASE/v1/models" | jq -r '.data[0].id')
CTX=$(curl -s "$BASE/v1/models" | jq -r '.data[0].context_length')

say "== health / models"
curl -s "$BASE/health" | tee "$T/health.json" | jq -c '{status,busy,server_rss_mib,engine}' | tee -a "$SUM"
check "health ok" "$(jq '.status=="ok"' "$T/health.json")"
say "   model $MODEL, context $CTX"

say "== non-streaming (effort off, T=0)"
jq -n --arg m "$MODEL" '{model:$m,messages:[{role:"user",content:"Reply with exactly one word: pong"}],temperature:0,
  max_tokens:64,reasoning_effort:"off"}' > "$T/a.json"
s=$(now); post "$T/a.json" > "$T/a.out"; e=$(now)
jq -c '{finish:.choices[0].finish_reason,content:.choices[0].message.content,usage,timings:{prompt_n:.timings.prompt_n,predicted_n:.timings.predicted_n}}' "$T/a.out" | tee -a "$SUM"
check "non-stream: content + usage" "$(jq '(.choices[0].message.content|length)>0 and .usage.completion_tokens>0 and .usage.prompt_tokens>0' "$T/a.out")"
check "non-stream: no reasoning with effort off" "$(jq '.choices[0].message.reasoning_content==null' "$T/a.out")"

say "== streaming (+include_usage)"
jq -n --arg m "$MODEL" '{model:$m,stream:true,stream_options:{include_usage:true},messages:[{role:"user",content:"Write a haiku about GPUs."}],
  temperature:0.7,seed:1,max_tokens:600,reasoning_effort:"low"}' > "$T/s.json"
read -r tt tot < <(sse "$T/s.json" s)
say "   first delta after ${tt}s, total ${tot}s; content: $(sse_text s content | head -c 200 | tr '\n' ' ')"
check "stream ends with [DONE]" "$([ "$(grep -v '^$' "$T/s.sse" | tail -1)" = 'data: [DONE]' ] && echo 1 || echo 0)"
check "stream carries usage" "$(grep '^data: {' "$T/s.sse" | sed 's/^data: //' | jq -s '[.[]|select(.usage)]|length==1')"
check "stream: reasoning and content deltas" "$(grep '^data: {' "$T/s.sse" | sed 's/^data: //' | jq -s '([.[]|.choices[0]?.delta.reasoning_content|select(.)]|length>0) and ([.[]|.choices[0]?.delta.content|select(.)]|length>0)')"

say "== reasoning efforts"
for eff in off none low medium high xhigh; do
  jq -n --arg m "$MODEL" --arg e "$eff" '{model:$m,messages:[{role:"user",content:"What is 17*3? Answer with just the number."}],
    temperature:0,max_tokens:2048,reasoning_effort:$e}' > "$T/e_$eff.json"
  post "$T/e_$eff.json" > "$T/e_$eff.out"
  r=$(jq '.choices[0].message.reasoning_content|length' "$T/e_$eff.out"); c=$(jq -r '.choices[0].message.content' "$T/e_$eff.out")
  say "   effort=$eff: reasoning ${r} chars, content '$(echo "$c" | head -c 60 | tr '\n' ' ')', finish $(jq -r '.choices[0].finish_reason' "$T/e_$eff.out"), completion tokens $(jq .usage.completion_tokens "$T/e_$eff.out")"
  case $eff in
    off|none) check "effort $eff: no reasoning, answer 51" "$([ "$r" = 0 ] && [[ "$c" == *51* ]] && echo 1 || echo 0)";;
    *) check "effort $eff: reasoning present, answer 51" "$([ "$r" -gt 0 ] && [[ "$c" == *51* ]] && echo 1 || echo 0)";;
  esac
done
jq -n --arg m "$MODEL" '{model:$m,messages:[{role:"user",content:"hi"}],reasoning:{effort:"low"},max_tokens:8,temperature:0}' > "$T/rn.json"
check "nested reasoning.effort accepted" "$(post "$T/rn.json" | jq '.choices[0].finish_reason!=null')"
jq -n --arg m "$MODEL" '{model:$m,messages:[{role:"user",content:"hi"}],reasoning_effort:"turbo",max_tokens:8}' > "$T/rb.json"
check "unknown effort -> 400" "$([ "$(code_of "$T/rb.json" "$T/rb.out")" = 400 ] && echo 1 || echo 0)"

say "== tool call round trip"
TOOLS='[{"type":"function","function":{"name":"get_weather","description":"Current weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string","description":"City name"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]}}}]'
jq -n --arg m "$MODEL" --argjson t "$TOOLS" '{model:$m,tools:$t,tool_choice:"auto",temperature:0,max_tokens:1024,reasoning_effort:"low",
  messages:[{role:"user",content:"What is the weather in Paris right now? Use the tool."}]}' > "$T/t1.json"
post "$T/t1.json" > "$T/t1.out"
jq -c '{finish:.choices[0].finish_reason,tool_calls:.choices[0].message.tool_calls,content:.choices[0].message.content}' "$T/t1.out" | tee -a "$SUM"
check "tool call emitted (finish tool_calls, get_weather, city Paris)" "$(jq '.choices[0].finish_reason=="tool_calls" and .choices[0].message.tool_calls[0].function.name=="get_weather" and ((.choices[0].message.tool_calls[0].function.arguments|fromjson).city|test("Paris"))' "$T/t1.out")"
CID=$(jq -r '.choices[0].message.tool_calls[0].id' "$T/t1.out")
jq --slurpfile r "$T/t1.out" --arg cid "$CID" '.messages += [$r[0].choices[0].message,
   {role:"tool",tool_call_id:$cid,content:"{\"city\":\"Paris\",\"temperature_c\":18,\"condition\":\"light rain\"}"}]' "$T/t1.json" > "$T/t2.json"
post "$T/t2.json" > "$T/t2.out"
say "   final: $(jq -r '.choices[0].message.content' "$T/t2.out" | head -c 300 | tr '\n' ' ') (cached $(jq .usage.prompt_tokens_details.cached_tokens "$T/t2.out") of $(jq .usage.prompt_tokens "$T/t2.out"))"
check "tool result -> final answer uses it (18 / rain)" "$(jq '.choices[0].finish_reason=="stop" and (.choices[0].message.content|test("18|rain";"i"))' "$T/t2.out")"
jq '.stream=true' "$T/t1.json" > "$T/t1s.json"
sse "$T/t1s.json" t1s > /dev/null
check "streamed tool_calls delta" "$(grep '^data: {' "$T/t1s.sse" | sed 's/^data: //' | jq -s '([.[]|.choices[0]?.delta.tool_calls|select(.)]|length>0) and ([.[]|.choices[0]?.finish_reason|select(.)]|.[0]=="tool_calls")')"

say "== stop strings"
jq -n --arg m "$MODEL" '{model:$m,messages:[{role:"user",content:"Count from 1 to 20, numbers separated by single spaces, nothing else."}],
  temperature:0,max_tokens:200,reasoning_effort:"off",stop:[" 7"]}' > "$T/st.json"
post "$T/st.json" > "$T/st.out"
say "   content: '$(jq -r '.choices[0].message.content' "$T/st.out")' finish $(jq -r '.choices[0].finish_reason' "$T/st.out")"
check "stop string cuts the content" "$(jq '.choices[0].finish_reason=="stop" and (.choices[0].message.content|test(" 7")|not) and (.choices[0].message.content|test("6"))' "$T/st.out")"

say "== seed determinism (T=0.8, seed 1234)"
for v in a b; do
  jq -n --arg m "$MODEL" '{model:$m,messages:[{role:"user",content:"Invent a short story about a lighthouse keeper (3 sentences)."}],
    temperature:0.8,top_p:0.95,top_k:20,seed:1234,max_tokens:300,reasoning_effort:"off"}' > "$T/sd.json"
  post "$T/sd.json" > "$T/sd_$v.out"
done
for sp in off pld; do jq --arg s "$sp" '.spec=$s' "$T/sd.json" > "$T/sd_$sp.json"; post "$T/sd_$sp.json" > "$T/sd_$sp.out"; done
jq --arg s "off" '.spec=$s | .seed=4321' "$T/sd.json" > "$T/sd_o2.json"; post "$T/sd_o2.json" > "$T/sd_o2.out"
for v in a b off pld o2; do say "   $v ($(jq -r '.timings.spec' "$T/sd_$v.out")): $(jq -r '.choices[0].message.content' "$T/sd_$v.out" | md5sum | cut -c1-12) $(jq -r '.timings.predicted_per_second' "$T/sd_$v.out") tok/s"; done
same() { [ "$(jq -r '.choices[0].message.content' "$T/sd_$1.out")" = "$(jq -r '.choices[0].message.content' "$T/sd_$2.out")" ] && echo 1 || echo 0; }
check "same seed twice -> identical text" "$(same a b)"
check "spec default (drafter) vs spec off -> identical text" "$(same a off)"
check "spec pld vs off -> identical text" "$(same pld off)"
check "another seed -> different text (sampling is live)" "$([ "$(same off o2)" = 0 ] && echo 1 || echo 0)"

say "== cancel mid-stream"
jq -n --arg m "$MODEL" '{model:$m,stream:true,messages:[{role:"user",content:"Count from 1 to 3000, one number per line."}],
  temperature:0,max_tokens:6000,reasoning_effort:"off"}' > "$T/c.json"
curl -sN -m 4 -H 'Content-Type: application/json' -d @"$T/c.json" "$BASE/v1/chat/completions" > "$T/c.sse"; true
sleep 2
check "engine idle after the client disconnected" "$(curl -s "$BASE/health" | jq '.busy==false')"
s=$(now); post "$T/a.json" > "$T/a2.out"; e=$(now)
say "   next request after the abort: $(printf '%.2f' "$(echo "$e - $s" | bc -l)") s"
check "request after cancel succeeds" "$(jq '(.choices[0].message.content|length)>0' "$T/a2.out")"

say "== over-context request"
python3 -c "import json,sys; print(json.dumps({'model':'$MODEL','max_tokens':8,'messages':[{'role':'user','content':'lorem ipsum dolor sit amet ' * int(sys.argv[1])}]}))" $(( CTX / 4 + 2000 )) > "$T/big.json"
cd_=$(code_of "$T/big.json" "$T/big.out")
say "   HTTP $cd_: $(jq -c .error "$T/big.out" | head -c 200)"
check "over-context -> 400 context_length_exceeded" "$([ "$cd_" = 400 ] && jq -e '.error.code=="context_length_exceeded"' "$T/big.out" >/dev/null && echo 1 || echo 0)"
check "server healthy after it" "$(curl -s "$BASE/health" | jq '.status=="ok"')"

say "== prefix reuse on a follow-up turn (long system prompt)"
head -c "${CODE_BYTES:-48000}" src/engine.cpp > "$T/code.txt"
jq -n --arg m "$MODEL" --rawfile code "$T/code.txt" '{model:$m,temperature:0,max_tokens:120,reasoning_effort:"off",
  messages:[{role:"system",content:("You are a code reviewer. The codebase:\n"+$code)},{role:"user",content:"In one sentence: what does Engine::forward do?"}]}' > "$T/p1.json"
s=$(now); post "$T/p1.json" > "$T/p1.out"; e=$(now)
P1=$(jq .usage.prompt_tokens "$T/p1.out")
say "   turn 1: prompt $P1 tokens, cached $(jq .usage.prompt_tokens_details.cached_tokens "$T/p1.out"), wall $(printf '%.2f' "$(echo "$e - $s" | bc -l)") s, prefill $(jq .timings.prompt_per_second "$T/p1.out") tok/s"
jq --slurpfile r "$T/p1.out" '.stream=true | .max_tokens=60 | .messages += [{role:"assistant",content:$r[0].choices[0].message.content},
   {role:"user",content:"And what does Engine::commit do? One sentence."}]' "$T/p1.json" > "$T/p2.json"
read -r ttft_hit _ < <(sse "$T/p2.json" p2)
hit=$(grep '^data: {' "$T/p2.sse" | sed 's/^data: //' | jq -s '[.[]|select(.timings)][0].timings.cache_n')
jq '.prefix_reuse=false' "$T/p2.json" > "$T/p2c.json"
read -r ttft_cold _ < <(sse "$T/p2c.json" p2c)
say "   turn 2: TTFT with reuse ${ttft_hit}s (cache_n $hit of ~$P1+), without reuse (prefix_reuse=false) ${ttft_cold}s"
check "turn 2 reused >= 95% of turn 1's prompt" "$(echo "${hit:-0} >= 0.95 * $P1" | bc -l)"
check "turn 2 TTFT with reuse < 1/5 of the cold TTFT" "$(echo "$ttft_hit * 5 < $ttft_cold" | bc -l)"
check "reused and cold turn 2 give identical text (T=0)" "$([ "$(sse_text p2 content)" = "$(sse_text p2c content)" ] && echo 1 || echo 0)"
say "   STATS: $(curl -s "$BASE/stats" | jq -c '{rss_gib,rss_anon_mib,memavail_gib,vram_gib,ctx,checkpoints,server_rss_mib}')"

say ""; say "e2e: $ok ok, $bad failed"; [ "$bad" = 0 ]
