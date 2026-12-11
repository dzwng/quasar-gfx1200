// Phase 6: `quasar --serve` — the long-lived engine process behind scripts/quasar_server.py.
// Load once, then serve requests one at a time over stdin/stdout (token ids in, token ids out). All logs go to
// stderr; stdout carries only the protocol below (one message per line, UTF-8, token ids as decimal integers).
//
//   stdin   GEN <id> [key=value ...] ids=<t1,t2,..>      one generation request (fields in any order, ids last)
//               max=N        tokens to generate (>= 1; clamped to the context: reason "length")
//               temp=T top_p=P top_k=K seed=S           sampler (temp 0 = greedy); one seeded draw per emitted token
//               stop=a,b,..  stop token ids (default 248046,248044); the stop token is emitted and ends the turn
//               spec=MODE    default | off | pld | dflash2 | mtp | dflash2+pld | mtp+pld (model drafters: only the
//                            one loaded by --spec); output is identical for every mode (Lock 3)
//               snap=p1,..   extra checkpoint positions (end of the system/tools block, start of the last turn)
//               reuse=0|1    1 (default): exact prefix reuse (live state / checkpoints / prefix bank); 0: cold
//               save=0|1     prefix bank: save a node at the end of the prompt (default 1 when --prefix-bank)
//               mm=FILE      vision sidecar output for these ids (image prompt: cold start, spec off or pld only)
//                            (no prefix-bank lookup or save; the next text request resets, then may use the bank)
//           CANCEL <id>      stop request <id> at the next chunk / cycle boundary (also before it starts)
//           RESET            empty context, drop every checkpoint
//           STATS            -> STATS <json>   (host RSS / heap, MemAvailable, VRAM, context, checkpoints, totals)
//           DUMPSTATE <file> -> OK DUMPSTATE   (Engine::dump_state: the full state, for the bit-exactness gate)
//           QUIT
//   stdout  READY <json>                       once, after the model is loaded
//           PRE <id> <json>                    prefix decision + prefill: start, src (live|checkpoint|bank|cold),
//                                              prompt, prefilled, reuse_ms, prefill_ms
//           PROG <id> <done> <total>           prefill progress (at most one per second; keep-alive for clients)
//           TOK <id> <t1> <t2> ..             emitted tokens of one cycle (the stop token included)
//           END <id> <json>                    reason stop|length|cancelled, gen tokens, decode ms, spec stats
//           ERR <id> <message>                 the request was refused or failed (the engine stays usable)
//
// Exact prefix reuse (no approximation): a request starts from the state with the longest usable prefix of its
// prompt: the live state (the previous request's prompt + generated tokens is a prefix), an in-memory checkpoint
// (complete non-KV state at a committed position on the live path: FP32 GDN/conv/PLE states + the partial KV block;
// the KV blocks below it are shared with the live store), the prefix bank (--prefix-bank) or the empty state.
// Rewinding truncates the KV store to the checkpoint and restores its bytes; the result is bit-identical to a fresh
// run of the same prompt (scripts/serve_gate.py compares tokens and the full final state with the CLI).
#pragma once
#include <string>

#include "drafter.hpp"
#include "engine.hpp"
#include "pld.hpp"
#include "prefix_bank.hpp"
#include "spec.hpp"

namespace qsr {

struct ServeOptions {
  std::string spec_mode = "off";   // the server's default mode (and which model drafter is loaded)
  int checkpoints = 6;             // in-memory checkpoint slots (~75 MiB pinned each)
  int chunk = 512;                 // prefill chunk
  SpecConfig spc;
  PromptLookup::Params pldp;
  BankConfig bank;                 // bank.dir empty = off
  bool profile_save = true;
};

int run_serve(Engine& e, Drafter* d, const ServeOptions& o);

// Bytes of one checkpoint slot (engine states + partial block + drafter state).
size_t serve_checkpoint_bytes(const Drafter* d);

}  // namespace qsr
