// Phase-4 drafter interface (DFlash2, native MTP). A drafter only proposes tokens; the target's verify
// forward decides every emitted token, so nothing a drafter computes can change the output (Lock 3).
#pragma once
#include <string>

#include "engine.hpp"

namespace qsr {

class Drafter {
 public:
  virtual ~Drafter() = default;
  virtual const char* name() const = 0;
  // After the prefill forward of prompt rows [p0, p0 + M) (taps / final residual of that forward are valid).
  virtual void prefill_chunk(Engine& e, const int* prompt, int n_prompt, int p0, int M) = 0;
  // After Engine::accept(a) of the verify forward that started at position p0 (a = 0: the first call after the
  // prompt, p0 = prompt length): toks[i] (i < a) is the emitted token at position p0 + 1 + i, anchor = the
  // last emitted token (at position p0 + a, not yet in the target). Updates the drafter's own context with the
  // a kept rows and, if k > 0, writes k draft tokens for positions p0 + a + 1 .. p0 + a + k to out.
  virtual void step(Engine& e, int p0, int a, const int* toks, int anchor, int k, int* out) = 0;
  virtual int max_drafts() const = 0;
  // Phase 5 prefix bank: the drafter's own context at a prefill boundary (draft quality only, never output).
  // prefill_chunk may be called with n_prompt = a checkpoint boundary B <= the real prompt length (the chunk then
  // ends at B): the drafter's state after it is the state a later run restoring the checkpoint needs.
  virtual size_t state_bytes() const { return 0; }
  virtual void save_state(uint8_t* host) { (void)host; }
  virtual void load_state(const uint8_t* host) { (void)host; }
  // Phase 6 serve checkpoints: the same bytes as save_state / load_state, moved by copy kernels into / out of a mapped
  // pinned buffer (dev = device view, host = host view of the same memory); no hipMemcpy on the request path.
  virtual void state_out(uint8_t* dev, uint8_t* host) { (void)dev; save_state(host); }
  virtual void state_in(const uint8_t* dev, const uint8_t* host) { (void)dev; load_state(host); }
  // Phase 5: draft head over the vocabulary rows [0, n) only (0 or >= vocab: full). Drafts only: the verify
  // decides every token, so output is unchanged; acceptance may change (a target token >= n cannot be drafted).
  void set_draft_vocab(int n) { dv_ = (n <= 0 || n > kVocab) ? kVocab : n; }
  int draft_vocab() const { return dv_; }
  virtual size_t vram_bytes() const = 0;
  virtual std::string describe() const = 0;

 protected:
  int dv_ = kVocab;
};

// pinned host buffer that kernels can read/write directly (coherent, mapped)
template <class T>
struct HostMapped {
  T* host = nullptr;
  T* dev = nullptr;
  void alloc(size_t n) {
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&host), n * sizeof(T),
                            hipHostMallocMapped | hipHostMallocCoherent));
    HIP_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&dev), host, 0));
    std::memset(host, 0, n * sizeof(T));
  }
  ~HostMapped() {
    if (host) (void)hipHostFree(host);
  }
};

}  // namespace qsr
