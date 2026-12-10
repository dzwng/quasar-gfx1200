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
  virtual size_t vram_bytes() const = 0;
  virtual std::string describe() const = 0;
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
