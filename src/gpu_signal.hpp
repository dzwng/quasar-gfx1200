// Phase 6: host <- GPU completion signals without HIP markers.
// On ROCm 7.1 every marker-type operation on the compute stream (hipEventRecord, hipStreamWaitEvent,
// hipStreamSynchronize) in the engine's two-stream pattern leaks ~0.2-0.6 KB of host heap per call (measured with an
// LD_PRELOAD heap tracer: ~66 KB per decode forward from three per-layer hipEventRecord sites; docs/phase6_report.md).
// A one-thread kernel that stores a monotonically increasing sequence number into fine-grained (coherent) pinned
// host memory replaces the per-layer events: kernels on one stream run in order, so seeing value v means every
// kernel enqueued before signal v has completed, and their stores to coherent host memory are visible (the same
// fine-grained buffers the host_direct path already relies on). No runtime object is created per signal.
#pragma once
#include <hip/hip_runtime.h>
#include <immintrin.h>

#include <cstdint>

namespace qsr {
namespace k {
void signal(uint64_t* flag_dev, uint64_t v, hipStream_t s);
}

struct GpuSignal {
  volatile uint64_t* host = nullptr;  // fine-grained pinned host word (written by the GPU)
  uint64_t* dev = nullptr;            // its device address
  uint64_t next = 0;                  // last value enqueued
  // enqueue "all work before this point is done" on stream s; returns its value
  uint64_t emit(hipStream_t s) {
    k::signal(dev, ++next, s);
    return next;
  }
  bool done(uint64_t v) const { return *host >= v; }
  void wait(uint64_t v) const {
    while (*host < v) _mm_pause();
  }
};

}  // namespace qsr
