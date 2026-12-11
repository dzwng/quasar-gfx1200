// Phase 6 probe: host-heap growth of hipEventRecord in the engine's pattern (non-blocking stream, one event
// re-recorded and waited per iteration) and of lossless replacements. Not part of the CMake build.
// Result (Phase 6): NONE of these isolated patterns grows the heap (0.0 MiB over 100k iterations; modes 7+ show a
// constant 14.7 MiB = one-time stream/event creation inside the measured loop, independent of N). The engine's
// per-forward growth (66 KB/token) was located instead with the LD_PRELOAD tracer (tests/leaktrace.c) and removed
// with GpuSignal (src/gpu_signal.hpp). This probe documents what does NOT reproduce it in isolation.
// Build: hipcc --offload-arch=gfx1200 -O2 tests/hip_event_probe.cpp -o build_dev/hip_event_probe
// Run:   scripts/safe_run.sh build_dev/hip_event_probe MODE [N]
//   0 kernel + hipEventRecord + hipEventSynchronize (non-blocking stream)    1 same, blocking stream
//   2 kernel + hipEventRecord, hipEventQuery spin                             3 kernel + hipStreamSynchronize
//   4 kernel + signal kernel (writes a sequence number to coherent host memory) + host spin on it
//   5 mode 0 with hipEventDisableSystemFence                                  6 kernel only (control)
//   7/8 engine-like two-stream pattern; 9 without compute waiting on copy; 10 without copy waiting on compute;
//   11 = 7 with hipStreamSynchronize instead of the final record + sync
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
__global__ void kwork(float* x, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = x[i] * 0.5f + 1.0f;
}
__global__ void ksignal(volatile unsigned long long* flag, unsigned long long v) {
  __threadfence_system();
  *flag = v;
  __threadfence_system();
}
static long anon_kb() {
  std::ifstream f("/proc/self/status");
  std::string k;
  long v = 0;
  while (f >> k) {
    if (k == "RssAnon:") { f >> v; return v; }
    std::getline(f, k);
  }
  return -1;
}
int main(int argc, char** argv) {
  const int mode = atoi(argv[1]);
  const int n = argc > 2 ? atoi(argv[2]) : 100000;
  hipStream_t s;
  if (mode == 1) hipStreamCreate(&s);
  else hipStreamCreateWithFlags(&s, hipStreamNonBlocking);
  float* d;
  hipMalloc(&d, 1 << 22);
  hipEvent_t ev;
  hipEventCreateWithFlags(&ev, mode == 5 ? (hipEventDisableTiming | hipEventDisableSystemFence) : hipEventDisableTiming);
  unsigned long long* flag;
  hipHostMalloc(reinterpret_cast<void**>(&flag), 64, hipHostMallocMapped | hipHostMallocCoherent);
  *flag = 0;
  unsigned long long* flag_dev;
  hipHostGetDevicePointer(reinterpret_cast<void**>(&flag_dev), flag, 0);
  for (int i = 0; i < 2000; ++i) kwork<<<64, 256, 0, s>>>(d, 1 << 18);
  hipStreamSynchronize(s);
  long a0 = anon_kb();
  for (int i = 0; i < n; ++i) {
    kwork<<<64, 256, 0, s>>>(d, 1 << 18);
    switch (mode) {
      case 0: case 1: case 5: hipEventRecord(ev, s); hipEventSynchronize(ev); break;
      case 2: hipEventRecord(ev, s); while (hipEventQuery(ev) == hipErrorNotReady) {} break;
      case 3: hipStreamSynchronize(s); break;
      case 4: {
        ksignal<<<1, 1, 0, s>>>(flag_dev, (unsigned long long)(i + 1));
        while (reinterpret_cast<volatile unsigned long long*>(flag)[0] < (unsigned long long)(i + 1)) {}
        break;
      }
      case 7: case 8: case 9: case 10: case 11: {  // engine-like: compute record -> copy stream waits; copy kernel + record -> compute waits
        static hipStream_t cp = nullptr;
        static hipEvent_t ue[64], ce[64];
        if (!cp) {
          hipStreamCreateWithFlags(&cp, hipStreamNonBlocking);
          for (int j = 0; j < 64; ++j) { hipEventCreateWithFlags(&ue[j], hipEventDisableTiming); hipEventCreateWithFlags(&ce[j], hipEventDisableTiming); }
        }
        if (mode == 7) hipEventSynchronize(ue[i % 64]);
        hipEventRecord(ue[i % 64], s);
        if (mode != 10) hipStreamWaitEvent(cp, ue[(i + 63) % 64], 0);
        kwork<<<16, 256, 0, cp>>>(d + (1 << 18), 1 << 12);
        hipEventRecord(ce[i % 64], cp);
        if (mode != 9) hipStreamWaitEvent(s, ce[i % 64], 0);
        if (mode == 11) hipStreamSynchronize(s); else { hipEventRecord(ev, s); hipEventSynchronize(ev); }
        break;
      }
      default:
        if (mode >= 100) {  // bits: 1 record ue on s, 2 cp waits ue, 4 kernel on cp, 8 record ce on cp, 16 s waits ce,
                            //       32 record ev on s + hipEventSynchronize (else hipStreamSynchronize both)
          const int b = mode - 100;
          static hipStream_t cp2 = nullptr;
          static hipEvent_t ue2[64], ce2[64];
          if (!cp2) {
            hipStreamCreateWithFlags(&cp2, hipStreamNonBlocking);
            for (int j = 0; j < 64; ++j) { hipEventCreateWithFlags(&ue2[j], hipEventDisableTiming); hipEventCreateWithFlags(&ce2[j], hipEventDisableTiming); }
          }
          if (b & 1) hipEventRecord(ue2[i % 64], s);
          if (b & 2) hipStreamWaitEvent(cp2, ue2[(i + 63) % 64], 0);
          if (b & 4) kwork<<<16, 256, 0, cp2>>>(d + (1 << 18), 1 << 12);
          if (b & 8) hipEventRecord(ce2[i % 64], cp2);
          if (b & 16) hipStreamWaitEvent(s, ce2[i % 64], 0);
          if (b & 32) { hipEventRecord(ev, s); hipEventSynchronize(ev); }
          else { hipStreamSynchronize(s); hipStreamSynchronize(cp2); }
        } else if (i % 1000 == 999) hipStreamSynchronize(s);
        break;
    }
  }
  hipDeviceSynchronize();
  std::printf("mode %d n %d: anon growth %.1f MiB = %.1f B/op\n", mode, n, (anon_kb() - a0) / 1024.0,
              (anon_kb() - a0) * 1024.0 / n);
  return 0;
}
