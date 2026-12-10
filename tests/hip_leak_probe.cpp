// ROCm runtime host-heap leak probe (Phase 3, docs/phase3_report.md §4.1). Not part of the CMake build.
// Build: hipcc --offload-arch=gfx1200 -O2 tests/hip_leak_probe.cpp -o build/hip_leak_probe
// Run:   scripts/safe_run.sh build/hip_leak_probe MODE [N]   (MODE bits: 32 = copy kernel instead of hipMemcpyAsync)
// Diagnostic: which HIP call pattern grows host anon memory? mode bits: 1 = event record per copy,
// 2 = hipStreamWaitEvent on the compute stream per copy, 4 = hipEventQuery polling, 8 = no copy (record only),
// 16 = hipEventRecord on compute stream + hipStreamWaitEvent(copy stream) per copy
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
__global__ void kcopy(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) dst[i] = src[i];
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
  const int n = argc > 2 ? atoi(argv[2]) : 200000;
  const size_t bytes = 65536;
  hipStream_t s, cp;
  hipStreamCreate(&s);
  hipStreamCreate(&cp);
  void *h, *d;
  hipHostMalloc(&h, bytes * 16, hipHostMallocDefault);
  hipMalloc(&d, bytes * 16);
  const int R = 1024;
  hipEvent_t ev[R], ue[R];
  for (int i = 0; i < R; ++i) {
    hipEventCreateWithFlags(&ev[i], hipEventDisableTiming);
    hipEventCreateWithFlags(&ue[i], hipEventDisableTiming);
  }
  long a0 = anon_kb();
  for (int i = 0; i < n; ++i) {
    if (mode & 16) {
      hipEventRecord(ue[i % R], s);
      hipStreamWaitEvent(cp, ue[i % R], 0);
    }
    if (mode & 32) kcopy<<<64, 256, 0, cp>>>((const uint4*)((char*)h + (i % 16) * bytes), (uint4*)((char*)d + (i % 16) * bytes), bytes / 16);
    else if (!(mode & 8)) hipMemcpyAsync((char*)d + (i % 16) * bytes, (char*)h + (i % 16) * bytes, bytes, hipMemcpyHostToDevice, cp);
    if (mode & 1) hipEventRecord(ev[i % R], cp);
    if (mode & 2) hipStreamWaitEvent(s, ev[i % R], 0);
    if (mode & 4) (void)hipEventQuery(ev[(i + 1) % R]);
    if (i % 1000 == 999) hipStreamSynchronize(cp);
    if (i % 50000 == 49999) std::printf("mode %d i %d anon +%ld MiB\n", mode, i + 1, (anon_kb() - a0) / 1024);
  }
  hipDeviceSynchronize();
  std::printf("mode %d n %d: anon growth %.1f MiB = %.0f B/op\n", mode, n, (anon_kb() - a0) / 1024.0,
              (anon_kb() - a0) * 1024.0 / n);
  return 0;
}
