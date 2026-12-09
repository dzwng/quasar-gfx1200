// Shared constants (Qwen4-35B-A3B text model, verified in ARCHITECTURE_LOCK.md), HIP error handling,
// exact host-side decoders for BF16 / FP8-E4M3 / FP4-E2M1.
#pragma once
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#define HIP_CHECK(expr)                                                                          \
  do {                                                                                           \
    hipError_t _e = (expr);                                                                      \
    if (_e != hipSuccess) {                                                                      \
      std::fprintf(stderr, "[HIP] %s failed: %s (%s:%d)\n", #expr, hipGetErrorString(_e),       \
                   __FILE__, __LINE__);                                                          \
      std::abort();                                                                              \
    }                                                                                            \
  } while (0)

namespace qsr {

// ---- text config
constexpr int kHidden = 2048;
constexpr int kHc = 4;                          // hyper-connection streams
constexpr int kWidth = kHidden * kHc;           // 8192 residual stream
constexpr int kHcLow = 256;                     // hc_lowrank
constexpr int kLayers = 40;
constexpr int kVocab = 248320;
constexpr float kEps = 1e-6f;
constexpr int kEos = 248044;
inline bool is_qsa(int L) { return (L + 1) % 4 == 0; }  // 3, 7, ..., 39
constexpr int kNumQsa = 10;
constexpr int kNumGdn = 30;
inline int qsa_index(int L) { return (L + 1) / 4 - 1; }
inline int gdn_index(int L) { return L - (L + 1) / 4; }

// ---- GDN (linear_attn)
constexpr int kGdnKH = 16, kGdnVH = 32, kGdnDK = 128, kGdnDV = 128;
constexpr int kGdnQkv = 2 * kGdnKH * kGdnDK + kGdnVH * kGdnDV;  // 8192
constexpr int kGdnZ = kGdnVH * kGdnDV;                          // 4096
constexpr int kConvK = 4;

// ---- QSA (self_attn)
constexpr int kQH = 16, kKvH = 2, kHd = 256, kRot = 64;
constexpr float kRopeTheta = 10000000.0f;
constexpr int kIdxH = 4, kIdxD = 128, kIdxBlk = 4, kIdxTopBlocks = 512;  // budget 2048 / 4

// ---- MoE
constexpr int kExperts = 256, kTopK = 8, kInter = 512, kSharedInter = 512;

// ---- PLE (layer index 1)
constexpr int kPleLayer = 1;
constexpr int kPleHeads = 16, kPleRowBytes = 128;
constexpr int64_t kPleRowsPerShard = 1250028;
constexpr int kPleShards = 128;
constexpr int kPleState = 9;  // (kernel 4 - 1) * dilation 3

// ---- host decoders (exact)
inline float bf16_to_f32(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline float e4m3_to_f32(uint8_t v) {  // OCP float8_e4m3fn (bias 7, no inf, 0x7f/0xff = NaN)
  int s = v >> 7, e = (v >> 3) & 15, m = v & 7;
  float r;
  if (e == 15 && m == 7) r = NAN;
  else if (e == 0) r = std::ldexp(float(m), -9);
  else r = std::ldexp(1.0f + float(m) / 8.0f, e - 7);
  return s ? -r : r;
}
inline float e2m1_to_f32(uint8_t nib) {
  static const float t[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  return t[nib & 15];
}

inline double mib(size_t b) { return double(b) / (1024.0 * 1024.0); }
inline double gib(size_t b) { return double(b) / (1024.0 * 1024.0 * 1024.0); }
[[noreturn]] inline void fail(const std::string& m) { throw std::runtime_error(m); }

}  // namespace qsr
