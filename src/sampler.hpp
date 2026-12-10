// Host sampler shared by spec-off and spec-on decoding (the ONLY place an emitted token is chosen).
//   temperature 0: argmax (ties -> lower id), no RNG use.
//   temperature > 0: logits / T -> top-k (k = 20 default; ties -> lower id; partial selection, the vocabulary is
//   never fully sorted) -> softmax in FP64 -> top-p (smallest prefix of the descending list with cumulative
//   probability >= p) -> renormalise -> ONE uniform draw from a seeded xoshiro256** stream per emitted token.
// Spec-on uses exactly the same function on bit-identical logits, in the same emitted order, so the RNG stream
// is consumed identically and the output equals spec-off token for token at any temperature (Lock 3).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace qsr {

struct SamplerConfig {
  float temperature = 0.f;
  int top_k = 20;
  float top_p = 0.95f;
  uint64_t seed = 0;
};

// argmax (ties -> lower id) and its margin over the runner-up (0 on a tie) in ONE pass over the logits.
inline int argmax_margin(const float* x, int n, float* margin) {
  int b = 0;
  float best = x[0], second = -INFINITY;
  for (int i = 1; i < n; ++i) {
    const float v = x[i];
    if (v > best) {
      second = best;
      best = v;
      b = i;
    } else if (v > second) {
      second = v;
    }
  }
  if (margin) *margin = best - second;
  return b;
}

class Sampler {
 public:
  explicit Sampler(const SamplerConfig& c) : c_(c) {
    uint64_t x = c.seed;
    for (auto& w : s_) {  // splitmix64 seeding
      x += 0x9e3779b97f4a7c15ull;
      uint64_t z = x;
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
      w = z ^ (z >> 31);
    }
  }
  bool greedy() const { return c_.temperature <= 0.f; }
  uint64_t draws() const { return draws_; }

  int sample(const float* logits, int n) {
    if (greedy()) {
      int b = 0;
      for (int i = 1; i < n; ++i)
        if (logits[i] > logits[b]) b = i;
      return b;
    }
    const int K = std::max(1, std::min(c_.top_k > 0 ? c_.top_k : n, n));
    // partial selection of the K best (value desc, id asc)
    auto better = [&](int a, int b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); };
    top_.clear();
    for (int i = 0; i < n; ++i) {
      if ((int)top_.size() < K) {
        top_.push_back(i);
        std::push_heap(top_.begin(), top_.end(), better);  // heap top = worst kept
      } else if (better(i, top_.front())) {
        std::pop_heap(top_.begin(), top_.end(), better);
        top_.back() = i;
        std::push_heap(top_.begin(), top_.end(), better);
      }
    }
    std::sort(top_.begin(), top_.end(), better);
    const double T = c_.temperature;
    const double mx = double(logits[top_[0]]) / T;
    p_.resize(top_.size());
    double z = 0;
    for (size_t j = 0; j < top_.size(); ++j) {
      p_[j] = std::exp(double(logits[top_[j]]) / T - mx);
      z += p_[j];
    }
    size_t keep = top_.size();
    if (c_.top_p > 0.f && c_.top_p < 1.f) {
      double cum = 0;
      for (size_t j = 0; j < top_.size(); ++j) {
        cum += p_[j] / z;
        if (cum >= double(c_.top_p)) {
          keep = j + 1;
          break;
        }
      }
    }
    double zk = 0;
    for (size_t j = 0; j < keep; ++j) zk += p_[j];
    const double u = uniform() * zk;
    double acc = 0;
    for (size_t j = 0; j < keep; ++j) {
      acc += p_[j];
      if (u < acc) return top_[j];
    }
    return top_[keep - 1];
  }

 private:
  SamplerConfig c_;
  uint64_t s_[4];
  uint64_t draws_ = 0;
  std::vector<int> top_;
  std::vector<double> p_;
  static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  double uniform() {  // xoshiro256**, 53-bit uniform in [0, 1)
    const uint64_t r = rotl(s_[1] * 5, 7) * 9, t = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = rotl(s_[3], 45);
    ++draws_;
    return double(r >> 11) * (1.0 / 9007199254740992.0);
  }
};

}  // namespace qsr
