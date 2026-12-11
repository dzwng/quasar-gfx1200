#include "dflash2.hpp"

#include <cstring>

#include "kdraft.hpp"

namespace qsr {

namespace {
constexpr int kQkvLd = 2048 + 256 + 256;  // q | k | v
constexpr float kDEps = 1e-6f;
}  // namespace

Dflash2::Dflash2(Engine& e) {
  s_ = e.stream();
  DeviceArena& ar = e.device_arena();
  st_ = std::make_unique<ShardSet>(e.config().model_dir + "/dflash2");
  auto up = [&](const std::string& name, std::initializer_list<int64_t> shape) {
    const uint16_t* src = st_->bf16(name, shape);
    const size_t nb = st_->info(name).nbytes;
    void* d = ar.alloc(nb, "dflash2");
    HIP_CHECK(hipMemcpy(d, src, nb, hipMemcpyHostToDevice));
    st_->drop_pages(name);
    vram_ += nb;
    return static_cast<const bf16*>(d);
  };
  fc_ = up("fc.weight", {kHidden, kTapWidth});
  hnorm_ = up("hidden_norm.weight", {kHidden});
  norm_ = up("norm.weight", {kHidden});
  hp_w_ = up("candidate_selector.hidden_projection.weight", {kRank, kHidden});
  cbA_ = up("candidate_selector.predecessor_codebook", {kVocab, kRank});
  cbB_ = up("candidate_selector.successor_codebook", {kVocab, kRank});
  L_.resize(kLayers);
  for (int l = 0; l < kLayers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    LW& w = L_[l];
    w.in_ln = up(p + "input_layernorm.weight", {kHidden});
    w.post_ln = up(p + "post_attention_layernorm.weight", {kHidden});
    w.a_base = up(p + "attention_conv.base_kernel", {2, 2, kHidden});
    w.a_kp = up(p + "attention_conv.kernel_projection.weight", {512, kHidden});
    w.m_base = up(p + "mlp_conv.base_kernel", {2, 2, kHidden});
    w.m_kp = up(p + "mlp_conv.kernel_projection.weight", {512, kHidden});
    w.q = up(p + "self_attn.q_proj.weight", {2048, kHidden});
    w.k = up(p + "self_attn.k_proj.weight", {256, kHidden});
    w.v = up(p + "self_attn.v_proj.weight", {256, kHidden});
    w.o = up(p + "self_attn.o_proj.weight", {kHidden, 2048});
    w.qn = up(p + "self_attn.q_norm.weight", {128});
    w.kn = up(p + "self_attn.k_norm.weight", {128});
    w.gate = up(p + "mlp.gate_proj.weight", {kInter, kHidden});
    w.up = up(p + "mlp.up_proj.weight", {kInter, kHidden});
    w.down = up(p + "mlp.down_proj.weight", {kHidden, kInter});
  }
  if (st_->count() != 81) fail("dflash2: expected 81 tensors, found " + std::to_string(st_->count()));
  lm_head_ = e.lm_head_device();
  embed_host_ = e.embed_host();
  // buffers
  const size_t before = ar.total();
  auto f = [&](size_t n) {
    void* p = ar.alloc(n * 4, "dflash2_buf");
    HIP_CHECK(hipMemset(p, 0, n * 4));
    return static_cast<float*>(p);
  };
  for (int l = 0; l < kLayers; ++l) {
    ring_k_[l] = static_cast<bf16*>(ar.alloc(size_t(kRing) * 256 * 2, "dflash2_kv"));
    ring_v_[l] = static_cast<bf16*>(ar.alloc(size_t(kRing) * 256 * 2, "dflash2_kv"));
    HIP_CHECK(hipMemset(ring_k_[l], 0, size_t(kRing) * 256 * 2));
    HIP_CHECK(hipMemset(ring_v_[l], 0, size_t(kRing) * 256 * 2));
  }
  ctx_rows_ = e.max_rows();
  const size_t R = size_t(ctx_rows_), B = kBlock;
  ctx_fc_ = f(R * kHidden);
  ctx_h_ = f(R * kHidden);
  ctx_kv_ = f(R * 512);
  h_ = f(B * kHidden); h2_ = f(B * kHidden); xn_ = f(B * kHidden); xc_ = f(B * kHidden); dyn_ = f(B * 512);
  qkv_ = f(B * kQkvLd); qn_ = f(B * 2048); kn_ = f(B * 256); att_ = f(B * 2048); o_ = f(B * kHidden);
  gu_ = f(B * 2 * kInter); act_ = f(B * kInter); mlp_ = f(B * kHidden); fn_ = f(B * kHidden);
  logits_ = f(size_t(kBlock - 1) * kVocab);
  topv_ = f(size_t(kBlock) * k::kTopKMax);
  topi_ = reinterpret_cast<int*>(f(size_t(kBlock) * k::kTopKMax));
  hp_ = f(B * kRank);
  topk_scr_ = f(k::topk_scratch_bytes(kBlock, kVocab) / 4 + 64);
  mask_rows_ = f(size_t(kBlock - 1) * kHidden);
  {
    std::vector<float> m(size_t(kBlock - 1) * kHidden);
    for (int r = 0; r < kBlock - 1; ++r)
      for (int i = 0; i < kHidden; ++i) m[size_t(r) * kHidden + i] = bf16_to_f32(embed_host_[size_t(kMask) * kHidden + i]);
    HIP_CHECK(hipMemcpy(mask_rows_, m.data(), m.size() * 4, hipMemcpyHostToDevice));
  }
  vram_ += ar.total() - before;
  anchor_.alloc(kHidden);
  out_.alloc(16);
}

Dflash2::~Dflash2() = default;

std::string Dflash2::describe() const {
  char b[256];
  std::snprintf(b, sizeof(b), "DFlash2 block %d, %d layers, window %d, BF16 weights + BF16 context KV, %.1f MiB VRAM",
                kBlock, kLayers, kWin, mib(vram_));
  return b;
}

void Dflash2::context(const float* taps, int n, int pos0) {
  for (int r0 = 0; r0 < n; r0 += ctx_rows_) {
    const int m = std::min(ctx_rows_, n - r0);
    k::Gemv g;
    g.K = kTapWidth;
    g.X = taps + size_t(r0) * kTapWidth;
    g.ldx = kTapWidth;
    g.add(fc_, ctx_fc_, kHidden, kHidden);
    k::gemv(g, m, s_);
    k::rms_rows(ctx_fc_, kHidden, hnorm_, ctx_h_, kHidden, kHidden, m, false, kDEps, s_);
    for (int l = 0; l < kLayers; ++l) {
      k::Gemv kv;
      kv.K = kHidden;
      kv.X = ctx_h_;
      kv.ldx = kHidden;
      kv.add(L_[l].k, ctx_kv_, 256, 512);
      kv.add(L_[l].v, ctx_kv_ + 256, 256, 512);
      k::gemv(kv, m, s_);
      k::df2_ctx_kv(ctx_kv_, L_[l].kn, pos0 + r0, m, ring_k_[l], ring_v_[l], kRing, s_);
    }
  }
}

void Dflash2::block(int anchor, int s, int k, int* out) {
  const int B = kBlock;
  std::memcpy(anchor_.host, embed_host_ + size_t(anchor) * kHidden, kHidden * 2);
  k::bf16_rows_to_f32(anchor_.dev, h_, kHidden, s_);
  k::copy_bytes(h_ + kHidden, mask_rows_, size_t(B - 1) * kHidden * 4, s_);
  for (int l = 0; l < kLayers; ++l) {
    const LW& w = L_[l];
    k::rms_rows(h_, kHidden, w.in_ln, xn_, kHidden, kHidden, B, false, kDEps, s_);
    {
      k::Gemv g;
      g.K = kHidden; g.X = xn_; g.ldx = kHidden;
      g.add(w.a_kp, dyn_, 512, 512);
      k::gemv(g, B, s_);
    }
    k::df2_conv(xn_, dyn_, 512, 0, w.a_base, nullptr, xc_, B, s_);
    {
      k::Gemv g;
      g.K = kHidden; g.X = xc_; g.ldx = kHidden;
      g.add(w.q, qkv_, 2048, kQkvLd);
      g.add(w.k, qkv_ + 2048, 256, kQkvLd);
      g.add(w.v, qkv_ + 2304, 256, kQkvLd);
      k::gemv(g, B, s_);
    }
    k::df2_norm_rope(qkv_, kQkvLd, w.qn, 16, s, qn_, 2048, B, s_);
    k::df2_norm_rope(qkv_ + 2048, kQkvLd, w.kn, 2, s, kn_, 256, B, s_);
    k::df2_attention(qn_, kn_, 256, qkv_ + 2304, kQkvLd, ring_k_[l], ring_v_[l], kRing, s, kWin, att_, s_, causal_);
    {
      k::Gemv g;
      g.K = 2048; g.X = att_; g.ldx = 2048;
      g.add(w.o, o_, kHidden, kHidden);
      k::gemv(g, B, s_);
    }
    k::df2_conv(o_, dyn_, 512, 256, w.a_base + 2 * kHidden, h_, h2_, B, s_);  // h2 = h + conv(o)
    k::rms_rows(h2_, kHidden, w.post_ln, xn_, kHidden, kHidden, B, false, kDEps, s_);
    {
      k::Gemv g;
      g.K = kHidden; g.X = xn_; g.ldx = kHidden;
      g.add(w.m_kp, dyn_, 512, 512);
      k::gemv(g, B, s_);
    }
    k::df2_conv(xn_, dyn_, 512, 0, w.m_base, nullptr, xc_, B, s_);
    {
      k::Gemv g;
      g.K = kHidden; g.X = xc_; g.ldx = kHidden;
      g.add(w.gate, gu_, kInter, 2 * kInter);
      g.add(w.up, gu_ + kInter, kInter, 2 * kInter);
      k::gemv(g, B, s_);
    }
    k::silu_mul(gu_, 2 * kInter, gu_ + kInter, 2 * kInter, act_, kInter, B, s_);
    {
      k::Gemv g;
      g.K = kInter; g.X = act_; g.ldx = kInter;
      g.add(w.down, mlp_, kHidden, kHidden);
      k::gemv(g, B, s_);
    }
    k::df2_conv(mlp_, dyn_, 512, 256, w.m_base + 2 * kHidden, h2_, h_, B, s_);  // h = h2 + conv(mlp)
  }
  k::rms_rows(h_, kHidden, norm_, fn_, kHidden, kHidden, B, false, kDEps, s_);
  {
    k::Gemv g;
    g.K = kHidden; g.X = fn_ + kHidden; g.ldx = kHidden;
    g.add(lm_head_, logits_, dv_, kVocab);
    k::gemv(g, k, s_);
  }
  k::topk_rows(logits_, kVocab, dv_, k, k::kTopKMax, topk_scr_, topv_, topi_, s_);
  {
    k::Gemv g;
    g.K = kHidden; g.X = fn_ + kHidden; g.ldx = kHidden;
    g.add(hp_w_, hp_, kRank, kRank);
    k::gemv(g, k, s_);
  }
  k::df2_select(hp_, topv_, topi_, cbA_, cbB_, anchor, k, out_.dev, s_);
  HIP_CHECK(hipStreamSynchronize(s_));
  for (int i = 0; i < k; ++i) out[i] = out_.host[i];
}

void Dflash2::save_state(uint8_t* host) {
  HIP_CHECK(hipStreamSynchronize(s_));
  const size_t b = size_t(kRing) * 256 * 2;
  for (int l = 0; l < kLayers; ++l) {
    HIP_CHECK(hipMemcpy(host + size_t(2 * l) * b, ring_k_[l], b, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(host + size_t(2 * l + 1) * b, ring_v_[l], b, hipMemcpyDeviceToHost));
  }
}

void Dflash2::load_state(const uint8_t* host) {
  HIP_CHECK(hipStreamSynchronize(s_));
  const size_t b = size_t(kRing) * 256 * 2;
  for (int l = 0; l < kLayers; ++l) {
    HIP_CHECK(hipMemcpy(ring_k_[l], host + size_t(2 * l) * b, b, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(ring_v_[l], host + size_t(2 * l + 1) * b, b, hipMemcpyHostToDevice));
  }
}

void Dflash2::state_out(uint8_t* dev, uint8_t* host) {
  (void)host;
  const size_t b = size_t(kRing) * 256 * 2;
  for (int l = 0; l < kLayers; ++l) {
    k::copy_bytes(dev + size_t(2 * l) * b, ring_k_[l], b, s_);
    k::copy_bytes(dev + size_t(2 * l + 1) * b, ring_v_[l], b, s_);
  }
  HIP_CHECK(hipStreamSynchronize(s_));
}

void Dflash2::state_in(const uint8_t* dev, const uint8_t* host) {
  (void)host;
  const size_t b = size_t(kRing) * 256 * 2;
  for (int l = 0; l < kLayers; ++l) {
    k::copy_bytes(ring_k_[l], dev + size_t(2 * l) * b, b, s_);
    k::copy_bytes(ring_v_[l], dev + size_t(2 * l + 1) * b, b, s_);
  }
  HIP_CHECK(hipStreamSynchronize(s_));
}

void Dflash2::prefill_chunk(Engine& e, const int* prompt, int n_prompt, int p0, int M) {
  (void)prompt;
  const int lo = std::max(p0, n_prompt - (kWin - 1));
  if (lo >= p0 + M) return;
  context(e.taps_device() + size_t(lo - p0) * kTapWidth, p0 + M - lo, lo);
}

void Dflash2::step(Engine& e, int p0, int a, const int* toks, int anchor, int k, int* out) {
  (void)toks;
  if (a > 0) context(e.taps_device(), a, p0);
  if (k > 0) block(anchor, p0 + a, std::min(k, kBlock - 1), out);
}

}  // namespace qsr
