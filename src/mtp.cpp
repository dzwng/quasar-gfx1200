#include "mtp.hpp"

#include <cstring>

#include "kdraft.hpp"

namespace qsr {

namespace {
constexpr int kLdDD = 264;
constexpr int kLdQsa = 2 * kQH * kHd + 2 * kKvH * kHd + (kIdxH + 1) * kIdxD;  // 9856
constexpr int kLdRt = 1284;
}  // namespace

Mtp::Mtp(Engine& e, bool hnorm_per_stream) : hnorm_stream_(hnorm_per_stream) {
  s_ = e.stream();
  DeviceArena& ar = e.device_arena();
  const ShardSet& st = e.shards();
  auto up = [&](const std::string& name, std::initializer_list<int64_t> shape) {
    const uint16_t* src = st.bf16(name, shape);
    const size_t nb = st.info(name).nbytes;
    void* d = ar.alloc(nb, "mtp");
    HIP_CHECK(hipMemcpy(d, src, nb, hipMemcpyHostToDevice));
    st.drop_pages(name);
    vram_ += nb;
    return static_cast<const bf16*>(d);
  };
  auto hcw = [&](const std::string& p, bool inj) {
    HcW w;
    w.norm = up(p + ".hc_norm.weight", {kWidth});
    w.down = up(p + ".input_mix_weight_down.weight", {kHcLow, kWidth});
    w.up = up(p + ".input_mix_weight_up.weight", {kWidth, kHcLow});
    if (inj) w.inj = up(p + ".block_inject_weight.weight", {kHc, kWidth});
    return w;
  };
  pre_emb_ = up("mtp.pre_fc_norm_embedding.weight", {kHidden});
  fc_emb_ = up("mtp.fc_embedding.weight", {kHidden, kHidden});
  pre_hid_ = up("mtp.pre_fc_norm_hidden.weight", {kWidth});
  fc_hid_ = up("mtp.fc_hidden.weight", {kHidden, kHidden});
  const std::string p = "mtp.layers.0.";
  ahc_ = hcw(p + "attn_hyper_connection", true);
  mhc_ = hcw(p + "mlp_hyper_connection", true);
  mixer_ = hcw("mtp.hyper_connection_mixer", false);
  q_ = up(p + "self_attn.q_proj.weight", {2 * kQH * kHd, kHidden});
  kp_ = up(p + "self_attn.k_proj.weight", {kKvH * kHd, kHidden});
  vp_ = up(p + "self_attn.v_proj.weight", {kKvH * kHd, kHidden});
  o_ = up(p + "self_attn.o_proj.weight", {kHidden, kQH * kHd});
  qn_ = up(p + "self_attn.q_norm.weight", {kHd});
  kn_ = up(p + "self_attn.k_norm.weight", {kHd});
  idx_qk_ = up(p + "self_attn.indexer.index_qk_proj.weight", {(kIdxH + 1) * kIdxD, kHidden});
  idx_qln_ = up(p + "self_attn.indexer.q_layernorm.weight", {kIdxD});
  (void)up(p + "self_attn.indexer.k_layernorm.weight", {kIdxD});  // loaded for completeness (dense attention)
  router_ = up(p + "mlp.gate.weight", {kExperts, kHidden});
  sh_gate_ = up(p + "mlp.shared_expert.gate_proj.weight", {kSharedInter, kHidden});
  sh_up_ = up(p + "mlp.shared_expert.up_proj.weight", {kSharedInter, kHidden});
  sh_down_ = up(p + "mlp.shared_expert.down_proj.weight", {kHidden, kSharedInter});
  sh_gw_ = up(p + "mlp.shared_expert_gate.weight", {1, kHidden});
  Wgu_ = up(p + "mlp.experts.gate_up_proj", {kExperts, 2 * kInter, kHidden});
  Wd_ = up(p + "mlp.experts.down_proj", {kExperts, kHidden, kInter});
  lm_head_ = e.lm_head_device();
  embed_host_ = e.embed_host();
  const size_t before = ar.total();
  auto f = [&](size_t n) {
    void* q = ar.alloc(n * 4, "mtp_buf");
    HIP_CHECK(hipMemset(q, 0, n * 4));
    return static_cast<float*>(q);
  };
  const size_t R = kRows;
  emb_ = f(R * kHidden); en_ = f(R * kHidden); e2_ = f(R * kHidden);
  hn_ = f(R * kWidth); h2_ = f(R * kWidth); R_ = f(R * kWidth); n_ = f(R * kWidth);
  dd_ = f(R * kLdDD); mixed_ = f(R * kHidden); inj_a_ = f(R * kHc); inj_m_ = f(R * kHc);
  P_ = f(R * kLdQsa); q_buf_ = f(R * kQH * kHd); gate_ = f(R * kQH * kHd); iq_ = f(R * kIdxH * kIdxD);
  attn_ = f(kQH * kHd); out_ = f(kHidden); Rt_ = f(kLdRt); wd_ = f(kTopK); swd_ = f(kTopK);
  shh_ = f(kSharedInter); shared_ = f(kHidden); H_ = f(size_t(kTopK) * kInter); Ye_ = f(size_t(kTopK) * kHidden);
  logits_ = f(kVocab); Rsave_ = f(kWidth);
  ids_ = reinterpret_cast<int*>(f(kTopK));
  sid_ = reinterpret_cast<int*>(f(kTopK));
  topk_scr_ = f(k::topk_scratch_bytes(1, kVocab) / 4 + 64);
  fr_.units = static_cast<uint8_t*>(ar.alloc(size_t(kFcap) * k::kUnitBytes, "mtp_kv"));
  HIP_CHECK(hipMemset(fr_.units, 0, size_t(kFcap) * k::kUnitBytes));
  fr_.rawk = static_cast<bf16*>(ar.alloc(size_t(kFcap) * 4 * kIdxD * 2, "mtp_kv"));
  fr_.bk = static_cast<bf16*>(ar.alloc(size_t(kFcap) * kIdxD * 2, "mtp_kv"));
  fr_.fcap_units = kFcap;
  const size_t rh = kQH;
  asc_.S = f(rh * k::kMaxAttnChunks * k::kAttnChunk);
  asc_.O = f(rh * k::kMaxAttnChunks * kHd);
  asc_.mx = f(rh * k::kMaxAttnChunks);
  asc_.sum = f(rh * k::kMaxAttnChunks);
  vram_ += ar.total() - before;
  emb_host_.alloc(R * kHidden);
  arow_.alloc(1);
  alist_.alloc(kIdxTopBlocks);
  topv_.alloc(k::kTopKMax);
  topi_.alloc(k::kTopKMax);
}

Mtp::~Mtp() = default;

std::string Mtp::describe() const {
  char b[256];
  std::snprintf(b, sizeof(b), "native MTP (1 QSA layer + 256 BF16 experts), exact BF16, pre_fc_norm_hidden %s, "
                "%.1f MiB VRAM", hnorm_stream_ ? "per stream" : "over 8192", mib(vram_));
  return b;
}

void Mtp::hc(const HcW& w, int M, float* inj) {
  k::Gemv g;
  g.K = kWidth;
  g.X = n_;
  g.ldx = kWidth;
  g.add(w.down, dd_, kHcLow, kLdDD);
  if (inj) g.add(w.inj, dd_ + kHcLow, kHc, kLdDD);
  k::gemv(g, M, s_);
  k::hc_up_mix(dd_, kLdDD, w.up, n_, kWidth, mixed_, kHidden, inj, M, s_);
}

// cells c0 .. c0+T-1: residual rows Rin (ld 8192; may alias R_ rows >= T... only read before R_ is written),
// next tokens -> R_ rows, attention HC (mixed_, inj_a_), q/k/v/idx, K/V into the ring.
void Mtp::front(const float* Rin, const int* next_tok, int T, int c0) {
  HIP_CHECK(hipStreamSynchronize(s_));  // emb_host_ may still be read by the previous front()
  for (int i = 0; i < T; ++i)
    std::memcpy(emb_host_.host + size_t(i) * kHidden, embed_host_ + size_t(next_tok[i]) * kHidden, kHidden * 2);
  k::bf16_rows_to_f32(emb_host_.dev, emb_, T * kHidden, s_);
  k::rms_rows(emb_, kHidden, pre_emb_, en_, kHidden, kHidden, T, true, kEps, s_);
  {
    k::Gemv g;
    g.K = kHidden; g.X = en_; g.ldx = kHidden;
    g.add(fc_emb_, e2_, kHidden, kHidden);
    k::gemv(g, T, s_);
  }
  if (hnorm_stream_)
    k::add_norm(const_cast<float*>(Rin), kWidth, nullptr, 0, nullptr, 0, pre_hid_, hn_, kWidth, kHc, true, T, s_);
  else
    k::rms_rows(Rin, kWidth, pre_hid_, hn_, kWidth, kWidth, T, true, kEps, s_);
  {
    k::Gemv g;
    g.K = kHidden; g.X = hn_; g.ldx = kHidden;
    g.add(fc_hid_, h2_, kHidden, kHidden);
    k::gemv(g, T * kHc, s_);
  }
  k::add_bcast_streams(h2_, e2_, R_, T, s_);
  k::add_norm(R_, kWidth, nullptr, 0, nullptr, 0, ahc_.norm, n_, kWidth, kHc, true, T, s_);
  hc(ahc_, T, inj_a_);
  {
    k::Gemv g;
    g.K = kHidden; g.X = mixed_; g.ldx = kHidden;
    g.add(q_, P_, 2 * kQH * kHd, kLdQsa);
    g.add(kp_, P_ + 2 * kQH * kHd, kKvH * kHd, kLdQsa);
    g.add(vp_, P_ + 2 * kQH * kHd + kKvH * kHd, kKvH * kHd, kLdQsa);
    g.add(idx_qk_, P_ + 2 * kQH * kHd + 2 * kKvH * kHd, (kIdxH + 1) * kIdxD, kLdQsa);
    k::gemv(g, T, s_);
  }
  k::qsa_prep(P_, kLdQsa, qn_, kn_, idx_qln_, c0, T, q_buf_, gate_, iq_, fr_, s_);
}

// the rest of the layer for row `row` (cell c) of the last front(): attention, MLP HC, MoE, residual write,
// mixer, lm_head, argmax. R_ row `row` becomes the cell's output residual. Returns the draft token.
int Mtp::rest(int row, int c) {
  const int nb = (c + 1) / kIdxBlk, tc = (c + 1) % kIdxBlk;
  const int nsel = std::min(nb, kWinBlocks), b0 = nb - nsel;
  for (int j = 0; j < nsel; ++j) alist_.host[j] = (b0 + j) & (kFcap - 1);
  arow_.host[0] = k::AttnRow{nsel, nb & (kFcap - 1), tc, 0};
  k::qsa_attention(q_buf_ + size_t(row) * kQH * kHd, gate_ + size_t(row) * kQH * kHd, fr_.units, arow_.dev,
                   alist_.dev, kIdxTopBlocks, 1, nsel * kIdxBlk + tc, asc_, attn_, s_);
  {
    k::Gemv g;
    g.K = kQH * kHd; g.X = attn_; g.ldx = kQH * kHd;
    g.add(o_, out_, kHidden, kHidden);
    k::gemv(g, 1, s_);
  }
  float* Rr = R_ + size_t(row) * kWidth;
  k::add_norm(Rr, kWidth, out_, kHidden, inj_a_ + size_t(row) * kHc, kHc, mhc_.norm, n_, kWidth, kHc, true, 1, s_);
  hc(mhc_, 1, inj_m_);
  {
    k::Gemv g;
    g.K = kHidden; g.X = mixed_; g.ldx = kHidden;
    g.add(router_, Rt_, kExperts, kLdRt);
    g.add(sh_gate_, Rt_ + kExperts, kSharedInter, kLdRt);
    g.add(sh_up_, Rt_ + kExperts + kSharedInter, kSharedInter, kLdRt);
    g.add(sh_gw_, Rt_ + kExperts + 2 * kSharedInter, 1, kLdRt);
    k::gemv(g, 1, s_);
  }
  k::router_topk(Rt_, kLdRt, 1, ids_, wd_, sid_, swd_, s_);
  k::silu_mul(Rt_ + kExperts, kLdRt, Rt_ + kExperts + kSharedInter, kLdRt, shh_, kSharedInter, 1, s_);
  {
    k::Gemv g;
    g.K = kSharedInter; g.X = shh_; g.ldx = kSharedInter;
    g.add(sh_down_, shared_, kHidden, kHidden);
    k::gemv(g, 1, s_);
  }
  k::bf16_moe_gateup(sid_, Wgu_, mixed_, H_, 1, s_);
  k::bf16_moe_down(sid_, Wd_, H_, Ye_, 1, s_);
  k::moe_combine(Ye_, swd_, shared_, Rt_ + kExperts + 2 * kSharedInter, kLdRt, out_, 1, s_);
  k::add_norm(Rr, kWidth, out_, kHidden, inj_m_, kHc, mixer_.norm, n_, kWidth, kHc, true, 1, s_);
  hc(mixer_, 1, nullptr);
  {
    k::Gemv g;
    g.K = kHidden; g.X = mixed_; g.ldx = kHidden;
    g.add(lm_head_, logits_, dv_, kVocab);
    k::gemv(g, 1, s_);
  }
  k::topk_rows(logits_, kVocab, dv_, 1, 1, topk_scr_, topv_.dev, topi_.dev, s_);
  HIP_CHECK(hipStreamSynchronize(s_));
  return topi_.host[0];
}

size_t Mtp::state_bytes() const {
  return size_t(kFcap) * k::kUnitBytes + size_t(kFcap) * 4 * kIdxD * 2 + size_t(kFcap) * kIdxD * 2 + size_t(kWidth) * 4 + 8;
}

void Mtp::save_state(uint8_t* host) {
  HIP_CHECK(hipStreamSynchronize(s_));
  size_t o = 0;
  auto d2h = [&](const void* p, size_t b) {
    HIP_CHECK(hipMemcpy(host + o, p, b, hipMemcpyDeviceToHost));
    o += b;
  };
  d2h(fr_.units, size_t(kFcap) * k::kUnitBytes);
  d2h(fr_.rawk, size_t(kFcap) * 4 * kIdxD * 2);
  d2h(fr_.bk, size_t(kFcap) * kIdxD * 2);
  d2h(Rsave_, size_t(kWidth) * 4);
  const int32_t pend[2] = {pending_first_ ? 1 : 0, pending_c_};
  std::memcpy(host + o, pend, 8);
}

void Mtp::load_state(const uint8_t* host) {
  HIP_CHECK(hipStreamSynchronize(s_));
  size_t o = 0;
  auto h2d = [&](void* p, size_t b) {
    HIP_CHECK(hipMemcpy(p, host + o, b, hipMemcpyHostToDevice));
    o += b;
  };
  h2d(fr_.units, size_t(kFcap) * k::kUnitBytes);
  h2d(fr_.rawk, size_t(kFcap) * 4 * kIdxD * 2);
  h2d(fr_.bk, size_t(kFcap) * kIdxD * 2);
  h2d(Rsave_, size_t(kWidth) * 4);
  int32_t pend[2];
  std::memcpy(pend, host + o, 8);
  pending_first_ = pend[0] != 0;
  pending_c_ = pend[1];
}

void Mtp::state_out(uint8_t* dev, uint8_t* host) {
  size_t o = 0;
  auto d2h = [&](const void* p, size_t b) {
    k::copy_bytes(dev + o, p, b, s_);
    o += b;
  };
  d2h(fr_.units, size_t(kFcap) * k::kUnitBytes);
  d2h(fr_.rawk, size_t(kFcap) * 4 * kIdxD * 2);
  d2h(fr_.bk, size_t(kFcap) * kIdxD * 2);
  d2h(Rsave_, size_t(kWidth) * 4);
  HIP_CHECK(hipStreamSynchronize(s_));
  const int32_t pend[2] = {pending_first_ ? 1 : 0, pending_c_};
  std::memcpy(host + o, pend, 8);
}

void Mtp::state_in(const uint8_t* dev, const uint8_t* host) {
  size_t o = 0;
  auto h2d = [&](void* p, size_t b) {
    k::copy_bytes(p, dev + o, b, s_);
    o += b;
  };
  h2d(fr_.units, size_t(kFcap) * k::kUnitBytes);
  h2d(fr_.rawk, size_t(kFcap) * 4 * kIdxD * 2);
  h2d(fr_.bk, size_t(kFcap) * kIdxD * 2);
  h2d(Rsave_, size_t(kWidth) * 4);
  HIP_CHECK(hipStreamSynchronize(s_));
  int32_t pend[2];
  std::memcpy(pend, host + o, 8);
  pending_first_ = pend[0] != 0;
  pending_c_ = pend[1];
}

void Mtp::prefill_chunk(Engine& e, const int* prompt, int n_prompt, int p0, int M) {
  // a checkpoint boundary (or a restored prefix) ended at p0: its last cell pairs R_{p0-1} with the token at p0
  if (pending_first_ && pending_c_ == p0 - 1 && p0 >= 1) {
    front(Rsave_, prompt + p0, 1, p0 - 1);
    pending_first_ = false;
  }
  // cells whose next token is in the prompt, within reach of the first draft's window; the last prompt cell
  // waits (Rsave_) for the first emitted token
  const int lo = std::max(p0, n_prompt - 1 - (kWinBlocks + 2) * kIdxBlk);
  const int hi = std::min(p0 + M, n_prompt - 1);
  const float* X = e.final_resid_device();
  for (int c = lo; c < hi; c += kRows) {
    const int T = std::min(kRows, hi - c);
    front(X + size_t(c - p0) * kWidth, prompt + c + 1, T, c);
  }
  if (n_prompt - 1 >= p0 && n_prompt - 1 < p0 + M) {
    k::copy_bytes(Rsave_, X + size_t(n_prompt - 1 - p0) * kWidth, size_t(kWidth) * 4, s_);
    pending_first_ = true;
    pending_c_ = n_prompt - 1;
  }
}

void Mtp::step(Engine& e, int p0, int a, const int* toks, int anchor, int k, int* out) {
  int row = 0, c = 0;
  if (a == 0) {
    if (!pending_first_) fail("mtp: no prompt cell pending");
    front(Rsave_, &anchor, 1, p0 - 1);
    row = 0;
    c = p0 - 1;
    pending_first_ = false;
  } else {
    const float* X = e.final_resid_device();
    for (int i0 = 0; i0 < a; i0 += kRows) {
      const int T = std::min(kRows, a - i0);
      front(X + size_t(i0) * kWidth, toks + i0, T, p0 + i0);
      row = T - 1;
      c = p0 + i0 + T - 1;
    }
  }
  if (k <= 0) return;
  out[0] = rest(row, c);
  for (int j = 1; j < k; ++j) {
    ++c;
    front(R_ + size_t(row) * kWidth, &out[j - 1], 1, c);
    row = 0;
    out[j] = rest(0, c);
  }
}

}  // namespace qsr
