#include "engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>

namespace qsr {

namespace {
constexpr int kLdDD = 264;                     // HC down (256) + inject (4), padded
constexpr int kLdGdn = kGdnQkv + kGdnZ + 2 * kGdnVH;  // 12352: qkv | z | b | a
constexpr int kLdQsa = 2 * kQH * kHd + 2 * kKvH * kHd + (kIdxH + 1) * kIdxD;  // 9856: q+gate | k | v | idx
constexpr int kLdRt = 1284;                    // router 256 | sh_gate 512 | sh_up 512 | sh_gw 1 (+pad)
constexpr int kMaxLogitRows = 8;
constexpr size_t kUploadBytes = 512 << 10;
}  // namespace

// ============================================================ construction / load
Engine::Engine(const EngineConfig& cfg) : cfg_(cfg) {
  if (cfg_.expert_slots < kExperts + kTopK) fail("--expert-slots must be >= 264 (a prefill layer can route 256)");
  if (cfg_.max_rows < 1 || cfg_.max_rows > 1000) fail("--prefill-chunk must be in [1, 1000]");
  if (cfg_.kv.frontier_tokens < cfg_.max_rows + 16) {
    int f = 64;
    while (f < cfg_.max_rows + 16) f *= 2;
    cfg_.kv.frontier_tokens = f;
  }
  cfg_.kv.max_ctx = cfg_.max_ctx;
  cfg_.kv.verbose = cfg_.verbose;
  const double t0 = now_s();
  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreateWithFlags(&s_, hipStreamNonBlocking));
  st_files_ = std::make_unique<ShardSet>(cfg_.model_dir);
  hash_ = std::make_unique<PleHash>(*st_files_);
  ple_ = std::make_unique<PleReader>(*st_files_, cfg_.ple_uring ? PleReader::Backend::IoUring
                                                                 : PleReader::Backend::Pread);
  ple_scale_ = hash_->weight_scale;
  load();
  kv_ = std::make_unique<KvStore>(cfg_.kv, arena_, s_);
  HIP_CHECK(hipDeviceSynchronize());
  st_.load_s = now_s() - t0;
}

Engine::~Engine() {
  if (s_) (void)hipStreamSynchronize(s_);
  for (void* p : {(void*)logits_host_, (void*)resid_host_, (void*)sid_host_, (void*)ids_host_, (void*)sel_host_,
                  (void*)dec_sel_host_, (void*)ple_raw_host_, (void*)embed_rows_host_, (void*)staging_,
                  (void*)up_[0].host, (void*)up_[1].host})
    if (p) (void)hipHostFree(p);
  for (auto& u : up_)
    if (u.ev) (void)hipEventDestroy(u.ev);
  for (auto& e : staging_ev_)
    if (e) (void)hipEventDestroy(e);
  if (ev_router_) (void)hipEventDestroy(ev_router_);
  kv_.reset();
  if (s_) (void)hipStreamDestroy(s_);
}

const bf16* Engine::up(const std::string& name, std::initializer_list<int64_t> shape) {
  const uint16_t* src = st_files_->bf16(name, shape);
  const size_t nb = st_files_->info(name).nbytes;
  void* d = arena_.alloc(nb, name == "lm_head.weight" ? "lm_head" : "dense_bf16");
  HIP_CHECK(hipMemcpy(d, src, nb, hipMemcpyHostToDevice));
  st_.dense_bytes += nb;
  return static_cast<const bf16*>(d);
}

void Engine::load() {
  const double t0 = now_s();
  auto hcw = [&](const std::string& p, bool inj) {
    HcW w;
    w.norm = up(p + ".hc_norm.weight", {kWidth});
    w.down = up(p + ".input_mix_weight_down.weight", {kHcLow, kWidth});
    w.up = up(p + ".input_mix_weight_up.weight", {kWidth, kHcLow});
    if (inj) w.inj = up(p + ".block_inject_weight.weight", {kHc, kWidth});
    return w;
  };
  L_.resize(kLayers);
  for (int L = 0; L < kLayers; ++L) {
    const std::string p = LM("layers." + std::to_string(L) + ".");
    LayerW& w = L_[L];
    w.ahc = hcw(p + "attn_hyper_connection", true);
    w.mhc = hcw(p + "mlp_hyper_connection", true);
    if (is_qsa(L)) {
      const std::string a = p + "self_attn.";
      w.q = up(a + "q_proj.weight", {2 * kQH * kHd, kHidden});
      w.kp = up(a + "k_proj.weight", {kKvH * kHd, kHidden});
      w.vp = up(a + "v_proj.weight", {kKvH * kHd, kHidden});
      w.o = up(a + "o_proj.weight", {kHidden, kQH * kHd});
      w.q_norm = up(a + "q_norm.weight", {kHd});
      w.k_norm = up(a + "k_norm.weight", {kHd});
      w.idx_qk = up(a + "indexer.index_qk_proj.weight", {(kIdxH + 1) * kIdxD, kHidden});
      w.idx_qln = up(a + "indexer.q_layernorm.weight", {kIdxD});
      w.idx_kln = up(a + "indexer.k_layernorm.weight", {kIdxD});
    } else {
      const std::string a = p + "linear_attn.";
      w.qkv = up(a + "in_proj_qkv.weight", {kGdnQkv, kHidden});
      w.z = up(a + "in_proj_z.weight", {kGdnZ, kHidden});
      w.a = up(a + "in_proj_a.weight", {kGdnVH, kHidden});
      w.b = up(a + "in_proj_b.weight", {kGdnVH, kHidden});
      w.A_log = up(a + "A_log", {kGdnVH});
      w.dt_bias = up(a + "dt_bias", {kGdnVH});
      w.conv = up(a + "conv1d.weight", {kGdnQkv, 1, kConvK});
      w.gnorm = up(a + "norm.weight", {kGdnDV});
      w.out = up(a + "out_proj.weight", {kHidden, kGdnZ});
    }
    const std::string m = p + "mlp.";
    w.router = up(m + "gate.weight", {kExperts, kHidden});
    w.sh_gate = up(m + "shared_expert.gate_proj.weight", {kSharedInter, kHidden});
    w.sh_up = up(m + "shared_expert.up_proj.weight", {kSharedInter, kHidden});
    w.sh_down = up(m + "shared_expert.down_proj.weight", {kHidden, kSharedInter});
    w.sh_gw = up(m + "shared_expert_gate.weight", {1, kHidden});
  }
  {
    const std::string p = LM("layers.1.ple.");
    plew_.key = up(p + "key_proj.weight", {kWidth, kHidden});
    plew_.value = up(p + "value_proj.weight", {kHidden, kHidden});
    plew_.norm_key = up(p + "norm_key.weight", {kWidth});
    plew_.norm_query = up(p + "norm_query.weight", {kWidth});
    plew_.norm_conv = up(p + "norm_conv.weight", {kWidth});
    plew_.conv = up(p + "conv1d.weight", {kWidth, 1, 4});
  }
  mixer_ = hcw(LM("hyper_connection_mixer"), false);
  lm_head_ = up("lm_head.weight", {kVocab, kHidden});
  embed_host_ = st_files_->bf16(LM("embed_tokens.weight"), {kVocab, kHidden});
  st_.upload_s = now_s() - t0;
  {  // RoPE inv_freq exactly as Qwen4ExpTextRotaryEmbedding (FP32): 1 / theta^(2i/64)
    float inv[kRot / 2];
    for (int i = 0; i < kRot / 2; ++i) inv[i] = 1.0f / powf(kRopeTheta, float(2 * i) / float(kRot));
    k::set_rope_inv_freq(inv);
  }

  // ---- state
  auto fz = [&](size_t n, const char* cat) {
    void* p = arena_.alloc(n, cat);
    HIP_CHECK(hipMemset(p, 0, n));
    return p;
  };
  S_ = static_cast<float*>(fz(size_t(kNumGdn) * kGdnVH * kGdnDK * kGdnDV * 4, "gdn_state"));
  conv_ = static_cast<float*>(fz(size_t(kNumGdn) * kGdnQkv * 3 * 4, "gdn_state"));
  ple_state_ = static_cast<float*>(fz(size_t(kPleState) * kWidth * 4, "ple_state"));

  // ---- activations for R rows
  R_ = cfg_.max_rows;
  const size_t R = size_t(R_);
  auto f = [&](size_t n) { return static_cast<float*>(fz(n * 4, "activations")); };
  x_ = f(R * kWidth); n_ = f(R * kWidth); dd_ = f(R * kLdDD); mixed_ = f(R * kHidden);
  inj_a_ = f(R * kHc); inj_m_ = f(R * kHc); out_ = f(R * kHidden);
  P_ = f(R * kLdGdn); C_ = f(R * kGdnQkv); Y_ = f(R * kGdnZ);
  q_ = f(R * kQH * kHd); gate_ = f(R * kQH * kHd); iq_ = f(R * kIdxH * kIdxD); attn_ = f(R * kQH * kHd);
  Rt_ = f(R * kLdRt); shh_ = f(R * kSharedInter); shared_ = f(R * kHidden);
  H_ = f(R * kTopK * kInter); Ye_ = f(R * kTopK * kHidden);
  emb_ = f(R * kHidden); pkey_ = f(R * kWidth); pval_ = f(R * kHidden); pq_ = f(R * kWidth);
  gv_ = f(R * kWidth); gvn_ = f(R * kWidth);
  logits_ = f(size_t(kMaxLogitRows) * kVocab);
  wd_ = f(R * kTopK); swd_ = f(R * kTopK);
  ld_scores_ = cfg_.max_ctx / kIdxBlk;
  score_rows_ = int(std::max<int64_t>(1, std::min<int64_t>(R_, cfg_.score_floats / ld_scores_)));
  scores_ = static_cast<float*>(fz(size_t(score_rows_) * ld_scores_ * 4, "indexer_scratch"));
  auto in = [&](size_t n) { return static_cast<int*>(fz(n * 4, "activations")); };
  ids_ = in(R * kTopK); sid_ = in(R * kTopK); sel_ = in(R * kIdxTopBlocks); members_ = in(R * kTopK);
  attn_rows_ = std::min(R_, cfg_.attn_rows_cap);
  arows_ = static_cast<k::AttnRow*>(fz(size_t(attn_rows_) * sizeof(k::AttnRow), "attn_scratch"));
  lists_ = static_cast<int*>(fz(size_t(attn_rows_) * kIdxTopBlocks * 4, "attn_scratch"));
  const size_t rh = size_t(attn_rows_) * kQH;
  asc_.S = static_cast<float*>(fz(rh * k::kMaxAttnChunks * k::kAttnChunk * 4, "attn_scratch"));
  asc_.O = static_cast<float*>(fz(rh * k::kMaxAttnChunks * kHd * 4, "attn_scratch"));
  asc_.mx = static_cast<float*>(fz(rh * k::kMaxAttnChunks * 4, "attn_scratch"));
  asc_.sum = static_cast<float*>(fz(rh * k::kMaxAttnChunks * 4, "attn_scratch"));
  items_ = static_cast<k::MoeItem*>(fz(size_t(kExperts) * sizeof(k::MoeItem), "activations"));
  ple_raw_dev_ = static_cast<uint8_t*>(fz(R * kPleHeads * kPleRowBytes, "activations"));
  embed_rows_dev_ = static_cast<bf16*>(fz(R * kHidden * 2, "activations"));

  // ---- expert slots
  slots_ = static_cast<uint8_t*>(arena_.alloc(size_t(cfg_.expert_slots) * ExpertRecord::kBytes, "expert_slots"));
  slot_of_.assign(size_t(kLayers) * kExperts, -1);
  slot_key_.assign(cfg_.expert_slots, -1);
  slot_pin_.assign(cfg_.expert_slots, 0);
  lru_prev_.assign(cfg_.expert_slots, -1);
  lru_next_.assign(cfg_.expert_slots, -1);
  for (int i = cfg_.expert_slots - 1; i >= 0; --i) free_slots_.push_back(i);

  // ---- host pinned
  auto hp = [&](size_t bytes) {
    void* p = nullptr;
    HIP_CHECK(hipHostMalloc(&p, bytes, hipHostMallocDefault));
    return p;
  };
  logits_host_ = static_cast<float*>(hp(size_t(kMaxLogitRows) * kVocab * 4));
  resid_host_ = static_cast<float*>(hp(size_t(kMaxLogitRows) * kLayers * kWidth * 4));
  sid_host_ = static_cast<int*>(hp(R * kTopK * 4));
  ids_host_ = static_cast<int*>(hp(R * kTopK * 4));
  sel_host_ = static_cast<int*>(hp(R * kIdxTopBlocks * 4));
  dec_sel_host_ = static_cast<int*>(hp(size_t(kNumQsa) * kIdxTopBlocks * 4));
  ple_raw_host_ = static_cast<uint8_t*>(hp(R * kPleHeads * kPleRowBytes));
  embed_rows_host_ = static_cast<uint16_t*>(hp(R * kHidden * 2));
  staging_ = static_cast<uint8_t*>(hp(size_t(kStaging) * ExpertRecord::kBytes));
  up_bytes_ = std::max(kUploadBytes, size_t(attn_rows_) * (sizeof(k::AttnRow) + kIdxTopBlocks * 4) +
                                         size_t(kExperts) * sizeof(k::MoeItem) + R * kTopK * 4 + 4096);
  for (auto& u : up_) {
    u.host = static_cast<uint8_t*>(hp(up_bytes_));
    HIP_CHECK(hipEventCreateWithFlags(&u.ev, hipEventDisableTiming));
  }
  for (auto& e : staging_ev_) HIP_CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
  HIP_CHECK(hipEventCreateWithFlags(&ev_router_, hipEventDisableTiming));
}

// ============================================================ uploads (pinned, double-buffered)
uint8_t* Engine::upload_begin() {
  Upload& u = up_[up_i_];
  if (u.used) HIP_CHECK(hipEventSynchronize(u.ev));
  return u.host;
}
void Engine::upload_end(const void* host_src, void* dev_dst, size_t bytes) {
  // host_src must lie inside the current upload buffer; may be called several times before the flip
  HIP_CHECK(hipMemcpyAsync(dev_dst, host_src, bytes, hipMemcpyHostToDevice, s_));
}

// ============================================================ expert slot cache
void Engine::lru_unlink(int s) {
  const int p = lru_prev_[s], n = lru_next_[s];
  if (p >= 0) lru_next_[p] = n;
  else if (lru_head_ == s) lru_head_ = n;
  if (n >= 0) lru_prev_[n] = p;
  else if (lru_tail_ == s) lru_tail_ = p;
  lru_prev_[s] = lru_next_[s] = -1;
}
void Engine::lru_front(int s) {
  lru_prev_[s] = -1;
  lru_next_[s] = lru_head_;
  if (lru_head_ >= 0) lru_prev_[lru_head_] = s;
  lru_head_ = s;
  if (lru_tail_ < 0) lru_tail_ = s;
}

const uint8_t* Engine::expert_record(int L, int e) {
  const int key = L * kExperts + e;
  int s = slot_of_[size_t(key)];
  if (s >= 0) {
    ++st_.expert_hits;
    lru_unlink(s);
    lru_front(s);
    slot_pin_[size_t(s)] = moe_epoch_;
    return slots_ + size_t(s) * ExpertRecord::kBytes;
  }
  ++st_.expert_misses;
  const double t0 = now_s();
  if (!free_slots_.empty()) {
    s = free_slots_.back();
    free_slots_.pop_back();
  } else {
    s = lru_tail_;
    while (s >= 0 && slot_pin_[size_t(s)] == moe_epoch_) s = lru_prev_[size_t(s)];
    if (s < 0) fail("expert slot cache: every slot is in use by the current layer");
    lru_unlink(s);
    slot_of_[size_t(slot_key_[size_t(s)])] = -1;
  }
  const int si = staging_i_;
  staging_i_ = (staging_i_ + 1) % kStaging;
  if (staging_used_[si]) HIP_CHECK(hipEventSynchronize(staging_ev_[si]));
  uint8_t* stg = staging_ + size_t(si) * ExpertRecord::kBytes;
  pack_expert(*st_files_, L, e, stg);
  uint8_t* dst = slots_ + size_t(s) * ExpertRecord::kBytes;
  HIP_CHECK(hipMemcpyAsync(dst, stg, ExpertRecord::kBytes, hipMemcpyHostToDevice, s_));
  HIP_CHECK(hipEventRecord(staging_ev_[si], s_));
  staging_used_[si] = true;
  st_.expert_upload_s += now_s() - t0;
  slot_of_[size_t(key)] = s;
  slot_key_[size_t(s)] = key;
  slot_pin_[size_t(s)] = moe_epoch_;
  lru_front(s);
  return dst;
}

// ============================================================ blocks
void Engine::hc(const HcW& w, int M, float* inj) {
  k::Gemv g;
  g.K = kWidth;
  g.X = n_;
  g.ldx = kWidth;
  g.add(w.down, dd_, kHcLow, kLdDD);
  if (inj) g.add(w.inj, dd_ + kHcLow, kHc, kLdDD);
  k::gemv(g, M, s_);
  k::hc_up_mix(dd_, kLdDD, w.up, n_, kWidth, mixed_, kHidden, inj, M, s_);
}

void Engine::gdn(int L, int M) {
  const LayerW& w = L_[L];
  const int gi = gdn_index(L);
  k::Gemv g;
  g.K = kHidden;
  g.X = mixed_;
  g.ldx = kHidden;
  g.add(w.qkv, P_, kGdnQkv, kLdGdn);
  g.add(w.z, P_ + kGdnQkv, kGdnZ, kLdGdn);
  g.add(w.b, P_ + kGdnQkv + kGdnZ, kGdnVH, kLdGdn);
  g.add(w.a, P_ + kGdnQkv + kGdnZ + kGdnVH, kGdnVH, kLdGdn);
  k::gemv(g, M, s_);
  k::gdn_conv(P_, kLdGdn, conv_ + size_t(gi) * kGdnQkv * 3, w.conv, C_, M, s_);
  k::gdn_recurrent(C_, P_, kLdGdn, S_ + size_t(gi) * kGdnVH * kGdnDK * kGdnDV, w.A_log, w.dt_bias, w.gnorm, Y_, M,
                   s_);
  k::Gemv o;
  o.K = kGdnZ;
  o.X = Y_;
  o.ldx = kGdnZ;
  o.add(w.out, out_, kHidden, kHidden);
  k::gemv(o, M, s_);
}

// rows [r0, r0 + rn) of the current forward (positions p0 + r): selections (if needed) -> host lists ->
// union staging sub-batches (halved until the union fits) -> attention.
void Engine::qsa_attend_host(int qi, int p0, int r0, int rn, bool need_sel) {
  const k::QsaFrontier fr = kv_->frontier(qi);
  if (need_sel) {
    k::idx_scores(iq_ + size_t(r0) * kIdxH * kIdxD, kv_->bk(qi), kv_->nb_commit(), fr, p0 + r0, rn, scores_,
                  ld_scores_, s_);
    k::idx_select(scores_, ld_scores_, p0 + r0, rn, sel_ + size_t(r0) * kIdxTopBlocks, s_);
    HIP_CHECK(hipMemcpyAsync(sel_host_ + size_t(r0) * kIdxTopBlocks, sel_ + size_t(r0) * kIdxTopBlocks,
                             size_t(rn) * kIdxTopBlocks * 4, hipMemcpyDeviceToHost, s_));
    const double t0 = now_s();
    HIP_CHECK(hipStreamSynchronize(s_));
    st_.qsa_wait_s += now_s() - t0;
  }
  auto row_blocks = [&](int m, std::vector<int>& out) {
    const int pos = p0 + m, nb = (pos + 1) / kIdxBlk, tc = (pos + 1) % kIdxBlk;
    out.clear();
    if (nb > kIdxTopBlocks) out.assign(sel_host_ + size_t(m) * kIdxTopBlocks, sel_host_ + size_t(m + 1) * kIdxTopBlocks);
    else for (int b = 0; b < nb; ++b) out.push_back(b);
    if (tc) out.push_back(nb);
  };
  if (rec_) {
    for (int m = r0; m < r0 + rn; ++m) {
      const int pos = p0 + m;
      if ((pos + 1) / kIdxBlk > kIdxTopBlocks)
        dec_[dec_.size() - size_t(R_cur_) + size_t(m)].sel[qi].assign(
            sel_host_ + size_t(m) * kIdxTopBlocks, sel_host_ + size_t(m + 1) * kIdxTopBlocks);
    }
  }
  std::vector<int> uni, tmp;
  int s = r0;
  while (s < r0 + rn) {
    int n = std::min(r0 + rn - s, attn_rows_);
    for (;;) {
      uni.clear();
      for (int m = s; m < s + n; ++m) {
        row_blocks(m, tmp);
        uni.insert(uni.end(), tmp.begin(), tmp.end());
      }
      std::sort(uni.begin(), uni.end());
      uni.erase(std::unique(uni.begin(), uni.end()), uni.end());
      if (int(uni.size()) <= kv_->stage_units() || n == 1) break;
      n /= 2;  // §4.5: halve the sub-batch until its union fits the bounded staging
    }
    kv_->gather(qi, uni.data(), int(uni.size()));
    uint8_t* ub = upload_begin();
    auto* rows = reinterpret_cast<k::AttnRow*>(ub);
    int* lists = reinterpret_cast<int*>(ub + size_t(attn_rows_) * sizeof(k::AttnRow));
    int max_keys = 0;
    for (int i = 0; i < n; ++i) {
      const int m = s + i, pos = p0 + m, nb = (pos + 1) / kIdxBlk, tc = (pos + 1) % kIdxBlk;
      row_blocks(m, tmp);
      const int nsel = std::min(nb, kIdxTopBlocks);
      for (int j = 0; j < nsel; ++j)
        lists[size_t(i) * kIdxTopBlocks + j] = int(std::lower_bound(uni.begin(), uni.end(), tmp[j]) - uni.begin());
      const int tu = tc ? int(std::lower_bound(uni.begin(), uni.end(), nb) - uni.begin()) : 0;
      rows[i] = k::AttnRow{nsel, tu, tc, 0};
      max_keys = std::max(max_keys, nsel * kIdxBlk + tc);
    }
    upload_end(rows, arows_, size_t(n) * sizeof(k::AttnRow));
    upload_end(lists, lists_, size_t(n) * kIdxTopBlocks * 4);
    HIP_CHECK(hipEventRecord(up_[up_i_].ev, s_));
    up_[up_i_].used = true;
    up_i_ ^= 1;
    k::qsa_attention(q_ + size_t(s) * kQH * kHd, gate_ + size_t(s) * kQH * kHd, kv_->staging(), arows_, lists_,
                     kIdxTopBlocks, n, max_keys, asc_, attn_ + size_t(s) * kQH * kHd, s_);
    s += n;
  }
}

void Engine::qsa(int L, int p0, int M) {
  const LayerW& w = L_[L];
  const int qi = qsa_index(L);
  const k::QsaFrontier fr = kv_->frontier(qi);
  k::Gemv g;
  g.K = kHidden;
  g.X = mixed_;
  g.ldx = kHidden;
  g.add(w.q, P_, 2 * kQH * kHd, kLdQsa);
  g.add(w.kp, P_ + 2 * kQH * kHd, kKvH * kHd, kLdQsa);
  g.add(w.vp, P_ + 2 * kQH * kHd + kKvH * kHd, kKvH * kHd, kLdQsa);
  g.add(w.idx_qk, P_ + 2 * kQH * kHd + 2 * kKvH * kHd, (kIdxH + 1) * kIdxD, kLdQsa);
  k::gemv(g, M, s_);
  k::qsa_prep(P_, kLdQsa, w.q_norm, w.k_norm, w.idx_qln, p0, M, q_, gate_, iq_, fr, s_);
  k::idx_blockkey(w.idx_kln, p0 / kIdxBlk, (p0 + M) / kIdxBlk - p0 / kIdxBlk, fr, s_);
  const bool sel_any = (p0 + M) / kIdxBlk > kIdxTopBlocks;
  if (M == 1 && !cfg_.host_staging_only && kv_->device_gather_ok(qi)) {
    if (sel_any) {
      k::idx_scores(iq_, kv_->bk(qi), kv_->nb_commit(), fr, p0, 1, scores_, ld_scores_, s_);
      k::idx_select(scores_, ld_scores_, p0, 1, sel_, s_);
      if (rec_)
        HIP_CHECK(hipMemcpyAsync(dec_sel_host_ + size_t(qi) * kIdxTopBlocks, sel_, kIdxTopBlocks * 4,
                                 hipMemcpyDeviceToHost, s_));
    }
    kv_->gather_single_dev(qi, sel_, p0, arows_, lists_);
    const int nb = (p0 + 1) / kIdxBlk;
    k::qsa_attention(q_, gate_, kv_->staging(), arows_, lists_, kIdxTopBlocks, 1,
                     std::min(nb, kIdxTopBlocks) * kIdxBlk + (p0 + 1) % kIdxBlk, asc_, attn_, s_);
    dev_sel_pending_[qi] = rec_ && sel_any;
  } else {
    for (int r = 0; r < M; r += score_rows_) {
      const int rn = std::min(score_rows_, M - r);
      qsa_attend_host(qi, p0, r, rn, (p0 + r + rn) / kIdxBlk > kIdxTopBlocks);
    }
  }
  k::Gemv o;
  o.K = kQH * kHd;
  o.X = attn_;
  o.ldx = kQH * kHd;
  o.add(w.o, out_, kHidden, kHidden);
  k::gemv(o, M, s_);
}

void Engine::moe(int L, int p0, int M) {
  const LayerW& w = L_[L];
  k::Gemv g;
  g.K = kHidden;
  g.X = mixed_;
  g.ldx = kHidden;
  g.add(w.router, Rt_, kExperts, kLdRt);
  g.add(w.sh_gate, Rt_ + kExperts, kSharedInter, kLdRt);
  g.add(w.sh_up, Rt_ + kExperts + kSharedInter, kSharedInter, kLdRt);
  g.add(w.sh_gw, Rt_ + kExperts + 2 * kSharedInter, 1, kLdRt);
  k::gemv(g, M, s_);
  k::router_topk(Rt_, kLdRt, M, ids_, wd_, sid_, swd_, s_);
  HIP_CHECK(hipMemcpyAsync(sid_host_, sid_, size_t(M) * kTopK * 4, hipMemcpyDeviceToHost, s_));
  if (rec_) HIP_CHECK(hipMemcpyAsync(ids_host_, ids_, size_t(M) * kTopK * 4, hipMemcpyDeviceToHost, s_));
  HIP_CHECK(hipEventRecord(ev_router_, s_));
  // shared expert does not depend on the routing: the GPU runs it while the host waits for the ids
  k::silu_mul(Rt_ + kExperts, kLdRt, Rt_ + kExperts + kSharedInter, kLdRt, shh_, kSharedInter, M, s_);
  {
    k::Gemv d;
    d.K = kSharedInter;
    d.X = shh_;
    d.ldx = kSharedInter;
    d.add(w.sh_down, shared_, kHidden, kHidden);
    k::gemv(d, M, s_);
  }
  const double t0 = now_s();
  HIP_CHECK(hipEventSynchronize(ev_router_));
  st_.moe_wait_s += now_s() - t0;
  ++moe_epoch_;
  // unique experts (ascending id) and their (row, slot) members
  int cnt[kExperts] = {0};
  for (int i = 0; i < M * kTopK; ++i) {
    const int e = sid_host_[i];
    if (e < 0 || e >= kExperts) fail("router produced an invalid expert id");
    cnt[e]++;
  }
  uint8_t* ub = upload_begin();
  auto* items = reinterpret_cast<k::MoeItem*>(ub);
  int* members = reinterpret_cast<int*>(ub + size_t(kExperts) * sizeof(k::MoeItem));
  int first[kExperts], nitems = 0, off = 0, maxc = 0;
  for (int e = 0; e < kExperts; ++e) {
    if (!cnt[e]) continue;
    items[nitems] = k::MoeItem{expert_record(L, e), off, cnt[e]};
    first[e] = off;
    off += cnt[e];
    maxc = std::max(maxc, cnt[e]);
    cnt[e] = 0;
    ++nitems;
  }
  for (int i = 0; i < M * kTopK; ++i) {  // members in row order inside each item
    const int e = sid_host_[i];
    members[first[e] + cnt[e]++] = i;
  }
  upload_end(items, items_, size_t(nitems) * sizeof(k::MoeItem));
  upload_end(members, members_, size_t(M) * kTopK * 4);
  HIP_CHECK(hipEventRecord(up_[up_i_].ev, s_));
  up_[up_i_].used = true;
  up_i_ ^= 1;
  k::moe_gateup(items_, nitems, members_, maxc, mixed_, kHidden, H_, s_);
  k::moe_down(items_, nitems, members_, maxc, H_, Ye_, s_);
  k::moe_combine(Ye_, swd_, shared_, Rt_ + kExperts + 2 * kSharedInter, kLdRt, out_, M, s_);
  if (rec_)
    for (int m = 0; m < M; ++m)
      std::memcpy(dec_[dec_.size() - size_t(M) + size_t(m)].experts[L], ids_host_ + size_t(m) * kTopK, kTopK * 4);
  (void)p0;
}

void Engine::ple(int p0, int M) {
  {
    const double t0 = now_s();
    std::vector<int64_t> ids(size_t(M) * kPleHeads);
    for (int m = 0; m < M; ++m) hash_->ids(hist_, p0 + m, ids.data() + size_t(m) * kPleHeads);
    ple_->read_rows(ids.data(), M * kPleHeads, ple_raw_host_);
    st_.ple_read_s += now_s() - t0;
  }
  HIP_CHECK(hipMemcpyAsync(ple_raw_dev_, ple_raw_host_, size_t(M) * kPleHeads * kPleRowBytes, hipMemcpyHostToDevice,
                           s_));
  k::ple_decode(ple_raw_dev_, ple_scale_, emb_, M, s_);
  k::Gemv g;
  g.K = kHidden;
  g.X = emb_;
  g.ldx = kHidden;
  g.add(plew_.key, pkey_, kWidth, kWidth);
  g.add(plew_.value, pval_, kHidden, kHidden);
  k::gemv(g, M, s_);
  k::add_norm(pkey_, kWidth, nullptr, 0, nullptr, 0, plew_.norm_key, pkey_, kWidth, kHc, true, M, s_);
  k::add_norm(x_, kWidth, nullptr, 0, nullptr, 0, plew_.norm_query, pq_, kWidth, kHc, true, M, s_);
  k::ple_gate(pkey_, pq_, pval_, gv_, M, s_);
  k::add_norm(gv_, kWidth, nullptr, 0, nullptr, 0, plew_.norm_conv, gvn_, kWidth, kHc, true, M, s_);
  k::ple_conv_add(gvn_, ple_state_, plew_.conv, gv_, x_, M, s_);
}

// ============================================================ forward
const float* Engine::forward(const int* toks, int M, int nlogits, float* resid) {
  if (M < 1 || M > R_) fail("forward: M outside [1, max_rows]");
  if (nlogits < 0 || nlogits > std::min(M, kMaxLogitRows)) fail("forward: nlogits outside [0, min(M, 8)]");
  if (resid && M > kMaxLogitRows) fail("forward: residual capture needs M <= 8");
  for (int m = 0; m < M; ++m)
    if (toks[m] < 0 || toks[m] >= kVocab) fail("token id out of range");
  const int p0 = kv_->n_total();
  kv_->append(M);
  hist_.insert(hist_.end(), toks, toks + M);
  ++st_.forwards;
  st_.rows += uint64_t(M);
  R_cur_ = M;
  if (rec_) {
    for (int m = 0; m < M; ++m) {
      PosDecisions d;
      d.pos = p0 + m;
      d.token = toks[m];
      dec_.push_back(std::move(d));
    }
  }
  for (int i = 0; i < kNumQsa; ++i) dev_sel_pending_[i] = false;
  for (int m = 0; m < M; ++m)
    std::memcpy(embed_rows_host_ + size_t(m) * kHidden, embed_host_ + size_t(toks[m]) * kHidden, kHidden * 2);
  HIP_CHECK(hipMemcpyAsync(embed_rows_dev_, embed_rows_host_, size_t(M) * kHidden * 2, hipMemcpyHostToDevice, s_));
  k::embed_rows(embed_rows_dev_, x_, M, s_);
  // pending residual update: x += out * inj (fused into the next grouped norm)
  const float* pend_inj = nullptr;
  auto capture = [&](int L) {
    if (resid)
      HIP_CHECK(hipMemcpy2DAsync(resid_host_ + size_t(L) * kWidth, size_t(kLayers) * kWidth * 4, x_, kWidth * 4,
                                 kWidth * 4, M, hipMemcpyDeviceToHost, s_));
  };
  for (int L = 0; L < kLayers; ++L) {
    if (L == kPleLayer) {
      // finish layer 0 (x += out * inj), then PLE adds to the residual before layer 1's attention HC
      k::add_norm(x_, kWidth, out_, kHidden, pend_inj, kHc, L_[L].ahc.norm, n_, kWidth, kHc, true, M, s_);
      capture(L - 1);
      ple(p0, M);
      k::add_norm(x_, kWidth, nullptr, 0, nullptr, 0, L_[L].ahc.norm, n_, kWidth, kHc, true, M, s_);
    } else {
      k::add_norm(x_, kWidth, pend_inj ? out_ : nullptr, kHidden, pend_inj, kHc, L_[L].ahc.norm, n_, kWidth, kHc,
                  true, M, s_);
      if (L > 0) capture(L - 1);
    }
    hc(L_[L].ahc, M, inj_a_);
    if (is_qsa(L)) qsa(L, p0, M);
    else gdn(L, M);
    k::add_norm(x_, kWidth, out_, kHidden, inj_a_, kHc, L_[L].mhc.norm, n_, kWidth, kHc, true, M, s_);
    hc(L_[L].mhc, M, inj_m_);
    moe(L, p0, M);
    pend_inj = inj_m_;
  }
  k::add_norm(x_, kWidth, out_, kHidden, pend_inj, kHc, mixer_.norm, n_, kWidth, kHc, true, M, s_);
  capture(kLayers - 1);
  if (nlogits > 0) {
    const int r0 = M - nlogits;
    k::Gemv g;
    g.K = kWidth;
    g.X = n_ + size_t(r0) * kWidth;
    g.ldx = kWidth;
    g.add(mixer_.down, dd_, kHcLow, kLdDD);
    k::gemv(g, nlogits, s_);
    k::hc_up_mix(dd_, kLdDD, mixer_.up, n_ + size_t(r0) * kWidth, kWidth, mixed_, kHidden, nullptr, nlogits, s_);
    k::Gemv lh;
    lh.K = kHidden;
    lh.X = mixed_;
    lh.ldx = kHidden;
    lh.add(lm_head_, logits_, kVocab, kVocab);
    k::gemv(lh, nlogits, s_);
    HIP_CHECK(hipMemcpyAsync(logits_host_, logits_, size_t(nlogits) * kVocab * 4, hipMemcpyDeviceToHost, s_));
  }
  HIP_CHECK(hipStreamSynchronize(s_));
  HIP_CHECK(hipGetLastError());
  if (rec_) {
    for (int qi = 0; qi < kNumQsa; ++qi)
      if (dev_sel_pending_[qi])
        dec_.back().sel[qi].assign(dec_sel_host_ + size_t(qi) * kIdxTopBlocks,
                                   dec_sel_host_ + size_t(qi + 1) * kIdxTopBlocks);
  }
  if (resid) std::memcpy(resid, resid_host_, size_t(M) * kLayers * kWidth * 4);
  return logits_host_;
}

void Engine::rollback_to(int len) {
  kv_->rollback_to(len);
  hist_.resize(size_t(len));
  if (rec_)
    while (!dec_.empty() && dec_.back().pos >= len) dec_.pop_back();
}

const float* Engine::step(int token, float* resid) {
  const float* l = forward(&token, 1, 1, resid);
  commit(n_total());
  return l;
}

const float* Engine::prefill(const std::vector<int>& toks, int chunk) {
  chunk = std::max(1, std::min(chunk, R_));
  const float* l = nullptr;
  for (size_t i = 0; i < toks.size(); i += size_t(chunk)) {
    const int n = int(std::min<size_t>(size_t(chunk), toks.size() - i));
    const bool last = i + size_t(n) == toks.size();
    l = forward(toks.data() + i, n, last ? 1 : 0);
    commit(n_total());
  }
  return l;
}

// ============================================================ snapshot / restore
void Engine::snapshot(Snapshot& s) {
  const size_t bs = size_t(kNumGdn) * kGdnVH * kGdnDK * kGdnDV * 4, bc = size_t(kNumGdn) * kGdnQkv * 3 * 4,
               bp = size_t(kPleState) * kWidth * 4;
  if (!s.S) {
    s.S = static_cast<float*>(arena_.alloc(bs, "snapshot"));
    s.conv = static_cast<float*>(arena_.alloc(bc, "snapshot"));
    s.ple = static_cast<float*>(arena_.alloc(bp, "snapshot"));
  }
  HIP_CHECK(hipMemcpyAsync(s.S, S_, bs, hipMemcpyDeviceToDevice, s_));
  HIP_CHECK(hipMemcpyAsync(s.conv, conv_, bc, hipMemcpyDeviceToDevice, s_));
  HIP_CHECK(hipMemcpyAsync(s.ple, ple_state_, bp, hipMemcpyDeviceToDevice, s_));
  HIP_CHECK(hipStreamSynchronize(s_));
  s.n = n_total();
}

void Engine::restore(const Snapshot& s) {
  if (!s.S) fail("restore: empty snapshot");
  rollback_to(s.n);
  HIP_CHECK(hipMemcpyAsync(S_, s.S, size_t(kNumGdn) * kGdnVH * kGdnDK * kGdnDV * 4, hipMemcpyDeviceToDevice, s_));
  HIP_CHECK(hipMemcpyAsync(conv_, s.conv, size_t(kNumGdn) * kGdnQkv * 3 * 4, hipMemcpyDeviceToDevice, s_));
  HIP_CHECK(hipMemcpyAsync(ple_state_, s.ple, size_t(kPleState) * kWidth * 4, hipMemcpyDeviceToDevice, s_));
  HIP_CHECK(hipStreamSynchronize(s_));
}

// ============================================================ dumps
void Engine::dump_state(const std::string& path) {
  HIP_CHECK(hipStreamSynchronize(s_));
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) fail("cannot open " + path);
  const int32_t h[4] = {n_total(), n_commit(), kv_->nb_commit(), 0};
  std::fwrite("QSTATE01", 1, 8, f);
  std::fwrite(h, 4, 4, f);
  std::fwrite(hist_.data(), 4, hist_.size(), f);
  auto dev = [&](const void* p, size_t bytes) {
    std::vector<uint8_t> b(bytes);
    HIP_CHECK(hipMemcpy(b.data(), p, bytes, hipMemcpyDeviceToHost));
    std::fwrite(b.data(), 1, bytes, f);
  };
  dev(S_, size_t(kNumGdn) * kGdnVH * kGdnDK * kGdnDV * 4);
  dev(conv_, size_t(kNumGdn) * kGdnQkv * 3 * 4);
  dev(ple_state_, size_t(kPleState) * kWidth * 4);
  std::vector<uint8_t> u(k::kUnitBytes);
  const int nbc = kv_->nb_commit();
  for (int qi = 0; qi < kNumQsa; ++qi) {
    for (int b = 0; b < nbc; ++b) {
      kv_->read_committed_unit(qi, b, u.data());
      std::fwrite(u.data(), 1, u.size(), f);
    }
    dev(kv_->bk(qi), size_t(nbc) * kIdxD * 2);
    for (int p = nbc * kIdxBlk; p < n_total(); ++p) {  // frontier tokens: K, V rows + raw indexer key
      kv_->read_frontier_unit(qi, p / kIdxBlk, u.data());
      const size_t tok = size_t(p % kIdxBlk) * kKvH * kHd * 2;
      std::fwrite(u.data() + tok, 1, size_t(kKvH) * kHd * 2, f);
      std::fwrite(u.data() + k::kUnitBytes / 2 + tok, 1, size_t(kKvH) * kHd * 2, f);
      uint8_t rk[kIdxD * 2];
      kv_->read_frontier_rawk(qi, p, rk);
      std::fwrite(rk, 1, sizeof(rk), f);
    }
    const k::QsaFrontier fr = kv_->frontier(qi);
    for (int b = nbc; b < n_total() / kIdxBlk; ++b) dev(fr.bk + size_t(b & (fr.fcap_units - 1)) * kIdxD, kIdxD * 2);
  }
  std::fclose(f);
}

void Engine::write_decisions(const std::string& path) const {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) fail("cannot open " + path);
  const int32_t h[4] = {int32_t(dec_.size()), kLayers, kTopK, kNumQsa};
  std::fwrite("QDEC0001", 1, 8, f);
  std::fwrite(h, 4, 4, f);
  for (const PosDecisions& d : dec_) {
    const int32_t ph[2] = {d.pos, d.token};
    std::fwrite(ph, 4, 2, f);
    std::fwrite(d.experts, 4, size_t(kLayers) * kTopK, f);
    for (int qi = 0; qi < kNumQsa; ++qi) {
      const int32_t n = d.sel[qi].empty() ? -1 : int32_t(d.sel[qi].size());
      std::fwrite(&n, 4, 1, f);
      if (n > 0) std::fwrite(d.sel[qi].data(), 4, size_t(n), f);
    }
  }
  std::fclose(f);
}

}  // namespace qsr
