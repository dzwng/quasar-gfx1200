#include "engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace qsr {

namespace {
double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
constexpr size_t kArenaBlock = 256ull << 20;
constexpr size_t kAlign = 256;
constexpr int kMaxAttnTokens = kIdxTopBlocks * kIdxBlk + kIdxBlk - 1;  // 2051
}  // namespace

// ============================================================ arena
DeviceArena::~DeviceArena() {
  for (void* p : blocks_) (void)hipFree(p);
}
void* DeviceArena::alloc(size_t bytes, const std::string& cat) {
  bytes = (bytes + kAlign - 1) / kAlign * kAlign;
  void* p = nullptr;
  if (bytes > kArenaBlock / 4) {  // dedicated allocation
    HIP_CHECK(hipMalloc(&p, bytes));
    blocks_.push_back(p);
  } else {
    if (bytes > left_) {
      HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&cur_), kArenaBlock));
      blocks_.push_back(cur_);
      left_ = kArenaBlock;
    }
    p = cur_;
    cur_ += bytes;
    left_ -= bytes;
  }
  total_ += bytes;
  auto it = std::find_if(cats_.begin(), cats_.end(), [&](auto& c) { return c.first == cat; });
  if (it == cats_.end()) cats_.push_back({cat, bytes});
  else it->second += bytes;
  return p;
}

// ============================================================ load
Engine::Engine(const EngineConfig& cfg) : cfg_(cfg) {
  if (cfg_.expert_slots < kTopK) fail("--expert-slots must be >= 8");
  if (cfg_.max_ctx < 4 || cfg_.max_ctx % 4) fail("--max-ctx must be a positive multiple of 4");
  const double t0 = now_s();
  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreateWithFlags(&s_, hipStreamNonBlocking));
  st_files_ = std::make_unique<ShardSet>(cfg_.model_dir);
  hash_ = std::make_unique<PleHash>(*st_files_);
  ple_ = std::make_unique<PleReader>(*st_files_, cfg_.ple_uring ? PleReader::Backend::IoUring
                                                                 : PleReader::Backend::Pread);
  ple_scale_ = hash_->weight_scale;
  load();
  st_.load_s = now_s() - t0;
}

Engine::~Engine() {
  if (logits_host_) (void)hipHostFree(logits_host_);
  if (rids_host_) (void)hipHostFree(rids_host_);
  if (rw_host_) (void)hipHostFree(rw_host_);
  if (ple_raw_host_) (void)hipHostFree(ple_raw_host_);
  if (embed_row_host_) (void)hipHostFree(embed_row_host_);
  if (resid_host_) (void)hipHostFree(resid_host_);
  if (staging_) (void)hipHostFree(staging_);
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

  // ---- state
  const size_t C = size_t(cfg_.max_ctx);
  auto fz = [&](size_t n, const char* cat) {
    void* p = arena_.alloc(n, cat);
    HIP_CHECK(hipMemset(p, 0, n));
    return p;
  };
  S_ = static_cast<float*>(fz(size_t(kNumGdn) * kGdnVH * kGdnDK * kGdnDV * 4, "gdn_state"));
  conv_ = static_cast<float*>(fz(size_t(kNumGdn) * kGdnQkv * 3 * 4, "gdn_state"));
  ple_state_ = static_cast<float*>(fz(size_t(kPleState) * kWidth * 4, "ple_state"));
  Kc_ = static_cast<bf16*>(fz(size_t(kNumQsa) * C * kKvH * kHd * 2, "kv_bf16"));
  Vc_ = static_cast<bf16*>(fz(size_t(kNumQsa) * C * kKvH * kHd * 2, "kv_bf16"));
  rawk_ = static_cast<bf16*>(fz(size_t(kNumQsa) * C * kIdxD * 2, "indexer_keys"));
  bk_ = static_cast<bf16*>(fz(size_t(kNumQsa) * (C / kIdxBlk) * kIdxD * 2, "indexer_keys"));
  // RoPE tables, FP32 exactly as Qwen4ExpTextRotaryEmbedding: inv_freq = 1 / theta^(i/64); freq = pos * inv_freq
  {
    std::vector<float> c(C * 32), s(C * 32);
    float inv[32];
    for (int i = 0; i < 32; ++i) inv[i] = 1.0f / powf(kRopeTheta, float(2 * i) / float(kRot));
    for (size_t p = 0; p < C; ++p)
      for (int i = 0; i < 32; ++i) {
        const float f = float(p) * inv[i];
        c[p * 32 + i] = float(std::cos(double(f)));
        s[p * 32 + i] = float(std::sin(double(f)));
      }
    cos_ = static_cast<float*>(arena_.alloc(C * 32 * 4, "rope"));
    sin_ = static_cast<float*>(arena_.alloc(C * 32 * 4, "rope"));
    HIP_CHECK(hipMemcpy(cos_, c.data(), C * 32 * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(sin_, s.data(), C * 32 * 4, hipMemcpyHostToDevice));
  }
  // ---- scratch
  auto f = [&](size_t n) { return static_cast<float*>(arena_.alloc(n * 4, "scratch")); };
  x_ = f(kWidth); n_ = f(kWidth); d_ = f(kHcLow); m_ = f(kWidth); mixed_ = f(kHidden); inj_ = f(kHc);
  out_ = f(kHidden); big_ = f(kGdnQkv); big2_ = f(kGdnQkv); zbuf_ = f(kGdnZ); ab_ = f(2 * kGdnVH);
  g_ = f(kGdnVH); beta_ = f(kGdnVH); core_ = f(kGdnZ); tmp_ = f(kGdnZ);
  iq_ = f(kIdxH * kIdxD); qk_ = f((kIdxH + 1) * kIdxD); qh_ = f(kQH * kHd); gate_ = f(kQH * kHd);
  scores_ = f(2 * (C / kIdxBlk) + 8); router_ = f(kExperts); rw_ = f(kTopK); hbuf_ = f(kTopK * kInter);
  ybuf_ = f(kTopK * kHidden); sh_g_ = f(kSharedInter); sh_u_ = f(kSharedInter); sh_h_ = f(kSharedInter);
  shared_ = f(kHidden); sgate_ = f(1); emb_ = f(kHidden); pkey_ = f(kWidth); pval_ = f(kHidden); pq_ = f(kWidth);
  gv_ = f(kWidth); gvn_ = f(kWidth); pout_ = f(kWidth); logits_ = f(kVocab);
  tok_ = static_cast<int*>(arena_.alloc(C * 4, "scratch"));
  ntok_ = static_cast<int*>(arena_.alloc(4, "scratch"));
  rids_ = static_cast<int*>(arena_.alloc(kTopK * 4, "scratch"));
  ple_raw_dev_ = static_cast<uint8_t*>(arena_.alloc(kPleHeads * kPleRowBytes, "scratch"));
  embed_row_dev_ = static_cast<bf16*>(arena_.alloc(kHidden * 2, "scratch"));
  // ---- expert slots
  slots_ = static_cast<uint8_t*>(arena_.alloc(size_t(cfg_.expert_slots) * ExpertRecord::kBytes, "expert_slots"));
  slot_key_.assign(cfg_.expert_slots, -1);
  for (int i = cfg_.expert_slots - 1; i >= 0; --i) free_slots_.push_back(i);
  // ---- host pinned
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&logits_host_), kVocab * 4, hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&rids_host_), kTopK * 4, hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&rw_host_), kTopK * 4, hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&ple_raw_host_), kPleHeads * kPleRowBytes, hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&embed_row_host_), kHidden * 2, hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&resid_host_), size_t(kLayers) * kWidth * 4, hipHostMallocDefault));
  HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&staging_), kTopK * ExpertRecord::kBytes, hipHostMallocDefault));
  HIP_CHECK(hipDeviceSynchronize());
}

// ============================================================ expert cache
const uint8_t* Engine::expert_record(int L, int e, int si) {
  const int key = L * kExperts + e;
  auto it = map_.find(key);
  if (it != map_.end()) {
    lru_.erase(it->second.second);
    lru_.push_front(key);
    it->second.second = lru_.begin();
    ++st_.expert_hits;
    return slots_ + size_t(it->second.first) * ExpertRecord::kBytes;
  }
  ++st_.expert_misses;
  int slot;
  if (!free_slots_.empty()) {
    slot = free_slots_.back();
    free_slots_.pop_back();
  } else {
    const int victim = lru_.back();
    lru_.pop_back();
    slot = map_[victim].first;
    map_.erase(victim);
  }
  const double t0 = now_s();
  uint8_t* stg = staging_ + size_t(si) * ExpertRecord::kBytes;
  pack_expert(*st_files_, L, e, stg);
  uint8_t* dst = slots_ + size_t(slot) * ExpertRecord::kBytes;
  HIP_CHECK(hipMemcpyAsync(dst, stg, ExpertRecord::kBytes, hipMemcpyHostToDevice, s_));
  st_.expert_upload_s += now_s() - t0;
  lru_.push_front(key);
  map_[key] = {slot, lru_.begin()};
  slot_key_[slot] = key;
  return dst;
}

// ============================================================ blocks
void Engine::hc(const HcW& w, bool inject) {
  k::rmsnorm(x_, w.norm, n_, kHc, kHidden, true, s_);
  k::gemv_bf16(w.down, n_, d_, kHcLow, kWidth, s_);
  k::silu_div(d_, kHcLow, float(kHc), s_);
  k::gemv_bf16(w.up, d_, m_, kWidth, kHcLow, s_);
  k::sigmoid_inplace(m_, kWidth, s_);
  k::hc_mix(m_, n_, mixed_, s_);
  if (inject) {
    k::gemv_bf16(w.inj, n_, inj_, kHc, kWidth, s_);
    k::hc_inject_weights(inj_, s_);
  }
}

void Engine::gdn(int L) {
  const LayerW& w = L_[L];
  const int gi = gdn_index(L);
  k::gemv_bf16(w.qkv, mixed_, big_, kGdnQkv, kHidden, s_);
  k::gemv_bf16(w.z, mixed_, zbuf_, kGdnZ, kHidden, s_);
  k::gemv_bf16(w.b, mixed_, ab_, kGdnVH, kHidden, s_);
  k::gemv_bf16(w.a, mixed_, ab_ + kGdnVH, kGdnVH, kHidden, s_);
  k::gdn_conv(big_, conv_ + size_t(gi) * kGdnQkv * 3, w.conv, big2_, s_);
  k::gdn_prep(big2_, ab_ + kGdnVH, ab_, w.A_log, w.dt_bias, g_, beta_, s_);
  k::gdn_recurrent(S_ + size_t(gi) * kGdnVH * kGdnDK * kGdnDV, big2_, g_, beta_, core_, s_);
  k::gdn_gated_norm(core_, zbuf_, w.gnorm, tmp_, s_);
  k::gemv_bf16(w.out, tmp_, out_, kHidden, kGdnZ, s_);
}

void Engine::qsa(int L, int pos) {
  const LayerW& w = L_[L];
  const size_t qi = size_t(qsa_index(L)), C = size_t(cfg_.max_ctx);
  bf16* rawk = rawk_ + qi * C * kIdxD;
  bf16* bk = bk_ + qi * (C / kIdxBlk) * kIdxD;
  bf16* Kc = Kc_ + qi * C * kKvH * kHd;
  bf16* Vc = Vc_ + qi * C * kKvH * kHd;
  k::gemv_bf16(w.idx_qk, mixed_, qk_, (kIdxH + 1) * kIdxD, kHidden, s_);
  k::idx_prep(qk_, w.idx_qln, w.idx_kln, cos_, sin_, pos, iq_, rawk, bk, s_);
  k::idx_select(iq_, bk, pos, scores_, tok_, ntok_, s_);
  k::gemv_bf16(w.q, mixed_, big_, 2 * kQH * kHd, kHidden, s_);
  k::qsa_q_prep(big_, w.q_norm, cos_, sin_, pos, qh_, gate_, s_);
  k::gemv_bf16(w.kp, mixed_, big2_, kKvH * kHd, kHidden, s_);
  k::gemv_bf16(w.vp, mixed_, big2_ + kKvH * kHd, kKvH * kHd, kHidden, s_);
  k::qsa_kv_prep(big2_, big2_ + kKvH * kHd, w.k_norm, cos_, sin_, pos, Kc, Vc, s_);
  k::qsa_attn(qh_, Kc, Vc, tok_, std::min(pos + 1, kMaxAttnTokens), ntok_, gate_, tmp_, s_);
  k::gemv_bf16(w.o, tmp_, out_, kHidden, kQH * kHd, s_);
}

void Engine::moe(int L) {
  const LayerW& w = L_[L];
  k::gemv_bf16(w.router, mixed_, router_, kExperts, kHidden, s_);
  k::router_topk(router_, rids_, rw_, s_);
  HIP_CHECK(hipMemcpyAsync(rids_host_, rids_, kTopK * 4, hipMemcpyDeviceToHost, s_));
  HIP_CHECK(hipMemcpyAsync(rw_host_, rw_, kTopK * 4, hipMemcpyDeviceToHost, s_));
  // shared expert does not depend on the routing
  k::gemv_bf16(w.sh_gate, mixed_, sh_g_, kSharedInter, kHidden, s_);
  k::gemv_bf16(w.sh_up, mixed_, sh_u_, kSharedInter, kHidden, s_);
  k::silu_mul(sh_g_, sh_u_, sh_h_, kSharedInter, s_);
  k::gemv_bf16(w.sh_down, sh_h_, shared_, kHidden, kSharedInter, s_);
  k::gemv_bf16(w.sh_gw, mixed_, sgate_, 1, kHidden, s_);
  HIP_CHECK(hipStreamSynchronize(s_));
  std::pair<int, float> sel[kTopK];
  for (int i = 0; i < kTopK; ++i) sel[i] = {rids_host_[i], rw_host_[i]};
  std::sort(sel, sel + kTopK, [](auto& a, auto& b) { return a.first < b.first; });  // HF index_add_ order
  k::MoeArgs a{};
  for (int i = 0; i < kTopK; ++i) {
    if (sel[i].first < 0 || sel[i].first >= kExperts) fail("router produced an invalid expert id");
    a.rec[i] = expert_record(L, sel[i].first, i);
    a.w[i] = sel[i].second;
  }
  k::moe_experts(a, mixed_, hbuf_, ybuf_, s_);
  k::moe_combine(ybuf_, a, shared_, sgate_, out_, s_);
}

void Engine::ple(int /*pos*/) {
  k::ple_decode(ple_raw_dev_, ple_scale_, emb_, s_);
  k::gemv_bf16(plew_.key, emb_, pkey_, kWidth, kHidden, s_);
  k::rmsnorm(pkey_, plew_.norm_key, pkey_, kHc, kHidden, true, s_);
  k::gemv_bf16(plew_.value, emb_, pval_, kHidden, kHidden, s_);
  k::rmsnorm(x_, plew_.norm_query, pq_, kHc, kHidden, true, s_);
  k::ple_gate(pkey_, pq_, pval_, gv_, s_);
  k::rmsnorm(gv_, plew_.norm_conv, gvn_, kHc, kHidden, true, s_);
  k::ple_conv(gvn_, ple_state_, plew_.conv, gv_, pout_, s_);
  k::add_inplace(x_, pout_, kWidth, s_);
}

// ============================================================ step
const float* Engine::step(int token, float* resid) {
  const int pos = int(hist_.size());
  if (pos >= cfg_.max_ctx) fail("context full (--max-ctx " + std::to_string(cfg_.max_ctx) + ")");
  if (token < 0 || token >= kVocab) fail("token id out of range");
  hist_.push_back(token);
  // PLE rows (known from token ids alone): read before layer 0
  {
    const double t0 = now_s();
    int64_t ids[kPleHeads];
    hash_->ids(hist_, pos, ids);
    ple_->read_rows(ids, kPleHeads, ple_raw_host_);
    st_.ple_read_s += now_s() - t0;
  }
  HIP_CHECK(hipMemcpyAsync(ple_raw_dev_, ple_raw_host_, kPleHeads * kPleRowBytes, hipMemcpyHostToDevice, s_));
  std::memcpy(embed_row_host_, embed_host_ + size_t(token) * kHidden, kHidden * 2);
  HIP_CHECK(hipMemcpyAsync(embed_row_dev_, embed_row_host_, kHidden * 2, hipMemcpyHostToDevice, s_));
  k::embed_repeat(embed_row_dev_, x_, s_);
  for (int L = 0; L < kLayers; ++L) {
    if (L == kPleLayer) ple(pos);
    hc(L_[L].ahc, true);
    if (is_qsa(L)) qsa(L, pos);
    else gdn(L);
    k::hc_add(x_, out_, inj_, s_);
    hc(L_[L].mhc, true);
    moe(L);
    k::hc_add(x_, out_, inj_, s_);
    if (resid)
      HIP_CHECK(hipMemcpyAsync(resid_host_ + size_t(L) * kWidth, x_, kWidth * 4, hipMemcpyDeviceToHost, s_));
  }
  hc(mixer_, false);
  k::gemv_bf16(lm_head_, mixed_, logits_, kVocab, kHidden, s_);
  HIP_CHECK(hipMemcpyAsync(logits_host_, logits_, size_t(kVocab) * 4, hipMemcpyDeviceToHost, s_));
  HIP_CHECK(hipStreamSynchronize(s_));
  HIP_CHECK(hipGetLastError());
  if (resid) std::memcpy(resid, resid_host_, size_t(kLayers) * kWidth * 4);
  return logits_host_;
}

}  // namespace qsr
