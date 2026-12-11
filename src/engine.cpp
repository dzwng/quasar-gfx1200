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
const char* time_cat_name(int c) {
  static const char* n[T_NCAT] = {"embed",   "hc",     "gdn",      "qsa",     "router",  "shared", "moe_sync",
                                  "exp_hit", "dma_wait", "exp_miss", "combine", "ple",    "lm_head"};
  return c >= 0 && c < T_NCAT ? n[c] : "?";
}

double device_used_gib() {
  size_t fr = 0, tot = 0;
  HIP_CHECK(hipMemGetInfo(&fr, &tot));
  return gib(tot - fr);
}

Engine::Engine(const EngineConfig& cfg) : cfg_(cfg) {
  if (cfg_.expert_slots > 0 && cfg_.expert_slots < 16) fail("--expert-slots must be >= 16 (or auto)");
  if (cfg_.max_rows < 1 || cfg_.max_rows > 1000) fail("--prefill-chunk must be in [1, 1000]");
  if (cfg_.miss_group < 1) cfg_.miss_group = 1;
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
  // ---- host budget (ARCHITECTURE_LOCK §8 item 4): arena + warm KV cap + engine pinned buffers + reserve
  //      must fit MemAvailable at start; the warm cap shrinks to whatever is left, never below 64 MiB.
  const long long avail0 = mem_available_bytes();
  const long long reserve = (long long)(cfg_.host_reserve_mib * 1048576.0), engine_pinned = 256ll << 20,
                  min_warm = 64ll << 20;
  {
    const double ta = now_s();
    harena_ = std::make_unique<HostArena>(*st_files_, cfg_.arena, reserve + engine_pinned + min_warm);
    st_.arena_s = now_s() - ta;
  }
  if (avail0 > 0) {
    const long long left = avail0 - (long long)HostArena::bytes() - reserve - engine_pinned;
    cfg_.kv.host_budget_bytes = std::max<long long>(0, left);
    const long long headroom = (long long)((cfg_.page_cache_mib + cfg_.drafter_host_mib + cfg_.extra_host_mib) *
                                           1048576.0);
    cfg_.kv.auto_budget_bytes = std::max<long long>(0, left - headroom);
    if (cfg_.verbose)
      std::printf("[host] MemAvailable at start %.2f GiB: arena %.2f GiB, reserve %.2f GiB, engine pinned %.2f GiB -> "
                  "hard warm budget %.2f GiB; automatic warm cap also leaves page cache %.2f + drafter %.2f + extra "
                  "%.2f GiB -> %.2f GiB (then min 6 GiB)\n",
                  avail0 / 1073741824.0, gib(HostArena::bytes()), reserve / 1073741824.0, engine_pinned / 1073741824.0,
                  std::max<long long>(0, left) / 1073741824.0, cfg_.page_cache_mib / 1024.0,
                  cfg_.drafter_host_mib / 1024.0, cfg_.extra_host_mib / 1024.0,
                  cfg_.kv.auto_budget_bytes / 1073741824.0);
  }
  load();
  kv_ = std::make_unique<KvStore>(cfg_.kv, arena_, s_);
  HIP_CHECK(hipDeviceSynchronize());
  if (cfg_.before_cache) {
    cfg_.before_cache(*this);
    HIP_CHECK(hipDeviceSynchronize());
  }
  init_cache();
  HIP_CHECK(hipDeviceSynchronize());
  st_.load_s = now_s() - t0;
}

void Engine::init_cache() {
  const double t0 = now_s();
  size_t f0 = 0, f1 = 0, tot = 0;
  HIP_CHECK(hipMemGetInfo(&f0, &tot));
  // the one extra stream; first use before measuring so lazily created resources are counted
  HIP_CHECK(hipStreamCreateWithFlags(&cp_, hipStreamNonBlocking));
  HIP_CHECK(hipMemcpyAsync(logits_, logits_host_, 4096, hipMemcpyHostToDevice, cp_));
  HIP_CHECK(hipStreamSynchronize(cp_));
  HIP_CHECK(hipMemGetInfo(&f1, &tot));
  st_.copy_stream_mib = (double(f0) - double(f1)) / 1048576.0;
  const double used = double(tot - f1);
  st_.vram_used_before_slots_gib = used / 1073741824.0;
  int slots = cfg_.expert_slots;
  if (slots <= 0) {
    // auto: everything left under min(ceiling, total - margin) after every other allocation and the reserve
    const double ceiling = std::min(cfg_.vram_ceiling_mib * 1048576.0, double(tot) - cfg_.vram_margin_mib * 1048576.0);
    const double left = ceiling - used - cfg_.vram_reserve_mib * 1048576.0;
    slots = left > 0 ? int(std::floor(left / double(ExpertRecord::kBytes))) : 0;
    slots = std::min(slots, kLayers * kExperts);
    if (slots < 16) {
      char b[256];
      std::snprintf(b, sizeof(b), "VRAM: only %.0f MiB left for expert slots under the %.0f MiB ceiling after %.0f MiB "
                    "used and %.0f MiB reserve (need >= 16 slots); refusing to start", left / 1048576.0,
                    ceiling / 1048576.0, used / 1048576.0, cfg_.vram_reserve_mib);
      fail(b);
    }
  }
  cache_ = std::make_unique<ExpertCache>(*harena_, arena_, slots, cfg_.cache_policy, s_, cp_);
  if (cfg_.host_direct) cache_->set_signal(&sig_, &csig_);  // the signal word itself is allocated with the host buffers
  st_.slots = cache_->slots();
  st_.slots_gib = gib(size_t(st_.slots) * ExpertRecord::kBytes);
  if (!cfg_.expert_profile.empty()) {
    if (cache_->load_profile(cfg_.expert_profile)) {
      const int n = cfg_.preload ? cache_->preload_hottest() : 0;
      if (cfg_.verbose)
        std::printf("[cache] profile %s loaded; preloaded %d hottest experts\n", cfg_.expert_profile.c_str(), n);
    } else if (cfg_.verbose) {
      std::printf("[cache] profile %s does not exist yet: starting cold, it will be written on exit\n",
                  cfg_.expert_profile.c_str());
    }
  }
  st_.cache_init_s = now_s() - t0;
}

void Engine::save_profile() const {
  if (!cfg_.expert_profile.empty() && cache_) cache_->save_profile(cfg_.expert_profile);
}

Engine::~Engine() {
  if (s_) (void)hipStreamSynchronize(s_);
  if (cp_) (void)hipStreamSynchronize(cp_);
  for (void* p : {(void*)mm_map_, (void*)mm_pos_, (void*)mm_rows_})
    if (p) (void)hipFree(p);
  cache_.reset();
  for (void* p : {(void*)logits_host_, (void*)resid_host_, (void*)sid_host_, (void*)ids_host_, (void*)sel_host_,
                  (void*)dec_sel_host_, (void*)ple_raw_host_, (void*)embed_rows_host_, (void*)psid_host_,
                  (void*)up_[0].host, (void*)up_[1].host, (void*)sig_.host,
                  (void*)csig_.host})
    if (p) (void)hipHostFree(p);
  for (auto& u : up_)
    if (u.ev) (void)hipEventDestroy(u.ev);
  for (auto& e : tev_) (void)hipEventDestroy(e);
  if (ev_router_) (void)hipEventDestroy(ev_router_);
  kv_.reset();
  if (cp_) (void)hipStreamDestroy(cp_);
  if (s_) (void)hipStreamDestroy(s_);
}

const bf16* Engine::up(const std::string& name, std::initializer_list<int64_t> shape) {
  const uint16_t* src = st_files_->bf16(name, shape);
  const size_t nb = st_files_->info(name).nbytes;
  void* d = arena_.alloc(nb, name == "lm_head.weight" ? "lm_head" : "dense_bf16");
  HIP_CHECK(hipMemcpy(d, src, nb, hipMemcpyHostToDevice));
  st_files_->drop_pages(name);  // the VRAM copy is the one used; release the page cache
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
  Rp_ = f(R * kExperts); pw_ = f(R * kTopK); pswd_ = f(R * kTopK); hcact_ = f(R * kHcLow);
  pids_ = in(R * kTopK); psid_ = in(R * kTopK);
  if (cfg_.spec) {
    auto sp = [&](size_t n) { return static_cast<float*>(fz(n * 4, "spec_state")); };
    S_alt_ = sp(size_t(kNumGdn) * kGdnVH * kGdnDK * kGdnDV);
    conv_alt_ = sp(size_t(kNumGdn) * kGdnQkv * 3);
    ple_alt_ = sp(size_t(kPleState) * kWidth);
    Pv_ = sp(size_t(kNumGdn) * kMaxVerify * kLdGdn);
    taps_dev_ = sp(R * kTapWidth);
  } else {
    taps_dev_ = f(size_t(kMaxLogitRows) * kTapWidth);
  }

  // ---- host pinned
  auto hp = [&](size_t bytes) {
    void* p = nullptr;
    HIP_CHECK(hipHostMalloc(&p, bytes, hipHostMallocDefault));
    return p;
  };
  // buffers the kernels access directly (host_direct): fine-grained (coherent) so that neither side ever sees a
  // stale cached line, whatever the fence scopes of the kernel dispatches
  auto hpc = [&](size_t bytes) {
    if (!cfg_.host_direct) return hp(bytes);
    void* p = nullptr;
    HIP_CHECK(hipHostMalloc(&p, bytes, hipHostMallocMapped | hipHostMallocCoherent));
    return p;
  };
  logits_host_ = static_cast<float*>(hp(size_t(kMaxLogitRows) * kVocab * 4));
  resid_host_ = static_cast<float*>(hp(size_t(kMaxLogitRows) * kLayers * kWidth * 4));
  sid_host_ = static_cast<int*>(hpc(R * kTopK * 4));
  ids_host_ = static_cast<int*>(hpc(R * kTopK * 4));
  sel_host_ = static_cast<int*>(hpc(R * kIdxTopBlocks * 4));
  dec_sel_host_ = static_cast<int*>(hp(size_t(kNumQsa) * kIdxTopBlocks * 4));
  ple_raw_host_ = static_cast<uint8_t*>(hpc(R * kPleHeads * kPleRowBytes));
  embed_rows_host_ = static_cast<uint16_t*>(hpc(R * kHidden * 2));
  psid_host_ = static_cast<int*>(hpc(R * kTopK * 4));
  ple_ids_.resize(R * kPleHeads);
  up_bytes_ = std::max(kUploadBytes, size_t(attn_rows_) * (sizeof(k::AttnRow) + kIdxTopBlocks * 4) +
                                         size_t(kExperts) * sizeof(k::MoeItem) + R * kTopK * 4 + 4096);
  auto hd = [&](void* h) {
    void* d = nullptr;
    HIP_CHECK(hipHostGetDevicePointer(&d, h, 0));
    return d;
  };
  sid_hd_ = static_cast<int*>(hd(sid_host_));
  ids_hd_ = static_cast<int*>(hd(ids_host_));
  psid_hd_ = static_cast<int*>(hd(psid_host_));
  sel_hd_ = static_cast<int*>(hd(sel_host_));
  ple_raw_hd_ = static_cast<uint8_t*>(hd(ple_raw_host_));
  embed_rows_hd_ = static_cast<bf16*>(hd(embed_rows_host_));
  for (auto& u : up_) {
    u.host = static_cast<uint8_t*>(hpc(up_bytes_));
    u.dev = static_cast<uint8_t*>(hd(u.host));
    HIP_CHECK(hipEventCreateWithFlags(&u.ev, hipEventDisableTiming));
  }
  HIP_CHECK(hipEventCreateWithFlags(&ev_router_, hipEventDisableTiming));
  if (cfg_.host_direct) {
    sig_.host = static_cast<volatile uint64_t*>(hpc(64));
    *sig_.host = 0;
    sig_.dev = static_cast<uint64_t*>(hd(const_cast<uint64_t*>(sig_.host)));
    csig_.host = static_cast<volatile uint64_t*>(hpc(64));
    *csig_.host = 0;
    csig_.dev = static_cast<uint64_t*>(hd(const_cast<uint64_t*>(csig_.host)));
  }
}

// ============================================================ uploads (pinned, double-buffered)
uint8_t* Engine::upload_begin() {
  Upload& u = up_[up_i_];
  if (u.used) {
    if (cfg_.host_direct) sig_.wait(u.sig);
    else HIP_CHECK(hipEventSynchronize(u.ev));
  }
  return u.host;
}
void Engine::upload_end(const void* host_src, void* dev_dst, size_t bytes) {
  // host_src must lie inside the current upload buffer; may be called several times before the flip
  HIP_CHECK(hipMemcpyAsync(dev_dst, host_src, bytes, hipMemcpyHostToDevice, s_));
}

// ============================================================ timing
void Engine::mark(int cat) {
  if (!tnow_) return;
  if (tcat_.size() >= tev_.size()) {
    hipEvent_t e;
    HIP_CHECK(hipEventCreate(&e));
    tev_.push_back(e);
  }
  HIP_CHECK(hipEventRecord(tev_[tcat_.size()], s_));
  tcat_.push_back(cat);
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
  k::hc_up_mix(dd_, kLdDD, w.up, n_, kWidth, mixed_, kHidden, inj, M, s_, hcact_);
}

void Engine::gdn(int L, int M) {
  const LayerW& w = L_[L];
  const int gi = gdn_index(L);
  // verify forward: the input rows are kept per layer (accept() replays them) and the states go out of place
  float* P = vmode_ ? Pv_ + size_t(gi) * kMaxVerify * kLdGdn : P_;
  const size_t co = size_t(gi) * kGdnQkv * 3, so = size_t(gi) * kGdnVH * kGdnDK * kGdnDV;
  k::Gemv g;
  g.K = kHidden;
  g.X = mixed_;
  g.ldx = kHidden;
  g.add(w.qkv, P, kGdnQkv, kLdGdn);
  g.add(w.z, P + kGdnQkv, kGdnZ, kLdGdn);
  g.add(w.b, P + kGdnQkv + kGdnZ, kGdnVH, kLdGdn);
  g.add(w.a, P + kGdnQkv + kGdnZ + kGdnVH, kGdnVH, kLdGdn);
  k::gemv(g, M, s_);
  k::gdn_conv(P, kLdGdn, conv_ + co, w.conv, C_, M, s_, vmode_ ? conv_alt_ + co : nullptr);
  k::gdn_recurrent(C_, P, kLdGdn, S_ + so, w.A_log, w.dt_bias, w.gnorm, Y_, M, s_, vmode_ ? S_alt_ + so : nullptr);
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
    if (cfg_.host_direct) {
      k::idx_select(scores_, ld_scores_, p0 + r0, rn, sel_hd_ + size_t(r0) * kIdxTopBlocks, s_);
    } else {
      k::idx_select(scores_, ld_scores_, p0 + r0, rn, sel_ + size_t(r0) * kIdxTopBlocks, s_);
      HIP_CHECK(hipMemcpyAsync(sel_host_ + size_t(r0) * kIdxTopBlocks, sel_ + size_t(r0) * kIdxTopBlocks,
                               size_t(rn) * kIdxTopBlocks * 4, hipMemcpyDeviceToHost, s_));
    }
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
    const k::AttnRow* rows_dev = arows_;
    const int* lists_dev = lists_;
    if (cfg_.host_direct) {  // the kernel reads the pinned rows/lists; the fence follows the kernel
      rows_dev = reinterpret_cast<const k::AttnRow*>(up_[up_i_].dev);
      lists_dev = reinterpret_cast<const int*>(up_[up_i_].dev + size_t(attn_rows_) * sizeof(k::AttnRow));
    } else {
      upload_end(rows, arows_, size_t(n) * sizeof(k::AttnRow));
      upload_end(lists, lists_, size_t(n) * kIdxTopBlocks * 4);
      HIP_CHECK(hipEventRecord(up_[up_i_].ev, s_));
    }
    k::qsa_attention(q_ + size_t(s) * kQH * kHd, gate_ + size_t(s) * kQH * kHd, kv_->staging(), rows_dev, lists_dev,
                     kIdxTopBlocks, n, max_keys, asc_, attn_ + size_t(s) * kQH * kHd, s_);
    if (cfg_.host_direct) up_[up_i_].sig = sig_.emit(s_);
    up_[up_i_].used = true;
    up_i_ ^= 1;
    s += n;
  }
}

void Engine::set_multimodal(const std::vector<int>& map, const std::vector<float>& rows, const std::vector<int>& pos3,
                            int delta) {
  if (kv_->n_total() != 0) fail("set_multimodal: before the prompt only");
  if (rows.size() % kHidden || map.empty() || pos3.size() % 3) fail("set_multimodal: bad shapes");
  for (int r : map)
    if (r >= int(rows.size() / kHidden)) fail("set_multimodal: map row out of range");
  HIP_CHECK(hipMalloc(&mm_map_, map.size() * 4));
  HIP_CHECK(hipMalloc(&mm_rows_, std::max<size_t>(rows.size(), 1) * 4));
  HIP_CHECK(hipMalloc(&mm_pos_, std::max<size_t>(pos3.size(), 3) * 4));
  HIP_CHECK(hipMemcpy(mm_map_, map.data(), map.size() * 4, hipMemcpyHostToDevice));
  if (!rows.empty()) HIP_CHECK(hipMemcpy(mm_rows_, rows.data(), rows.size() * 4, hipMemcpyHostToDevice));
  if (!pos3.empty()) HIP_CHECK(hipMemcpy(mm_pos_, pos3.data(), pos3.size() * 4, hipMemcpyHostToDevice));
  mm_map_n_ = int(map.size());
  mm_pos_n_ = int(pos3.size() / 3);
  mm_delta_ = delta;
}

void Engine::qsa(int L, int p0, int M) {
  const LayerW& w = L_[L];
  const int qi = qsa_index(L);
  k::QsaFrontier fr = kv_->frontier(qi);
  if (mm_pos_) {
    fr.rpos = mm_pos_;
    fr.rpos_n = mm_pos_n_;
    fr.rpos_delta = mm_delta_;
  }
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

void Engine::moe_launch(const k::MoeItem* items_dev, const k::MoeItem* items_host, int n, int M,
                        const int* members_dev) {
  (void)M;
  if (n <= 0) return;
  int maxc = 0;
  for (int i = 0; i < n; ++i) maxc = std::max(maxc, items_host[i].count);
  k::moe_gateup(items_dev, n, members_dev, maxc, mixed_, kHidden, H_, s_);
  k::moe_down(items_dev, n, members_dev, maxc, H_, Ye_, s_);
}

// MoE of layer L. Router (+ predicted router of L+1) -> one host sync for the ids while the GPU runs the
// shared expert -> per batch of <= slots distinct experts: acquire (hits pinned, misses copied on the copy
// stream), launch the resident experts first, then the missing ones in groups after their copy events ->
// prefetch L+1's predicted experts -> combine in the fixed id order. Each (row, expert) output is written
// by exactly one launch with the same per-row arithmetic, so the result does not depend on hits, misses,
// grouping, batching or timing.
void Engine::moe(int L, int p0, int M) {
  const LayerW& w = L_[L];
  const bool pred = (cfg_.prefetch == 1 || (cfg_.prefetch == 2 && M > kMaxLogitRows)) && L + 1 < kLayers;
  k::Gemv g;
  g.K = kHidden;
  g.X = mixed_;
  g.ldx = kHidden;
  g.add(w.router, Rt_, kExperts, kLdRt);
  g.add(w.sh_gate, Rt_ + kExperts, kSharedInter, kLdRt);
  g.add(w.sh_up, Rt_ + kExperts + kSharedInter, kSharedInter, kLdRt);
  g.add(w.sh_gw, Rt_ + kExperts + 2 * kSharedInter, 1, kLdRt);
  if (pred) g.add(L_[L + 1].router, Rp_, kExperts, kExperts);
  k::gemv(g, M, s_);
  if (cfg_.host_direct) {  // ids written straight into pinned host memory (read after ev_router_)
    k::router_topk(Rt_, kLdRt, M, rec_ ? ids_hd_ : ids_, wd_, sid_hd_, swd_, s_);
    if (pred) k::router_topk(Rp_, kExperts, M, pids_, pw_, psid_hd_, pswd_, s_);
  } else {
    k::router_topk(Rt_, kLdRt, M, ids_, wd_, sid_, swd_, s_);
    if (pred) k::router_topk(Rp_, kExperts, M, pids_, pw_, psid_, pswd_, s_);
    HIP_CHECK(hipMemcpyAsync(sid_host_, sid_, size_t(M) * kTopK * 4, hipMemcpyDeviceToHost, s_));
    if (rec_) HIP_CHECK(hipMemcpyAsync(ids_host_, ids_, size_t(M) * kTopK * 4, hipMemcpyDeviceToHost, s_));
    if (pred) HIP_CHECK(hipMemcpyAsync(psid_host_, psid_, size_t(M) * kTopK * 4, hipMemcpyDeviceToHost, s_));
  }
  uint64_t router_sig = 0;
  if (cfg_.host_direct) router_sig = sig_.emit(s_);
  else HIP_CHECK(hipEventRecord(ev_router_, s_));
  const uint64_t done_epoch = cache_->last_ended_epoch();  // every batch ended so far precedes ev_router_
  mark(T_ROUTER);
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
  mark(T_SHARED);
  {
    const double t0 = now_s();
    if (cfg_.host_direct) sig_.wait(router_sig);
    else HIP_CHECK(hipEventSynchronize(ev_router_));
    st_.moe_wait_s += now_s() - t0;
  }
  const double th = now_s();
  cache_->set_compute_done(done_epoch);
  cache_->set_phase(M > kMaxLogitRows ? 1 : 0);
  // unique experts (ascending id) and their (row, slot) members, members in row order inside each expert
  int cnt[kExperts] = {0};
  for (int i = 0; i < M * kTopK; ++i) {
    const int e = sid_host_[i];
    if (e < 0 || e >= kExperts) fail("router produced an invalid expert id");
    cnt[e]++;
  }
  int uniq[kExperts], first[kExperts], fill_[kExperts], nu = 0, off = 0;
  for (int e = 0; e < kExperts; ++e) {
    if (!cnt[e]) continue;
    uniq[nu++] = e;
    first[e] = off;
    fill_[e] = 0;
    off += cnt[e];
  }
  const int cap = cache_->slots();
  struct Pend {
    k::MoeItem it;
    uint64_t seq;
  };
  std::vector<Pend> pend;
  for (int b0 = 0; b0 < nu; b0 += cap) {  // sub-batches when a layer needs more distinct experts than slots
    const int b1 = std::min(nu, b0 + cap);
    uint8_t* ub = upload_begin();
    auto* items = reinterpret_cast<k::MoeItem*>(ub);
    int* members = reinterpret_cast<int*>(ub + size_t(kExperts) * sizeof(k::MoeItem));
    if (b0 == 0)
      for (int i = 0; i < M * kTopK; ++i) {
        const int e = sid_host_[i];
        members[first[e] + fill_[e]++] = i;
      }
    else
      std::memcpy(members, reinterpret_cast<int*>(up_[up_i_ ^ 1].host + size_t(kExperts) * sizeof(k::MoeItem)),
                  size_t(M) * kTopK * 4);
    int nready = 0;
    pend.clear();
    for (int u = b0; u < b1; ++u) {
      const int e = uniq[u];
      const ExpertCache::Ref r = cache_->acquire(L, e, cnt[e]);
      const k::MoeItem it{r.rec, first[e], cnt[e]};
      if (r.seq == 0 || cache_->copy_done(r.seq)) items[nready++] = it;
      else pend.push_back(Pend{it, r.seq});
    }
    std::stable_sort(pend.begin(), pend.end(), [](const Pend& x, const Pend& y) { return x.seq < y.seq; });
    for (size_t i = 0; i < pend.size(); ++i) items[nready + int(i)] = pend[i].it;
    const int n = nready + int(pend.size());
    const k::MoeItem* items_dev = items_;
    const int* members_dev = members_;
    const int ub_i = up_i_;
    if (cfg_.host_direct) {  // the expert kernels read the pinned items/members; the fence follows them
      items_dev = reinterpret_cast<const k::MoeItem*>(up_[ub_i].dev);
      members_dev = reinterpret_cast<const int*>(up_[ub_i].dev + size_t(kExperts) * sizeof(k::MoeItem));
    } else {
      upload_end(items, items_, size_t(n) * sizeof(k::MoeItem));
      upload_end(members, members_, size_t(M) * kTopK * 4);
      HIP_CHECK(hipEventRecord(up_[ub_i].ev, s_));
    }
    mark(T_MOE_SYNC);
    if (nready) {
      moe_launch(items_dev, items, nready, M, members_dev);
      mark(T_EXP_HIT);
    }
    for (int g0 = nready; g0 < n; g0 += cfg_.miss_group) {
      const int g1 = std::min(n, g0 + cfg_.miss_group);
      cache_->wait_copy(pend[size_t(g1 - 1 - nready)].seq, s_);  // copies complete in order
      mark(T_DMA_WAIT);
      moe_launch(items_dev + g0, items + g0, g1 - g0, M, members_dev);
      mark(T_EXP_MISS);
    }
    up_[ub_i].used = true;
    up_i_ ^= 1;
    // host_direct: the batch-end signal follows the expert kernels, so it also fences this upload buffer
    const uint64_t bsig = cache_->batch_end();
    if (cfg_.host_direct) up_[ub_i].sig = bsig;
  }
  if (pred) {  // next-layer prefetch: predicted experts of L+1 (union over the rows), ascending id
    bool want[kExperts] = {false};
    for (int i = 0; i < M * kTopK; ++i) {
      const int e = psid_host_[i];
      if (e >= 0 && e < kExperts) want[e] = true;
    }
    for (int e = 0; e < kExperts; ++e)
      if (want[e]) cache_->prefetch(L + 1, e);
  }
  st_.expert_upload_s += now_s() - th;
  k::moe_combine(Ye_, swd_, shared_, Rt_ + kExperts + 2 * kSharedInter, kLdRt, out_, M, s_);
  mark(T_COMBINE);
  if (rec_)
    for (int m = 0; m < M; ++m)
      std::memcpy(dec_[dec_.size() - size_t(M) + size_t(m)].experts[L], ids_host_ + size_t(m) * kTopK, kTopK * 4);
  (void)p0;
}

void Engine::ple(int p0, int M) {
  {
    const double t0 = now_s();
    if (cfg_.ple_prefetch) {
      ple_->wait();  // reads were submitted before layer 0
      st_.ple_wait_s += now_s() - t0;
      st_.ple_wait_phase_s[M > 8 ? 1 : 0] += now_s() - t0;
    } else {
      for (int m = 0; m < M; ++m) hash_->ids(hist_, p0 + m, ple_ids_.data() + size_t(m) * kPleHeads);
      ple_->read_rows(ple_ids_.data(), M * kPleHeads, ple_raw_host_);
      st_.ple_read_s += now_s() - t0;
      st_.ple_wait_s += now_s() - t0;
      st_.ple_wait_phase_s[M > 8 ? 1 : 0] += now_s() - t0;
    }
  }
  if (cfg_.host_direct) {
    k::ple_decode(ple_raw_hd_, ple_scale_, emb_, M, s_);
  } else {
    HIP_CHECK(hipMemcpyAsync(ple_raw_dev_, ple_raw_host_, size_t(M) * kPleHeads * kPleRowBytes,
                             hipMemcpyHostToDevice, s_));
    k::ple_decode(ple_raw_dev_, ple_scale_, emb_, M, s_);
  }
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
  k::ple_conv_add(gvn_, ple_state_, plew_.conv, gv_, x_, M, s_, vmode_ ? ple_alt_ : nullptr);
}

// ============================================================ forward
const float* Engine::forward(const int* toks, int M, int nlogits, float* resid) {
  if (M < 1 || M > R_) fail("forward: M outside [1, max_rows]");
  if (nlogits < 0 || nlogits > std::min(M, kMaxLogitRows)) fail("forward: nlogits outside [0, min(M, 8)]");
  if (resid && M > kMaxLogitRows) fail("forward: residual capture needs M <= 8");
  for (int m = 0; m < M; ++m)
    if (toks[m] < 0 || toks[m] >= kVocab) fail("token id out of range");
  const int p0 = kv_->n_total();
  if (verify_on_ && !cfg_.spec) fail("forward: verify mode needs EngineConfig::spec");
  if (vlast_) fail("forward: the previous verify forward was not accepted (Engine::accept)");
  if (taps_on_ && !cfg_.spec && M > kMaxLogitRows) fail("forward: taps of more than 8 rows need EngineConfig::spec");
  vmode_ = verify_on_ && M <= kMaxVerify;
  vp0_ = p0;
  vM_ = M;
  kv_->append(M);
  hist_.insert(hist_.end(), toks, toks + M);
  ++st_.forwards;
  st_.rows += uint64_t(M);
  tphase_ = M > kMaxLogitRows ? 1 : 0;
  st_.rows_phase[tphase_] += uint64_t(M);
  st_.forwards_phase[tphase_]++;
  R_cur_ = M;
  if (rec_) {
    for (int m = 0; m < M; ++m) {
      PosDecisions d;
      d.pos = p0 + m;
      d.token = toks[m];
      dec_.push_back(std::move(d));
    }
  }
  // PLE rows depend on token ids only: issue the reads now, reap them before layer 1
  if (cfg_.ple_prefetch) {
    const double t0 = now_s();
    for (int m = 0; m < M; ++m) hash_->ids(hist_, p0 + m, ple_ids_.data() + size_t(m) * kPleHeads);
    ple_->submit(ple_ids_.data(), M * kPleHeads, ple_raw_host_);
    st_.ple_read_s += now_s() - t0;
  }
  tcat_.clear();
  tnow_ = cfg_.timing &&
          (tphase_ == 1 || (st_.forwards_phase[0] - 1) % uint64_t(std::max(1, cfg_.timing_sample)) == 0);
  if (tnow_) {
    st_.timed_rows[tphase_] += uint64_t(M);
    st_.timed_forwards[tphase_]++;
  }
  mark(-1);
  for (int i = 0; i < kNumQsa; ++i) dev_sel_pending_[i] = false;
  for (int m = 0; m < M; ++m)
    std::memcpy(embed_rows_host_ + size_t(m) * kHidden, embed_host_ + size_t(toks[m]) * kHidden, kHidden * 2);
  if (cfg_.host_direct) {
    k::embed_rows(embed_rows_hd_, x_, M, s_);
  } else {
    HIP_CHECK(hipMemcpyAsync(embed_rows_dev_, embed_rows_host_, size_t(M) * kHidden * 2, hipMemcpyHostToDevice, s_));
    k::embed_rows(embed_rows_dev_, x_, M, s_);
  }
  if (mm_map_) k::inject_rows(mm_map_, mm_map_n_, mm_rows_, p0, x_, M, s_);
  mark(T_EMBED);
  // pending residual update: x += out * inj (fused into the next grouped norm)
  const float* pend_inj = nullptr;
  auto capture = [&](int L) {
    if (resid)
      HIP_CHECK(hipMemcpy2DAsync(resid_host_ + size_t(L) * kWidth, size_t(kLayers) * kWidth * 4, x_, kWidth * 4,
                                 kWidth * 4, M, hipMemcpyDeviceToHost, s_));
    if (taps_on_)
      for (int t = 0; t < kNumTaps; ++t)
        if (kTapLayers[t] == L) k::tap_mean(x_, kWidth, taps_dev_ + size_t(t) * kHidden, kTapWidth, M, s_);
  };
  for (int L = 0; L < kLayers; ++L) {
    if (L == kPleLayer) {
      // finish layer 0 (x += out * inj), then PLE adds to the residual before layer 1's attention HC
      k::add_norm(x_, kWidth, out_, kHidden, pend_inj, kHc, L_[L].ahc.norm, n_, kWidth, kHc, true, M, s_);
      capture(L - 1);
      mark(T_HC);
      ple(p0, M);
      mark(T_PLE);
      k::add_norm(x_, kWidth, nullptr, 0, nullptr, 0, L_[L].ahc.norm, n_, kWidth, kHc, true, M, s_);
    } else {
      k::add_norm(x_, kWidth, pend_inj ? out_ : nullptr, kHidden, pend_inj, kHc, L_[L].ahc.norm, n_, kWidth, kHc,
                  true, M, s_);
      if (L > 0) capture(L - 1);
    }
    hc(L_[L].ahc, M, inj_a_);
    mark(T_HC);
    if (is_qsa(L)) {
      qsa(L, p0, M);
      mark(T_QSA);
    } else {
      gdn(L, M);
      mark(T_GDN);
    }
    k::add_norm(x_, kWidth, out_, kHidden, inj_a_, kHc, L_[L].mhc.norm, n_, kWidth, kHc, true, M, s_);
    hc(L_[L].mhc, M, inj_m_);
    mark(T_HC);
    moe(L, p0, M);
    pend_inj = inj_m_;
  }
  k::add_norm(x_, kWidth, out_, kHidden, pend_inj, kHc, mixer_.norm, n_, kWidth, kHc, true, M, s_);
  capture(kLayers - 1);
  mark(T_HC);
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
    mark(T_LMHEAD);
  }
  HIP_CHECK(hipStreamSynchronize(s_));
  HIP_CHECK(hipGetLastError());
  if (tnow_) {
    for (size_t i = 1; i < tcat_.size(); ++i) {
      float ms = 0.f;
      HIP_CHECK(hipEventElapsedTime(&ms, tev_[i - 1], tev_[i]));
      if (tcat_[i] >= 0) st_.gpu_ms[tphase_][tcat_[i]] += ms;
    }
  }
  {
    const ExpertCacheStats& cs = cache_->stats();
    st_.expert_hits = cs.hits[0] + cs.hits[1];
    st_.expert_misses = cs.misses[0] + cs.misses[1];
  }
  if (rec_) {
    for (int qi = 0; qi < kNumQsa; ++qi)
      if (dev_sel_pending_[qi])
        dec_.back().sel[qi].assign(dec_sel_host_ + size_t(qi) * kIdxTopBlocks,
                                   dec_sel_host_ + size_t(qi + 1) * kIdxTopBlocks);
  }
  if (resid) std::memcpy(resid, resid_host_, size_t(M) * kLayers * kWidth * 4);
  vlast_ = vmode_;
  vmode_ = false;
  return logits_host_;
}

void Engine::copy_taps(float* host, int M) const {
  HIP_CHECK(hipMemcpy(host, taps_dev_, size_t(M) * kTapWidth * 4, hipMemcpyDeviceToHost));
}

void Engine::accept(int a) {
  if (!vlast_) fail("accept: the last forward was not a verify forward");
  const int M = vM_, p0 = vp0_;
  if (a < 1 || a > M) fail("accept: rows to keep outside [1, M]");
  if (a < M) {
    // replay the first a rows from the pre-verify states (same kernels, M = a): the states after row a-1
    for (int L = 0; L < kLayers; ++L) {
      if (is_qsa(L)) continue;
      const LayerW& w = L_[L];
      const int gi = gdn_index(L);
      const float* P = Pv_ + size_t(gi) * kMaxVerify * kLdGdn;
      const size_t co = size_t(gi) * kGdnQkv * 3, so = size_t(gi) * kGdnVH * kGdnDK * kGdnDV;
      k::gdn_conv(P, kLdGdn, conv_ + co, w.conv, C_, a, s_, conv_alt_ + co);
      k::gdn_recurrent(C_, P, kLdGdn, S_ + so, w.A_log, w.dt_bias, w.gnorm, Y_, a, s_, S_alt_ + so);
    }
    k::ple_state_roll(ple_state_, gvn_, ple_alt_, a, s_);
  }
  std::swap(S_, S_alt_);
  std::swap(conv_, conv_alt_);
  std::swap(ple_state_, ple_alt_);
  vlast_ = false;
  rollback_to(p0 + a);
  commit(p0 + a);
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

// ============================================================ Phase 5: prefix bank
size_t Engine::state_bytes() {
  return (size_t(kNumGdn) * kGdnVH * kGdnDK * kGdnDV + size_t(kNumGdn) * kGdnQkv * 3 + size_t(kPleState) * kWidth) * 4;
}

void Engine::export_states(uint8_t* host) {
  if (vlast_) fail("export_states: a verify forward is pending");
  HIP_CHECK(hipStreamSynchronize(s_));
  const size_t bs = size_t(kNumGdn) * kGdnVH * kGdnDK * kGdnDV * 4, bc = size_t(kNumGdn) * kGdnQkv * 3 * 4,
               bp = size_t(kPleState) * kWidth * 4;
  HIP_CHECK(hipMemcpy(host, S_, bs, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(host + bs, conv_, bc, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(host + bs + bc, ple_state_, bp, hipMemcpyDeviceToHost));
}

void Engine::import_states(const uint8_t* host) {
  if (n_total() != 0 || vlast_) fail("import_states: the engine is not empty (fresh or reset())");
  HIP_CHECK(hipStreamSynchronize(s_));
  const size_t bs = size_t(kNumGdn) * kGdnVH * kGdnDK * kGdnDV * 4, bc = size_t(kNumGdn) * kGdnQkv * 3 * 4,
               bp = size_t(kPleState) * kWidth * 4;
  HIP_CHECK(hipMemcpy(S_, host, bs, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(conv_, host + bs, bc, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(ple_state_, host + bs + bc, bp, hipMemcpyHostToDevice));
}

void Engine::import_finish(const int* toks, int n) {
  if (n_total() != 0 || vlast_) fail("import_finish: the engine is not empty (fresh or reset())");
  for (int i = 0; i < n; ++i)
    if (toks[i] < 0 || toks[i] >= kVocab) fail("import_finish: token id out of range");
  kv_->import_finish(n);
  hist_.assign(toks, toks + n);
}

// ============================================================ Phase 6: serve-mode checkpoints / rewind / reset
void Engine::states_out(uint8_t* dst) {
  if (vlast_) fail("states_out: a verify forward is pending");
  if (n_total() != n_commit()) fail("states_out: uncommitted tokens present");
  const size_t bs = size_t(kNumGdn) * kGdnVH * kGdnDK * kGdnDV * 4, bc = size_t(kNumGdn) * kGdnQkv * 3 * 4,
               bp = size_t(kPleState) * kWidth * 4;
  k::copy_bytes(dst, S_, bs, s_);
  k::copy_bytes(dst + bs, conv_, bc, s_);
  k::copy_bytes(dst + bs + bc, ple_state_, bp, s_);
  kv_->tail_out(dst + state_bytes(), n_commit());
  HIP_CHECK(hipStreamSynchronize(s_));
}

void Engine::rewind(int n, const uint8_t* src) {
  if (vlast_) fail("rewind: a verify forward is pending");
  if (n < 0 || n > n_commit() || n_total() != n_commit()) fail("rewind: position outside [0, committed]");
  const size_t bs = size_t(kNumGdn) * kGdnVH * kGdnDK * kGdnDV * 4, bc = size_t(kNumGdn) * kGdnQkv * 3 * 4,
               bp = size_t(kPleState) * kWidth * 4;
  kv_->truncate(n);
  kv_->tail_in(src + state_bytes(), n);
  k::copy_bytes(S_, src, bs, s_);
  k::copy_bytes(conv_, src + bs, bc, s_);
  k::copy_bytes(ple_state_, src + bs + bc, bp, s_);
  kv_->set_length(n);  // synchronises
  hist_.resize(size_t(n));
  if (rec_)
    while (!dec_.empty() && dec_.back().pos >= n) dec_.pop_back();
}

void Engine::reset() {
  if (vlast_) fail("reset: a verify forward is pending");
  if (n_total() != n_commit()) rollback_to(n_commit());
  kv_->truncate(0);
  HIP_CHECK(hipMemsetAsync(S_, 0, size_t(kNumGdn) * kGdnVH * kGdnDK * kGdnDV * 4, s_));
  HIP_CHECK(hipMemsetAsync(conv_, 0, size_t(kNumGdn) * kGdnQkv * 3 * 4, s_));
  HIP_CHECK(hipMemsetAsync(ple_state_, 0, size_t(kPleState) * kWidth * 4, s_));
  HIP_CHECK(hipStreamSynchronize(s_));
  hist_.clear();
  dec_.clear();
  clear_multimodal();
}

void Engine::clear_multimodal() {
  HIP_CHECK(hipStreamSynchronize(s_));
  for (void* p : {(void*)mm_map_, (void*)mm_pos_, (void*)mm_rows_})
    if (p) HIP_CHECK(hipFree(p));
  mm_map_ = mm_pos_ = nullptr;
  mm_rows_ = nullptr;
  mm_map_n_ = mm_pos_n_ = mm_delta_ = 0;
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
