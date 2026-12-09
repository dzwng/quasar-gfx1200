#include "expert_pack.hpp"

namespace qsr {

void pack_expert(const ShardSet& st, int layer, int e, uint8_t* dst) {
  const std::string b = LM("layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(e) + ".");
  std::memset(dst, 0, ExpertRecord::kHeader);
  const uint32_t hdr[4] = {ExpertRecord::kMagic, uint32_t(layer), uint32_t(e), 0u};
  std::memcpy(dst, hdr, sizeof(hdr));
  const char* proj[3] = {"gate_proj", "up_proj", "down_proj"};
  for (int i = 0; i < 3; ++i) {
    float s2 = st.f32_scalar(b + proj[i] + ".weight_scale_2");
    float in = st.f32_scalar(b + proj[i] + ".input_scale");
    std::memcpy(dst + ExpertRecord::kOffS2 + 4 * i, &s2, 4);
    std::memcpy(dst + ExpertRecord::kOffIn + 4 * i, &in, 4);
  }
  std::memcpy(dst + ExpertRecord::kGateW, st.u8(b + "gate_proj.weight", {kInter, kHidden / 2}), ExpertRecord::kWBytes);
  std::memcpy(dst + ExpertRecord::kUpW, st.u8(b + "up_proj.weight", {kInter, kHidden / 2}), ExpertRecord::kWBytes);
  std::memcpy(dst + ExpertRecord::kDownW, st.u8(b + "down_proj.weight", {kHidden, kInter / 2}), ExpertRecord::kWBytes);
  std::memcpy(dst + ExpertRecord::kGateS, st.f8(b + "gate_proj.weight_scale", {kInter, kHidden / 16}),
              ExpertRecord::kSBytes);
  std::memcpy(dst + ExpertRecord::kUpS, st.f8(b + "up_proj.weight_scale", {kInter, kHidden / 16}), ExpertRecord::kSBytes);
  std::memcpy(dst + ExpertRecord::kDownS, st.f8(b + "down_proj.weight_scale", {kHidden, kInter / 16}),
              ExpertRecord::kSBytes);
}

}  // namespace qsr
