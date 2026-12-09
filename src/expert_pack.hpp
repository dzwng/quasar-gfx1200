// One routed expert = ONE contiguous record, identical in the host arena and in a VRAM slot, so that a
// cache miss is a single copy. Bytes are the checkpoint's NVFP4 bits, copied verbatim (no requantisation).
//
//   offset      size      content
//   0           256       header: u32 magic 'QXP1', u32 layer, u32 expert, u32 reserved,
//                         f32 weight_scale_2 {gate, up, down}, f32 input_scale {gate, up, down} (loaded, ignored: W4A16)
//   256         524288    gate_proj.weight  U8 (512, 1024)   two E2M1 per byte (low nibble = even column)
//   524544      524288    up_proj.weight    U8 (512, 1024)
//   1048832     524288    down_proj.weight  U8 (2048, 256)
//   1573120     65536     gate_proj.weight_scale F8_E4M3 (512, 128)   one per 16 inputs
//   1638656     65536     up_proj.weight_scale   F8_E4M3 (512, 128)
//   1704192     65536     down_proj.weight_scale F8_E4M3 (2048, 32)
//   total       1769728 B = 1.6875 MiB of checkpoint payload + 256 B header (every array 256-B aligned)
#pragma once
#include <cstddef>
#include <cstdint>

#include "safetensors.hpp"

namespace qsr {

struct ExpertRecord {
  static constexpr uint32_t kMagic = 0x31505851u;  // "QXP1"
  static constexpr size_t kHeader = 256;
  static constexpr size_t kGateW = kHeader;
  static constexpr size_t kWBytes = size_t(kInter) * kHidden / 2;          // 524288 (gate/up/down alike)
  static constexpr size_t kUpW = kGateW + kWBytes;
  static constexpr size_t kDownW = kUpW + kWBytes;
  static constexpr size_t kSBytes = size_t(kInter) * kHidden / 16;         // 65536
  static constexpr size_t kGateS = kDownW + kWBytes;
  static constexpr size_t kUpS = kGateS + kSBytes;
  static constexpr size_t kDownS = kUpS + kSBytes;
  static constexpr size_t kBytes = kDownS + kSBytes;                        // 1769728
  static constexpr size_t kPayload = kBytes - kHeader;                      // 1769472 = 1.6875 MiB
  // header field offsets
  static constexpr size_t kOffS2 = 16;  // 3 x f32
  static constexpr size_t kOffIn = 28;  // 3 x f32
};
static_assert(ExpertRecord::kPayload == 1769472, "1.6875 MiB payload");
static_assert(ExpertRecord::kGateW % 256 == 0 && ExpertRecord::kGateS % 256 == 0 && ExpertRecord::kBytes % 256 == 0,
              "256-B alignment");

// Copy expert (layer, e) from the mmap'd checkpoint into dst[ExpertRecord::kBytes]. Validates dtype/shape.
void pack_expert(const ShardSet& st, int layer, int expert, uint8_t* dst);

}  // namespace qsr
