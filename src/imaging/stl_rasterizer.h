#pragma once

#include "render/core/image_decoder.h"

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>

namespace luciole {

  bool isStlMime(std::string_view mime);

  // Renders a binary or ASCII STL mesh into an anti-aliased RGBA image on an
  // opaque studio gradient backdrop using a bounded CPU Z-buffer rasterizer.
  [[nodiscard]] std::expected<LoadedImageFile, std::string> rasterizeStl(std::span<const std::uint8_t> bytes, int side);

} // namespace luciole
