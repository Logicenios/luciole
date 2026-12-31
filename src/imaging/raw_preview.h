#pragma once

#include "render/core/image_orientation.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace luciole {

  struct RawPreview {
    std::span<const std::uint8_t> jpeg;
    ImageOrientation orientation = ImageOrientation::Normal;
  };

  bool isRawImageMime(std::string_view mime);

  // Locates the best embedded JPEG preview in a camera RAW file (TIFF-based
  // formats such as NEF/CR2/ARW/ORF/DNG/PEF/RW2/SRW, Canon CR3 ISO-BMFF, and
  // Fujifilm RAF). Returned span aliases the input buffer.
  std::optional<RawPreview> extractRawPreview(std::span<const std::uint8_t> bytes, int targetSide);

} // namespace luciole
