#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace luciole {

  struct ArchiveThumbnail {
    std::vector<std::uint8_t> bytes;
    std::string mime;
  };

  bool hasArchiveThumbnailMime(std::string_view mime);

  // Extracts an embedded thumbnail image from ZIP-based document formats
  // (Krita KRA, OpenRaster ORA, 3MF, and FreeCAD FCStd).
  [[nodiscard]] std::expected<ArchiveThumbnail, std::string>
  extractArchiveThumbnail(std::span<const std::uint8_t> archiveBytes, std::string_view mime, int targetSide);

} // namespace luciole
