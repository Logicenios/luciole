#include "imaging/archive_thumbnail.h"

#include <algorithm>
#include <archive.h>
#include <archive_entry.h>
#include <array>
#include <cctype>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

  constexpr std::size_t kMaxEntries = 8192U;
  constexpr std::size_t kMaxExtractedBytes = 16U * 1024U * 1024U;

  struct ArchiveDeleter {
    void operator()(struct archive* handle) const {
      if (handle != nullptr) {
        (void)archive_read_free(handle);
      }
    }
  };

  std::string normalizePath(std::string_view raw) {
    while (raw.starts_with("./") || raw.starts_with('/')) {
      raw.remove_prefix(raw.starts_with("./") ? 2U : 1U);
    }
    std::string lower;
    lower.reserve(raw.size());
    for (const char ch : raw) {
      const char normalized = ch == '\\' ? '/' : ch;
      lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(normalized))));
    }
    return lower;
  }

  std::optional<std::size_t> candidateRank(std::string_view lowerPath, std::string_view mime, int targetSide) {
    if (mime == "application/x-krita") {
      const std::array<std::string_view, 2> order = targetSide <= 256
          ? std::array<std::string_view, 2>{"preview.png", "mergedimage.png"}
          : std::array<std::string_view, 2>{"mergedimage.png", "preview.png"};
      for (std::size_t i = 0U; i < order.size(); ++i) {
        if (lowerPath == order[i]) {
          return i;
        }
      }
      return std::nullopt;
    }
    if (mime == "image/openraster") {
      constexpr std::array<std::string_view, 2> kOrder{"thumbnails/thumbnail.png", "mergedimage.png"};
      for (std::size_t i = 0U; i < kOrder.size(); ++i) {
        if (lowerPath == kOrder[i]) {
          return i;
        }
      }
      return std::nullopt;
    }
    if (mime == "application/x-freecad" || mime == "application/x-extension-fcstd") {
      if (lowerPath == "thumbnails/thumbnail.png") {
        return 0U;
      }
      return std::nullopt;
    }
    if (mime == "model/3mf") {
      constexpr std::array<std::string_view, 5> kOrder{
          "metadata/thumbnail.png",
          "auxiliaries/.thumbnails/thumbnail_3mf.png",
          "metadata/plate_1.png",
          "auxiliaries/.thumbnails/thumbnail_middle.png",
          "auxiliaries/.thumbnails/thumbnail_small.png",
      };
      for (std::size_t i = 0U; i < kOrder.size(); ++i) {
        if (lowerPath == kOrder[i]) {
          return i;
        }
      }
      const bool isImage = lowerPath.ends_with(".png") || lowerPath.ends_with(".jpg") || lowerPath.ends_with(".jpeg");
      const bool inThumbDir = lowerPath.starts_with("metadata/")
          || lowerPath.starts_with("thumbnails/")
          || lowerPath.starts_with("auxiliaries/.thumbnails/");
      if (isImage && inThumbDir) {
        return kOrder.size();
      }
    }
    return std::nullopt;
  }

  std::string_view mimeFromPath(std::string_view lowerPath) {
    if (lowerPath.ends_with(".jpg") || lowerPath.ends_with(".jpeg")) {
      return "image/jpeg";
    }
    return "image/png";
  }

  std::optional<std::vector<std::uint8_t>> readEntryBytes(struct archive* handle, struct archive_entry* entry) {
    if (archive_entry_size_is_set(entry) != 0) {
      const auto declared = archive_entry_size(entry);
      if (declared <= 0 || static_cast<std::uint64_t>(declared) > kMaxExtractedBytes) {
        return std::nullopt;
      }
    }
    std::vector<std::uint8_t> output;
    std::array<std::uint8_t, 16384> chunk{};
    while (true) {
      const auto count = archive_read_data(handle, chunk.data(), chunk.size());
      if (count < 0) {
        return std::nullopt;
      }
      if (count == 0) {
        break;
      }
      const auto bytesRead = static_cast<std::size_t>(count);
      if (bytesRead > kMaxExtractedBytes - output.size()) {
        return std::nullopt;
      }
      output.insert(output.end(), chunk.begin(), chunk.begin() + count);
    }
    if (output.empty()) {
      return std::nullopt;
    }
    return output;
  }

} // namespace

bool luciole::hasArchiveThumbnailMime(std::string_view mime) {
  return mime == "application/x-krita"
      || mime == "image/openraster"
      || mime == "model/3mf"
      || mime == "application/x-freecad"
      || mime == "application/x-extension-fcstd";
}

std::expected<luciole::ArchiveThumbnail, std::string>
luciole::extractArchiveThumbnail(std::span<const std::uint8_t> archiveBytes, std::string_view mime, int targetSide) {
  if (archiveBytes.empty() || !hasArchiveThumbnailMime(mime)) {
    return std::unexpected("unsupported archive thumbnail format");
  }
  const std::unique_ptr<struct archive, ArchiveDeleter> handle(archive_read_new());
  if (!handle) {
    return std::unexpected("cannot initialize archive reader");
  }
  if (archive_read_support_format_zip_seekable(handle.get()) != ARCHIVE_OK
      || archive_read_support_filter_none(handle.get()) != ARCHIVE_OK
      || archive_read_open_memory(handle.get(), archiveBytes.data(), archiveBytes.size()) != ARCHIVE_OK) {
    return std::unexpected("not a readable zip archive");
  }

  auto bestRank = std::numeric_limits<std::size_t>::max();
  std::optional<ArchiveThumbnail> best;

  struct archive_entry* entry = nullptr;
  for (std::size_t seen = 0U; seen < kMaxEntries; ++seen) {
    const int status = archive_read_next_header(handle.get(), &entry);
    if (status == ARCHIVE_EOF) {
      break;
    }
    if (status != ARCHIVE_OK && status != ARCHIVE_WARN) {
      break;
    }
    if (archive_entry_filetype(entry) != AE_IFREG) {
      continue;
    }
    const char* rawName = archive_entry_pathname(entry);
    if (rawName == nullptr) {
      continue;
    }
    const auto lower = normalizePath(rawName);
    const auto rank = candidateRank(lower, mime, targetSide);
    if (!rank || *rank >= bestRank) {
      continue;
    }
    if (auto data = readEntryBytes(handle.get(), entry)) {
      bestRank = *rank;
      best = ArchiveThumbnail{.bytes = std::move(*data), .mime = std::string(mimeFromPath(lower))};
      if (bestRank == 0U) {
        break;
      }
    }
  }
  if (!best) {
    return std::unexpected("no embedded thumbnail in archive");
  }
  return std::move(*best);
}
