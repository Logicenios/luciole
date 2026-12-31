#include "imaging/raw_preview.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

  constexpr std::size_t kMinJpegBytes = 128U;
  constexpr std::size_t kMaxJpegBytes = 32U * 1024U * 1024U;
  constexpr std::size_t kMaxIfdCount = 16U;
  constexpr std::size_t kMaxIfdEntries = 256U;
  constexpr int kMaxRecursionDepth = 4;

  struct JpegCandidate {
    std::span<const std::uint8_t> bytes;
    int maxDimension = 0;
  };

  std::uint16_t readU16(std::span<const std::uint8_t> data, std::size_t offset, bool little) {
    if (offset + 2U > data.size()) {
      return 0U;
    }
    const auto a = static_cast<std::uint16_t>(data[offset]);
    const auto b = static_cast<std::uint16_t>(data[offset + 1U]);
    return little ? static_cast<std::uint16_t>((b << 8U) | a) : static_cast<std::uint16_t>((a << 8U) | b);
  }

  std::uint32_t readU32(std::span<const std::uint8_t> data, std::size_t offset, bool little) {
    if (offset + 4U > data.size()) {
      return 0U;
    }
    const auto b0 = static_cast<std::uint32_t>(data[offset]);
    const auto b1 = static_cast<std::uint32_t>(data[offset + 1U]);
    const auto b2 = static_cast<std::uint32_t>(data[offset + 2U]);
    const auto b3 = static_cast<std::uint32_t>(data[offset + 3U]);
    return little ? ((b3 << 24U) | (b2 << 16U) | (b1 << 8U) | b0) : ((b0 << 24U) | (b1 << 16U) | (b2 << 8U) | b3);
  }

  std::uint64_t readU64Be(std::span<const std::uint8_t> data, std::size_t offset) {
    if (offset + 8U > data.size()) {
      return 0U;
    }
    std::uint64_t value = 0U;
    for (std::size_t i = 0U; i < 8U; ++i) {
      value = (value << 8U) | data[offset + i];
    }
    return value;
  }

  bool isJpegHeader(std::span<const std::uint8_t> bytes) {
    return bytes.size() >= kMinJpegBytes && bytes[0] == 0xFFU && bytes[1] == 0xD8U && bytes[2] == 0xFFU;
  }

  // Reads the JPEG SOF segment to learn pixel dimensions without decoding.
  int jpegMaxDimension(std::span<const std::uint8_t> jpeg) {
    if (!isJpegHeader(jpeg)) {
      return 0;
    }
    const auto limit = std::min<std::size_t>(jpeg.size(), 128U * 1024U);
    std::size_t pos = 2U;
    while (pos + 4U <= limit) {
      if (jpeg[pos] != 0xFFU) {
        return 0;
      }
      while (pos < limit && jpeg[pos] == 0xFFU) {
        ++pos;
      }
      if (pos >= limit) {
        return 0;
      }
      const auto marker = jpeg[pos++];
      if (marker == 0xD9U || marker == 0xDAU) {
        return 0;
      }
      if (marker == 0x01U || (marker >= 0xD0U && marker <= 0xD8U)) {
        continue;
      }
      if (pos + 2U > limit) {
        return 0;
      }
      const auto length = static_cast<std::size_t>(readU16(jpeg, pos, false));
      if (length < 2U || pos + length > limit) {
        return 0;
      }
      const bool isSof = (marker >= 0xC0U && marker <= 0xCFU) && marker != 0xC4U && marker != 0xC8U && marker != 0xCCU;
      if (isSof && length >= 7U) {
        const auto height = static_cast<int>(readU16(jpeg, pos + 3U, false));
        const auto width = static_cast<int>(readU16(jpeg, pos + 5U, false));
        return std::max(width, height);
      }
      pos += length;
    }
    return 0;
  }

  void addCandidate(
      std::vector<JpegCandidate>& candidates, std::span<const std::uint8_t> base, std::size_t offset, std::size_t length
  ) {
    if (length < kMinJpegBytes || length > kMaxJpegBytes || offset > base.size() || length > base.size() - offset) {
      return;
    }
    const auto slice = base.subspan(offset, length);
    if (!isJpegHeader(slice)) {
      return;
    }
    candidates.push_back(JpegCandidate{.bytes = slice, .maxDimension = jpegMaxDimension(slice)});
  }

  std::optional<std::span<const std::uint8_t>>
  pickBestCandidate(const std::vector<JpegCandidate>& candidates, int targetSide) {
    if (candidates.empty()) {
      return std::nullopt;
    }
    const JpegCandidate* bestAdequate = nullptr;
    const JpegCandidate* largest = nullptr;
    for (const auto& candidate : candidates) {
      if (largest == nullptr
          || candidate.maxDimension > largest->maxDimension
          || (candidate.maxDimension == largest->maxDimension && candidate.bytes.size() > largest->bytes.size())) {
        largest = &candidate;
      }
      if (candidate.maxDimension >= targetSide
          && (bestAdequate == nullptr
              || candidate.maxDimension < bestAdequate->maxDimension
              || (candidate.maxDimension == bestAdequate->maxDimension
                  && candidate.bytes.size() < bestAdequate->bytes.size()))) {
        bestAdequate = &candidate;
      }
    }
    return bestAdequate != nullptr ? bestAdequate->bytes : largest->bytes;
  }

  struct TiffScanState {
    std::vector<JpegCandidate> candidates;
    ImageOrientation orientation = ImageOrientation::Normal;
    bool hasOrientation = false;
    std::unordered_set<std::size_t> visited;
  };

  void scanTiffIfd(
      std::span<const std::uint8_t> tiff, std::size_t baseOffset, bool little, std::size_t ifdOffset, int depth,
      TiffScanState& state
  );

  void scanNikonMakerNote(std::span<const std::uint8_t> maker, std::size_t makerBase, int depth, TiffScanState& state) {
    constexpr std::array<std::uint8_t, 10> kNikonPrefix{'N', 'i', 'k', 'o', 'n', 0x00U, 0x02U, 0x00U, 0x00U, 0x00U};
    if (maker.size() < 18U || !std::ranges::equal(kNikonPrefix, maker.first(kNikonPrefix.size()))) {
      return;
    }
    const auto inner = maker.subspan(10U);
    const bool little = inner[0] == 'I' && inner[1] == 'I';
    const bool big = inner[0] == 'M' && inner[1] == 'M';
    if ((!little && !big) || readU16(inner, 2U, little) != 42U) {
      return;
    }
    const auto firstIfd = static_cast<std::size_t>(readU32(inner, 4U, little));
    if (firstIfd + 2U > inner.size()) {
      return;
    }
    const auto count = static_cast<std::size_t>(readU16(inner, firstIfd, little));
    if (count > kMaxIfdEntries || firstIfd + 2U + count * 12U > inner.size()) {
      return;
    }
    for (std::size_t i = 0U; i < count; ++i) {
      const auto entry = firstIfd + 2U + i * 12U;
      if (readU16(inner, entry, little) == 0x0011U) {
        const auto previewIfd = static_cast<std::size_t>(readU32(inner, entry + 8U, little));
        scanTiffIfd(inner, makerBase + 10U, little, previewIfd, depth + 1, state);
      }
    }
  }

  void scanTiffIfd(
      std::span<const std::uint8_t> tiff, std::size_t baseOffset, bool little, std::size_t ifdOffset, int depth,
      TiffScanState& state
  ) {
    if (depth > kMaxRecursionDepth) {
      return;
    }
    std::size_t current = ifdOffset;
    for (std::size_t chain = 0U; chain < kMaxIfdCount && current != 0U; ++chain) {
      if (current + 2U > tiff.size() || !state.visited.insert(baseOffset + current).second) {
        return;
      }
      const auto count = static_cast<std::size_t>(readU16(tiff, current, little));
      if (count > kMaxIfdEntries || current + 2U + count * 12U > tiff.size()) {
        return;
      }

      std::optional<std::size_t> jpegOffset;
      std::optional<std::size_t> jpegLength;
      std::optional<std::size_t> stripOffset;
      std::optional<std::size_t> stripBytes;
      std::uint16_t compression = 0U;

      for (std::size_t i = 0U; i < count; ++i) {
        const auto entry = current + 2U + i * 12U;
        const auto tag = readU16(tiff, entry, little);
        const auto type = readU16(tiff, entry + 2U, little);
        const auto valCount = readU32(tiff, entry + 4U, little);
        const auto valOffset = readU32(tiff, entry + 8U, little);

        if (tag == 0x0112U && !state.hasOrientation && depth == 0 && chain == 0U) {
          const auto orient = (type == 3U) ? readU16(tiff, entry + 8U, little) : static_cast<std::uint16_t>(valOffset);
          if (orient >= 1U && orient <= 8U) {
            state.orientation = static_cast<ImageOrientation>(orient);
            state.hasOrientation = true;
          }
        } else if (tag == 0x0103U && type == 3U) {
          compression = readU16(tiff, entry + 8U, little);
        } else if (tag == 0x0201U && (type == 4U || type == 3U)) {
          jpegOffset = (type == 3U) ? readU16(tiff, entry + 8U, little) : valOffset;
        } else if (tag == 0x0202U && (type == 4U || type == 3U)) {
          jpegLength = (type == 3U) ? readU16(tiff, entry + 8U, little) : valOffset;
        } else if (tag == 0x0111U && valCount == 1U && (type == 4U || type == 3U)) {
          stripOffset = (type == 3U) ? readU16(tiff, entry + 8U, little) : valOffset;
        } else if (tag == 0x0117U && valCount == 1U && (type == 4U || type == 3U)) {
          stripBytes = (type == 3U) ? readU16(tiff, entry + 8U, little) : valOffset;
        } else if (tag == 0x002EU && valCount >= kMinJpegBytes) {
          addCandidate(state.candidates, tiff, valOffset, valCount);
        } else if (tag == 0x014AU && (type == 4U || type == 13U)) {
          if (valCount == 1U) {
            scanTiffIfd(tiff, baseOffset, little, valOffset, depth + 1, state);
          } else if (
              valCount > 1U && valCount <= 16U && static_cast<std::size_t>(valOffset) + valCount * 4U <= tiff.size()
          ) {
            for (std::uint32_t s = 0U; s < valCount; ++s) {
              const auto sub = readU32(tiff, static_cast<std::size_t>(valOffset) + s * 4U, little);
              scanTiffIfd(tiff, baseOffset, little, sub, depth + 1, state);
            }
          }
        } else if (tag == 0x8769U && (type == 4U || type == 13U)) {
          scanTiffIfd(tiff, baseOffset, little, valOffset, depth + 1, state);
        } else if (
            tag == 0x927CU
            && valCount >= 18U
            && static_cast<std::size_t>(valOffset) < tiff.size()
            && valCount <= tiff.size() - valOffset
        ) {
          scanNikonMakerNote(tiff.subspan(valOffset, valCount), baseOffset + valOffset, depth + 1, state);
        }
      }

      if (jpegOffset && jpegLength) {
        addCandidate(state.candidates, tiff, *jpegOffset, *jpegLength);
      }
      if (stripOffset && stripBytes && (compression == 6U || compression == 7U)) {
        addCandidate(state.candidates, tiff, *stripOffset, *stripBytes);
      }

      const auto nextPos = current + 2U + count * 12U;
      if (nextPos + 4U > tiff.size()) {
        return;
      }
      current = readU32(tiff, nextPos, little);
    }
  }

  std::optional<luciole::RawPreview> extractRaf(std::span<const std::uint8_t> bytes) {
    constexpr std::string_view kRafMagic = "FUJIFILMCCD-RAW ";
    if (bytes.size() < 0x60U || std::memcmp(bytes.data(), kRafMagic.data(), kRafMagic.size()) != 0) {
      return std::nullopt;
    }
    const auto offset = static_cast<std::size_t>(readU32(bytes, 0x54U, false));
    const auto length = static_cast<std::size_t>(readU32(bytes, 0x58U, false));
    if (length < kMinJpegBytes || length > kMaxJpegBytes || offset > bytes.size() || length > bytes.size() - offset) {
      return std::nullopt;
    }
    const auto slice = bytes.subspan(offset, length);
    if (!isJpegHeader(slice)) {
      return std::nullopt;
    }
    return luciole::RawPreview{.jpeg = slice, .orientation = ImageOrientation::Normal};
  }

  void scanIsoBmffBoxes(
      std::span<const std::uint8_t> data, int depth, std::vector<JpegCandidate>& candidates,
      ImageOrientation& orientation, bool& hasOrientation
  ) {
    if (depth > kMaxRecursionDepth) {
      return;
    }
    std::size_t pos = 0U;
    for (std::size_t boxes = 0U; boxes < 64U && pos + 8U <= data.size(); ++boxes) {
      auto boxSize = static_cast<std::uint64_t>(readU32(data, pos, false));
      std::size_t headerSize = 8U;
      if (boxSize == 1U) {
        if (pos + 16U > data.size()) {
          return;
        }
        boxSize = readU64Be(data, pos + 8U);
        headerSize = 16U;
      } else if (boxSize == 0U) {
        boxSize = data.size() - pos;
      }
      if (boxSize < headerSize || boxSize > data.size() - pos) {
        return;
      }
      const std::string_view type(reinterpret_cast<const char*>(data.data() + pos + 4U), 4U);
      const auto payload = data.subspan(pos + headerSize, static_cast<std::size_t>(boxSize) - headerSize);
      if (type == "moov") {
        scanIsoBmffBoxes(payload, depth + 1, candidates, orientation, hasOrientation);
      } else if (type == "uuid" && payload.size() > 16U) {
        scanIsoBmffBoxes(payload.subspan(16U), depth + 1, candidates, orientation, hasOrientation);
      } else if (type == "PRVW" || type == "THMB") {
        for (std::size_t offset = 0U; offset + 3U < std::min<std::size_t>(payload.size(), 64U); ++offset) {
          if (payload[offset] == 0xFFU && payload[offset + 1U] == 0xD8U && payload[offset + 2U] == 0xFFU) {
            addCandidate(candidates, payload, offset, payload.size() - offset);
            break;
          }
        }
      } else if (type == "CMT1" && !hasOrientation && payload.size() >= 8U) {
        const bool little = payload[0] == 'I' && payload[1] == 'I';
        const bool big = payload[0] == 'M' && payload[1] == 'M';
        if ((little || big) && readU16(payload, 2U, little) == 42U) {
          TiffScanState cmtState;
          scanTiffIfd(payload, 0U, little, readU32(payload, 4U, little), 0, cmtState);
          if (cmtState.hasOrientation) {
            orientation = cmtState.orientation;
            hasOrientation = true;
          }
        }
      }
      pos += static_cast<std::size_t>(boxSize);
    }
  }

  std::optional<luciole::RawPreview> extractCr3(std::span<const std::uint8_t> bytes, int targetSide) {
    if (bytes.size() < 16U || std::memcmp(bytes.data() + 4U, "ftypcrx ", 8U) != 0) {
      return std::nullopt;
    }
    std::vector<JpegCandidate> candidates;
    auto orientation = ImageOrientation::Normal;
    bool hasOrientation = false;
    scanIsoBmffBoxes(bytes, 0, candidates, orientation, hasOrientation);
    const auto best = pickBestCandidate(candidates, targetSide);
    if (!best) {
      return std::nullopt;
    }
    return luciole::RawPreview{.jpeg = *best, .orientation = orientation};
  }

  std::optional<luciole::RawPreview> extractTiffRaw(std::span<const std::uint8_t> bytes, int targetSide) {
    if (bytes.size() < 16U) {
      return std::nullopt;
    }
    const bool little = bytes[0] == 'I' && bytes[1] == 'I';
    const bool big = bytes[0] == 'M' && bytes[1] == 'M';
    if (!little && !big) {
      return std::nullopt;
    }
    const auto magic = readU16(bytes, 2U, little);
    // 42 = standard TIFF/NEF/CR2/ARW/DNG/PEF/SRW, 0x4F52/0x5352 = Olympus ORF, 0x0055 = Panasonic RW2.
    if (magic != 42U && magic != 0x4F52U && magic != 0x5352U && magic != 0x0055U) {
      return std::nullopt;
    }
    const auto firstIfd = static_cast<std::size_t>(readU32(bytes, 4U, little));
    TiffScanState state;
    scanTiffIfd(bytes, 0U, little, firstIfd, 0, state);
    const auto best = pickBestCandidate(state.candidates, targetSide);
    if (!best) {
      return std::nullopt;
    }
    return luciole::RawPreview{.jpeg = *best, .orientation = state.orientation};
  }

} // namespace

bool luciole::isRawImageMime(std::string_view mime) {
  constexpr std::array<std::string_view, 18> kRawMimes{
      "image/x-adobe-dng",  "image/x-canon-cr2",   "image/x-canon-cr3",    "image/x-canon-crw",
      "image/x-dcraw",      "image/x-epson-erf",   "image/x-fuji-raf",     "image/x-kodak-dcr",
      "image/x-kodak-k25",  "image/x-kodak-kdc",   "image/x-minolta-mrw",  "image/x-nikon-nef",
      "image/x-nikon-nrw",  "image/x-olympus-orf", "image/x-panasonic-rw", "image/x-panasonic-rw2",
      "image/x-pentax-pef", "image/x-samsung-srw",
  };
  return mime == "image/x-sony-arw"
      || mime == "image/x-sony-sr2"
      || mime == "image/x-sony-srf"
      || std::ranges::find(kRawMimes, mime) != kRawMimes.end();
}

std::optional<luciole::RawPreview> luciole::extractRawPreview(std::span<const std::uint8_t> bytes, int targetSide) {
  if (bytes.size() < 16U || targetSide < 1) {
    return std::nullopt;
  }
  if (auto raf = extractRaf(bytes)) {
    return raf;
  }
  if (auto cr3 = extractCr3(bytes, targetSide)) {
    return cr3;
  }
  return extractTiffRaw(bytes, targetSide);
}
