#include "imaging/stl_rasterizer.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace {

  constexpr std::size_t kBinaryHeaderBytes = 84U;
  constexpr std::size_t kBinaryTriangleBytes = 50U;
  constexpr std::size_t kMaxTriangles = 5U * 1024U * 1024U;
  constexpr int kMaxSide = 1024;
  constexpr int kSupersample = 2;

  struct Vec3 {
    float x = 0.0F;
    float y = 0.0F;
    float z = 0.0F;
  };

  struct Triangle {
    Vec3 a;
    Vec3 b;
    Vec3 c;
  };

  Vec3 operator-(Vec3 lhs, Vec3 rhs) { return {lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z}; }

  float dot(Vec3 lhs, Vec3 rhs) { return lhs.x * rhs.x + lhs.y * rhs.y + lhs.z * rhs.z; }

  Vec3 cross(Vec3 lhs, Vec3 rhs) {
    return {
        lhs.y * rhs.z - lhs.z * rhs.y,
        lhs.z * rhs.x - lhs.x * rhs.z,
        lhs.x * rhs.y - lhs.y * rhs.x,
    };
  }

  Vec3 normalize(Vec3 v) {
    const float len = std::sqrt(dot(v, v));
    if (len <= 1e-12F) {
      return {0.0F, 0.0F, 1.0F};
    }
    const float inv = 1.0F / len;
    return {v.x * inv, v.y * inv, v.z * inv};
  }

  std::uint32_t readU32Le(std::span<const std::uint8_t> data, std::size_t offset) {
    return static_cast<std::uint32_t>(data[offset])
        | (static_cast<std::uint32_t>(data[offset + 1U]) << 8U)
        | (static_cast<std::uint32_t>(data[offset + 2U]) << 16U)
        | (static_cast<std::uint32_t>(data[offset + 3U]) << 24U);
  }

  float readF32Le(std::span<const std::uint8_t> data, std::size_t offset) {
    const auto bits = readU32Le(data, offset);
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }

  bool isFiniteVec(Vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

  std::expected<std::vector<Triangle>, std::string> parseBinaryStl(std::span<const std::uint8_t> bytes) {
    const auto count = static_cast<std::size_t>(readU32Le(bytes, 80U));
    if (count == 0U || count > kMaxTriangles) {
      return std::unexpected("stl triangle count out of bounds");
    }
    std::vector<Triangle> triangles;
    triangles.reserve(count);
    for (std::size_t i = 0U; i < count; ++i) {
      const auto base = kBinaryHeaderBytes + i * kBinaryTriangleBytes;
      const Vec3 a{readF32Le(bytes, base + 12U), readF32Le(bytes, base + 16U), readF32Le(bytes, base + 20U)};
      const Vec3 b{readF32Le(bytes, base + 24U), readF32Le(bytes, base + 28U), readF32Le(bytes, base + 32U)};
      const Vec3 c{readF32Le(bytes, base + 36U), readF32Le(bytes, base + 40U), readF32Le(bytes, base + 44U)};
      if (isFiniteVec(a) && isFiniteVec(b) && isFiniteVec(c)) {
        triangles.push_back(Triangle{.a = a, .b = b, .c = c});
      }
    }
    if (triangles.empty()) {
      return std::unexpected("stl has no finite triangles");
    }
    return triangles;
  }

  bool parseFloatToken(std::string_view& line, float& out) {
    while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) {
      line.remove_prefix(1U);
    }
    if (line.empty()) {
      return false;
    }
    const auto* end = line.data() + line.size();
    const auto result = std::from_chars(line.data(), end, out);
    if (result.ec != std::errc{} || !std::isfinite(out)) {
      return false;
    }
    line.remove_prefix(static_cast<std::size_t>(result.ptr - line.data()));
    return true;
  }

  std::expected<std::vector<Triangle>, std::string> parseAsciiStl(std::span<const std::uint8_t> bytes) {
    const std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    std::vector<Triangle> triangles;
    std::array<Vec3, 3> vertices{};
    int vertexCount = 0;

    std::size_t pos = 0U;
    while (pos < text.size()) {
      const auto nl = text.find('\n', pos);
      auto line = nl == std::string_view::npos ? text.substr(pos) : text.substr(pos, nl - pos);
      pos = nl == std::string_view::npos ? text.size() : nl + 1U;

      while (!line.empty() && (line.front() == ' ' || line.front() == '\t' || line.front() == '\r')) {
        line.remove_prefix(1U);
      }
      if (!line.starts_with("vertex")) {
        continue;
      }
      line.remove_prefix(6U);
      if (line.empty() || (line.front() != ' ' && line.front() != '\t')) {
        continue;
      }
      Vec3 v{};
      if (!parseFloatToken(line, v.x) || !parseFloatToken(line, v.y) || !parseFloatToken(line, v.z)) {
        continue;
      }
      vertices[static_cast<std::size_t>(vertexCount++)] = v;
      if (vertexCount == 3) {
        if (triangles.size() >= kMaxTriangles) {
          return std::unexpected("ascii stl exceeds triangle limit");
        }
        triangles.push_back(Triangle{.a = vertices[0], .b = vertices[1], .c = vertices[2]});
        vertexCount = 0;
      }
    }
    if (triangles.empty()) {
      return std::unexpected("stl contains no triangles");
    }
    return triangles;
  }

  bool isBinaryStl(std::span<const std::uint8_t> bytes) {
    if (bytes.size() < kBinaryHeaderBytes) {
      return false;
    }
    const auto count = static_cast<std::uint64_t>(readU32Le(bytes, 80U));
    return kBinaryHeaderBytes + count * kBinaryTriangleBytes == bytes.size();
  }

  std::array<std::uint8_t, 3> shadeNormal(Vec3 normal) {
    const Vec3 keyDir = normalize({-0.45F, 0.65F, 0.62F});
    const Vec3 fillDir = normalize({0.75F, 0.15F, 0.48F});
    const Vec3 rimDir = normalize({0.10F, -0.78F, 0.45F});
    const Vec3 viewDir{0.0F, 0.0F, 1.0F};

    // Two-sided shading handles meshes with inverted winding cleanly.
    Vec3 n = normal;
    if (n.z < 0.0F) {
      n = {-n.x, -n.y, -n.z};
    }

    const float key = std::max(0.0F, dot(n, keyDir));
    const float fill = std::max(0.0F, dot(n, fillDir));
    const float rim = std::max(0.0F, dot(n, rimDir));
    const Vec3 halfVec = normalize({keyDir.x + viewDir.x, keyDir.y + viewDir.y, keyDir.z + viewDir.z});
    const float spec = std::pow(std::max(0.0F, dot(n, halfVec)), 32.0F) * 0.30F;

    const float light = 0.24F + key * 0.68F + fill * 0.22F + rim * 0.14F;
    const float r = std::clamp(0.56F * light + spec, 0.0F, 1.0F);
    const float g = std::clamp(0.71F * light + spec, 0.0F, 1.0F);
    const float b = std::clamp(0.88F * light + spec, 0.0F, 1.0F);
    return {
        static_cast<std::uint8_t>(std::lround(r * 255.0F)),
        static_cast<std::uint8_t>(std::lround(g * 255.0F)),
        static_cast<std::uint8_t>(std::lround(b * 255.0F)),
    };
  }

  std::array<std::uint8_t, 3> backdropColor(int x, int y, int side, float shadowCy, float shadowRx, float shadowRy) {
    const float nx = (static_cast<float>(x) + 0.5F) / static_cast<float>(side);
    const float ny = (static_cast<float>(y) + 0.5F) / static_cast<float>(side);
    const float dx = nx - 0.5F;
    const float dy = ny - 0.45F;
    const float radial = std::clamp(1.0F - (dx * dx + dy * dy) * 0.85F, 0.0F, 1.0F);
    const float vertical = 1.0F - ny * 0.22F;
    const float shade = 0.80F + 0.28F * radial * vertical;

    float shadow = 1.0F;
    if (shadowRx > 1.0F && shadowRy > 1.0F) {
      const float sx = (static_cast<float>(x) + 0.5F - 0.5F * static_cast<float>(side)) / shadowRx;
      const float sy = (static_cast<float>(y) + 0.5F - shadowCy) / shadowRy;
      const float dist2 = sx * sx + sy * sy;
      if (dist2 < 1.0F) {
        const float falloff = 1.0F - dist2;
        shadow = 1.0F - 0.45F * falloff * falloff;
      }
    }

    const float r = std::clamp(0.155F * shade * shadow, 0.0F, 1.0F);
    const float g = std::clamp(0.175F * shade * shadow, 0.0F, 1.0F);
    const float b = std::clamp(0.215F * shade * shadow, 0.0F, 1.0F);
    return {
        static_cast<std::uint8_t>(std::lround(r * 255.0F)),
        static_cast<std::uint8_t>(std::lround(g * 255.0F)),
        static_cast<std::uint8_t>(std::lround(b * 255.0F)),
    };
  }

  float edgeFunction(float ax, float ay, float bx, float by, float cx, float cy) {
    return (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
  }

} // namespace

bool luciole::isStlMime(std::string_view mime) {
  return mime == "model/stl" || mime == "application/sla" || mime == "application/vnd.ms-pki.stl";
}

std::expected<LoadedImageFile, std::string> luciole::rasterizeStl(std::span<const std::uint8_t> bytes, int side) {
  if (bytes.empty() || side < 1 || side > kMaxSide) {
    return std::unexpected("invalid stl rasterize input");
  }
  auto parsed = isBinaryStl(bytes) ? parseBinaryStl(bytes) : parseAsciiStl(bytes);
  if (!parsed) {
    return std::unexpected(parsed.error());
  }
  const auto& triangles = *parsed;

  const Vec3 forward = normalize({0.58F, 0.68F, -0.45F});
  const Vec3 worldUp{0.0F, 0.0F, 1.0F};
  const Vec3 right = normalize(cross(forward, worldUp));
  const Vec3 up = normalize(cross(right, forward));
  const Vec3 camZ{-forward.x, -forward.y, -forward.z};

  auto project = [&](Vec3 p) -> Vec3 { return {dot(p, right), dot(p, up), dot(p, camZ)}; };

  float minX = std::numeric_limits<float>::max();
  float maxX = std::numeric_limits<float>::lowest();
  float minY = std::numeric_limits<float>::max();
  float maxY = std::numeric_limits<float>::lowest();
  for (const auto& tri : triangles) {
    for (const Vec3 v : {tri.a, tri.b, tri.c}) {
      const Vec3 p = project(v);
      minX = std::min(minX, p.x);
      maxX = std::max(maxX, p.x);
      minY = std::min(minY, p.y);
      maxY = std::max(maxY, p.y);
    }
  }
  const float spanX = maxX - minX;
  const float spanY = maxY - minY;
  const float span = std::max(spanX, spanY);
  if (!(span > 0.0F) || !std::isfinite(span)) {
    return std::unexpected("degenerate stl bounds");
  }

  const int hiSide = side * kSupersample;
  const float margin = static_cast<float>(hiSide) * 0.10F;
  const float usable = static_cast<float>(hiSide) - 2.0F * margin;
  const float scale = usable / span;
  const float midX = 0.5F * (minX + maxX);
  const float midY = 0.5F * (minY + maxY);
  const float halfCanvas = 0.5F * static_cast<float>(hiSide);
  const float centerY = halfCanvas - static_cast<float>(hiSide) * 0.02F;

  const float bottomHiY = centerY + (midY - minY) * scale;
  const float shadowCy = (bottomHiY + static_cast<float>(hiSide) * 0.015F) / static_cast<float>(kSupersample);
  const float shadowRx = std::max(4.0F, (spanX * scale * 0.42F) / static_cast<float>(kSupersample));
  const float shadowRy = std::max(3.0F, static_cast<float>(side) * 0.075F);

  std::vector<std::uint8_t> hiRgba(static_cast<std::size_t>(hiSide) * static_cast<std::size_t>(hiSide) * 4U, 0U);
  std::vector<float> zBuffer(
      static_cast<std::size_t>(hiSide) * static_cast<std::size_t>(hiSide), std::numeric_limits<float>::lowest()
  );

  for (const auto& tri : triangles) {
    const Vec3 pa = project(tri.a);
    const Vec3 pb = project(tri.b);
    const Vec3 pc = project(tri.c);
    const Vec3 normal = normalize(cross(pb - pa, pc - pa));
    const auto color = shadeNormal(normal);

    const float ax = halfCanvas + (pa.x - midX) * scale;
    const float ay = centerY - (pa.y - midY) * scale;
    const float bx = halfCanvas + (pb.x - midX) * scale;
    const float by = centerY - (pb.y - midY) * scale;
    const float cx = halfCanvas + (pc.x - midX) * scale;
    const float cy = centerY - (pc.y - midY) * scale;

    float area = edgeFunction(ax, ay, bx, by, cx, cy);
    if (std::abs(area) < 1e-6F) {
      continue;
    }

    float v0x = ax;
    float v0y = ay;
    float v0z = pa.z;
    float v1x = bx;
    float v1y = by;
    float v1z = pb.z;
    float v2x = cx;
    float v2y = cy;
    float v2z = pc.z;
    if (area < 0.0F) {
      std::swap(v1x, v2x);
      std::swap(v1y, v2y);
      std::swap(v1z, v2z);
      area = -area;
    }
    const float invArea = 1.0F / area;

    const int minPx = std::max(0, static_cast<int>(std::floor(std::min({v0x, v1x, v2x}))));
    const int maxPx = std::min(hiSide - 1, static_cast<int>(std::ceil(std::max({v0x, v1x, v2x}))));
    const int minPy = std::max(0, static_cast<int>(std::floor(std::min({v0y, v1y, v2y}))));
    const int maxPy = std::min(hiSide - 1, static_cast<int>(std::ceil(std::max({v0y, v1y, v2y}))));

    for (int py = minPy; py <= maxPy; ++py) {
      const float sampleY = static_cast<float>(py) + 0.5F;
      const auto rowBase = static_cast<std::size_t>(py) * static_cast<std::size_t>(hiSide);
      for (int px = minPx; px <= maxPx; ++px) {
        const float sampleX = static_cast<float>(px) + 0.5F;
        const float w0 = edgeFunction(v1x, v1y, v2x, v2y, sampleX, sampleY);
        const float w1 = edgeFunction(v2x, v2y, v0x, v0y, sampleX, sampleY);
        const float w2 = edgeFunction(v0x, v0y, v1x, v1y, sampleX, sampleY);
        if (w0 < 0.0F || w1 < 0.0F || w2 < 0.0F) {
          continue;
        }
        const float z = (w0 * v0z + w1 * v1z + w2 * v2z) * invArea;
        const auto idx = rowBase + static_cast<std::size_t>(px);
        if (z > zBuffer[idx]) {
          zBuffer[idx] = z;
          const auto rgbaIdx = idx * 4U;
          hiRgba[rgbaIdx] = color[0];
          hiRgba[rgbaIdx + 1U] = color[1];
          hiRgba[rgbaIdx + 2U] = color[2];
          hiRgba[rgbaIdx + 3U] = 255U;
        }
      }
    }
  }

  LoadedImageFile output{
      .rgba = std::vector<std::uint8_t>(static_cast<std::size_t>(side) * static_cast<std::size_t>(side) * 4U, 255U),
      .width = side,
      .height = side,
      .sourceWidth = 0,
      .sourceHeight = 0,
  };
  constexpr auto kSamples = static_cast<std::uint32_t>(kSupersample * kSupersample);
  for (int y = 0; y < side; ++y) {
    for (int x = 0; x < side; ++x) {
      const auto bg = backdropColor(x, y, side, shadowCy, shadowRx, shadowRy);
      std::uint32_t sumR = 0U;
      std::uint32_t sumG = 0U;
      std::uint32_t sumB = 0U;
      for (int dy = 0; dy < kSupersample; ++dy) {
        const auto srcRow = static_cast<std::size_t>(y * kSupersample + dy) * static_cast<std::size_t>(hiSide);
        for (int dx = 0; dx < kSupersample; ++dx) {
          const auto srcIdx = (srcRow + static_cast<std::size_t>(x * kSupersample + dx)) * 4U;
          if (hiRgba[srcIdx + 3U] > 0U) {
            sumR += hiRgba[srcIdx];
            sumG += hiRgba[srcIdx + 1U];
            sumB += hiRgba[srcIdx + 2U];
          } else {
            sumR += bg[0];
            sumG += bg[1];
            sumB += bg[2];
          }
        }
      }
      const auto dstIdx =
          (static_cast<std::size_t>(y) * static_cast<std::size_t>(side) + static_cast<std::size_t>(x)) * 4U;
      output.rgba[dstIdx] = static_cast<std::uint8_t>(sumR / kSamples);
      output.rgba[dstIdx + 1U] = static_cast<std::uint8_t>(sumG / kSamples);
      output.rgba[dstIdx + 2U] = static_cast<std::uint8_t>(sumB / kSamples);
      output.rgba[dstIdx + 3U] = 255U;
    }
  }
  return output;
}
