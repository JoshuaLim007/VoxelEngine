#pragma once

// Minimal RGBA8 PNG writer. Uses uncompressed deflate stored blocks so the
// encoder stays small and has no third-party dependency.

#include <cstdint>
#include <cstdio>
#include <vector>

namespace PngWrite {
namespace detail {

inline uint32_t Crc32(const uint8_t* data, size_t n, uint32_t crc = 0xffffffffu)
{
    static uint32_t table[256];
    static bool ready = false;
    if (!ready) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k)
                c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
            table[i] = c;
        }
        ready = true;
    }
    for (size_t i = 0; i < n; ++i)
        crc = table[(crc ^ data[i]) & 0xffu] ^ (crc >> 8);
    return crc;
}

inline uint32_t Adler32(const uint8_t* data, size_t n)
{
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < n; ++i) {
        a = (a + data[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}

inline void Put32(std::vector<uint8_t>& out, uint32_t v)
{
    out.push_back(static_cast<uint8_t>(v >> 24));
    out.push_back(static_cast<uint8_t>(v >> 16));
    out.push_back(static_cast<uint8_t>(v >> 8));
    out.push_back(static_cast<uint8_t>(v));
}

inline void Chunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, uint32_t n)
{
    Put32(out, n);
    const size_t start = out.size();
    out.push_back(static_cast<uint8_t>(type[0]));
    out.push_back(static_cast<uint8_t>(type[1]));
    out.push_back(static_cast<uint8_t>(type[2]));
    out.push_back(static_cast<uint8_t>(type[3]));
    if (n && data) out.insert(out.end(), data, data + n);
    const uint32_t crc = Crc32(out.data() + start, 4 + n) ^ 0xffffffffu;
    Put32(out, crc);
}

inline void AppendZlibStored(std::vector<uint8_t>& zlib, const std::vector<uint8_t>& raw)
{
    zlib.push_back(0x78);
    zlib.push_back(0x01);
    size_t off = 0;
    while (off < raw.size() || raw.empty()) {
        const size_t remain = raw.size() - off;
        const uint16_t block = static_cast<uint16_t>(remain > 65535 ? 65535 : remain);
        const bool last = off + block >= raw.size();
        zlib.push_back(last ? 1 : 0);
        zlib.push_back(static_cast<uint8_t>(block & 0xff));
        zlib.push_back(static_cast<uint8_t>(block >> 8));
        const uint16_t nlen = static_cast<uint16_t>(~block);
        zlib.push_back(static_cast<uint8_t>(nlen & 0xff));
        zlib.push_back(static_cast<uint8_t>(nlen >> 8));
        if (block) zlib.insert(zlib.end(), raw.begin() + static_cast<std::ptrdiff_t>(off),
                               raw.begin() + static_cast<std::ptrdiff_t>(off + block));
        off += block;
        if (raw.empty()) break;
    }
    const uint32_t adler = Adler32(raw.data(), raw.size());
    Put32(zlib, adler);
}

} // namespace detail

inline bool WriteRgba(const char* path, const uint8_t* rgba, int width, int height)
{
    if (!path || !rgba || width <= 0 || height <= 0) return false;

    std::vector<uint8_t> raw;
    raw.resize(static_cast<size_t>(height) * (1 + static_cast<size_t>(width) * 4));
    for (int y = 0; y < height; ++y) {
        uint8_t* row = raw.data() + static_cast<size_t>(y) * (1 + static_cast<size_t>(width) * 4);
        row[0] = 0;
        const uint8_t* src = rgba + static_cast<size_t>(y) * static_cast<size_t>(width) * 4;
        for (int i = 0; i < width * 4; ++i) row[1 + i] = src[i];
    }

    std::vector<uint8_t> zlib;
    zlib.reserve(raw.size() + 64 + raw.size() / 65535 * 5);
    detail::AppendZlibStored(zlib, raw);

    std::vector<uint8_t> png;
    png.reserve(zlib.size() + 64);
    const uint8_t sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
    png.insert(png.end(), sig, sig + 8);

    uint8_t ihdr[13] = {};
    ihdr[0] = static_cast<uint8_t>(width >> 24);
    ihdr[1] = static_cast<uint8_t>(width >> 16);
    ihdr[2] = static_cast<uint8_t>(width >> 8);
    ihdr[3] = static_cast<uint8_t>(width);
    ihdr[4] = static_cast<uint8_t>(height >> 24);
    ihdr[5] = static_cast<uint8_t>(height >> 16);
    ihdr[6] = static_cast<uint8_t>(height >> 8);
    ihdr[7] = static_cast<uint8_t>(height);
    ihdr[8] = 8;
    ihdr[9] = 6;
    detail::Chunk(png, "IHDR", ihdr, 13);
    detail::Chunk(png, "IDAT", zlib.data(), static_cast<uint32_t>(zlib.size()));
    detail::Chunk(png, "IEND", nullptr, 0);

    FILE* f = nullptr;
    if (fopen_s(&f, path, "wb") != 0 || !f) return false;
    const size_t wrote = std::fwrite(png.data(), 1, png.size(), f);
    std::fclose(f);
    return wrote == png.size();
}

} // namespace PngWrite
