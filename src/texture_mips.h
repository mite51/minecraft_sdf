#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

inline float srgbToLinear(float value) {
    return value <= 0.04045f ? value / 12.92f : std::pow((value + 0.055f) / 1.055f, 2.4f);
}

inline uint8_t linearToSrgb(float value) {
    value = std::clamp(value, 0.0f, 1.0f);
    float encoded = value <= 0.0031308f ? value * 12.92f : 1.055f * std::pow(value, 1.0f / 2.4f) - 0.055f;
    return uint8_t(std::lround(encoded * 255.0f));
}

// RGB in sRGB images must be averaged as light, then encoded again. Alpha
// carries linear height/coverage and must never receive the sRGB transform.
inline std::vector<uint8_t> downsampleRgba(const std::vector<uint8_t>& pixels, int size, bool srgb) {
    static const auto linear = [] {
        std::array<float, 256> values{};
        for (int i = 0; i < 256; ++i) values[i] = srgbToLinear(i / 255.0f);
        return values;
    }();
    int half = size / 2;
    std::vector<uint8_t> result(size_t(half) * half * 4);
    for (int y = 0; y < half; ++y)
        for (int x = 0; x < half; ++x)
            for (int c = 0; c < 4; ++c) {
                float sum = 0;
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx) {
                        auto value = pixels[((2 * y + dy) * size + 2 * x + dx) * 4 + c];
                        sum += srgb && c < 3 ? linear[value] : value / 255.0f;
                    }
                result[(y * half + x) * 4 + c] = srgb && c < 3
                    ? linearToSrgb(sum * 0.25f) : uint8_t(std::lround(sum * 0.25f * 255.0f));
            }
    return result;
}
