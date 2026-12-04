#include "sprites.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <stdexcept>
#include <cstring>
#include "blocks.h"
#ifdef _WIN32
#include <windows.h>
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_NO_STDIO_WARNINGS
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif
#include "stb_image.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace {

const char* const SPRITE_FILES[SPRITE_COUNT] = {"leaf.png", "grass.png"};

stbi_uc* openSprite(const char* name, int& w, int& h) {
    auto path = assetDirectory() / name;
#ifdef _WIN32
    FILE* file = _wfopen(path.c_str(), L"rb");
#else
    FILE* file = std::fopen(path.c_str(), "rb");
#endif
    if (!file) return nullptr;
    int channels;
    stbi_uc* pixels = stbi_load_from_file(file, &w, &h, &channels, 4);
    std::fclose(file);
    return pixels;
}

// Bilinear resample of an RGBA image to SPRITE_SIZE x SPRITE_SIZE.
void resample(const stbi_uc* src, int w, int h, uint8_t* dst) {
    for (int y = 0; y < SPRITE_SIZE; ++y)
        for (int x = 0; x < SPRITE_SIZE; ++x) {
            float fx = (x + 0.5f) * w / SPRITE_SIZE - 0.5f, fy = (y + 0.5f) * h / SPRITE_SIZE - 0.5f;
            int x0 = (int)std::floor(fx), y0 = (int)std::floor(fy);
            float tx = fx - x0, ty = fy - y0;
            auto at = [&](int xx, int yy, int c) {
                xx = xx < 0 ? 0 : (xx >= w ? w - 1 : xx);
                yy = yy < 0 ? 0 : (yy >= h ? h - 1 : yy);
                return (float)src[((size_t)yy * w + xx) * 4 + c];
            };
            for (int c = 0; c < 4; ++c) {
                float top = at(x0, y0, c) * (1 - tx) + at(x0 + 1, y0, c) * tx;
                float bottom = at(x0, y0 + 1, c) * (1 - tx) + at(x0 + 1, y0 + 1, c) * tx;
                dst[((size_t)y * SPRITE_SIZE + x) * 4 + c] = (uint8_t)(top * (1 - ty) + bottom * ty + 0.5f);
            }
        }
}

void placeholder(uint8_t* dst) {
    for (int y = 0; y < SPRITE_SIZE; ++y)
        for (int x = 0; x < SPRITE_SIZE; ++x) {
            float dx = (x + 0.5f) / SPRITE_SIZE - 0.5f, dy = (y + 0.5f) / SPRITE_SIZE - 0.5f;
            float d = std::sqrt(dx * dx * 3.0f + dy * dy) * 2.0f; // 1 at the outline
            float a = d < 0.9f ? 1.0f : (d > 1.0f ? 0.0f : (1.0f - d) * 10.0f);
            uint8_t* p = dst + ((size_t)y * SPRITE_SIZE + x) * 4;
            p[0] = 70; p[1] = 125; p[2] = 50; p[3] = (uint8_t)(a * 255.0f);
        }
}

} // namespace

const std::filesystem::path& assetDirectory() {
    static const std::filesystem::path directory = [] {
#ifdef _WIN32
        std::wstring path(512, L'\0');
        for (;;) {
            DWORD count = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
            if (!count) break;
            if (count < path.size()) {
                path.resize(count);
                auto assets = std::filesystem::path(path).parent_path() / "assets";
                if (std::filesystem::is_directory(assets)) return assets;
                break;
            }
            path.resize(path.size() * 2);
        }
#endif
        // Source builds share the project assets and the existing project save.
        return std::filesystem::path(ASSET_DIR);
    }();
    return directory;
}

std::vector<uint8_t> loadSprites() {
    const size_t layerBytes = (size_t)SPRITE_SIZE * SPRITE_SIZE * 4;
    std::vector<uint8_t> data(layerBytes * SPRITE_COUNT);
    for (int i = 0; i < SPRITE_COUNT; ++i) {
        uint8_t* dst = data.data() + layerBytes * i;
        int w = 0, h = 0;
        stbi_uc* px = openSprite(SPRITE_FILES[i], w, h);
        if (!px) {
            std::fprintf(stderr, "Warning: assets/%s not found; using a placeholder.\n", SPRITE_FILES[i]);
            placeholder(dst);
            continue;
        }
        resample(px, w, h, dst);
        stbi_image_free(px);
    }
    return data;
}

std::vector<uint8_t> loadMaterialTextures() {
    const char* files[] = {"baked_materials.png", "generated_materials.png"};
    const size_t layerBytes = MATERIAL_SIZE * MATERIAL_SIZE * 4;
    std::vector<uint8_t> data(2 * TEX_COUNT * layerBytes);
    for (int pack = 0; pack < 2; ++pack) {
        int w = 0, h = 0;
        stbi_uc* px = openSprite(files[pack], w, h);
        if (!px || w != 4 * MATERIAL_SIZE || h != 3 * MATERIAL_SIZE) {
            stbi_image_free(px);
            throw std::runtime_error(std::string("Missing or invalid 2048x1536 material atlas: assets/") + files[pack]);
        }
        for (int l = 0; l < TEX_COUNT; ++l)
            for (int y = 0; y < MATERIAL_SIZE; ++y)
                std::memcpy(data.data() + (pack * TEX_COUNT + l) * layerBytes + y * MATERIAL_SIZE * 4,
                            px + (((l / 4) * MATERIAL_SIZE + y) * w + (l % 4) * MATERIAL_SIZE) * 4,
                            MATERIAL_SIZE * 4);
        stbi_image_free(px);
    }
    return data;
}
