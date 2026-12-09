#include "sprites.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <stdexcept>
#include <cstring>
#include "blocks.h"
#include "noise.h"
#include "trees/tree_textures.h"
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

const char* const SPRITE_FILES[SPRITE_COUNT] = {"leaf.png", "grass.png", "needle.png"};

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

// A conifer sprig: a thin stem up the middle with short needles angled up
// along both sides. Used when assets/needle.png is absent.
void needleSprite(uint8_t* dst) {
    std::memset(dst, 0, (size_t)SPRITE_SIZE * SPRITE_SIZE * 4);
    auto blend = [&](int x, int y, float a, float r, float g, float b) {
        if (x < 0 || y < 0 || x >= SPRITE_SIZE || y >= SPRITE_SIZE || a <= 0) return;
        uint8_t* p = dst + ((size_t)y * SPRITE_SIZE + x) * 4;
        float old = p[3] / 255.0f, na = a + old * (1 - a);
        auto mixc = [&](uint8_t o, float c) { return (uint8_t)((c * 255.0f * a + o * old * (1 - a)) / std::max(na, 1e-4f)); };
        p[0] = mixc(p[0], r);
        p[1] = mixc(p[1], g);
        p[2] = mixc(p[2], b);
        p[3] = (uint8_t)(na * 255.0f);
    };
    // Anti-aliased line of half-width w.
    auto line = [&](float x0, float y0, float x1, float y1, float w, float r, float g, float b) {
        int xa = (int)std::floor(std::min(x0, x1) - w - 1), xb = (int)std::ceil(std::max(x0, x1) + w + 1);
        int ya = (int)std::floor(std::min(y0, y1) - w - 1), yb = (int)std::ceil(std::max(y0, y1) + w + 1);
        float dx = x1 - x0, dy = y1 - y0, len2 = std::max(dx * dx + dy * dy, 1e-4f);
        for (int y = ya; y <= yb; ++y)
            for (int x = xa; x <= xb; ++x) {
                float t = std::clamp(((x + 0.5f - x0) * dx + (y + 0.5f - y0) * dy) / len2, 0.0f, 1.0f);
                float ex = x + 0.5f - (x0 + dx * t), ey = y + 0.5f - (y0 + dy * t);
                float d = std::sqrt(ex * ex + ey * ey);
                blend(x, y, std::clamp(w + 0.5f - d, 0.0f, 1.0f), r, g, b);
            }
    };
    const float cx = SPRITE_SIZE * 0.5f, bottom = SPRITE_SIZE * 0.96f, top = SPRITE_SIZE * 0.06f;
    uint32_t h = 12345u;
    auto next = [&]() { h = h * 1664525u + 1013904223u; return (float)(h >> 8) / 16777216.0f; };
    for (int i = 0; i < 46; ++i) {
        float t = (float)i / 45.0f;
        float y = bottom - (bottom - top) * t;
        float len = SPRITE_SIZE * (0.20f + 0.10f * next()) * (1.0f - 0.55f * t);
        float side = (i & 1) ? 1.0f : -1.0f;
        float ang = 0.55f + 0.25f * next(); // radians up from horizontal
        float shade = 0.80f + 0.30f * next();
        line(cx, y, cx + side * len * std::cos(ang), y - len * std::sin(ang), 2.2f, 0.36f * shade, 0.50f * shade,
             0.38f * shade);
    }
    line(cx, bottom, cx, top, 3.0f, 0.32f, 0.26f, 0.18f);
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
        if (!px && i == SPRITE_NEEDLE) {
            needleSprite(dst);
            continue;
        }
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

namespace {

float luma(const uint8_t* p) { return (0.30f * p[0] + 0.59f * p[1] + 0.11f * p[2]) / 255.0f; }
uint8_t to8(float v) { return (uint8_t)std::clamp((int)(v * 255.0f + 0.5f), 0, 255); }

// Stand-in tree layers for a pack without a tree atlas, made from its own
// log side, log top and leaf materials so they match its style.
void deriveTreeLayers(const uint8_t* logSide, const uint8_t* logTop, const uint8_t* leaves, uint8_t* out) {
    const int N = MATERIAL_SIZE;
    const size_t layerBytes = (size_t)N * N * 4;
    auto meanLuma = [&](const uint8_t* img) {
        double sum = 0;
        for (size_t i = 0; i < (size_t)N * N; ++i) sum += luma(img + i * 4);
        return (float)(sum / ((double)N * N));
    };
    const float sideMean = meanLuma(logSide), leafMean = meanLuma(leaves);
    auto layer = [&](int l) { return out + layerBytes * l; };
    auto hash = [](int x, int y, uint32_t seed) { return hash01(x, y, seed); };

    // Birch lenticels: short dark horizontal dashes, wrapped so the tile repeats.
    std::vector<float> dash((size_t)N * N, 0.0f);
    for (int band = 0; band < 16; ++band)
        for (int k = 0; k < 3; ++k) {
            float y0 = (band + 0.3f * hash(band, k, 401)) * N / 16.0f;
            float x0 = hash(band, k, 402) * N;
            float len = N * (0.05f + 0.14f * hash(band, k, 403));
            float half = 1.5f + 2.5f * hash(band, k, 404);
            for (int dy = -6; dy <= 6; ++dy)
                for (int dx = 0; dx < (int)len; ++dx) {
                    float taper = 1.0f - std::fabs(2.0f * dx / len - 1.0f);
                    float a = std::clamp(half * (0.4f + 0.6f * taper) + 0.5f - std::fabs((float)dy), 0.0f, 1.0f);
                    int x = ((int)x0 + dx) % N, y = (((int)y0 + dy) % N + N) % N;
                    dash[(size_t)y * N + x] = std::max(dash[(size_t)y * N + x], a);
                }
        }

    for (int y = 0; y < N; ++y)
        for (int x = 0; x < N; ++x) {
            size_t i = ((size_t)y * N + x) * 4;
            const uint8_t* s = logSide + i;
            const uint8_t* t = logTop + i;
            const uint8_t* l = leaves + i;
            float r = s[0] / 255.0f, g = s[1] / 255.0f, b = s[2] / 255.0f, L = luma(s);
            auto put = [&](int lay, float cr, float cg, float cb, uint8_t a) {
                uint8_t* o = layer(lay) + i;
                o[0] = to8(cr);
                o[1] = to8(cg);
                o[2] = to8(cb);
                o[3] = a;
            };
            put(TREE_TEX_BARK_OAK, r, g, b, s[3]);
            float bv = std::clamp(0.90f + 0.55f * (L - sideMean), 0.55f, 1.02f);
            float d = dash[(size_t)y * N + x];
            put(TREE_TEX_BARK_BIRCH, (0.94f * bv) * (1 - d) + 0.17f * d, (0.92f * bv) * (1 - d) + 0.15f * d,
                (0.86f * bv) * (1 - d) + 0.14f * d, to8(s[3] / 255.0f * 0.4f + 0.45f - 0.35f * d));
            put(TREE_TEX_BARK_CONIFER, r * 1.25f, g * 0.80f, b * 0.62f, s[3]);
            float sv = 0.92f + 0.45f * (L - sideMean);
            put(TREE_TEX_BARK_SMOOTH, 0.56f * sv, 0.56f * sv, 0.48f * sv, (uint8_t)(128 + (s[3] - 128) * 2 / 5));
            put(TREE_TEX_ENDGRAIN_LIGHT, t[0] / 255.0f, t[1] / 255.0f, t[2] / 255.0f, t[3]);
            put(TREE_TEX_ENDGRAIN_CONIFER, t[0] / 255.0f * 1.08f, t[1] / 255.0f * 0.82f, t[2] / 255.0f * 0.55f, t[3]);
            // Leaves: keep the light and dark, drop most of the colour, and
            // brighten to the average the tints expect (1 / LEAF_TINT_GAIN).
            float ll = luma(l), k = (1.0f / LEAF_TINT_GAIN) / std::max(leafMean, 0.02f);
            float lr = (ll + 0.25f * (l[0] / 255.0f - ll)) * k, lg = (ll + 0.25f * (l[1] / 255.0f - ll)) * k,
                  lb = (ll + 0.25f * (l[2] / 255.0f - ll)) * k;
            put(TREE_TEX_CANOPY_BROADLEAF, lr, lg, lb, l[3]);
            float streak = 0.82f + 0.36f * hash(x / 3, y / 10, 411);
            put(TREE_TEX_CANOPY_NEEDLE, lr * 0.92f * streak, lg * streak, lb * 0.98f * streak, l[3]);
        }
}

} // namespace

std::vector<uint8_t> loadTreeTextures(const std::vector<uint8_t>& materials) {
    const char* files[] = {"baked_trees.png", "generated_trees.png"};
    const size_t layerBytes = (size_t)MATERIAL_SIZE * MATERIAL_SIZE * 4;
    std::vector<uint8_t> data(2 * TREE_TEX_COUNT * layerBytes);
    for (int pack = 0; pack < 2; ++pack) {
        uint8_t* out = data.data() + (size_t)pack * TREE_TEX_COUNT * layerBytes;
        int w = 0, h = 0;
        stbi_uc* px = openSprite(files[pack], w, h);
        if (px && w == 4 * MATERIAL_SIZE && h == 2 * MATERIAL_SIZE) {
            for (int l = 0; l < TREE_TEX_COUNT; ++l)
                for (int y = 0; y < MATERIAL_SIZE; ++y)
                    std::memcpy(out + l * layerBytes + (size_t)y * MATERIAL_SIZE * 4,
                                px + (((size_t)(l / 4) * MATERIAL_SIZE + y) * w + (size_t)(l % 4) * MATERIAL_SIZE) * 4,
                                (size_t)MATERIAL_SIZE * 4);
            stbi_image_free(px);
            continue;
        }
        if (px) std::fprintf(stderr, "Warning: assets/%s is not 2048x1024; ignoring it.\n", files[pack]);
        stbi_image_free(px);
        const uint8_t* mats = materials.data() + (size_t)pack * TEX_COUNT * layerBytes;
        deriveTreeLayers(mats + TEX_LOG_SIDE * layerBytes, mats + TEX_LOG_TOP * layerBytes, mats + TEX_LEAVES * layerBytes,
                         out);
    }
    return data;
}
