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

namespace {

// Bilinear RGBA sample of a SPRITE_SIZE sprite at (u, v) in 0..1; transparent outside.
void sampleSprite(const uint8_t* spr, float u, float v, float out[4]) {
    out[0] = out[1] = out[2] = out[3] = 0;
    if (u <= 0 || v <= 0 || u >= 1 || v >= 1) return;
    float fx = u * SPRITE_SIZE - 0.5f, fy = v * SPRITE_SIZE - 0.5f;
    int x0 = (int)std::floor(fx), y0 = (int)std::floor(fy);
    float tx = fx - x0, ty = fy - y0;
    for (int k = 0; k < 4; ++k) {
        int x = std::clamp(x0 + (k & 1), 0, SPRITE_SIZE - 1), y = std::clamp(y0 + (k >> 1), 0, SPRITE_SIZE - 1);
        float w = ((k & 1) ? tx : 1 - tx) * ((k >> 1) ? ty : 1 - ty);
        const uint8_t* p = spr + ((size_t)y * SPRITE_SIZE + x) * 4;
        float a = p[3] / 255.0f * w;
        for (int c = 0; c < 3; ++c) out[c] += p[c] / 255.0f * a; // premultiplied
        out[3] += a;
    }
}

// Four shoot silhouettes per sheet, assembled from the source leaf or needle sprite.
void composeCardSheet(int sheet, const std::vector<uint8_t>& sprites, uint8_t* out, bool oak = false) {
    const int N = MATERIAL_SIZE, Q = N / 2;
    const size_t spriteBytes = (size_t)SPRITE_SIZE * SPRITE_SIZE * 4;
    const uint8_t* leaf = sprites.data() + spriteBytes * SPRITE_LEAF;
    const uint8_t* needle = sprites.data() + spriteBytes * SPRITE_NEEDLE;
    const bool mask = sheet != CARDS_NEEDLE;
    if (mask) {
        // Keep white RGB even in transparent texels so filtered edges stay neutral.
        std::fill_n(out, (size_t)N * N * 4, uint8_t{255});
        for (size_t i = 0; i < (size_t)N * N; ++i) out[4 * i + 3] = 0;
    }
    std::vector<float> img(mask ? 0 : (size_t)N * N * 4, 0.0f); // premultiplied needle sprites
    auto over = [&](int x, int y, const float src[4]) {
        if (x < 0 || y < 0 || x >= N || y >= N || src[3] <= 0) return;
        float* d = &img[((size_t)y * N + x) * 4];
        for (int c = 0; c < 4; ++c) d[c] = src[c] + d[c] * (1 - src[3]);
    };
    // Stamp a sprite of side `size` px with its stem (bottom middle) at (sx, sy), pointing along angle `ang` (0 = up).
    auto stamp = [&](const uint8_t* spr, float sx, float sy, float size, float ang, bool mirror, int qx, int qy) {
        float ca = std::cos(ang), sa = std::sin(ang);
        int r = (int)size + 2;
        for (int y = (int)sy - r; y <= (int)sy + r; ++y)
            for (int x = (int)sx - r; x <= (int)sx + r; ++x) {
                if (x < qx || y < qy || x >= qx + Q || y >= qy + Q) continue; // stay in the variant's quadrant
                float dx = x + 0.5f - sx, dy = y + 0.5f - sy;
                // Into sprite space: up the sprite = -y.
                float lx = dx * ca + dy * sa, ly = -dx * sa + dy * ca;
                float u = lx / size + 0.5f, v = 1.0f + ly / size;
                if (mirror) u = 1.0f - u;
                float c[4];
                if (sheet != CARDS_NEEDLE) {
                    // Rounded lobes widen toward the tip, with a narrow petiole at the base.
                    if (v <= 0.02f || v >= 0.98f) continue;
                    float t = (0.98f - v) / 0.96f;
                    float midrib = 0.50f + 0.035f * std::sin(4.0f * t);
                    float dxLeaf = u - midrib;
                    float lobes = std::cos(18.0f * t + (dxLeaf > 0 ? 0.65f : 0.0f));
                    float width = 0.012f + std::pow(std::sin(3.141593f * t), 0.65f) *
                                  (0.22f + 0.11f * t) * (0.92f + 0.08f * lobes);
                    if (!oak) {
                        float outline = std::sin(3.141593f * t);
                        if (sheet == CARDS_MAPLE)
                            width = outline * (0.29f + 0.16f * std::cos(16.0f * t));
                        else
                            width = outline * (sheet == CARDS_BIRCH ? 0.31f : 0.20f) * (1.24f - 0.5f * t);
                    }
                    if (std::fabs(dxLeaf) > width) continue;
                    out[((size_t)y * N + x) * 4 + 3] = 255;
                    continue;
                } else {
                    sampleSprite(spr, u, v, c);
                }
                over(x, y, c);
            }
    };
    auto rnd = [&](int a, int b) { return hash01(a, b, 900u + (uint32_t)sheet); };
    for (int var = 0; var < TREE_CARD_VARIANTS; ++var) {
        const int qx = (var & 1) * Q, qy = (var >> 1) * Q;
        if (sheet != CARDS_NEEDLE) {
            // A dense middle and a few isolated leaves at the edge keep the
            // silhouette broken even when several cards overlap in a crown.
            const int blades = sheet == CARDS_BIRCH ? 56 : 44;
            for (int i = 0; i < blades; ++i) {
                int seed = var * blades + i;
                float az = 2.3999632f * i + 0.95f * rnd(seed, 0);
                float radius = 0.40f * std::pow((i + rnd(seed, 4)) / blades, 0.76f);
                float cx = qx + Q * (0.5f + radius * std::cos(az));
                float cy = qy + Q * (0.5f + radius * std::sin(az));
                float angle = az + 2.1f * (rnd(seed, 1) - 0.5f);
                float size = Q * (0.13f + 0.075f * rnd(seed, 2));
                stamp(leaf, cx - 0.5f * size * std::sin(angle), cy + 0.5f * size * std::cos(angle),
                      size, angle, rnd(seed, 3) < 0.5f, qx, qy);
            }
            continue;
        }
        const float baseX = qx + Q * 0.5f, baseY = qy + Q * 0.97f;
        const uint8_t* spr = sheet == CARDS_NEEDLE ? needle : leaf;
        float lean = (rnd(var, 1) - 0.5f) * 0.38f;
        auto stemX = [&](float t) { return baseX + lean * Q * t * t; };
        const float stem[4] = {0.34f, 0.29f, 0.19f, 1.0f};
        for (int y = 0; y < Q * 0.70f; ++y) {
            int x = (int)stemX((float)y / Q);
            for (int dx = -1; dx <= 1; ++dx) over(x + dx, (int)baseY - y, stem);
        }
        constexpr int pairs = 3;
        for (int pair = 0; pair < pairs; ++pair) {
            float t = (float)pair / pairs;
            for (int side : {-1, 1}) {
                float h = 0.10f + 0.62f * t + (side > 0 ? 0.055f : 0.0f);
                float size = Q * (0.47f - 0.17f * t) * (0.90f + 0.10f * rnd(var + side, pair));
                float ang = side * (1.03f - 0.35f * t) + lean;
                stamp(spr, stemX(h), baseY - Q * h, size, ang, side < 0, qx, qy);
            }
        }
        stamp(spr, stemX(0.67f), baseY - Q * 0.67f, Q * 0.29f, lean, false, qx, qy);
    }
    if (mask) return;
    // Un-premultiply, neutralise colour, brighten to the tint's expected average.
    double lumSum = 0, wSum = 0;
    for (size_t i = 0; i < (size_t)N * N; ++i) {
        float a = img[i * 4 + 3];
        if (a < 0.5f) continue;
        float r = img[i * 4] / a, g = img[i * 4 + 1] / a, b = img[i * 4 + 2] / a;
        lumSum += 0.30f * r + 0.59f * g + 0.11f * b;
        wSum += 1;
    }
    float gain = (1.0f / LEAF_TINT_GAIN) / (float)std::max(lumSum / std::max(wSum, 1.0), 0.05);
    float avg[3] = {0, 0, 0};
    double n = 0;
    for (size_t i = 0; i < (size_t)N * N; ++i) {
        float a = img[i * 4 + 3];
        uint8_t* o = out + i * 4;
        if (a <= 0.0f) {
            o[3] = 0;
            continue;
        }
        float r = img[i * 4] / a, g = img[i * 4 + 1] / a, b = img[i * 4 + 2] / a;
        float l = 0.30f * r + 0.59f * g + 0.11f * b;
        constexpr float k = 0.30f;
        float rr = (l + k * (r - l)) * gain, gg = (l + k * (g - l)) * gain, bb = (l + k * (b - l)) * gain;
        o[0] = to8(rr);
        o[1] = to8(gg);
        o[2] = to8(bb);
        o[3] = to8(a);
        if (a > 0.5f) {
            avg[0] += rr;
            avg[1] += gg;
            avg[2] += bb;
            n += 1;
        }
    }
    // Transparent texels take the average leaf colour, so mips fade to leaf
    // rather than to black around the edges.
    for (size_t i = 0; i < (size_t)N * N; ++i)
        if (out[i * 4 + 3] == 0)
            for (int c = 0; c < 3; ++c) out[i * 4 + c] = to8(n > 0 ? avg[c] / (float)n : 0.5f);
}

// Cuts a card atlas tile out of `px`; a flat magenta background is keyed to
// alpha (with the magenta spill removed) unless the image already has alpha.
void unpackCardSheet(const stbi_uc* px, int w, int tile, bool key, uint8_t* out) {
    const int N = MATERIAL_SIZE;
    for (int y = 0; y < N; ++y)
        for (int x = 0; x < N; ++x) {
            const stbi_uc* s = px + ((size_t)y * w + (size_t)tile * N + x) * 4;
            uint8_t* o = out + ((size_t)y * N + x) * 4;
            if (!key) {
                std::memcpy(o, s, 4);
                continue;
            }
            float r = s[0] / 255.0f, g = s[1] / 255.0f, b = s[2] / 255.0f;
            // Magenta-ness: how far green sits below red and blue.
            float m = std::clamp((std::min(r, b) - g) * 1.6f, 0.0f, 1.0f);
            float a = 1.0f - m;
            float rr = r, gg = g, bb = b;
            if (a > 0.0f && a < 1.0f) {
                rr = std::clamp((r - m) / a, 0.0f, 1.0f);
                bb = std::clamp((b - m) / a, 0.0f, 1.0f);
            }
            o[0] = to8(rr);
            o[1] = to8(gg);
            o[2] = to8(bb);
            o[3] = to8(a);
        }
}

} // namespace

std::vector<uint8_t> loadTreeTextures(const std::vector<uint8_t>& materials, const std::vector<uint8_t>& sprites) {
    const char* files[] = {"baked_trees.png", "generated_trees.png"};
    const char* cardFiles[] = {"baked_leafcards.png", "generated_leafcards.png"};
    const size_t layerBytes = (size_t)MATERIAL_SIZE * MATERIAL_SIZE * 4;
    std::vector<uint8_t> data((size_t)TREE_TEXTURE_ARRAY_LAYERS * layerBytes);
    // Sprite-composed card sheets: the procedural pack's, and the stand-ins.
    std::vector<uint8_t> composed((size_t)CARDS_COUNT * layerBytes);
    for (int sheet = 0; sheet < CARDS_COUNT; ++sheet) composeCardSheet(sheet, sprites, composed.data() + sheet * layerBytes);
    std::memcpy(data.data() + (size_t)TREE_PROCEDURAL_CARDS_BASE * layerBytes, composed.data(), composed.size());
    composeCardSheet(CARDS_BROADLEAF, sprites, data.data() + TREE_OAK_SPRAY_LAYER * layerBytes, true);

    for (int pack = 0; pack < 2; ++pack) {
        uint8_t* out = data.data() + (size_t)pack * TREE_TEX_COUNT * layerBytes;
        int w = 0, h = 0;
        stbi_uc* px = openSprite(files[pack], w, h);
        if (px && w == 4 * MATERIAL_SIZE && h == 2 * MATERIAL_SIZE) {
            for (int l = 0; l < TREE_TEX_CARDS_BROADLEAF; ++l)
                for (int y = 0; y < MATERIAL_SIZE; ++y)
                    std::memcpy(out + l * layerBytes + (size_t)y * MATERIAL_SIZE * 4,
                                px + (((size_t)(l / 4) * MATERIAL_SIZE + y) * w + (size_t)(l % 4) * MATERIAL_SIZE) * 4,
                                (size_t)MATERIAL_SIZE * 4);
        } else {
            if (px) std::fprintf(stderr, "Warning: assets/%s is not 2048x1024; ignoring it.\n", files[pack]);
            const uint8_t* mats = materials.data() + (size_t)pack * TEX_COUNT * layerBytes;
            deriveTreeLayers(mats + TEX_LOG_SIDE * layerBytes, mats + TEX_LOG_TOP * layerBytes,
                             mats + TEX_LEAVES * layerBytes, out);
        }
        stbi_image_free(px);

        uint8_t* cards = out + (size_t)TREE_TEX_CARDS_BROADLEAF * layerBytes;
        px = openSprite(cardFiles[pack], w, h);
        if (px && w == 4 * MATERIAL_SIZE && h == MATERIAL_SIZE) {
            bool hasAlpha = false;
            for (size_t i = 0; i < (size_t)w * h && !hasAlpha; ++i) hasAlpha = px[i * 4 + 3] < 250;
            for (int sheet = 0; sheet < CARDS_COUNT; ++sheet)
                unpackCardSheet(px, w, sheet, !hasAlpha, cards + sheet * layerBytes);
        } else {
            if (px) std::fprintf(stderr, "Warning: assets/%s is not 2048x512; ignoring it.\n", cardFiles[pack]);
            std::memcpy(cards, composed.data(), composed.size());
        }
        stbi_image_free(px);
    }
    return data;
}
