#version 450

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 chunkOffset;
    vec4 camPos;
    vec4 sunDir;
    vec4 fogColor; // rgb = fog; a = MaterialMode: procedural, classic, baked, generated
} pc;

layout(set = 0, binding = 0) uniform sampler2DArray blockTextures;
// Sprites that some materials stamp many times: layer 0 = leaf, 1 = grass tuft
// (SpriteLayer in src/sprites.h). Colours are stored as authored (sRGB values).
layout(set = 0, binding = 1) uniform sampler2DArray spriteTextures;
layout(set = 0, binding = 2) uniform sampler2DArray materialTextures;

layout(location = 0) in vec3 vNormal;
layout(location = 1) in vec2 vUV;
layout(location = 2) in vec3 vWorld;
layout(location = 3) flat in uvec4 vLayers;
layout(location = 4) in vec4 vBlend;
layout(location = 5) in float vFeature;

layout(location = 0) out vec4 outColor;

// Sprite `layer` at uv, read from mip level `level`. The level is explicit
// because uv jumps from one stamp to the next, which automatic mip selection
// would mistake for a huge minification along every stamp's border.
vec4 spriteTex(int layer, vec2 uv, float level) { return textureLod(spriteTextures, vec3(uv, float(layer)), level); }

// =============================================================================
// Procedural materials.
//
// Every material is a function of a position on the face measured in blocks
// (taken from world space, so nothing ever repeats) and of `fw`, the size of
// one pixel in blocks. Detail finer than a pixel is faded out, which is what
// mip maps do for ordinary textures; without it the noise would shimmer.
// Each returns a colour and a height (in blocks) used for bump lighting.
//
// This section sticks to a small GLSL subset (no swizzles, no out parameters)
// so that it also compiles as C++ for offline previews.
// --- materials begin
const float TAU = 6.2831853;
// Stamps per block along each axis for the top layer of leaves / grass tufts
// (the sprite is about 1.4 / this many blocks across), and the colours those
// materials average out to, used where the stamps are too small to draw.
const float LEAF_CELLS = 5.0;
const float GRASS_CELLS = 7.0;
const vec3 LEAF_FAR = vec3(0.20, 0.27, 0.15);
const vec3 GRASS_FAR = vec3(0.30, 0.42, 0.20);

struct Surf {
    vec3 col;
    float h;
};
struct Cell {
    float f1; // distance to the nearest feature point (in cells)
    float f2; // ... and to the second nearest
    vec2 d;   // offset from the nearest feature point
    uint id;  // hash of the nearest cell
};

float ss(float a, float b, float x) { // smoothstep that also accepts a > b
    float t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
vec2 rot(vec2 p, float c, float s) { return vec2(p.x * c - p.y * s, p.x * s + p.y * c); }

uint ihash(int x, int y, uint seed) {
    uint h = seed * 0x9E3779B1u + 0x7F4A7C15u;
    h ^= uint(x) * 0x85EBCA6Bu;
    h = (h << 13) | (h >> 19);
    h *= 0xC2B2AE35u;
    h ^= uint(y) * 0x27D4EB2Fu;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    h *= 0x297A2D39u;
    h ^= h >> 15;
    return h;
}
float rnd(int x, int y, uint seed) { return float(ihash(x, y, seed) >> 8) * (1.0 / 16777216.0); }
float urnd(uint id, uint salt) { return rnd(int(id & 0xFFFFu), int(id >> 16), salt); }

float gdot(int ix, int iy, float dx, float dy, uint seed) {
    uint h = ihash(ix, iy, seed);
    return (float(h & 0xFFFFu) * (2.0 / 65535.0) - 1.0) * dx + (float(h >> 16) * (2.0 / 65535.0) - 1.0) * dy;
}
// Gradient noise, roughly [-1, 1].
float gnoise(vec2 p, uint seed) {
    float fx = floor(p.x), fy = floor(p.y);
    int ix = int(fx), iy = int(fy);
    float dx = p.x - fx, dy = p.y - fy;
    float u = dx * dx * dx * (dx * (dx * 6.0 - 15.0) + 10.0);
    float v = dy * dy * dy * (dy * (dy * 6.0 - 15.0) + 10.0);
    float a = mix(gdot(ix, iy, dx, dy, seed), gdot(ix + 1, iy, dx - 1.0, dy, seed), u);
    float b = mix(gdot(ix, iy + 1, dx, dy - 1.0, seed), gdot(ix + 1, iy + 1, dx - 1.0, dy - 1.0, seed), u);
    return mix(a, b, v) * 2.1;
}

// How much of a feature with `freq` cycles per block survives at this pixel size.
float lod(float freq, float fw) { return 1.0 - ss(0.22, 0.55, freq * fw); }
// A dark line of half-width w0 around e = 0 that widens and fades rather than aliasing.
float thinLine(float e, float w0, float pix) {
    float w = max(w0, pix);
    return ss(w, 0.0, e) * (w0 / w);
}

float nz(vec2 p, float freq, float fw, uint seed) {
    float k = lod(freq, fw);
    if (k <= 0.0) return 0.0;
    return gnoise(p * freq, seed) * k;
}
// Stretched noise: fx cycles per block along x, fy along y.
float nz2(vec2 p, float fx, float fy, float fw, uint seed) {
    float k = lod(max(fx, fy), fw);
    if (k <= 0.0) return 0.0;
    return gnoise(vec2(p.x * fx, p.y * fy), seed) * k;
}
float fbm(vec2 p, float freq, int octaves, float fw, uint seed) {
    float sum = 0.0, amp = 1.0, norm = 0.0;
    for (int i = 0; i < octaves; i++) {
        float k = lod(freq, fw);
        if (k > 0.0) sum += gnoise(p * freq, seed + uint(i) * 101u) * amp * k;
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    return sum / norm;
}

// Cellular noise; p is in cells.
Cell worley(vec2 p, uint seed) {
    float fx = floor(p.x), fy = floor(p.y);
    int ix = int(fx), iy = int(fy);
    Cell c;
    c.f1 = 1e9;
    c.f2 = 1e9;
    c.d = vec2(0.0, 0.0);
    c.id = 0u;
    for (int oy = -1; oy <= 1; oy++)
        for (int ox = -1; ox <= 1; ox++) {
            int cx = ix + ox, cy = iy + oy;
            float dx = p.x - (float(cx) + rnd(cx, cy, seed));
            float dy = p.y - (float(cy) + rnd(cx, cy, seed + 1u));
            float d = sqrt(dx * dx + dy * dy);
            if (d < c.f1) {
                c.f2 = c.f1;
                c.f1 = d;
                c.d = vec2(dx, dy);
                c.id = ihash(cx, cy, seed + 2u);
            } else if (d < c.f2) {
                c.f2 = d;
            }
        }
    return c;
}

// -------------------------------------------------------------- stamping --
// Stamps one sprite per grid cell (`cells` cells per block) over `under`, each
// at a random position, angle, size and tint, and mirrored half the time.
// `size` is the sprite's side in cells; keep it at or below 1.4 so the 3x3
// cells searched here contain every stamp that can reach the pixel.
// `under.h` and `level` are heights in 0..1. `shadow` > 0 adds a soft shadow
// under each stamp (one more texture read per stamp).
Surf stampLayer(Surf under, vec2 p, float cells, float size, int layer, uint seed, vec3 tintA, vec3 tintB, float level,
                float shadow, float fw) {
    float qx = p.x * cells, qy = p.y * cells;
    float fx = floor(qx), fy = floor(qy);
    int ix = int(fx), iy = int(fy);
    float mipLevel = log2(max(1.0, fw * cells * 256.0 / size)); // sprite texels per pixel
    Surf s = under;
    for (int oy = -1; oy <= 1; oy++)
        for (int ox = -1; ox <= 1; ox++) {
            int cx = ix + ox, cy = iy + oy;
            uint id = ihash(cx, cy, seed);
            float dx = qx - (float(cx) + rnd(cx, cy, seed + 1u));
            float dy = qy - (float(cy) + rnd(cx, cy, seed + 2u));
            float sz = size * (0.72 + 0.28 * urnd(id, 3u));
            float reach = sz * 0.7072;
            if (abs(dx) < reach && abs(dy) < reach) {
                float a = TAU * urnd(id, 4u);
                float ca = cos(a) / sz, sa = sin(a) / sz;
                float u = dx * ca + dy * sa + 0.5, v = dy * ca - dx * sa + 0.5;
                if (u > 0.0 && u < 1.0 && v > 0.0 && v < 1.0) {
                    bool mirrored = urnd(id, 5u) < 0.5;
                    if (shadow > 0.0) {
                        // The same sprite, blurred, as seen from a point shifted toward the light.
                        float sx = dx - 0.07, sy = dy - 0.05;
                        float su = sx * ca + sy * sa + 0.5, sv = sy * ca - sx * sa + 0.5;
                        float shade = spriteTex(layer, vec2(mirrored ? 1.0 - su : su, sv), mipLevel + 2.5).w;
                        s.col = s.col * (1.0 - shadow * shade);
                    }
                    vec4 t = spriteTex(layer, vec2(mirrored ? 1.0 - u : u, v), mipLevel);
                    if (t.w > 0.004) {
                        vec3 tint = mix(tintA, tintB, urnd(id, 6u));
                        float lum = 0.3 * t.x + 0.6 * t.y + 0.1 * t.z;
                        s.col = mix(s.col, vec3(t.x * tint.x, t.y * tint.y, t.z * tint.z), t.w);
                        s.h = mix(s.h, level + 0.5 * (lum - 0.40), t.w); // painted light and dark as slight relief
                    }
                }
            }
        }
    return s;
}

// ------------------------------------------------------------------ dirt --
Surf dirt(vec2 p, float fw) {
    float n = fbm(p, 1.5, 5, fw, 11u);
    float fine = fbm(p, 24.0, 3, fw, 12u);
    float big = gnoise(p * 0.17, 13u); // slow drift over several blocks
    float shade = 0.88 + 0.24 * n + 0.16 * fine + 0.10 * big;
    float h = 0.45 + 0.22 * n + 0.10 * fine;

    // Clumps of soil with darker crevices between them.
    float kc = lod(7.0, fw);
    if (kc > 0.0) {
        vec2 wp = p + vec2(fbm(p, 3.0, 2, fw, 14u), fbm(p, 3.0, 2, fw, 15u)) * 0.06;
        Cell k = worley(wp * 3.5, 16u);
        float crev = ss(0.30, 0.0, k.f2 - k.f1) * kc;
        shade *= (1.0 - 0.10 * crev) * mix(1.0, 0.94 + 0.12 * urnd(k.id, 10u), kc);
        h -= 0.12 * crev;
    }
    vec3 col = vec3(0.52, 0.37, 0.25) * shade;

    // Scattered pebbles.
    float kp = lod(14.0, fw);
    if (kp > 0.0) {
        Cell pb = worley(p * 6.0, 17u);
        if (urnd(pb.id, 18u) < 0.20) {
            float r = 0.07 + 0.24 * urnd(pb.id, 19u) * urnd(pb.id, 9u);
            float q = pb.f1 / r;
            float inside = ss(1.0, 0.75, q) * kp;
            vec3 pebble = vec3(0.58, 0.53, 0.47) * (0.80 + 0.35 * urnd(pb.id, 20u)) * (1.0 - 0.15 * q * q);
            col = col * (1.0 - 0.25 * ss(1.6, 1.0, q) * (1.0 - inside) * kp); // contact shadow
            col = mix(col, pebble, inside);
            h = mix(h, 0.62 + 0.38 * sqrt(max(0.0, 1.0 - q * q)), inside);
        }
    }
    Surf s;
    s.col = col;
    s.h = h * 0.035;
    return s;
}

// ----------------------------------------------------------------- grass --
Surf grass(vec2 p, float fw) {
    float low = fbm(p, 1.2, 4, fw, 23u);
    float big = fbm(p, 0.23, 2, fw, 28u);
    float fine = fbm(p, 26.0, 2, fw, 27u);

    // Shaded thatch at the bottom, then layers of tufts stamped from the grass
    // sprite, darker at the back and brighter on top.
    Surf s;
    s.col = mix(vec3(0.12, 0.25, 0.08), vec3(0.24, 0.42, 0.14), clamp(0.5 + 0.6 * low + 0.5 * fine, 0.0, 1.0));
    s.h = 0.25 + 0.2 * fine;
    float k = lod(GRASS_CELLS * 1.8, fw);
    if (k > 0.0) {
        s = stampLayer(s, p, GRASS_CELLS + 2.0, 1.4, 1, 301u, vec3(0.62, 0.72, 0.55), vec3(0.80, 0.90, 0.66), 0.45, 0.0, fw);
        s = stampLayer(s, p + vec2(0.31, 0.57), GRASS_CELLS + 1.0, 1.4, 1, 311u, vec3(0.80, 0.90, 0.68), vec3(1.00, 1.06, 0.80), 0.62, 0.0, fw);
        s = stampLayer(s, p + vec2(0.63, 0.19), GRASS_CELLS, 1.4, 1, 321u, vec3(0.95, 1.02, 0.80), vec3(1.18, 1.22, 0.92), 0.80, 0.0, fw);
        s = stampLayer(s, p + vec2(0.11, 0.83), GRASS_CELLS - 1.0, 1.4, 1, 331u, vec3(1.02, 1.10, 0.84), vec3(1.25, 1.30, 0.96), 0.95, 0.0, fw);
    }
    // Far away the tufts blur into their average colour.
    vec3 col = mix(GRASS_FAR * (1.0 + 0.30 * low), s.col, k);
    col = mix(col, vec3(col.x * 1.30, col.y * 1.10, col.z * 0.95), 0.50 * ss(0.05, 0.45, big)); // dry, yellower patches
    col = col * (1.0 + 0.14 * gnoise(p * 0.09, 29u));                                          // lusher / thinner areas
    s.col = col;
    s.h = clamp(mix(0.6, s.h, k) + 0.10 * low, 0.0, 1.0) * 0.020;
    return s;
}

// The side of a grass block: dirt, with turf hanging `v` blocks down from the top edge.
Surf grassSide(vec2 p, float v, float fw) {
    Surf s = dirt(p, fw);
    float depth = 0.15 + 0.05 * nz(vec2(p.x, 3.7), 2.5, fw, 32u) + 0.075 * abs(nz(vec2(p.x, 9.1), 19.0, fw, 33u)) +
                  0.035 * abs(nz(vec2(p.x, 5.3), 60.0, fw, 34u));
    if (v < depth + 0.07) {
        float edge = ss(depth, depth - max(0.006, fw), v);
        Surf g = grass(p, fw);
        s.col = s.col * (1.0 - 0.40 * ss(depth + 0.07, depth, v)); // shadow under the overhang
        s.col = mix(s.col, g.col * (1.0 - 0.28 * clamp(v / depth, 0.0, 1.0)), edge);
        s.h = mix(s.h, 0.021 + 0.45 * g.h, edge); // the turf stands proud of the soil
    }
    return s;
}

// ----------------------------------------------------------------- stone --
Surf stone(vec2 p, float fw) {
    float n = fbm(p, 1.2, 5, fw, 41u);
    float m = fbm(p, 6.0, 3, fw, 42u);
    float s = 0.50 + 0.11 * n + 0.07 * m + 0.05 * gnoise(p * 0.11, 39u);
    float h = 0.62 + 0.16 * n + 0.08 * m;

    // Fracture lines along warped cell borders. They fade in and out so the
    // plates merge, and each plate gets its own tone.
    vec2 wp = p + vec2(fbm(p, 2.5, 3, fw, 44u), fbm(p, 2.5, 3, fw, 45u)) * 0.07;
    Cell k = worley(wp * 2.0, 46u);
    float e = k.f2 - k.f1;
    float gape = ss(-0.25, 0.20, fbm(p, 0.8, 3, fw, 40u));
    float crack = gape * thinLine(e, 0.035, 3.0 * fw);
    s += 0.04 * (urnd(k.id, 47u) - 0.5);
    s += 0.04 * gape * ss(0.10, 0.03, e) * lod(8.0, fw); // chipped, lighter lip
    s *= 1.0 - 0.50 * crack;
    h -= 0.55 * crack;
    // Hairline secondary cracks.
    if (lod(18.0, fw) > 0.0) {
        Cell hr = worley(vec2(wp.y, wp.x) * 4.5, 48u);
        float hair = thinLine(hr.f2 - hr.f1, 0.02, 6.75 * fw) * lod(18.0, fw);
        s *= 1.0 - 0.18 * hair;
        h -= 0.15 * hair;
    }
    // Mineral flecks.
    float fl = nz(p, 45.0, fw, 49u);
    s += 0.07 * (ss(0.45, 0.80, fl) - ss(0.45, 0.80, -fl));
    Surf r;
    r.col = vec3(s, s, s * 1.03);
    r.h = clamp(h, 0.0, 1.0) * 0.040;
    return r;
}

// ------------------------------------------------------------------ sand --
Surf sand(vec2 p, float fw) {
    float n = fbm(p, 2.0, 4, fw, 52u);
    float wander = fbm(p, 0.3, 2, fw, 56u); // bends the ripples so they never line up
    float ripple = sin(TAU * (p.y * 7.0 + p.x + 0.55 * fbm(p, 1.5, 3, fw, 53u) + 2.5 * wander)) * lod(14.0, fw);
    float fine = fbm(p, 48.0, 2, fw, 54u);
    float g = nz(p, 180.0, fw, 55u);
    float sd = 0.90 + 0.05 * n + 0.035 * ripple + 0.05 * fine + 0.07 * g + 0.04 * gnoise(p * 0.13, 57u);
    Surf s;
    s.col = vec3(0.86, 0.79, 0.56) * sd;
    s.h = (0.5 + 0.22 * ripple + 0.10 * n + 0.04 * fine) * 0.020;
    return s;
}

// ------------------------------------------------------------------- log --
Surf logSide(vec2 p, float fw) {
    vec2 q = vec2(p.x + 0.014 * fbm(vec2(p.x, p.y * 1.5), 4.0, 3, fw, 61u), p.y);
    // Ridged noise stretched vertically: zero crossings become deep furrows.
    float r1 = 1.0 - abs(0.7 * nz2(q, 7.0, 1.2, fw, 62u) + 0.4 * nz2(q, 11.0, 1.9, fw, 68u));
    float r2 = 1.0 - abs(0.7 * nz2(q, 19.0, 3.0, fw, 63u) + 0.4 * nz2(q, 27.0, 4.5, fw, 69u));
    float furrow = 0.65 * mix(0.42, r1 * r1 * r1 * r1, lod(11.0, fw)) + 0.35 * mix(0.50, r2 * r2 * r2, lod(27.0, fw));
    float plates = fbm(vec2(q.x, q.y * 0.3), 6.0, 3, fw, 64u);
    float fibre = fbm(vec2(q.x, q.y * 0.11), 60.0, 2, fw, 65u);
    float bark = 1.12 - 0.62 * furrow + 0.16 * plates + 0.10 * fibre + 0.06 * gnoise(p * 0.21, 66u);
    vec3 col = vec3(0.42, 0.30, 0.18) * bark;
    col = mix(col, vec3(0.36, 0.33, 0.24) * bark, 0.5 * ss(0.1, 0.6, fbm(vec2(p.x, p.y * 0.66), 3.0, 2, fw, 67u))); // weathered patches
    Surf s;
    s.col = col;
    s.h = clamp(0.85 - 0.75 * furrow + 0.14 * plates + 0.06 * fibre, 0.0, 1.0) * 0.060;
    return s;
}

// The cut end of a log; one set of rings per block, each block's different.
Surf logTop(vec2 p, float fw) {
    float cxf = floor(p.x), cyf = floor(p.y);
    int cx = int(cxf), cy = int(cyf);
    float qx = p.x - cxf - 0.5, qy = p.y - cyf - 0.5;
    float dx = abs(qx), dy = abs(qy);
    // Round rings in the middle that square off toward the edge of the block.
    float e = 2.0 + 7.0 * ss(0.22, 0.5, max(dx, dy));
    float r = pow(pow(dx, e) + pow(dy, e), 1.0 / e);
    r += 0.010 * fbm(p, 4.0, 3, fw, 71u);

    float ring = 0.5 + 0.5 * sin(TAU * (r * (20.0 + 8.0 * rnd(cx, cy, 79u)) + 0.35 * fbm(p, 3.0, 2, fw, 72u)));
    ring = mix(0.5, ring, lod(56.0, fw));
    float tone = 0.90 + 0.16 * ring * ring + 0.07 * fbm(p, 40.0, 2, fw, 73u);
    tone *= 1.0 - 0.25 * ss(0.05, 0.0, r);  // dark heart
    tone *= 1.0 - 0.12 * ss(0.25, 0.44, r); // sapwood darkens outward
    // A few drying cracks radiating from the centre, each with its own length.
    int cs = int(ihash(cx, cy, 77u) & 0xFFFu);
    float ang = atan(qy, qx) / TAU + 0.5 + 0.012 * gnoise(vec2(r * 14.0, float(cs)), 75u);
    float sa = ang * 5.0;
    float sf = floor(sa);
    int sector = int(sf);
    float off = sa - sf - (0.25 + 0.5 * rnd(sector, cs, 77u));
    float arc = abs(off) / 5.0 * TAU * r; // distance to the split, in blocks
    float len = 0.12 + 0.30 * rnd(sector, cs, 78u);
    float crack = thinLine(arc, 0.0045, 1.5 * fw) * ss(len, len * 0.6, r) * ss(0.01, 0.04, r);
    tone *= 1.0 - 0.45 * crack;
    vec3 wood = vec3(0.70, 0.55, 0.33) * tone;

    float barkN = fbm(p, 24.0, 3, fw, 76u), isBark = ss(0.435, 0.45, r);
    vec3 col = mix(wood, vec3(0.34, 0.24, 0.14) * (0.85 + 0.30 * barkN), isBark);
    float cambium = ss(0.02, 0.0, abs(r - 0.44));
    Surf s;
    s.col = col * (1.0 - 0.21 * cambium);
    s.h = (mix(0.55 + 0.06 * ring - 0.40 * crack, 0.72 + 0.25 * barkN, isBark) - 0.15 * cambium) * 0.025;
    return s;
}

// ---------------------------------------------------------------- leaves --
// Layers of leaves stamped from the leaf sprite over the dark inside of the tree.
Surf leaves(vec2 p, float fw) {
    float big = 1.0 + 0.22 * fbm(p, 0.45, 3, fw, 80u); // sunlit and shaded clumps
    Surf s;
    s.col = vec3(0.04, 0.10, 0.04) * (1.0 + 0.5 * fbm(p, 16.0, 2, fw, 81u));
    s.h = 0.05;
    float k = lod(LEAF_CELLS * 1.8, fw);
    if (k > 0.0) {
        s = stampLayer(s, p, LEAF_CELLS + 2.0, 1.4, 0, 82u, vec3(0.42, 0.52, 0.40), vec3(0.58, 0.68, 0.50), 0.40, 0.30, fw);
        s = stampLayer(s, p + vec2(0.37, 0.61), LEAF_CELLS + 1.0, 1.4, 0, 88u, vec3(0.66, 0.76, 0.60), vec3(0.86, 0.95, 0.74), 0.65, 0.35, fw);
        s = stampLayer(s, p + vec2(0.71, 0.13), LEAF_CELLS, 1.4, 0, 94u, vec3(0.92, 1.00, 0.86), vec3(1.16, 1.22, 1.00), 0.90, 0.40, fw);
    }
    // Far away the individual leaves blur into their average colour.
    s.col = mix(LEAF_FAR * (1.0 + 0.25 * fbm(p, 3.0, 3, fw, 83u)), s.col, k) * big;
    s.h = mix(0.5, s.h, k) * 0.060;
    return s;
}

// ---------------------------------------------------------------- planks --
float nail(float dj, float bv, float ny) {
    float nx = dj - 0.035, nv = (bv - ny) * 0.25;
    return sqrt(nx * nx + nv * nv);
}

Surf planks(vec2 p, float fw) {
    // Four boards per block; each board is cut into lengths of two blocks at
    // its own offset, and every length has its own grain, tint and knot.
    float rowf = floor(p.y * 4.0);
    int board = int(rowf);
    float bv = p.y * 4.0 - rowf; // 0..1 across this board
    float sx = p.x * 0.5 + 7.0 * rnd(board, 0, 104u);
    float segf = floor(sx);
    int seg = int(segf);
    float su = sx - segf; // 0..1 along this length
    vec2 gp = vec2(p.x + 31.7 * rnd(board, seg, 108u), bv * 0.25 + 5.3 * rnd(board, seg, 109u));

    // Growth-ring lines running along the board, bent by slow noise.
    float bend = fbm(vec2(gp.x, gp.y * 4.0), 2.0, 3, fw, 100u);
    float ringLine = sin(TAU * (bv * 5.0 + 2.2 * bend)) * lod(40.0, fw);
    float streak = fbm(vec2(gp.x * 0.04, gp.y), 128.0, 2, fw, 101u);
    float tone = 0.93 + 0.07 * ringLine + 0.08 * streak + 0.04 * fbm(gp, 3.0, 2, fw, 102u);
    tone += 0.16 * (rnd(board, seg, 103u) - 0.5);
    float h = 0.80 + 0.04 * ringLine + 0.04 * streak;

    // A knot on some lengths.
    if (rnd(board, seg, 106u) < 0.6) {
        float du = (su - (0.15 + 0.70 * rnd(board, seg, 105u))) * 2.0, dv = (bv - 0.3 - 0.4 * rnd(board, seg, 107u)) * 0.25;
        float kd = sqrt(du * du * 0.35 + dv * dv);
        float kk = lod(30.0, fw);
        float core = ss(0.022, 0.008, kd) * kk;
        tone *= 1.0 - 0.45 * core + 0.08 * sin(kd * 520.0) * ss(0.06, 0.02, kd) * lod(160.0, fw);
        h -= 0.10 * core;
    }

    // Gaps between boards, the butt joint between lengths, and two nails beside it.
    float pix = 1.5 * fw;
    float gapLine = thinLine(min(bv, 1.0 - bv) * 0.25, 0.010, pix);
    float dj = min(su, 1.0 - su) * 2.0; // blocks to the nearest joint
    float joint = thinLine(dj, 0.006, pix);
    float nails = (ss(0.011, 0.007, nail(dj, bv, 0.25)) + ss(0.011, 0.007, nail(dj, bv, 0.75))) * lod(45.0, fw);
    tone *= (1.0 - 0.55 * gapLine) * (1.0 - 0.50 * joint) * (1.0 - 0.55 * nails);
    h = h * (1.0 - 0.75 * gapLine) * (1.0 - 0.60 * joint) - 0.20 * nails;
    Surf s;
    s.col = vec3(0.76, 0.59, 0.36) * tone;
    s.h = h * 0.025;
    return s;
}

// ------------------------------------------------------------------ snow --
Surf snow(vec2 p, float fw) {
    float n = 0.6 * fbm(p, 0.7, 5, fw, 111u) + 0.4 * fbm(p, 2.5, 4, fw, 114u);
    float fine = fbm(p, 20.0, 3, fw, 112u);
    float sn = 0.955 + 0.035 * n + 0.022 * fine;
    vec3 col = vec3(0.94, 0.96, 1.0) * sn;
    col = mix(col, vec3(0.80, 0.87, 0.97), 0.40 * ss(0.15, -0.75, n + 0.15 * fine)); // blue in the hollows
    col = mix(col, vec3(1.0, 1.0, 1.0), 0.8 * ss(0.62, 0.80, nz(p, 220.0, fw, 113u))); // ice sparkle
    Surf s;
    s.col = col;
    s.h = clamp(0.5 + 0.35 * n + 0.10 * fine, 0.0, 1.0) * 0.020;
    return s;
}

// ----------------------------------------------------------------- brick --
Surf brick(vec2 p, float fw) {
    // Four courses per block, two bricks per block, every other course offset.
    float rowf = floor(p.y * 4.0);
    int row = int(rowf);
    float rv = p.y * 4.0 - rowf;
    float odd = rowf - 2.0 * floor(rowf * 0.5);
    float uu = p.x * 2.0 + odd * 0.5;
    float colf = floor(uu);
    float bu = uu - colf;
    uint id = ihash(int(colf), row, 121u);

    // Distance to the brick's edge in blocks, with a slightly chipped outline.
    float ex = min(bu, 1.0 - bu) * 0.5, ey = min(rv, 1.0 - rv) * 0.25;
    float m = min(ex, ey) + 0.004 * fbm(p, 20.0, 3, fw, 122u);
    float joint = 0.013;
    float kb = lod(6.0, fw);
    float isBrick = mix(0.88, ss(joint, joint + max(0.005, 1.5 * fw), m), kb);
    float shoulder = mix(0.88, ss(joint - 0.002, joint + max(0.022, 2.0 * fw), m), kb);

    float relief = 0.14 * fbm(p, 6.0, 5, fw, 123u) + 0.07 * fbm(vec2(p.x, p.y * 4.0), 20.0, 2, fw, 124u);
    float kp = lod(40.0, fw);
    if (kp > 0.0) {
        Cell pit = worley(p * 34.0, 126u);
        if (urnd(pit.id, 127u) < 0.35) relief -= 0.16 * ss(0.20, 0.06, pit.f1) * kp;
    }
    float tone = (0.86 + 0.30 * urnd(id, 128u)) * (1.0 + relief + 0.04 * nz(p, 150.0, fw, 125u));
    vec3 base = mix(vec3(0.60, 0.24, 0.19), vec3(0.68, 0.34, 0.22), urnd(id, 129u));
    base = mix(base, vec3(0.42, 0.22, 0.20), 0.6 * ss(0.80, 1.0, urnd(id, 130u))); // the odd over-fired brick
    base = base * (1.0 + 0.10 * gnoise(p * 0.19, 133u));                            // weathering drift across the wall

    float mortarN = fbm(p, 48.0, 3, fw, 131u);
    vec3 mortar = vec3(0.72, 0.70, 0.66) * (0.92 + 0.10 * mortarN + 0.06 * nz(p, 170.0, fw, 132u)) * (0.80 + 0.20 * ss(joint, 0.0, m));
    Surf s;
    s.col = mix(mortar, base * tone, isBrick);
    // Bricks stand proud of the mortar, with a rounded shoulder.
    s.h = mix(0.30 + 0.06 * mortarN, clamp(0.82 + 0.5 * relief, 0.0, 1.0), shoulder) * 0.035;
    return s;
}

// Layer numbers match TexLayer in src/blocks.h.
Surf surface(int layer, vec2 p, float v, float fw) {
    if (layer == 0) return grass(p, fw);
    if (layer == 1) return grassSide(p, v, fw);
    if (layer == 2) return dirt(p, fw);
    if (layer == 3) return stone(p, fw);
    if (layer == 4) return sand(p, fw);
    if (layer == 5) return logSide(p, fw);
    if (layer == 6) return logTop(p, fw);
    if (layer == 7) return leaves(p, fw);
    if (layer == 8) return planks(p, fw);
    if (layer == 9) return snow(p, fw);
    if (layer == 10) return brick(p, fw);
    Surf s;
    s.col = vec3(1.0, 0.0, 1.0);
    s.h = 0.0;
    return s;
}

// ------------------------------------------------------------- overlays --
float overlayMask(float w, vec2 p, float fw, float reach, float wander, float lumps, float teeth, float soft, uint seed) {
    if (w <= 0.0) return 0.0;
    float n = wander * fbm(p, 1.1, 2, fw, seed) + lumps * (0.6 * nz(p, 3.5, fw, seed + 5u) + 0.4 * nz(p, 9.0, fw, seed + 7u)) +
              teeth * abs(nz(p, 38.0, fw, seed + 9u));
    float e = max(soft, 0.75 * fw);
    // Keep full coverage along the actual contact even when the noise
    // retreats. The separate contour bounds the reach of the fringe.
    float wr = pow(w, 0.65); // 0.25 -> 0.41, 0.5 -> 0.64
    n = max(n, min(0.0, reach + e - 0.40));
    return ss(reach - e, reach + e, wr + n * min(1.0, w * 6.0));
}
// Grass ends in one firm, gently curving line with a blade-sized fringe;
// snow thins out in soft patches.
float grassMask(float w, vec2 p, float fw) { return overlayMask(w, p, fw, 0.36, 0.32, 0.0, 0.035, 0.008, 201u); }
float snowMask(float w, vec2 p, float fw) { return overlayMask(w, p, fw, 0.32, 0.27, 0.30, 0.0, 0.050, 211u); }

// Proximity is measured along the horizontal projection in block units.
float spreadMask(float proximity, bool snowCover, vec2 world, float fw) {
    float distance = .5 * (1. - proximity);
    uint seed = snowCover ? 411u : 401u;
    float reach = mix(.14,.23,ss(-.5,.5,fbm(world,4.,2,fw,seed)));
    float fade = clamp(fw,.005,.025);
    float limit = 1. - ss(reach-fade,reach,distance);
    float t = clamp(distance / reach, 0., 1.);
    float w = .5 * (1. - t*t);
    return limit * (snowCover ? snowMask(w,world,fw) : grassMask(w,world,fw));
}

// Sample a neighboring top in the same projection, material pack and color
// space as the source. Explicit gradients keep mip selection stable at the fringe.
void spread(inout vec3 color, inout float height, int layer, float coverage,
            vec2 uv, vec2 dx, vec2 dy, float fw) {
    if (coverage <= 0.0) return;
    vec3 over;
    float h = 0.0;
    if (pc.fogColor.a < .5) {
        Surf sampleTop = surface(layer, uv, 0., fw);
        over = pow(max(sampleTop.col, vec3(0)), vec3(2.2));
        h = sampleTop.h;
    } else if (pc.fogColor.a < 1.5) {
        over = textureGrad(blockTextures, vec3(uv,layer), dx, dy).rgb;
    } else {
        float offset = pc.fogColor.a < 2.5 ? 0. : 11.;
        vec4 sampleTop = textureGrad(materialTextures, vec3(uv,offset+float(layer)), dx, dy);
        over = sampleTop.rgb;
        if (offset == 0.) h = .08 * sampleTop.a;
    }
    color = mix(color, over, coverage);
    height = mix(height, h, coverage);
}

// The side coordinates carry physical distance below the rim and the entire
// unobstructed drop. Base material UVs always stay in world units.
void main() {
    vec3 dpx=dFdx(vWorld), dpy=dFdy(vWorld);
    vec3 geometric=abs(cross(dpx,dpy));
    vec2 uv=geometric.y>=max(geometric.x,geometric.z)?vWorld.xz:
        (geometric.x>geometric.z?vec2(vWorld.z,-vWorld.y):vec2(vWorld.x,-vWorld.y));
    float fw=.75*max(length(dpx),length(dpy));
    uint base=vLayers.x & 15u, style=vLayers.x >> 4, finish=vLayers.y;
    float mask=0.;
    if(finish!=0u) {
        float authored=float(vLayers.z)/256.;
        float depth=min(authored,.75*vUV.y);
        float grain=fbm(vWorld.xz+vec2(vWorld.y*.19),9.,3,fw,71u);
        float fringe=finish==2u?.035:.11;
        float tip=clamp(.72+grain*.45+fringe*sin(dot(vWorld.xz,vec2(67.,89.))),.32,.97);
        float fade=max(.001,fwidth(vUV.x));
        mask=vUV.x<0.?1.: (1.-smoothstep(tip*depth-fade,tip*depth+fade,vUV.x))*smoothstep(0.,.027,vUV.y);
    }
    int top=int(vLayers.w);
    vec2 topUV = vUV.x < 0. ? vWorld.xz : uv;
    vec3 color, cover;
    float height=0.;
    if(pc.fogColor.a<.5) {
        Surf under=surface(int(base),uv,0.,fw), over=under;
        if(finish!=0u)over=surface(top,topUV,0.,fw);
        color=pow(max(under.col,vec3(0)),vec3(2.2));
        cover=pow(max(over.col,vec3(0)),vec3(2.2));
        height=mix(under.h,over.h,mask);
    } else if(pc.fogColor.a<1.5) {
        color=texture(blockTextures,vec3(uv,base)).rgb;
        cover=texture(blockTextures,vec3(topUV,top)).rgb;
    } else {
        float offset=pc.fogColor.a<2.5?0.:11.;
        vec4 under=texture(materialTextures,vec3(uv,offset+float(base)));
        vec4 over=texture(materialTextures,vec3(topUV,offset+float(top)));
        color=under.rgb;cover=over.rgb;
        if(offset==0.)height=.08*mix(under.a,over.a,mask);
    }
    if (style == 1u) {
        // Running bond cut into the stone in world units, including across brush seams.
        vec2 course = uv / vec2(1.45, .74);
        course.x += .5 * mod(floor(course.y), 2.);
        vec2 within = fract(course);
        vec2 edge = min(within, 1.-within) * vec2(1.45,.74);
        float bevel = smoothstep(.006, .028 + min(fw,.033), min(edge.x,edge.y));
        float tone = rnd(int(floor(course.x)),int(floor(course.y)),159u);
        float grain = dot(color,vec3(.21,.72,.07));
        color = mix(vec3(.18,.17,.15), vec3(.64,.61,.54)*(.53+.65*grain+.21*tone), bevel);
        height = .012*grain+.026*bevel;
    } else if (style == 2u) {
        float fold = .82+.14*cos(uv.x*13.)+.04*cos(uv.x*30.);
        color = vec3(.42,.014,.027)*fold;
    } else if (style == 3u) {
        color = vec3(.90,.48,.075)*(.85+.15*color.r);
    } else if (style == 4u) {
        color = vec3(1.,.46,.055);
    }
    if(finish==3u) {
        float tufts=smoothstep(-.35,.4,fbm(uv,16.,3,fw,93u));
        cover=mix(cover*.50,mix(vec3(.036,.075,.019),vec3(.115,.17,.046),tufts),.65);
    }
    color = mix(color, cover, mask);
    vec2 dx = dpx.xz, dy = dpy.xz;
    if (vBlend.x > 0.)
        spread(color,height,0, spreadMask(vBlend.x,false,vWorld.xz,fw)*vBlend.z, vWorld.xz,dx,dy,fw);
    if (vBlend.y > 0.)
        spread(color,height,9, spreadMask(vBlend.y,true,vWorld.xz,fw)*vBlend.w, vWorld.xz,dx,dy,fw);
    vec3 n=normalize(vNormal);
    if (pc.fogColor.a > 3.5) {
        // SDFRefine Feature Overlay: Smooth=blue, Crease=orange, Corner=red, Material Seam=green
        vec3 fcol = vec3(0.32, 0.56, 0.85);
        if (vFeature > 0.62)      fcol = vec3(0.20, 0.90, 0.40);
        else if (vFeature > 0.38) fcol = vec3(0.98, 0.15, 0.20);
        else if (vFeature > 0.12) fcol = vec3(0.98, 0.55, 0.12);
        float sun = max(dot(n, pc.sunDir.xyz), 0.);
        vec3 light = vec3(.45, .50, .60) * mix(.55, 1., .5 + .5 * n.y) + vec3(1., .96, .88) * sun * .75;
        float fog = smoothstep(pc.camPos.w, pc.sunDir.w, length(vWorld - pc.camPos.xyz));
        outColor = vec4(mix(fcol * light, pc.fogColor.rgb, fog), 1.);
        return;
    }
    if(pc.fogColor.a<.5 || (pc.fogColor.a>=1.5 && pc.fogColor.a<2.5)) {
        vec3 r1=cross(dpy,n),r2=cross(n,dpx);
        float determinant=dot(dpx,r1);
        n=normalize(abs(determinant)*n-sign(determinant)*(dFdx(height)*r1+dFdy(height)*r2));
    }
    float sun=max(dot(n,pc.sunDir.xyz),0.);
    vec3 light=vec3(.5,.56,.68)*mix(.5,1.,.5+.5*n.y)+vec3(1.,.95,.84)*sun*.78;
    float fog=smoothstep(pc.camPos.w,pc.sunDir.w,length(vWorld-pc.camPos.xyz));
    vec3 lit = color*light;
    if (style == 4u) lit += (1.-mask)*vec3(.78,.29,.045);
    outColor=vec4(mix(lit,pc.fogColor.rgb,fog),1.);
}
