#include "tree_mesher.h"

#include <algorithm>
#include <cmath>

#include "../world.h"
#include "tree_textures.h"

namespace {

constexpr float kTwoPi = 6.28318530718f;

inline int8_t packNorm(float v) { return (int8_t)std::lround(clampf(v, -1.0f, 1.0f) * 127.0f); }

// Tree vertex (see tree_textures.h): uv = bark coordinates in blocks.
inline Vertex barkVert(const Vec3& p, const Vec3& n, float u, float v, uint8_t layer, const uint8_t tint[3]) {
    Vertex vert{};
    vert.pos[0] = p.x;
    vert.pos[1] = p.y;
    vert.pos[2] = p.z;
    vert.normal[0] = packNorm(n.x);
    vert.normal[1] = packNorm(n.y);
    vert.normal[2] = packNorm(n.z);
    vert.uv[0] = u;
    vert.uv[1] = v;
    vert.blend[0] = tint[0];
    vert.blend[1] = tint[1];
    vert.blend[2] = tint[2];
    vert.layers[0] = layer;
    vert.layers[1] = FINISH_TREE;
    return vert;
}

int sidesFor(float r) { return r >= 0.6f ? 12 : (r >= 0.3f ? 8 : (r >= 0.12f ? 6 : 4)); }

Vec3 anyPerpendicular(const Vec3& d) {
    Vec3 a = std::fabs(d.y) < 0.9f ? Vec3(0, 1, 0) : Vec3(1, 0, 0);
    return normalize(cross(d, a));
}

Vec3 projectOut(const Vec3& u, const Vec3& t) {
    Vec3 p = u - t * dot(u, t);
    return length(p) > 1e-5f ? normalize(p) : anyPerpendicular(t);
}

// A cross-section: centre, radius, tangent and a frame (u, v = u x t) around
// it, plus its distance along the segment (bark texture V).
struct Ring {
    Vec3 c, t, u, v;
    float r, arc;
};

// Tangents and parallel-transported frames along one segment polyline. Rings
// at nodes use the bisector of the neighbouring pieces so bends stay sealed.
struct SegmentFrames {
    std::vector<Vec3> pieceDir, pieceU, nodeTan, nodeU;
    std::vector<float> nodeArc;

    void build(const TreeSkeleton& t, const TreeSegment& s) {
        uint32_t n = s.nodeCount;
        pieceDir.resize(n - 1);
        pieceU.resize(n - 1);
        nodeTan.resize(n);
        nodeU.resize(n);
        nodeArc.resize(n);
        nodeArc[0] = 0.0f;
        for (uint32_t i = 0; i + 1 < n; ++i) {
            pieceDir[i] = normalize(t.node(s, i + 1).p - t.node(s, i).p);
            nodeArc[i + 1] = nodeArc[i] + length(t.node(s, i + 1).p - t.node(s, i).p);
        }
        for (uint32_t i = 0; i < n; ++i) {
            if (i == 0) nodeTan[i] = pieceDir[0];
            else if (i + 1 == n) nodeTan[i] = pieceDir[n - 2];
            else nodeTan[i] = normalize(pieceDir[i - 1] + pieceDir[i]);
        }
        nodeU[0] = anyPerpendicular(nodeTan[0]);
        for (uint32_t i = 0; i + 1 < n; ++i) {
            pieceU[i] = projectOut(nodeU[i], pieceDir[i]);
            nodeU[i + 1] = projectOut(pieceU[i], nodeTan[i + 1]);
        }
    }

    Ring at(const TreeSkeleton& t, const TreeSegment& s, uint32_t piece, float k) const {
        const TreeNode& a = t.node(s, piece);
        const TreeNode& b = t.node(s, piece + 1);
        Ring r;
        r.c = a.p + (b.p - a.p) * k;
        r.r = lerpf(a.r, b.r, k);
        r.arc = lerpf(nodeArc[piece], nodeArc[piece + 1], k);
        if (k <= 0.0f) {
            r.t = nodeTan[piece];
            r.u = nodeU[piece];
        } else if (k >= 1.0f) {
            r.t = nodeTan[piece + 1];
            r.u = nodeU[piece + 1];
        } else {
            r.t = pieceDir[piece];
            r.u = pieceU[piece];
        }
        r.v = cross(r.u, r.t);
        return r;
    }
};

struct BarkWriter {
    std::vector<Vertex>& verts;
    std::vector<uint32_t>& idx;
    Vec3 origin; // chunk origin, subtracted from every position
    TreeMeshStats* stats;
    // Per tree / segment:
    uint8_t sideTex = 0, capTex = 0;
    uint8_t tint[3] = {128, 128, 128};
    float wraps = 1.0f;          // bark texture repeats around the circumference
    float uOffset = 0, vOffset = 0;
    float capU = 0, capV = 0;    // whole-number offset: varies procedural end grain

    Vec3 point(const Ring& r, float c, float s) const { return r.c + r.u * (r.r * c) - r.v * (r.r * s) - origin; }

    void tube(const Ring& a, const Ring& b, int sides) {
        float len = std::max(length(b.c - a.c), 1e-3f);
        float slope = (a.r - b.r) / len;
        uint32_t base = (uint32_t)verts.size();
        for (int k = 0; k <= sides; ++k) {
            float ang = kTwoPi * (float)k / (float)sides;
            float c = std::cos(ang), s = std::sin(ang);
            Vec3 na = normalize(a.u * c - a.v * s + a.t * slope);
            Vec3 nb = normalize(b.u * c - b.v * s + b.t * slope);
            float u = uOffset + wraps * (float)k / (float)sides;
            verts.push_back(barkVert(point(a, c, s), na, u, vOffset - a.arc, sideTex, tint));
            verts.push_back(barkVert(point(b, c, s), nb, u, vOffset - b.arc, sideTex, tint));
        }
        for (int k = 0; k < sides; ++k) {
            uint32_t a0 = base + 2 * k, b0 = a0 + 1, a1 = a0 + 2, b1 = a0 + 3;
            idx.insert(idx.end(), {a0, a1, b1, a0, b1, b0});
        }
        if (stats) ++stats->spans;
    }

    // facing = +1: cap faces along the tangent (end of a span), -1: against it.
    void cap(const Ring& r, int sides, float facing) {
        Vec3 n = r.t * facing;
        uint32_t c = (uint32_t)verts.size();
        // End grain fills the unit square: centre (0.5, 0.5), bark ring at the edge.
        verts.push_back(barkVert(r.c - origin, n, capU + 0.5f, capV + 0.5f, capTex, tint));
        for (int k = 0; k < sides; ++k) {
            float ang = kTwoPi * (float)k / (float)sides;
            float c = std::cos(ang), s = std::sin(ang);
            verts.push_back(barkVert(point(r, c, s), n, capU + 0.5f + 0.47f * c, capV + 0.5f + 0.47f * s, capTex, tint));
        }
        for (int k = 0; k < sides; ++k) {
            uint32_t p0 = c + 1 + (uint32_t)k, p1 = c + 1 + (uint32_t)((k + 1) % sides);
            if (facing > 0) idx.insert(idx.end(), {c, p0, p1});
            else idx.insert(idx.end(), {c, p1, p0});
        }
        if (stats) ++stats->caps;
    }
};

struct Span {
    uint32_t piece;
    float k0, k1;
    int x, y, z; // voxel holding the midpoint
    bool drawn;
};

// Parameters in (0,1) where the axis a->b crosses an integer plane.
void voxelCrossings(const Vec3& a, const Vec3& b, std::vector<float>& out) {
    out.clear();
    const float pa[3] = {a.x, a.y, a.z}, pb[3] = {b.x, b.y, b.z};
    for (int ax = 0; ax < 3; ++ax) {
        float d = pb[ax] - pa[ax];
        if (std::fabs(d) < 1e-7f) continue;
        float lo = std::min(pa[ax], pb[ax]), hi = std::max(pa[ax], pb[ax]);
        for (int k = (int)std::floor(lo) + 1; (float)k < hi; ++k) {
            float t = ((float)k - pa[ax]) / d;
            if (t > 1e-5f && t < 1.0f - 1e-5f) out.push_back(t);
        }
    }
    std::sort(out.begin(), out.end());
}

} // namespace

void emitTreeBark(const World& world, const Chunk& chunk, const std::function<bool(float, float, float)>* skip,
                  std::vector<Vertex>& verts, std::vector<uint32_t>& idx, TreeMeshStats* stats) {
    if (chunk.treeKeys.empty()) return;
    BarkWriter w{verts, idx, Vec3((float)(chunk.cx * CHUNK_SIZE), 0.0f, (float)(chunk.cz * CHUNK_SIZE)), stats};

    auto isWood = [&](int x, int y, int z) { return world.getBlock(x, y, z) == TREE_WOOD; };
    auto ownedHere = [&](int x, int z) { return (x >> 4) == chunk.cx && (z >> 4) == chunk.cz; };
    auto skipped = [&](int x, int y, int z) {
        return skip && (*skip)((float)x + 0.5f, (float)y + 0.5f, (float)z + 0.5f);
    };
    auto crossSectionWood = [&](int x, int y, int z, float r) {
        if (isWood(x, y, z)) return true;
        return r >= 0.75f && (isWood(x + 1, y, z) || isWood(x - 1, y, z) || isWood(x, y, z + 1) || isWood(x, y, z - 1));
    };

    SegmentFrames frames;
    std::vector<Span> spans;
    std::vector<float> cuts;
    for (const TreeKey& key : chunk.treeKeys) {
        const TreeSkeleton& t = world.trees.get(key);
        const TreeSpecies& species = treeSpecies(t.species);
        w.sideTex = treeBarkLayer(species.bark);
        w.capTex = treeEndGrainLayer(species.endGrain);
        for (int c = 0; c < 3; ++c) w.tint[c] = encodeTreeTint(t.barkTint[c]);

        // Trunk base: sink the first ring below the lowest ground around the
        // trunk so sloped terrain never shows a gap under the tree.
        int rx = floorToInt(t.root.x), ry = floorToInt(t.root.y), rz = floorToInt(t.root.z);
        bool baseDrawn = crossSectionWood(rx, ry, rz, t.baseRadius) && !skipped(rx, ry, rz);
        float groundMin = t.root.y;
        for (int i = 0; i < 4; ++i) {
            float ox = (i & 1 ? 1.0f : -1.0f) * t.baseRadius, oz = (i & 2 ? 1.0f : -1.0f) * t.baseRadius;
            groundMin = std::min(groundMin, terrainHeight(t.root.x + ox, t.root.z + oz));
        }

        for (const TreeSegment& s : t.segments) {
            if (s.nodeCount < 2) continue;
            frames.build(t, s);
            {
                // Each segment gets its own patch of bark and end grain.
                uint32_t h = t.seed * 0x9E3779B1u + (uint32_t)(&s - t.segments.data()) * 0x85EBCA6Bu;
                h ^= h >> 15;
                h *= 0x2C1B3C6Du;
                h ^= h >> 12;
                w.wraps = std::max(1.0f, std::round(kTwoPi * t.node(s, 0).r));
                w.uOffset = (float)(h & 0xFF) / 256.0f;
                w.vOffset = (float)((h >> 8) & 0xFF) / 16.0f;
                w.capU = (float)((h >> 16) & 0x3F);
                w.capV = (float)((h >> 22) & 0x3F);
            }
            int sides = sidesFor(std::max(t.node(s, 0).r, t.node(s, s.nodeCount - 1).r));

            if (s.kind == SEG_TWIG) {
                const Vec3& a = t.node(s, 0).p;
                const Vec3& b = t.node(s, s.nodeCount - 1).p;
                int ax = floorToInt(a.x), ay = floorToInt(a.y), az = floorToInt(a.z);
                if (!ownedHere(ax, az) || skipped(ax, ay, az)) continue;
                bool drawn = isWood(ax, ay, az) || world.getBlock(floorToInt(b.x), floorToInt(b.y), floorToInt(b.z)) == TREE_LEAF;
                if (!drawn) continue;
                for (uint32_t i = 0; i + 1 < s.nodeCount; ++i)
                    w.tube(frames.at(t, s, i, 0.0f), frames.at(t, s, i, 1.0f), sides);
                w.cap(frames.at(t, s, s.nodeCount - 2, 1.0f), sides, 1.0f);
                if (stats) ++stats->twigs;
                continue;
            }

            // Cut the polyline into one span per voxel the axis passes through.
            spans.clear();
            for (uint32_t i = 0; i + 1 < s.nodeCount; ++i) {
                const TreeNode& a = t.node(s, i);
                const TreeNode& b = t.node(s, i + 1);
                voxelCrossings(a.p, b.p, cuts);
                float k0 = 0.0f;
                for (size_t c = 0; c <= cuts.size(); ++c) {
                    float k1 = c < cuts.size() ? cuts[c] : 1.0f;
                    if (k1 - k0 < 1e-5f) continue;
                    float km = 0.5f * (k0 + k1);
                    Vec3 m = a.p + (b.p - a.p) * km;
                    Span sp{i, k0, k1, floorToInt(m.x), floorToInt(m.y), floorToInt(m.z), false};
                    if (s.kind == SEG_ROOT) sp.drawn = baseDrawn;
                    else sp.drawn = crossSectionWood(sp.x, sp.y, sp.z, lerpf(a.r, b.r, km)) && !skipped(sp.x, sp.y, sp.z);
                    spans.push_back(sp);
                    k0 = k1;
                }
            }

            // Runs of drawn spans on the same straight piece, owned here, become
            // one tube: the voxel cuts only matter where wood is missing.
            for (size_t i = 0; i < spans.size();) {
                const Span& first = spans[i];
                if (!first.drawn || !ownedHere(first.x, first.z)) {
                    ++i;
                    continue;
                }
                size_t j = i;
                while (j + 1 < spans.size() && spans[j + 1].drawn && spans[j + 1].piece == first.piece &&
                       ownedHere(spans[j + 1].x, spans[j + 1].z))
                    ++j;
                Ring a = frames.at(t, s, first.piece, first.k0);
                Ring b = frames.at(t, s, spans[j].piece, spans[j].k1);
                if (s.kind == SEG_TRUNK && i == 0) a.c.y = std::min(a.c.y, groundMin - 0.15f);
                w.tube(a, b, sides);
                if (i > 0 && !spans[i - 1].drawn) w.cap(a, sides, -1.0f);
                bool last = j + 1 == spans.size();
                if ((!last && !spans[j + 1].drawn) || (last && s.kind != SEG_ROOT)) w.cap(b, sides, 1.0f);
                i = j + 1;
            }
        }
    }
}
