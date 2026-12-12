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
    const TreeSkeleton* tree = nullptr;
    const TreeSegment* socket = nullptr;
    float blendWidth = 0;

    Vec3 point(const Ring& r, float c, float s) const { return r.c + r.u * (r.r * c) - r.v * (r.r * s) - origin; }

    Vertex sideVertex(const Ring& ring, float c, float s, Vec3 normal, float u) const {
        Vec3 p = point(ring, c, s);
        if (socket && ring.arc < 8.0f * blendWidth) {
            // Sample the parent as a union of tapered capsules. Ease the emerging
            // limb onto that surface in a narrow collar, fading inside the wood.
            float distance = 1e9f;
            Vec3 parentNormal;
            for (uint32_t j = 1; j < socket->nodeCount; ++j) {
                const TreeNode& a = tree->node(*socket, j - 1);
                const TreeNode& b = tree->node(*socket, j);
                Vec3 span = b.p - a.p, offset = p + origin - a.p;
                float len2 = std::max(dot(span, span), 1e-8f);
                float t = clampf(dot(offset, span) / len2, 0, 1);
                Vec3 radial = offset - span * t;
                float d = length(radial) - lerpf(a.r, b.r, t);
                if (d < distance) {
                    distance = d;
                    parentNormal = normalize(normalize(radial) + span * ((a.r - b.r) / len2));
                }
            }
            float k = blendWidth;
            float fade = smoothstepf(-2*k, -k, distance) * (1 - smoothstepf(5*k, 8*k, ring.arc));
            // Polynomial smooth maximum of the parent surface (zero) and the
            // tube's signed height above it. Bury the inner lip just under bark.
            float h = std::max(0.0f, 1.0f - std::fabs(distance) / k);
            float height = std::max(0.0f, distance) + 0.25f*k*h*h;
            float weight = fade * clampf(0.5f - 0.5f*distance/k, 0, 1);
            p += parentNormal * (fade * (height - distance) - 0.05f*k*weight);
            normal = normalize(normal * (1 - weight) + parentNormal * weight);
        }
        return barkVert(p, normal, u, vOffset - ring.arc, sideTex, tint);
    }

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
            verts.push_back(sideVertex(a, c, s, na, u));
            verts.push_back(sideVertex(b, c, s, nb, u));
        }
        for (int k = 0; k < sides; ++k) {
            uint32_t a0 = base + 2 * k, b0 = a0 + 1, a1 = a0 + 2, b1 = a0 + 3;
            idx.insert(idx.end(), {a0, a1, b1});
            if (b.r > 0) idx.insert(idx.end(), {a0, b1, b0});
        }
        if (stats) ++stats->spans;
    }

    // facing = +1: cap faces along the tangent (end of a span), -1: against it.
    void cap(const Ring& r, int sides, float facing) {
        if (r.r <= 0) return;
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

// A flat polygon (triangle fan from p[0]) wound to face along `n`.
void flatFan(BarkWriter& w, const Vec3* p, const float (*uv)[2], int count, const Vec3& n, uint8_t layer) {
    uint32_t base = (uint32_t)w.verts.size();
    for (int i = 0; i < count; ++i) w.verts.push_back(barkVert(p[i] - w.origin, n, uv[i][0], uv[i][1], layer, w.tint));
    Vec3 fn = cross(p[1] - p[0], p[2] - p[0]);
    bool flip = dot(fn, n) < 0;
    for (int i = 1; i + 1 < count; ++i) {
        if (flip) w.idx.insert(w.idx.end(), {base, base + (uint32_t)i + 1, base + (uint32_t)i});
        else w.idx.insert(w.idx.end(), {base, base + (uint32_t)i, base + (uint32_t)i + 1});
    }
}

constexpr int kSquareSub = 4; // arc pieces per quarter-wedge

// A large tree's 2x2 trunk (TreeSegment::square): a vertical axis on a block
// corner, drawn as four quarter-wedges, one per block column. A quarter is
// drawn over every run of levels whose block in its column is still wood;
// faces left open by a missing neighbour (the quarter beside, above or
// below) are closed with cut wood, so mining one block opens exactly it.
void emitSquareTrunk(BarkWriter& w, const TreeSkeleton& t, const TreeSegment& s, float groundMin,
                     const std::function<bool(int, int, int)>& present, const std::function<bool(int, int)>& ownedHere) {
    const TreeNode& n0 = t.node(s, 0);
    const TreeNode& nTop = t.node(s, s.nodeCount - 1);
    const float ax = n0.p.x, az = n0.p.z;
    const int cxBase = (int)std::lround(ax), czBase = (int)std::lround(az); // columns cxBase-1 .. cxBase
    const float yBottom = std::min(n0.p.y, groundMin - 0.15f), yTop = nTop.p.y;
    auto radiusAt = [&](float y) {
        if (y <= n0.p.y) return n0.r;
        for (uint32_t i = 1; i < s.nodeCount; ++i) {
            const TreeNode& a = t.node(s, i - 1);
            const TreeNode& b = t.node(s, i);
            if (y <= b.p.y || i + 1 == s.nodeCount) return lerpf(a.r, b.r, clampf((y - a.p.y) / std::max(1e-4f, b.p.y - a.p.y), 0.0f, 1.0f));
        }
        return nTop.r;
    };
    const int ly0 = floorToInt(n0.p.y), ly1 = floorToInt(yTop - 1e-4f);
    // kSquareSub arc pieces per quarter
    // Quarter k spans angles [k, k+1] * 90 degrees; angle 0 = +x, 90 = +z.
    auto column = [&](int k, int& cx, int& cz) {
        bool px = k == 0 || k == 3, pz = k == 0 || k == 1;
        cx = px ? cxBase : cxBase - 1;
        cz = pz ? czBase : czBase - 1;
    };
    auto has = [&](int k, int ly) {
        if (ly < ly0 || ly > ly1) return false;
        int cx, cz;
        column(((k % 4) + 4) % 4, cx, cz);
        return present(cx, ly, cz);
    };
    auto levelY0 = [&](int ly) { return ly == ly0 ? yBottom : (float)ly; };
    auto levelY1 = [&](int ly) { return ly == ly1 ? yTop : (float)(ly + 1); };
    const float kHalfPi = 1.57079633f;
    const uint8_t side = w.sideTex, cut = w.capTex;

    for (int k = 0; k < 4; ++k) {
        int cx, cz;
        column(k, cx, cz);
        if (!ownedHere(cx, cz)) continue;
        // Runs of present levels: one bark wedge each.
        for (int ly = ly0; ly <= ly1;) {
            if (!has(k, ly)) {
                ++ly;
                continue;
            }
            int run = ly;
            while (run + 1 <= ly1 && has(k, run + 1)) ++run;
            float ya = levelY0(ly), yb = levelY1(run);
            float ra = radiusAt(std::max(ya, n0.p.y)), rb = radiusAt(yb);
            float slope = (ra - rb) / std::max(1e-3f, yb - ya);
            uint32_t base = (uint32_t)w.verts.size();
            for (int i = 0; i <= kSquareSub; ++i) {
                float ang = kHalfPi * ((float)k + (float)i / (float)kSquareSub);
                float c = std::cos(ang), sn = std::sin(ang);
                Vec3 nrm = normalize(Vec3(c, slope, sn));
                float u = w.uOffset + w.wraps * ((float)k + (float)i / (float)kSquareSub) * 0.25f;
                w.verts.push_back(barkVert(Vec3(ax + c * ra, ya, az + sn * ra) - w.origin, nrm, u, w.vOffset - ya, side, w.tint));
                w.verts.push_back(barkVert(Vec3(ax + c * rb, yb, az + sn * rb) - w.origin, nrm, u, w.vOffset - yb, side, w.tint));
            }
            for (int i = 0; i < kSquareSub; ++i) {
                uint32_t a0 = base + 2 * i, b0 = a0 + 1, a1 = a0 + 2, b1 = a0 + 3;
                w.idx.insert(w.idx.end(), {a0, b0, a1, a1, b0, b1});
            }
            if (w.stats) ++w.stats->spans;

            // Quarter-disc caps where the column above / below is gone.
            auto capAt = [&](float y, float r, float facing) {
                Vec3 p[kSquareSub + 2];
                float uv[kSquareSub + 2][2];
                p[0] = Vec3(ax, y, az);
                uv[0][0] = w.capU + 0.5f;
                uv[0][1] = w.capV + 0.5f;
                for (int i = 0; i <= kSquareSub; ++i) {
                    float ang = kHalfPi * ((float)k + (float)i / (float)kSquareSub);
                    float c = std::cos(ang), sn = std::sin(ang);
                    p[i + 1] = Vec3(ax + c * r, y, az + sn * r);
                    uv[i + 1][0] = w.capU + 0.5f + 0.47f * c;
                    uv[i + 1][1] = w.capV + 0.5f + 0.47f * sn;
                }
                flatFan(w, p, uv, kSquareSub + 2, Vec3(0, facing, 0), cut);
                if (w.stats) ++w.stats->caps;
            };
            if (run == ly1 || !has(k, run + 1)) capAt(yb, rb, 1.0f);
            if (ly > ly0) capAt(ya, ra, -1.0f); // the level below is gone (runs end at missing levels)
            ly = run + 1;
        }
        // Flat cut faces toward a missing neighbouring quarter, level by level.
        for (int edge = 0; edge < 2; ++edge) {
            int nb = edge == 0 ? k - 1 : k + 1;
            float ang = kHalfPi * (float)(edge == 0 ? k : k + 1);
            float c = std::cos(ang), sn = std::sin(ang);
            Vec3 tangent(-sn, 0, c);
            Vec3 nrm = edge == 0 ? tangent * -1.0f : tangent;
            for (int ly = ly0; ly <= ly1;) {
                if (!has(k, ly) || has(nb, ly)) {
                    ++ly;
                    continue;
                }
                int run = ly;
                while (run + 1 <= ly1 && has(k, run + 1) && !has(nb, run + 1)) ++run;
                float ya = levelY0(ly), yb = levelY1(run);
                float ra = radiusAt(std::max(ya, n0.p.y)), rb = radiusAt(yb);
                Vec3 p[4] = {Vec3(ax, ya, az), Vec3(ax + c * ra, ya, az + sn * ra), Vec3(ax + c * rb, yb, az + sn * rb),
                             Vec3(ax, yb, az)};
                // Split wood: the end-grain texture's radial profile, stretched up the cut.
                float uv[4][2] = {{w.capU + 0.5f, w.capV + 0.5f},
                                  {w.capU + 0.97f, w.capV + 0.5f},
                                  {w.capU + 0.97f, w.capV + 0.52f},
                                  {w.capU + 0.5f, w.capV + 0.52f}};
                flatFan(w, p, uv, 4, nrm, cut);
                ly = run + 1;
            }
        }
    }
}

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
        float groundMin = t.root.y;
        for (int i = 0; i < 4; ++i) {
            float ox = (i & 1 ? 1.0f : -1.0f) * t.baseRadius, oz = (i & 2 ? 1.0f : -1.0f) * t.baseRadius;
            groundMin = std::min(groundMin, terrainHeight(t.root.x + ox, t.root.z + oz));
        }

        const bool unifiedBase = t.giant;
        if (unifiedBase) emitLargeTreeWood(world, chunk, t, groundMin, skip, verts, idx, stats);
        for (const TreeSegment& s : t.segments) {
            if (unifiedBase && s.level <= 1 && s.kind != SEG_TWIG) continue;
            if (s.nodeCount < 2) continue;
            frames.build(t, s);
            w.tree = &t;
            w.socket = nullptr;
            const TreeNode& bud = t.node(s, 0);
            int bx = floorToInt(bud.p.x), by = floorToInt(bud.p.y), bz = floorToInt(bud.p.z);
            if (s.parent >= 0 && !skipped(bx, by, bz) &&
                (isWood(bx, by, bz) || (t.segments[s.parent].kind == SEG_TWIG && world.getBlock(bx, by, bz) == TREE_LEAF))) {
                w.socket = &t.segments[s.parent];
                w.blendWidth = std::max(0.035f, bud.r * 1.15f);
            }
            auto emitPiece = [&](uint32_t piece, float k0, float k1, int sides, Ring a, const Ring& b) {
                if (w.socket && a.arc < 8.0f * w.blendWidth) {
                    float step = 0.6f * w.blendWidth;
                    for (float arc = (std::floor(a.arc / step) + 1) * step;
                         arc < std::min(b.arc - 0.0001f, 8.0f * w.blendWidth); arc += step) {
                        float fraction = (arc - frames.nodeArc[piece]) / (frames.nodeArc[piece + 1] - frames.nodeArc[piece]);
                        Ring next = frames.at(t, s, piece, clampf(fraction, k0, k1));
                        w.tube(a, next, sides);
                        a = next;
                    }
                }
                w.tube(a, b, sides);
            };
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
            if (s.square) {
                emitSquareTrunk(w, t, s, groundMin,
                                [&](int x, int y, int z) {
                                    // Solid terrain (a column on a slope) hides its quarter anyway;
                                    // only an opened block (air, leaves, glass) cuts the trunk.
                                    uint8_t blk = world.getBlock(x, y, z);
                                    bool solid = blk != AIR && blk != TREE_LEAF && blk != AMBER_GLASS;
                                    return solid && !skipped(x, y, z);
                                }, ownedHere);
                continue;
            }

            if (s.kind == SEG_TWIG) {
                const Vec3& a = t.node(s, 0).p;
                const Vec3& b = t.node(s, s.nodeCount - 1).p;
                int ax = floorToInt(a.x), ay = floorToInt(a.y), az = floorToInt(a.z);
                if (!ownedHere(ax, az) || skipped(ax, ay, az)) continue;
                bool drawn = isWood(ax, ay, az) || world.getBlock(floorToInt(b.x), floorToInt(b.y), floorToInt(b.z)) == TREE_LEAF;
                if (!drawn) continue;
                for (uint32_t i = 0; i + 1 < s.nodeCount; ++i)
                    emitPiece(i, 0, 1, sides, frames.at(t, s, i, 0.0f), frames.at(t, s, i, 1.0f));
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
                    sp.drawn = crossSectionWood(sp.x, sp.y, sp.z, lerpf(a.r, b.r, km)) && !skipped(sp.x, sp.y, sp.z);
                    spans.push_back(sp);
                    k0 = k1;
                }
            }

            // Runs of drawn spans on the same straight piece, owned here, become
            // one tube: the voxel cuts only matter where wood is missing.
            if (w.socket && std::any_of(spans.begin(), spans.end(), [](const Span& span) { return !span.drawn; }))
                w.socket = nullptr; // A mined end must meet its flat cut face exactly.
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
                if (s.kind == SEG_TRUNK && s.parent < 0 && i == 0) a.c.y = std::min(a.c.y, groundMin - 0.15f);
                emitPiece(first.piece, first.k0, spans[j].k1, sides, a, b);
                if (i > 0 && !spans[i - 1].drawn) w.cap(a, sides, -1.0f);
                bool last = j + 1 == spans.size();
                if (last || !spans[j + 1].drawn) w.cap(b, sides, 1.0f);
                i = j + 1;
            }
        }
    }
}
