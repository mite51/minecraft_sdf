#include "terrain_mesh.h"
#include "trees/tree_mesher.h"

#include <algorithm>
#include <cmath>

namespace {

inline int8_t packNorm(float v) {
    return (int8_t)std::lround(clampf(v, -1.0f, 1.0f) * 127.0f);
}

inline uint8_t packU8(float v) {
    return (uint8_t)std::lround(clampf(v, 0.0f, 1.0f) * 255.0f);
}

inline Vertex makeVert(Vec3 localPos, Vec3 n, float u, float v,
                       uint8_t baseTex, uint8_t finishId, uint8_t fringeDepth, uint8_t finTex,
                       uint8_t bGrass = 0, uint8_t bSnow = 0, uint8_t cGrass = 255, uint8_t cSnow = 255) {
    Vertex vert{};
    vert.pos[0] = localPos.x;
    vert.pos[1] = localPos.y;
    vert.pos[2] = localPos.z;
    vert.normal[0] = packNorm(n.x);
    vert.normal[1] = packNorm(n.y);
    vert.normal[2] = packNorm(n.z);
    vert.normal[3] = 0;
    vert.uv[0] = u;
    vert.uv[1] = v;
    vert.blend[0] = bGrass;
    vert.blend[1] = bSnow;
    vert.blend[2] = cGrass;
    vert.blend[3] = cSnow;
    vert.layers[0] = baseTex;
    vert.layers[1] = finishId;
    vert.layers[2] = fringeDepth;
    vert.layers[3] = finTex;
    return vert;
}

inline void emitTri(std::vector<Vertex>& verts, std::vector<uint32_t>& idx,
                    const Vertex& a, const Vertex& b, const Vertex& c) {
    uint32_t base = (uint32_t)verts.size();
    verts.push_back(a);
    verts.push_back(b);
    verts.push_back(c);
    idx.push_back(base + 0);
    idx.push_back(base + 1);
    idx.push_back(base + 2);
}

inline void emitQuad(std::vector<Vertex>& verts, std::vector<uint32_t>& idx,
                     const Vertex& v0, const Vertex& v1, const Vertex& v2, const Vertex& v3) {
    uint32_t base = (uint32_t)verts.size();
    verts.push_back(v0);
    verts.push_back(v1);
    verts.push_back(v2);
    verts.push_back(v3);
    idx.push_back(base + 0);
    idx.push_back(base + 1);
    idx.push_back(base + 2);
    idx.push_back(base + 0);
    idx.push_back(base + 2);
    idx.push_back(base + 3);
}

inline uint32_t hashLeaf3(int x, int y, int z) {
    uint32_t h = (uint32_t)x * 374761393u ^ (uint32_t)y * 668265263u ^ (uint32_t)z * 2147483647u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

// Smooth 12-sided cylindrical tree trunk segment (with optional organic root flare into sloped terrain)
void emitRoundLog(std::vector<Vertex>& verts, std::vector<uint32_t>& idx,
                  int lx, int lz, float y0, float y1,
                  float rBot, float rTop,
                  bool emitTopCap, bool emitBotCap) {
    constexpr int kSides = 12;
    constexpr float kTwoPi = 6.28318530718f;
    const BlockInfo& bi = blockInfo(LOG);
    const float cx = (float)lx + 0.5f;
    const float cz = (float)lz + 0.5f;
    const float dy = std::max(0.01f, y1 - y0);
    const float slopeY = (rBot - rTop) / dy;

    float cs[kSides + 1], sn[kSides + 1];
    for (int k = 0; k <= kSides; ++k) {
        float a = kTwoPi * ((float)k / (float)kSides);
        cs[k] = std::cos(a);
        sn[k] = std::sin(a);
    }

    for (int k = 0; k < kSides; ++k) {
        Vec3 n0 = normalize({cs[k],     slopeY, -sn[k]});
        Vec3 n1 = normalize({cs[k + 1], slopeY, -sn[k + 1]});
        Vec3 p0b = {cx + rBot * cs[k],     y0, cz - rBot * sn[k]};
        Vec3 p1b = {cx + rBot * cs[k + 1], y0, cz - rBot * sn[k + 1]};
        Vec3 p1t = {cx + rTop * cs[k + 1], y1, cz - rTop * sn[k + 1]};
        Vec3 p0t = {cx + rTop * cs[k],     y1, cz - rTop * sn[k]};
        emitQuad(verts, idx,
                 makeVert(p0b, n0, 0.0f, 1.0f, bi.side, 0, 0, 0),
                 makeVert(p1b, n1, 0.0f, 1.0f, bi.side, 0, 0, 0),
                 makeVert(p1t, n1, 0.0f, 1.0f, bi.side, 0, 0, 0),
                 makeVert(p0t, n0, 0.0f, 1.0f, bi.side, 0, 0, 0));
    }

    if (emitTopCap) {
        Vec3 nUp = {0, 1, 0};
        uint32_t cIdx = (uint32_t)verts.size();
        verts.push_back(makeVert({cx, y1, cz}, nUp, -1.0f, 1.0f, bi.top, 0, 0, 0));
        for (int k = 0; k < kSides; ++k) {
            verts.push_back(makeVert({cx + rTop * cs[k], y1, cz - rTop * sn[k]}, nUp, -1.0f, 1.0f, bi.top, 0, 0, 0));
        }
        for (int k = 0; k < kSides; ++k) {
            idx.push_back(cIdx);
            idx.push_back(cIdx + 1u + (uint32_t)k);
            idx.push_back(cIdx + 1u + (uint32_t)((k + 1) % kSides));
        }
    }

    if (emitBotCap) {
        Vec3 nDn = {0, -1, 0};
        uint32_t cIdx = (uint32_t)verts.size();
        verts.push_back(makeVert({cx, y0, cz}, nDn, 0.0f, 1.0f, bi.bottom, 0, 0, 0));
        for (int k = 0; k < kSides; ++k) {
            verts.push_back(makeVert({cx + rBot * cs[k], y0, cz - rBot * sn[k]}, nDn, 0.0f, 1.0f, bi.bottom, 0, 0, 0));
        }
        for (int k = 0; k < kSides; ++k) {
            idx.push_back(cIdx);
            idx.push_back(cIdx + 1u + (uint32_t)((k + 1) % kSides));
            idx.push_back(cIdx + 1u + (uint32_t)k);
        }
    }
}

// Plump 2x2-subdivided spherified-cube foliage puff for rounded, organic leaf blocks
void emitRoundedLeaves(std::vector<Vertex>& verts, std::vector<uint32_t>& idx,
                       int lx, int y, int lz, int wx, int wz) {
    const BlockInfo& bi = blockInfo(LEAVES);
    uint32_t h = hashLeaf3(wx, y, wz);
    auto rf = [](uint32_t v) { return ((float)(v & 0xFFu) / 255.0f) * 2.0f - 1.0f; };

    Vec3 center = {
        (float)lx + 0.5f + rf(h)       * 0.05f,
        (float)y  + 0.5f + rf(h >> 8)  * 0.04f,
        (float)lz + 0.5f + rf(h >> 16) * 0.05f
    };
    float baseR = 0.63f + rf(h >> 24) * 0.04f;
    float rx = baseR * 1.05f;
    float ry = baseR * 0.96f;
    float rz = baseR * 1.05f;

    struct FaceBasis { Vec3 n, u, v; };
    static const FaceBasis faces[6] = {
        {{ 1, 0, 0}, { 0, 0,-1}, { 0, 1, 0}}, // +X
        {{-1, 0, 0}, { 0, 0, 1}, { 0, 1, 0}}, // -X
        {{ 0, 1, 0}, { 1, 0, 0}, { 0, 0,-1}}, // +Y
        {{ 0,-1, 0}, { 1, 0, 0}, { 0, 0, 1}}, // -Y
        {{ 0, 0, 1}, { 1, 0, 0}, { 0, 1, 0}}, // +Z
        {{ 0, 0,-1}, {-1, 0, 0}, { 0, 1, 0}}  // -Z
    };

    for (const auto& f : faces) {
        Vertex grid[3][3];
        for (int iv = 0; iv < 3; ++iv) {
            float fv = (float)iv - 1.0f; // -1, 0, +1
            for (int iu = 0; iu < 3; ++iu) {
                float fu = (float)iu - 1.0f;
                Vec3 q = f.n + f.u * fu + f.v * fv;
                Vec3 s = normalize(q);
                // Spherified rounded-cube blend (78% sphere, 22% cube) for soft pillowy leaf blocks
                Vec3 rDir = {
                    (q.x * 0.80f) * 0.22f + s.x * 0.78f,
                    (q.y * 0.80f) * 0.22f + s.y * 0.78f,
                    (q.z * 0.80f) * 0.22f + s.z * 0.78f
                };
                Vec3 pos = {
                    center.x + rDir.x * rx,
                    center.y + rDir.y * ry,
                    center.z + rDir.z * rz
                };
                Vec3 norm = normalize({s.x / rx, s.y / ry, s.z / rz});
                grid[iv][iu] = makeVert(pos, norm, -1.0f, 1.0f, bi.top, 0, 0, 0);
            }
        }
        for (int iv = 0; iv < 2; ++iv) {
            for (int iu = 0; iu < 2; ++iu) {
                emitQuad(verts, idx,
                         grid[iv][iu],
                         grid[iv][iu + 1],
                         grid[iv + 1][iu + 1],
                         grid[iv + 1][iu]);
            }
        }
    }
}

inline uint8_t columnFinish(const World& world, int wx, int wz) {
    const Chunk* c = world.find(wx >> 4, wz >> 4);
    if (!c) return 0;
    return c->finish[(wz & 15) * CHUNK_SIZE + (wx & 15)];
}

inline int columnShapedY(const World& world, int wx, int wz) {
    const Chunk* c = world.find(wx >> 4, wz >> 4);
    if (!c) return -1;
    return c->shapedY[(wz & 15) * CHUNK_SIZE + (wx & 15)];
}

// Compute corner grass/snow spread blend weights for bare stone/dirt/sand terrain tops
inline void cornerSpread(const World& world, int wx, int wz, int cornerX, int cornerZ,
                         uint8_t myMat, uint8_t myFinish,
                         uint8_t& outGrass, uint8_t& outSnow) {
    outGrass = 0;
    outSnow = 0;
    bool canGrass = (myFinish == 0) && (myMat == DIRT || myMat == STONE || myMat == SAND);
    bool canSnow  = (myFinish == 0 || myFinish == 1) && (myMat == DIRT || myMat == STONE || myMat == SAND || myMat == GRASS);
    if (!canGrass && !canSnow) return;

    int cx = wx + cornerX;
    int cz = wz + cornerZ;
    for (int dz = -1; dz <= 0; ++dz) {
        for (int dx = -1; dx <= 0; ++dx) {
            int nx = cx + dx;
            int nz = cz + dz;
            if (nx == wx && nz == wz) continue;
            uint8_t nf = columnFinish(world, nx, nz);
            if (canGrass && nf == 1) outGrass = 255;
            if (canSnow  && nf == 2) outSnow = 255;
        }
    }
}

inline void emitBlockFace(std::vector<Vertex>& verts, std::vector<uint32_t>& idx,
                          int lx, int y, int lz, int face, uint8_t mat,
                          uint8_t finishId = 0, float dropAvail = 1.0f) {
    const BlockInfo& bi = blockInfo(mat);
    uint8_t baseTex = (face == 2) ? bi.top : (face == 3 ? bi.bottom : bi.side);
    FinishInfo fi = sdfFinishInfo(finishId);
    uint8_t finId = (face == 2 || (face != 3 && finishId != 0)) ? finishId : 0;

    float x0 = (float)lx, x1 = (float)(lx + 1);
    float y0 = (float)y,  y1 = (float)(y + 1);
    float z0 = (float)lz, z1 = (float)(lz + 1);

    Vec3 p[4], n;
    switch (face) {
        case 0: // +X
            n = {1, 0, 0};
            p[0] = {x1, y0, z1}; p[1] = {x1, y0, z0}; p[2] = {x1, y1, z0}; p[3] = {x1, y1, z1};
            break;
        case 1: // -X
            n = {-1, 0, 0};
            p[0] = {x0, y0, z0}; p[1] = {x0, y0, z1}; p[2] = {x0, y1, z1}; p[3] = {x0, y1, z0};
            break;
        case 2: // +Y
            n = {0, 1, 0};
            p[0] = {x0, y1, z1}; p[1] = {x1, y1, z1}; p[2] = {x1, y1, z0}; p[3] = {x0, y1, z0};
            break;
        case 3: // -Y
            n = {0, -1, 0};
            p[0] = {x0, y0, z0}; p[1] = {x1, y0, z0}; p[2] = {x1, y0, z1}; p[3] = {x0, y0, z1};
            break;
        case 4: // +Z
            n = {0, 0, 1};
            p[0] = {x0, y0, z1}; p[1] = {x1, y0, z1}; p[2] = {x1, y1, z1}; p[3] = {x0, y1, z1};
            break;
        default: // -Z
            n = {0, 0, -1};
            p[0] = {x1, y0, z0}; p[1] = {x0, y0, z0}; p[2] = {x0, y1, z0}; p[3] = {x1, y1, z0};
            break;
    }

    float uTop = (face == 2) ? -1.0f : 0.0f;
    float uBot = (face == 2) ? -1.0f : 1.0f;
    Vertex v0 = makeVert(p[0], n, uBot, dropAvail, baseTex, finId, fi.fringeDepth, fi.texture);
    Vertex v1 = makeVert(p[1], n, uBot, dropAvail, baseTex, finId, fi.fringeDepth, fi.texture);
    Vertex v2 = makeVert(p[2], n, uTop, dropAvail, baseTex, finId, fi.fringeDepth, fi.texture);
    Vertex v3 = makeVert(p[3], n, uTop, dropAvail, baseTex, finId, fi.fringeDepth, fi.texture);
    emitQuad(verts, idx, v0, v1, v2, v3);
}

// Compute the highest solid surface height at a shared edge of a column
inline void columnTopEdgeHeights(const World& world, int wx, int wz, float outH[4]) {
    const ColumnShape cs = world.columnShape(wx, wz);
    if (cs.shapedY >= 0) {
        for (int i = 0; i < 4; ++i) outH[i] = (float)cs.shapedY + cs.h[i];
    } else {
        for (int i = 0; i < 4; ++i) outH[i] = -1.0f;
    }
}

} // namespace

namespace TerrainMesh {

void meshChunk(const World& world, const Chunk& chunk,
               std::vector<Vertex>& outVerts,
               std::vector<uint32_t>& outIndices) {
    outVerts.clear();
    outIndices.clear();

    const int ox = chunk.cx * CHUNK_SIZE;
    const int oz = chunk.cz * CHUNK_SIZE;

    for (int lz = 0; lz < CHUNK_SIZE; ++lz) {
        for (int lx = 0; lx < CHUNK_SIZE; ++lx) {
            const int wx = ox + lx;
            const int wz = oz + lz;
            const int sy = chunk.shapedY[lz * CHUNK_SIZE + lx];
            const uint8_t colFin = chunk.finish[lz * CHUNK_SIZE + lx];

            float topH[4] = {0, 0, 0, 0};
            if (sy >= 0) {
                world.blockTopHeights(wx, sy, wz, topH);
            }

            // 1. Shaped top terrain cap + exposed sides if sloped/stepped against neighbors
            if (sy >= 0) {
                uint8_t topMat = chunk.get(lx, sy, lz);
                if (topMat != AIR) {
                    const BlockInfo& bi = blockInfo(topMat);
                    FinishInfo fi = sdfFinishInfo(colFin);
                    float yC[4] = {
                        (float)sy + topH[0],
                        (float)sy + topH[1],
                        (float)sy + topH[2],
                        (float)sy + topH[3]
                    };
                    Vec3 cPos[4] = {
                        {(float)lx,     yC[0], (float)lz},
                        {(float)(lx+1), yC[1], (float)lz},
                        {(float)lx,     yC[2], (float)(lz+1)},
                        {(float)(lx+1), yC[3], (float)(lz+1)}
                    };

                    // Same diagonal selection as MineCraftBrush geometry.cpp
                    int tris[2][3] = {{0, 2, 1}, {1, 2, 3}};
                    if (std::fabs(topH[0] - topH[3]) < std::fabs(topH[1] - topH[2])) {
                        tris[0][0] = 0; tris[0][1] = 2; tris[0][2] = 3;
                        tris[1][0] = 0; tris[1][1] = 3; tris[1][2] = 1;
                    }

                    uint8_t bg[4], bs[4];
                    for (int k = 0; k < 4; ++k) {
                        cornerSpread(world, wx, wz, k & 1, k >> 1, topMat, colFin, bg[k], bs[k]);
                    }

                    // Compute smooth corner normals from heightmap lattice (matches MineCraftBrush)
                    auto latticeH = [&](int cx, int cz) -> float {
                        const Chunk* nc = world.find(cx >> 4, cz >> 4);
                        return nc ? nc->cornerH[(cz & 15) * CORNERS + (cx & 15)] : terrainHeight((float)cx, (float)cz);
                    };
                    Vec3 smoothN[4];
                    for (int k = 0; k < 4; ++k) {
                        int kx = wx + (k & 1), kz = wz + (k >> 1);
                        smoothN[k] = normalize({
                            (latticeH(kx - 1, kz) - latticeH(kx + 1, kz)) * 0.5f,
                            1.0f,
                            (latticeH(kx, kz - 1) - latticeH(kx, kz + 1)) * 0.5f
                        });
                    }

                    // Emit the 2 top triangles (check normal slope eligibility for finish)
                    for (auto& tri : tris) {
                        Vec3 p0 = cPos[tri[0]], p1 = cPos[tri[1]], p2 = cPos[tri[2]];
                        Vec3 faceN = normalize(cross(p1 - p0, p2 - p0));
                        if (faceN.y < 0) faceN = faceN * -1.0f;
                        uint8_t effFin = (colFin != 0 && faceN.y >= fi.minNormalY) ? colFin : 0;
                        FinishInfo efi = sdfFinishInfo(effFin);
                        auto pickN = [&](int cornerIdx) {
                            return dot(faceN, smoothN[cornerIdx]) > 0.4226f ? smoothN[cornerIdx] : faceN;
                        };
                        Vertex v0 = makeVert(p0, pickN(tri[0]), -1.0f, 1.0f, bi.top, effFin, efi.fringeDepth, efi.texture, bg[tri[0]], bs[tri[0]]);
                        Vertex v1 = makeVert(p1, pickN(tri[1]), -1.0f, 1.0f, bi.top, effFin, efi.fringeDepth, efi.texture, bg[tri[1]], bs[tri[1]]);
                        Vertex v2 = makeVert(p2, pickN(tri[2]), -1.0f, 1.0f, bi.top, effFin, efi.fringeDepth, efi.texture, bg[tri[2]], bs[tri[2]]);
                        emitTri(outVerts, outIndices, v0, v1, v2);
                    }

                    // Check the 4 horizontal sides of the shaped top block for exposed skirts/cliffs
                    struct SideDef {
                        int dx, dz;
                        int cA, cB;      // my corner indices in CCW outward order
                        int nA, nB;      // matching neighbor corner indices
                        Vec3 normal;
                    };
                    static const SideDef sides[4] = {
                        { 1,  0, 3, 1, 2, 0, { 1, 0,  0}}, // +X
                        {-1,  0, 0, 2, 1, 3, {-1, 0,  0}}, // -X
                        { 0,  1, 2, 3, 0, 1, { 0, 0,  1}}, // +Z
                        { 0, -1, 1, 0, 3, 2, { 0, 0, -1}}  // -Z
                    };

                    for (const auto& sd : sides) {
                        int nx = wx + sd.dx, nz = wz + sd.dz;
                        float myTopA = yC[sd.cA], myTopB = yC[sd.cB];
                        float myBot  = (float)sy;

                        float nTopA = myBot, nTopB = myBot;
                        int nsy = columnShapedY(world, nx, nz);
                        if (nsy >= 0) {
                            float nh[4];
                            columnTopEdgeHeights(world, nx, nz, nh);
                            nTopA = nh[sd.nA];
                            nTopB = nh[sd.nB];
                        } else {
                            // Neighbor was mined: check solid block at sy
                            if (world.getBlock(nx, sy, nz) != AIR) {
                                nTopA = nTopB = (float)(sy + 1);
                            }
                        }

                        // Matching top edges do not imply a solid neighbor below its cap:
                        // mining a cubic cell beneath a higher neighboring cap exposes this
                        // column's stretched side. Keep the full side, as for a cliff; the
                        // neighboring solid blocks hide the portions outside the excavation.
                        bool neighborUndercut = false;
                        if (nsy > sy) {
                            const float highestEdge = std::max(myTopA, myTopB);
                            for (int y = sy; y < nsy && (float)y < highestEdge - 1e-4f; ++y) {
                                if (world.getBlock(nx, y, nz) == AIR) {
                                    neighborUndercut = true;
                                    break;
                                }
                            }
                        }

                        // Emit exposed wall strip whenever my top rises above neighbor's top
                        // or mining exposes rock beneath that neighbor's still-intact cap.
                        // Always anchor the wall bottom flush to myBot (= sy) so sloped cliffs never
                        // leave triangular sky holes when one corner dips below myBot and the other is above.
                        bool emittedWall = false;
                        if ((neighborUndercut || myTopA > nTopA + 1e-4f || myTopB > nTopB + 1e-4f) &&
                            ((myTopA - myBot) > 1e-4f || (myTopB - myBot) > 1e-4f)) {
                            float visBotA = std::max(myBot, std::min(myTopA, nTopA));
                            float visBotB = std::max(myBot, std::min(myTopB, nTopB));
                            float availA = std::max(0.05f, myTopA - visBotA);
                            float availB = std::max(0.05f, myTopB - visBotB);
                            float fullA = std::max(0.0f, myTopA - myBot);
                            float fullB = std::max(0.0f, myTopB - myBot);
                            Vec3 pA_top = cPos[sd.cA];
                            Vec3 pB_top = cPos[sd.cB];
                            Vec3 pA_bot = {pA_top.x, myBot, pA_top.z};
                            Vec3 pB_bot = {pB_top.x, myBot, pB_top.z};

                            uint8_t baseSide = (topMat == GRASS) ? (uint8_t)TEX_DIRT : bi.side;
                            Vertex v0 = makeVert(pA_bot, sd.normal, fullA, availA, baseSide, colFin, fi.fringeDepth, fi.texture);
                            Vertex v1 = makeVert(pB_bot, sd.normal, fullB, availB, baseSide, colFin, fi.fringeDepth, fi.texture);
                            Vertex v2 = makeVert(pB_top, sd.normal, 0.0f,  availB, baseSide, colFin, fi.fringeDepth, fi.texture);
                            Vertex v3 = makeVert(pA_top, sd.normal, 0.0f,  availA, baseSide, colFin, fi.fringeDepth, fi.texture);
                            emitQuad(outVerts, outIndices, v0, v1, v2, v3);
                            emittedWall = true;
                        }

                        // Watertight chunk-perimeter downward skirt: seals T-junction pinholes where
                        // an ordinary heightfield chunk meets an adaptive SDF chunk along a curved hillside.
                        bool onChunkBorder = (sd.dx ==  1 && lx == CHUNK_SIZE - 1) ||
                                             (sd.dx == -1 && lx == 0) ||
                                             (sd.dz ==  1 && lz == CHUNK_SIZE - 1) ||
                                             (sd.dz == -1 && lz == 0);
                        if (onChunkBorder && !emittedWall) {
                            const float skirtDrop = 0.18f;
                            Vec3 pA_top = cPos[sd.cA];
                            Vec3 pB_top = cPos[sd.cB];
                            Vec3 pA_bot = {pA_top.x, pA_top.y - skirtDrop, pA_top.z};
                            Vec3 pB_bot = {pB_top.x, pB_top.y - skirtDrop, pB_top.z};
                            Vec3 nA = smoothN[sd.cA];
                            Vec3 nB = smoothN[sd.cB];
                            uint8_t effFinA = (colFin != 0 && nA.y >= fi.minNormalY) ? colFin : 0;
                            uint8_t effFinB = (colFin != 0 && nB.y >= fi.minNormalY) ? colFin : 0;
                            FinishInfo efiA = sdfFinishInfo(effFinA);
                            FinishInfo efiB = sdfFinishInfo(effFinB);
                            Vertex v0 = makeVert(pA_bot, nA, -1.0f, 1.0f, bi.top, effFinA, efiA.fringeDepth, efiA.texture, bg[sd.cA], bs[sd.cA]);
                            Vertex v1 = makeVert(pB_bot, nB, -1.0f, 1.0f, bi.top, effFinB, efiB.fringeDepth, efiB.texture, bg[sd.cB], bs[sd.cB]);
                            Vertex v2 = makeVert(pB_top, nB, -1.0f, 1.0f, bi.top, effFinB, efiB.fringeDepth, efiB.texture, bg[sd.cB], bs[sd.cB]);
                            Vertex v3 = makeVert(pA_top, nA, -1.0f, 1.0f, bi.top, effFinA, efiA.fringeDepth, efiA.texture, bg[sd.cA], bs[sd.cA]);
                            emitQuad(outVerts, outIndices, v0, v1, v2, v3);
                        }
                    }

                    // Bottom face of shaped block if mined out underneath
                    if (sy > 0 && chunk.get(lx, sy - 1, lz) == AIR) {
                        emitBlockFace(outVerts, outIndices, lx, sy, lz, 3, topMat, 0);
                    }
                }
            }

            // 2. Ordinary cubic blocks below shapedY (when exposed by mining) and above shapedY (trees, placed blocks)
            // Precompute the 4 horizontal neighbor columns once so underground blocks behind tall sloped
            // mountain/hillside caps never emit unseeable floating cube faces beneath the ground.
            struct NbrCol {
                int dx, dz;
                int nA, nB;
                int faceId;
                bool loaded;
                int nsy;
                bool shapedSolid;
                float nTopA, nTopB;
            };
            NbrCol nbrs[4] = {
                { 1,  0, 2, 0, 0, false, -1, false, -1.0f, -1.0f}, // +X
                {-1,  0, 1, 3, 1, false, -1, false, -1.0f, -1.0f}, // -X
                { 0,  1, 0, 1, 4, false, -1, false, -1.0f, -1.0f}, // +Z
                { 0, -1, 3, 2, 5, false, -1, false, -1.0f, -1.0f}  // -Z
            };
            for (auto& nb : nbrs) {
                int nx = wx + nb.dx, nz = wz + nb.dz;
                const Chunk* nc = world.find(nx >> 4, nz >> 4);
                if (!nc) continue;
                nb.loaded = true;
                int nlx = nx & 15, nlz = nz & 15;
                nb.nsy = nc->shapedY[nlz * CHUNK_SIZE + nlx];
                if (nb.nsy >= 0 && nc->get(nlx, nb.nsy, nlz) != AIR) {
                    nb.shapedSolid = true;
                    float nh[4];
                    columnTopEdgeHeights(world, nx, nz, nh);
                    nb.nTopA = nh[nb.nA];
                    nb.nTopB = nh[nb.nB];
                }
            }

            for (int y = 0; y < CHUNK_HEIGHT; ++y) {
                if (y == sy) continue;
                uint8_t b = chunk.get(lx, y, lz);
                if (b == AIR) continue;

                bool topCovered = (y + 1 < CHUNK_HEIGHT) && (chunk.get(lx, y + 1, lz) != AIR);
                bool botCovered = (y == 0) ||
                    ((y - 1 == sy && sy >= 0 && chunk.get(lx, sy, lz) != AIR)
                        ? (std::min({topH[0], topH[1], topH[2], topH[3]}) >= 1.0f - 1e-4f)
                        : (chunk.get(lx, y - 1, lz) != AIR));

                auto sideCovered = [&](const NbrCol& nb) -> bool {
                    if (!nb.loaded) {
                        // Don't emit tall subterranean stone curtains along the outer rim of the loaded radius
                        return (sy >= 0 && y < sy);
                    }
                    if (nb.shapedSolid && y >= nb.nsy) {
                        // Neighbor's sloped/alpine terrain cap is solid from nb.nsy up to (nTopA, nTopB)
                        if (nb.nTopA >= (float)(y + 1) - 1e-4f && nb.nTopB >= (float)(y + 1) - 1e-4f) {
                            return true;
                        }
                        // Above or partially exposed past neighbor's shaped cap: only occluded by a full block above nsy
                        return (y > nb.nsy) && (world.getBlock(wx + nb.dx, y, wz + nb.dz) != AIR);
                    }
                    return world.getBlock(wx + nb.dx, y, wz + nb.dz) != AIR;
                };

                if (b == TREE_WOOD) continue; // drawn by emitTreeBark
                if (b == LOG) {
                    bool isRoot = (y == sy + 1 && sy >= 0);
                    float y0 = (float)y;
                    float y1 = (float)(y + 1);
                    float rBot = 0.42f;
                    float rTop = 0.42f;
                    if (isRoot) {
                        float minH = std::min({topH[0], topH[1], topH[2], topH[3]});
                        y0 = std::min(y0, (float)sy + minH) - 0.08f;
                        rBot = 0.50f; // Gentle organic root flare into sloped terrain
                    }
                    bool logAbove = (y + 1 < CHUNK_HEIGHT) && isWoodBlock(chunk.get(lx, y + 1, lz));
                    bool logBelow = (y > 0) && isWoodBlock(chunk.get(lx, y - 1, lz));
                    emitRoundLog(outVerts, outIndices, lx, lz, y0, y1, rBot, rTop, !logAbove, !isRoot && !logBelow && !botCovered);
                    continue;
                }

                if (b == TREE_LEAF) continue; // drawn by emitTreeCanopy
                if (isLeafBlock(b)) {
                    bool buried = (y + 1 < CHUNK_HEIGHT && isLeafBlock(chunk.get(lx, y + 1, lz))) &&
                                  (y > 0 && isLeafBlock(chunk.get(lx, y - 1, lz))) &&
                                  isLeafBlock(world.getBlock(wx + 1, y, wz)) &&
                                  isLeafBlock(world.getBlock(wx - 1, y, wz)) &&
                                  isLeafBlock(world.getBlock(wx, y, wz + 1)) &&
                                  isLeafBlock(world.getBlock(wx, y, wz - 1));
                    if (!buried) {
                        emitRoundedLeaves(outVerts, outIndices, lx, y, lz, wx, wz);
                    }
                    continue;
                }

                if (!sideCovered(nbrs[0])) emitBlockFace(outVerts, outIndices, lx, y, lz, 0, b);
                if (!sideCovered(nbrs[1])) emitBlockFace(outVerts, outIndices, lx, y, lz, 1, b);
                if (!topCovered)           emitBlockFace(outVerts, outIndices, lx, y, lz, 2, b);
                if (!botCovered)           emitBlockFace(outVerts, outIndices, lx, y, lz, 3, b);
                if (!sideCovered(nbrs[2])) emitBlockFace(outVerts, outIndices, lx, y, lz, 4, b);
                if (!sideCovered(nbrs[3])) emitBlockFace(outVerts, outIndices, lx, y, lz, 5, b);
            }
        }
    }
    emitTreeBark(world, chunk, nullptr, outVerts, outIndices);
    emitTreeCanopy(world, chunk, nullptr, outVerts, outIndices);
}

void meshGeneratedTrees(const World& world, const Chunk& chunk,
                        std::vector<Vertex>& outVerts, std::vector<uint32_t>& outIndices) {
    outVerts.clear();
    outIndices.clear();
    emitTreeBark(world, chunk, nullptr, outVerts, outIndices);
    emitTreeCanopy(world, chunk, nullptr, outVerts, outIndices);
}

void appendTreesOnly(const World& world, const Chunk& chunk,
                     const std::function<bool(float x, float y, float z)>& skipFn,
                     std::vector<Vertex>& outVerts,
                     std::vector<uint32_t>& outIndices) {
    const int ox = chunk.cx * CHUNK_SIZE;
    const int oz = chunk.cz * CHUNK_SIZE;

    // match: LOG = any wood block, LEAVES = any leaf block.
    auto isBlockAt = [&](int wx, int y, int wz, uint8_t match) -> bool {
        if (y < 0 || y >= CHUNK_HEIGHT) return false;
        uint8_t got = world.getBlock(wx, y, wz);
        if (match == LOG ? !isWoodBlock(got) : !isLeafBlock(got)) return false;
        if (skipFn && skipFn(wx + 0.5f, y + 0.5f, wz + 0.5f)) return false;
        return true;
    };

    for (int lz = 0; lz < CHUNK_SIZE; ++lz) {
        for (int lx = 0; lx < CHUNK_SIZE; ++lx) {
            const int wx = ox + lx;
            const int wz = oz + lz;
            const int sy = chunk.shapedY[lz * CHUNK_SIZE + lx];
            float topH[4] = {1, 1, 1, 1};
            if (sy >= 0) world.blockTopHeights(wx, sy, wz, topH);

            for (int y = 0; y < CHUNK_HEIGHT; ++y) {
                uint8_t b = chunk.get(lx, y, lz);
                if (!isWoodBlock(b) && !isLeafBlock(b)) continue;
                if (isTreeBlock(b)) continue; // generated trees: emitTreeBark / emitTreeCanopy
                if (skipFn && skipFn(wx + 0.5f, y + 0.5f, wz + 0.5f)) continue;

                if (b == TREE_WOOD) continue; // drawn by emitTreeBark
                if (b == LOG) {
                    bool isRoot = (y == sy + 1 && sy >= 0);
                    float y0 = (float)y;
                    float y1 = (float)(y + 1);
                    float rBot = 0.42f;
                    float rTop = 0.42f;
                    if (isRoot) {
                        float minH = std::min({topH[0], topH[1], topH[2], topH[3]});
                        y0 = std::min(y0, (float)sy + minH) - 0.08f;
                        rBot = 0.50f;
                    }
                    bool logAbove = isBlockAt(wx, y + 1, wz, LOG);
                    bool logBelow = isBlockAt(wx, y - 1, wz, LOG);
                    emitRoundLog(outVerts, outIndices, lx, lz, y0, y1, rBot, rTop, !logAbove, !isRoot && !logBelow);
                } else {
                    bool buried = isBlockAt(wx + 1, y, wz, LEAVES) &&
                                  isBlockAt(wx - 1, y, wz, LEAVES) &&
                                  isBlockAt(wx, y + 1, wz, LEAVES) &&
                                  isBlockAt(wx, y - 1, wz, LEAVES) &&
                                  isBlockAt(wx, y, wz + 1, LEAVES) &&
                                  isBlockAt(wx, y, wz - 1, LEAVES);
                    if (!buried) {
                        emitRoundedLeaves(outVerts, outIndices, lx, y, lz, wx, wz);
                    }
                }
            }
        }
    }
    emitTreeBark(world, chunk, skipFn ? &skipFn : nullptr, outVerts, outIndices);
    emitTreeCanopy(world, chunk, skipFn ? &skipFn : nullptr, outVerts, outIndices);
}

} // namespace TerrainMesh
