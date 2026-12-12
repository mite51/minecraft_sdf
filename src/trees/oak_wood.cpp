// Mesh thick tree wood as a single field. Block faces and the bark surface use
// the same lattice edges, so a mined quarter has a flat, matching cut outline.
#include "tree_mesher.h"
#include "tree_textures.h"
#include "tree_voxelize.h"
#include "../world.h"

#include <array>
#include <map>
#include <set>

namespace {
constexpr int resolution = 6, nodes = resolution + 1;
using Cell = std::array<int, 3>;
struct Limb {
    Vec3 start, axis;
    float invLength2, radius, taper;
};
struct Sample {
    Vec3 p, n;
    float d;
};

Sample sample(Vec3 p, const std::vector<Limb>& limbs, const std::vector<int>& nearby) {
    Sample s{p, {}, 1e6f};
    for (int id : nearby) {
        const Limb& l = limbs[id];
        Vec3 v = p - l.start;
        float u = clampf(dot(v, l.axis) * l.invLength2, 0, 1);
        Vec3 radial = v - l.axis * u;
        float radius = l.radius + l.taper * u;
        float d = length(radial) - radius;
        float k = std::min(0.19f, 0.34f * radius + 0.015f);
        if (d >= s.d + k)
            continue;
        Vec3 n = normalize(radial);
        if (u > 0 && u < 1)
            n = n - l.axis * (l.taper * l.invLength2);
        float h = clampf(0.5f + 0.5f * (s.d - d) / k, 0, 1);
        s.n = s.n * (1 - h) + n * h;
        s.d = lerpf(s.d, d, h) - k * h * (1 - h);
    }
    return s;
}

Sample crossing(const Sample& a, const Sample& b) {
    float u = a.d / (a.d - b.d);
    return {a.p + (b.p - a.p) * u, normalize(a.n + (b.n - a.n) * u), 0};
}

struct BlockMesh {
    const TreeSkeleton& tree;
    Vec3 origin;
    std::vector<Vertex>& verts;
    std::vector<uint32_t>& idx;
    std::array<Sample, nodes * nodes * nodes> samples;
    // Every tetrahedron edge runs between comparable lattice corners.
    // Its smaller node and XYZ step bits uniquely identify the crossing.
    std::array<uint32_t, nodes * nodes * nodes * 7> cache;
    uint8_t tint[3];
    uint8_t bark, endGrain;

    uint32_t vertex(Vec3 p, Vec3 n, bool cut) {
        Vertex v{};
        Vec3 local = p - origin;
        v.pos[0] = local.x;
        v.pos[1] = local.y;
        v.pos[2] = local.z;
        n = normalize(n);
        v.normal[0] = (int8_t)std::lround(n.x * 127);
        v.normal[1] = (int8_t)std::lround(n.y * 127);
        v.normal[2] = (int8_t)std::lround(n.z * 127);
        std::copy_n(tint, 3, v.blend);
        v.layers[0] = cut ? endGrain : bark;
        v.layers[1] = FINISH_TREE;
        if (!cut)
            v.layers[2] = 2; // world-space bark across forks
        else if (n.y == 0) {
            v.layers[2] = 3; // longitudinal split
            v.uv[0] = n.x != 0 ? p.z - tree.root.z : p.x - tree.root.x;
            v.uv[1] = p.y - tree.root.y;
        } else {
            float scale = 0.46f / tree.baseRadius;
            v.uv[0] = 0.5f + (p.x - tree.root.x) * scale;
            v.uv[1] = 0.5f + (p.z - tree.root.z) * scale;
        }
        verts.push_back(v);
        return (uint32_t)verts.size() - 1;
    }

    void triangle(uint32_t a, uint32_t b, uint32_t c, Vec3 outward) {
        auto pos = [&](uint32_t i) {
            auto& p = verts[i].pos;
            return Vec3(p[0], p[1], p[2]);
        };
        Vec3 face = cross(pos(b) - pos(a), pos(c) - pos(a));
        if (dot(face, face) < 1e-16f)
            return;
        if (dot(face, outward) < 0)
            std::swap(b, c);
        idx.insert(idx.end(), {a, b, c});
    }

    uint32_t edge(int a, int b) {
        if (a > b)
            std::swap(a, b);
        int delta = b - a;
        int bits = (delta % nodes) + 2 * ((delta / nodes) % nodes) + 4 * (delta / (nodes * nodes));
        auto& cached = cache[a * 7 + bits - 1];
        if (cached == UINT32_MAX) {
            Sample s = crossing(samples[a], samples[b]);
            cached = vertex(s.p, s.n, false);
        }
        return cached;
    }

    void tetra(int a, int b, int c, int d) {
        int inside[4], outside[4], ni = 0, no = 0;
        for (int j : {a, b, c, d}) {
            if (samples[j].d < 0)
                inside[ni++] = j;
            else
                outside[no++] = j;
        }
        if (!ni || !no)
            return;
        Vec3 outward = samples[outside[0]].p - samples[inside[0]].p;
        if (ni == 2) {
            auto p = edge(inside[0], outside[0]), q = edge(inside[0], outside[1]);
            auto r = edge(inside[1], outside[0]), s = edge(inside[1], outside[1]);
            triangle(p, q, r, outward);
            triangle(q, s, r, outward);
        } else {
            int single = ni == 1 ? inside[0] : outside[0];
            int* rest = ni == 1 ? outside : inside;
            triangle(edge(single, rest[0]), edge(single, rest[1]), edge(single, rest[2]), outward);
        }
    }

    void cutFace(int a, int b, int c, Vec3 normal) {
        int corners[] = {a, b, c};
        uint32_t polygon[4];
        int count = 0;
        for (int i = 0; i < 3; ++i) {
            const Sample &p = samples[corners[i]], &q = samples[corners[(i + 1) % 3]];
            if (p.d < 0)
                polygon[count++] = vertex(p.p, normal, true);
            if ((p.d < 0) != (q.d < 0))
                polygon[count++] = vertex(crossing(p, q).p, normal, true);
        }
        for (int i = 2; i < count; ++i)
            triangle(polygon[0], polygon[i - 1], polygon[i], normal);
    }
};
} // namespace

void emitLargeTreeWood(const World& world, const Chunk& chunk, const TreeSkeleton& t, float groundMin,
                      const std::function<bool(float, float, float)>* skip, std::vector<Vertex>& verts,
                      std::vector<uint32_t>& idx, TreeMeshStats* stats) {
    int ox = chunk.cx * CHUNK_SIZE, oz = chunk.cz * CHUNK_SIZE;
    std::vector<Limb> limbs;
    std::map<Cell, std::vector<int>> blocks;
    for (const TreeSegment& seg : t.segments) {
        if (seg.level > 1 || seg.kind == SEG_TWIG)
            continue;
        for (uint32_t j = 1; j < seg.nodeCount; ++j) {
            TreeNode a = t.node(seg, j - 1), b = t.node(seg, j);
            if (seg.parent < 0 && j == 1)
                a.p.y = std::min(a.p.y, groundMin - 0.15f);
            Vec3 axis = b.p - a.p;
            int id = (int)limbs.size();
            limbs.push_back({a.p, axis, 1 / std::max(dot(axis, axis), 1e-8f), a.r, b.r - a.r});
            // Padding includes the smooth union and a lattice cell on both sides.
            float pad = std::max(a.r, b.r) + 0.55f;
            for (int y = std::max(0, floorToInt(std::min(a.p.y, b.p.y) - pad));
                 y <= std::min(CHUNK_HEIGHT - 1, floorToInt(std::max(a.p.y, b.p.y) + pad)); ++y)
                for (int z = std::max(oz, floorToInt(std::min(a.p.z, b.p.z) - pad));
                     z <= std::min(oz + 15, floorToInt(std::max(a.p.z, b.p.z) + pad)); ++z)
                    for (int x = std::max(ox, floorToInt(std::min(a.p.x, b.p.x) - pad));
                         x <= std::min(ox + 15, floorToInt(std::max(a.p.x, b.p.x) + pad)); ++x)
                        blocks[{x, y, z}].push_back(id);
        }
    }
    if (blocks.empty())
        return;
    std::set<Cell> removed;
    forEachTreeVoxel(t, ox - 1, 0, oz - 1, ox + CHUNK_SIZE, CHUNK_HEIGHT - 1, oz + CHUNK_SIZE,
                     [&](int x, int y, int z, bool wood) {
                         if (wood && world.find(x >> 4, z >> 4) && world.getBlock(x, y, z) == AIR)
                             removed.insert({x, y, z});
                     });
    auto missing = [&](const Cell& c) {
        return removed.count(c) || (skip && (*skip)(c[0] + 0.5f, c[1] + 0.5f, c[2] + 0.5f));
    };
    BlockMesh mesh{t, Vec3((float)ox, 0, (float)oz), verts, idx};
    for (int i = 0; i < 3; ++i)
        mesh.tint[i] = encodeTreeTint(t.barkTint[i]);
    const auto& species = treeSpecies(t.species);
    mesh.bark = treeBarkLayer(species.bark);
    mesh.endGrain = treeEndGrainLayer(species.endGrain);
    const int strides[] = {1, nodes, nodes * nodes};
    for (const auto& [cell, nearby] : blocks) {
        if (missing(cell))
            continue;
        Vec3 base((float)cell[0], (float)cell[1], (float)cell[2]);
        if (sample(base + Vec3(.5f, .5f, .5f), limbs, nearby).d > 1.15f)
            continue;
        auto at = [](int x, int y, int z) { return x + nodes * (y + nodes * z); };
        for (int z = 0; z < nodes; ++z)
            for (int y = 0; y < nodes; ++y)
                for (int x = 0; x < nodes; ++x)
                    mesh.samples[at(x, y, z)] =
                        sample(base + Vec3((float)x, (float)y, (float)z) * (1.0f / resolution), limbs, nearby);
        mesh.cache.fill(UINT32_MAX);
        for (int z = 0; z < resolution; ++z)
            for (int y = 0; y < resolution; ++y)
                for (int x = 0; x < resolution; ++x) {
                    int a = at(x, y, z), far = at(x + 1, y + 1, z + 1);
                    bool sign = mesh.samples[a].d < 0, uniform = true;
                    for (int k = 1; k < 8 && uniform; ++k)
                        uniform = (mesh.samples[a + (k & 1) + nodes * ((k >> 1) & 1) + nodes * nodes * (k >> 2)].d <
                                   0) == sign;
                    if (uniform)
                        continue;
                    for (int i = 0; i < 3; ++i)
                        for (int j = 0; j < 3; ++j)
                            if (i != j)
                                mesh.tetra(a, a + strides[i], a + strides[i] + strides[j], far);
                }
        for (int axis = 0; axis < 3; ++axis)
            for (int side : {-1, 1}) {
                Cell neighbour = cell;
                neighbour[axis] += side;
                if (!missing(neighbour))
                    continue;
                Vec3 normal((float)(axis == 0) * side, (float)(axis == 1) * side, (float)(axis == 2) * side);
                int u = strides[(axis + 1) % 3], v = strides[(axis + 2) % 3];
                size_t before = idx.size();
                for (int j = 0; j < resolution; ++j)
                    for (int i = 0; i < resolution; ++i) {
                        int a = (side > 0 ? resolution * strides[axis] : 0) + i * u + j * v;
                        mesh.cutFace(a, a + u, a + u + v, normal);
                        mesh.cutFace(a, a + v, a + u + v, normal);
                    }
                if (stats && idx.size() != before)
                    ++stats->caps;
            }
    }
}
