#include "sdf_world.h"
#include "sdf/SDFEval.cuh"
#include "terrain_mesh.h"
#include "trees/forest_library.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <set>

namespace {

inline float3 toF3(Vec3 v) { return make_float3(v.x, v.y, v.z); }
inline Vec3 toV3(float3 v) { return {v.x, v.y, v.z}; }

// Margin beyond primitive AABB to also promote neighbor chunks to SDF mode,
// guaranteeing SDF <-> CPU-terrain transitions always lie on untouched terrain!
constexpr float kChunkPromoteMargin = 1.6f;

// Each source chunk holds every placement crossing it. Stamping keeps the first
// cell of equal material, with wood taking precedence over leaves.
std::optional<TreeKey> treeAt(const TreePrefabs::Library& library, const Chunk& chunk,
                              int x, int y, int z, uint8_t material) {
    if (!isTreeBlock(material) || unsigned(y) >= CHUNK_HEIGHT ||
        chunk.get(x & 15, y, z & 15) != material) return {};
    for (const auto& key : chunk.prefabTrees) {
        const auto local = TreePrefabs::localCell(key, x, y, z);
        const auto& cells = library[TreePrefabs::slot(key)].cells;
        for (const auto& cell : cells)
            if (cell.x == local.x && cell.y == local.y && cell.z == local.z && cell.material == material)
                return key;
    }
    return {};
}

} // namespace

SDFPrimitive makeDefaultSDF(PrimitiveType type, Vec3 pos, uint8_t material,
                            OperationType op, float blend, Finish finish) {
    SDFPrimitive p{};
    p.rotation = quatIdentity();
    p.position = toF3(pos);
    p.blendFactor = (op == SDF_UNION_BLEND || op == SDF_SUBTRACT_BLEND || op == SDF_INTERSECT_BLEND)
                        ? std::max(0.05f, blend)
                        : 0.0f;
    p.scale = make_float3(1.0f, 1.0f, 1.0f);
    p.rounding = 0.0f;
    p.annular = 0.0f;
    p.type = (int)type;
    p.operation = (int)op;
    p.displacement = DISP_NONE;
    p.dispParams[0] = 2.0f;
    p.dispParams[1] = 0.12f;
    p.material = (int)material;
    p.finish = (int)finish;

    switch (type) {
        case SDF_BOX:
            p.params[0] = 1.0f; p.params[1] = 1.0f; p.params[2] = 1.0f;
            break;
        case SDF_ROUNDED_BOX:
            p.params[0] = 0.85f; p.params[1] = 0.85f; p.params[2] = 0.85f; p.params[3] = 0.15f;
            break;
        case SDF_SPHERE:
            p.params[0] = 1.25f;
            break;
        case SDF_CYLINDER:
            p.params[0] = 1.5f; p.params[1] = 1.0f; // halfHeight, radius
            break;
        case SDF_CAPSULE:
            p.params[0] = 1.0f; p.params[1] = 0.65f; // halfSegment, radius
            break;
        case SDF_CONE:
            p.params[0] = 2.5f; p.params[1] = 32.0f; // height, halfAngleDeg
            break;
        case SDF_TORUS:
            p.params[0] = 1.6f; p.params[1] = 0.42f; // majorR, minorR
            break;
        case SDF_ELLIPSOID:
            p.params[0] = 1.6f; p.params[1] = 1.0f; p.params[2] = 1.2f;
            break;
        case SDF_HEX_PRISM:
            p.params[0] = 1.1f; p.params[1] = 1.5f; // radius, halfHeight
            break;
        case SDF_TRIANGULAR_PRISM:
            p.params[0] = 1.4f; p.params[1] = 1.5f; // radius, halfDepth
            break;
        case SDF_OCTAHEDRON:
            p.params[0] = 1.4f;
            break;
        case SDF_ROUNDED_CYLINDER:
            p.params[0] = 1.2f; p.params[1] = 0.55f; p.params[2] = 0.18f;
            break;
        case SDF_ROUNDED_CONE:
            p.params[0] = 2.0f; p.params[1] = 1.1f; p.params[2] = 0.35f;
            break;
        default:
            p.params[0] = 1.0f; p.params[1] = 1.0f; p.params[2] = 1.0f;
            break;
    }

    computePrimitiveAABB(p);
    return p;
}

Vec3 primitiveHalfExtents(const SDFPrimitive& p) {
    Vec3 e{1, 1, 1};
    switch (p.type) {
        case SDF_BOX:
            e = {p.params[0], p.params[1], p.params[2]};
            break;
        case SDF_ROUNDED_BOX:
            e = {p.params[0] + p.params[3], p.params[1] + p.params[3], p.params[2] + p.params[3]};
            break;
        case SDF_SPHERE:
            e = {p.params[0], p.params[0], p.params[0]};
            break;
        case SDF_CYLINDER:
            e = {p.params[1], p.params[0], p.params[1]};
            break;
        case SDF_ROUNDED_CYLINDER:
            e = {2.0f * p.params[1], p.params[0] + p.params[2], 2.0f * p.params[1]};
            break;
        case SDF_CAPSULE:
            e = {p.params[1], p.params[0] + p.params[1], p.params[1]};
            break;
        case SDF_CONE: {
            float rad = clampf(p.params[1], 5.0f, 75.0f) * 0.01745329f;
            float r = p.params[0] * std::tan(rad);
            e = {r, p.params[0] * 0.5f, r};
            break;
        }
        case SDF_ROUNDED_CONE: {
            float r = std::max(p.params[1], p.params[2]);
            e = {r, p.params[0] * 0.5f + r * 0.5f, r};
            break;
        }
        case SDF_TORUS:
            e = {p.params[0] + p.params[1], p.params[1], p.params[0] + p.params[1]};
            break;
        case SDF_ELLIPSOID:
            e = {p.params[0], p.params[1], p.params[2]};
            break;
        case SDF_HEX_PRISM:
            e = {p.params[0], p.params[1], p.params[0]};
            break;
        case SDF_TRIANGULAR_PRISM:
            e = {p.params[0] * 0.9f, p.params[0] * 0.7f, p.params[1]};
            break;
        case SDF_OCTAHEDRON:
            e = {p.params[0], p.params[0], p.params[0]};
            break;
        default:
            break;
    }
    return {
        std::max(0.125f, (e.x + p.rounding + p.annular) * p.scale.x),
        std::max(0.125f, (e.y + p.rounding + p.annular) * p.scale.y),
        std::max(0.125f, (e.z + p.rounding + p.annular) * p.scale.z)
    };
}

void setPrimitiveHalfExtent(SDFPrimitive& p, int axis, float halfExt) {
    halfExt = std::clamp(halfExt, 0.125f, 24.0f);
    switch (p.type) {
        case SDF_BOX:
            p.params[axis] = halfExt;
            break;
        case SDF_ROUNDED_BOX: {
            float r = std::min(p.params[3], halfExt * 0.45f);
            p.params[3] = r;
            p.params[axis] = std::max(0.05f, halfExt - r);
            break;
        }
        case SDF_ELLIPSOID:
            p.params[axis] = halfExt;
            break;
        case SDF_SPHERE:
        case SDF_OCTAHEDRON:
            p.params[0] = halfExt;
            break;
        case SDF_CYLINDER:
            if (axis == 1) p.params[0] = halfExt;
            else           p.params[1] = halfExt;
            break;
        case SDF_CAPSULE:
            if (axis == 1) p.params[0] = std::max(0.1f, halfExt - p.params[1]);
            else           p.params[1] = halfExt;
            break;
        case SDF_TORUS:
            if (axis == 1) p.params[1] = std::clamp(halfExt, 0.1f, p.params[0] * 0.9f);
            else           p.params[0] = std::max(0.25f, halfExt - p.params[1]);
            break;
        case SDF_HEX_PRISM:
            if (axis == 1) p.params[1] = halfExt;
            else           p.params[0] = halfExt;
            break;
        case SDF_TRIANGULAR_PRISM:
            if (axis == 2) p.params[1] = halfExt;
            else           p.params[0] = halfExt;
            break;
        case SDF_CONE:
            if (axis == 1) p.params[0] = halfExt * 2.0f;
            else {
                float ang = std::atan2(halfExt, std::max(0.25f, p.params[0])) * 57.29578f;
                p.params[1] = clampf(ang, 8.0f, 70.0f);
            }
            break;
        case SDF_ROUNDED_CYLINDER:
            if (axis == 1) p.params[0] = std::max(0.1f, halfExt - p.params[2]);
            else           p.params[1] = halfExt * 0.5f;
            break;
        case SDF_ROUNDED_CONE:
            if (axis == 1) p.params[0] = halfExt * 2.0f;
            else           p.params[1] = halfExt;
            break;
        default:
            break;
    }
    computePrimitiveAABB(p);
}

// ---- Persistence (world.sdf) -----------------------------------------------

bool saveSDFState(const SDFState& state, const std::filesystem::path& path) {
    std::ofstream out(path);
    if (!out) return false;
    const int version = state.treeLayout == TreeLayout::Unspecified ? 2 :
                        (state.treeLayout == TreeLayout::PrefabsV1 && !state.inferOldTreeEdits ? 4 : 3);
    out << "MINECRAFTSDF " << version << '\n';
    if (version >= 3) out << "TREE_LAYOUT " << int(state.treeLayout) << '\n';
    out << "PRIMS " << state.primitives.size() << "\n";
    for (const auto& p : state.primitives) {
        out << p.id << ' ' << p.type << ' ' << p.operation << ' ' << p.displacement << ' '
            << p.material << ' ' << p.finish << ' '
            << p.position.x << ' ' << p.position.y << ' ' << p.position.z << ' '
            << p.rotation.x << ' ' << p.rotation.y << ' ' << p.rotation.z << ' ' << p.rotation.w << ' '
            << p.scale.x << ' ' << p.scale.y << ' ' << p.scale.z << ' '
            << p.blendFactor << ' ' << p.rounding << ' ' << p.annular << ' '
            << p.params[0] << ' ' << p.params[1] << ' ' << p.params[2] << ' '
            << p.params[3] << ' ' << p.params[4] << ' ' << p.params[5] << ' '
            << p.dispParams[0] << ' ' << p.dispParams[1] << ' ' << p.dispParams[2] << ' ' << p.dispParams[3]
            << '\n';
    }
    out << "PAINT " << state.terrainPaint.size() << "\n";
    for (const auto& kv : state.terrainPaint) {
        out << kv.first.first << ' ' << kv.first.second << ' ' << (int)kv.second << '\n';
    }
    out << "VOXELS " << state.voxelEdits.size() << "\n";
    for (const auto& ve : state.voxelEdits) {
        out << ve.x << ' ' << ve.y << ' ' << ve.z << ' ' << (int)ve.material << ' ' << ve.afterPrimId;
        if (version == 4) {
            if (ve.minedTree) {
                const auto& mined = *ve.minedTree;
                const auto& k = mined.instance;
                out << ' ' << (mined.inferred ? 2 : 1) << ' ' << int(mined.material) << ' '
                    << k.x << ' ' << k.y << ' ' << k.z << ' ' << int(k.species) << ' ' << int(k.age) << ' ' << k.seed;
            } else out << " 0";
        }
        out << '\n';
    }
    return out.good();
}

bool loadSDFState(SDFState& state, const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) return false;
    std::string tag;
    int version = 0;
    if (!(in >> tag >> version) || tag != "MINECRAFTSDF" || version<1 || version>4) return false;

    SDFState next;
    if(version>=3) {
        int layout;
        if(!(in>>tag>>layout) || tag!="TREE_LAYOUT" || layout<0 || layout>int(TreeLayout::PrefabsV1)) return false;
        next.treeLayout=TreeLayout(layout);
    }
    size_t n = 0;
    if (!(in >> tag >> n) || tag != "PRIMS") return false;
    next.primitives.reserve(n);
    int maxPid = 0;
    for (size_t i = 0; i < n; ++i) {
        SDFPrimitive p{};
        if (!(in >> p.id >> p.type >> p.operation >> p.displacement
                 >> p.material >> p.finish
                 >> p.position.x >> p.position.y >> p.position.z
                 >> p.rotation.x >> p.rotation.y >> p.rotation.z >> p.rotation.w
                 >> p.scale.x >> p.scale.y >> p.scale.z
                 >> p.blendFactor >> p.rounding >> p.annular
                 >> p.params[0] >> p.params[1] >> p.params[2]
                 >> p.params[3] >> p.params[4] >> p.params[5]
                 >> p.dispParams[0] >> p.dispParams[1] >> p.dispParams[2] >> p.dispParams[3]))
            return false;
        computePrimitiveAABB(p);
        maxPid = std::max(maxPid, p.id);
        next.primitives.push_back(p);
    }
    if (in >> tag >> n && tag == "PAINT") {
        for (size_t i = 0; i < n; ++i) {
            int wx, wz, f;
            if (!(in >> wx >> wz >> f)) return false;
            next.terrainPaint[{wx, wz}] = Finish(std::clamp(f, 0, 3));
        }
    }
    if (in >> tag >> n && tag == "VOXELS") {
        for (size_t i = 0; i < n; ++i) {
            int x, y, z, m, afterPid = maxPid;
            if (!(in >> x >> y >> z >> m)) return false;
            if (version >= 2) {
                if (!(in >> afterPid)) return false;
            }
            VoxelEdit edit{x, y, z, (uint8_t)m, afterPid};
            if (version == 4) {
                int owner;
                if (!(in >> owner) || owner < 0 || owner > 2) return false;
                if (owner) {
                    TreeKey k;
                    int original, species, age;
                    if (!(in >> original >> k.x >> k.y >> k.z >> species >> age >> k.seed) ||
                        (original != TREE_WOOD && original != TREE_LEAF) ||
                        unsigned(species) >= TREE_SPECIES_COUNT || unsigned(age) >= AGE_COUNT) return false;
                    k.species = uint8_t(species);
                    k.age = uint8_t(age);
                    edit.minedTree = MinedTreeBlock{k, uint8_t(original), owner == 2};
                }
            } else if (m == AIR) next.inferOldTreeEdits = true;
            next.voxelEdits.push_back(edit);
        }
    }
    state = std::move(next);
    return true;
}

// ---- SDFLandscape ----------------------------------------------------------

void SDFLandscape::invalidateBounds(float minX, float minZ, float maxX, float maxZ, bool urgent) {
    int cx0 = floorToInt(minX - kChunkPromoteMargin - 1.0f) >> 4;
    int cz0 = floorToInt(minZ - kChunkPromoteMargin - 1.0f) >> 4;
    int cx1 = floorToInt(maxX + kChunkPromoteMargin + 1.0f) >> 4;
    int cz1 = floorToInt(maxZ + kChunkPromoteMargin + 1.0f) >> 4;
    for (int cz = cz0; cz <= cz1; ++cz) {
        for (int cx = cx0; cx <= cx1; ++cx) {
            if (Chunk* c = terrain.find(cx, cz)) {
                c->dirty = true;
                if (urgent && (c->mesh != nullptr || c->terrainResident)) c->urgent = true;
            }
        }
    }
}

void SDFLandscape::invalidateAllSDFChunks() {
    for (const auto& kv : m_byChunk) {
        if (Chunk* c = terrain.find(kv.first.first, kv.first.second)) {
            c->dirty = true;
            if (c->mesh != nullptr || c->terrainResident) c->urgent = true;
        }
    }
}

void SDFLandscape::rebuildIndex() {
    m_byChunk.clear();
    for (int i = 0; i < (int)state.primitives.size(); ++i) {
        SDFPrimitive& p = state.primitives[i];
        computePrimitiveAABB(p);
        int cx0 = floorToInt(p.aabbMin.x - kChunkPromoteMargin) >> 4;
        int cz0 = floorToInt(p.aabbMin.z - kChunkPromoteMargin) >> 4;
        int cx1 = floorToInt(p.aabbMax.x + kChunkPromoteMargin) >> 4;
        int cz1 = floorToInt(p.aabbMax.z + kChunkPromoteMargin) >> 4;
        for (int cz = cz0; cz <= cz1; ++cz) {
            for (int cx = cx0; cx <= cx1; ++cx) {
                m_byChunk[{cx, cz}].push_back(i);
            }
        }
    }
}

void SDFLandscape::setState(SDFState next) {
    ++treeEditRevision;
    auto touchAll = [&](const SDFState& s) {
        for (const auto& p : s.primitives)
            invalidateBounds(p.aabbMin.x, p.aabbMin.z, p.aabbMax.x, p.aabbMax.z);
        for (const auto& kv : s.terrainPaint)
            invalidateBounds((float)kv.first.first, (float)kv.first.second,
                             (float)(kv.first.first + 1), (float)(kv.first.second + 1));
        for (const auto& ve : s.voxelEdits)
            invalidateBounds((float)ve.x, (float)ve.z, (float)(ve.x + 1), (float)(ve.z + 1));
    };
    touchAll(state);
    if (terrain.trees.prefabs) {
        // Undo/reload can remove a voxel edit. Reconstruct the original columns before replay.
        std::set<std::pair<int, int>> touched;
        for (const auto& v : state.voxelEdits)
            touched.emplace(v.x >> 4, v.z >> 4);
        World base;
        base.settings = terrain.settings;
        base.trees.prefabs = terrain.trees.prefabs;
        if (next.inferOldTreeEdits && next.treeLayout == TreeLayout::PrefabsV1) {
            std::map<std::pair<int, int>, std::vector<VoxelEdit*>> oldHoles;
            for (auto& v : next.voxelEdits)
                if (v.material == AIR && unsigned(v.y) < CHUNK_HEIGHT)
                    oldHoles[{v.x >> 4, v.z >> 4}].push_back(&v);
            for (const auto& [coord, holes] : oldHoles) {
                const auto* c = base.generate(coord.first, coord.second);
                for (auto* v : holes) {
                    auto material = c->get(v->x & 15, v->y, v->z & 15);
                    auto key = treeAt(*base.trees.prefabs, *c, v->x, v->y, v->z, material);
                    if (key) v->minedTree = MinedTreeBlock{*key, material, true};
                }
                base.chunks.clear();
            }
            next.inferOldTreeEdits = false;
        }
        for (auto [cx, cz] : touched)
            if (auto* c = terrain.find(cx, cz)) {
                auto* original = base.generate(cx, cz);
                c->blocks = std::move(original->blocks);
                std::copy_n(original->shapedY, 256, c->shapedY);
                base.chunks.clear();
                ++c->revision;
            }
    }
    state = std::move(next);
    rebuildIndex();
    // Apply voxel edits & terrain paint to already-loaded chunks
    for (auto& kv : terrain.chunks) {
        applyStateToWorldChunk(*kv.second);
    }
    touchAll(state);
}

void SDFLandscape::updatePrimitive(const SDFPrimitive& prim) {
    ++treeEditRevision;
    SDFPrimitive copy = prim;
    computePrimitiveAABB(copy);
    auto it = std::find_if(state.primitives.begin(), state.primitives.end(),
                           [&](const SDFPrimitive& q) { return q.id == copy.id; });
    if (it != state.primitives.end()) {
        invalidateBounds(it->aabbMin.x, it->aabbMin.z, it->aabbMax.x, it->aabbMax.z);
        *it = copy;
    } else {
        state.primitives.push_back(copy);
    }
    rebuildIndex();
    invalidateBounds(copy.aabbMin.x, copy.aabbMin.z, copy.aabbMax.x, copy.aabbMax.z);
}

void SDFLandscape::removePrimitive(int id) {
    auto it = std::find_if(state.primitives.begin(), state.primitives.end(),
                           [&](const SDFPrimitive& q) { return q.id == id; });
    if (it == state.primitives.end()) return;
    float x0 = it->aabbMin.x, z0 = it->aabbMin.z, x1 = it->aabbMax.x, z1 = it->aabbMax.z;
    state.primitives.erase(it);
    ++treeEditRevision;
    rebuildIndex();
    invalidateBounds(x0, z0, x1, z1);
}

void SDFLandscape::setTerrainPaint(int wx, int wz, Finish f) {
    state.terrainPaint[{wx, wz}] = f;
    if (Chunk* c = terrain.find(wx >> 4, wz >> 4)) {
        auto& finish = c->finish[(wz & 15) * CHUNK_SIZE + (wx & 15)];
        if (finish != (uint8_t)f) { finish = (uint8_t)f; ++c->revision; }
    }
    invalidateBounds((float)wx, (float)wz, (float)(wx + 1), (float)(wz + 1));
}

// Edited crowns keep their chunk-clipped cards, including on the far side of a chunk seam.
bool SDFLandscape::prefabCellHidden(int x, int y, int z, uint8_t original) const {
    for (const auto& edit : state.voxelEdits)
        if (edit.x == x && edit.y == y && edit.z == z && edit.material != original) return true;
    float3 p = make_float3(x + .5f, y + .5f, z + .5f);
    for (const auto& prim : state.primitives)
        if (distToAABB(p, prim.aabbMin, prim.aabbMax) <= .35f && evalSinglePrimitive(prim, p, 0.f) <= .35f) return true;
    return false;
}
bool SDFLandscape::legacyEditsTouchTrees(const SDFState& saved) const {
    World oldWorld, prefabWorld;
    oldWorld.settings = prefabWorld.settings = terrain.settings;
    prefabWorld.trees.prefabs = terrain.trees.prefabs;
    std::map<std::pair<int, int>, std::vector<const VoxelEdit*>> edits;
    for (const auto& edit : saved.voxelEdits) {
        if (unsigned(edit.y) < CHUNK_HEIGHT) edits[{edit.x >> 4, edit.z >> 4}].push_back(&edit);
    }
    for (const auto& [chunk, cells] : edits) {
        for (World* w : {&oldWorld, &prefabWorld}) {
            auto* c = w->generate(chunk.first, chunk.second);
            for (const auto* edit : cells)
                if (isTreeBlock(c->get(edit->x & 15, edit->y, edit->z & 15))) return true;
            w->chunks.clear();
        }
    }
    return false;
}
std::vector<VoxelEdit> SDFState::minedBlocksFor(const TreeKey& instance) const {
    std::vector<VoxelEdit> blocks;
    for (const auto& v : voxelEdits)
        if (v.minedTree && v.minedTree->instance == instance) blocks.push_back(v);
    return blocks;
}

bool SDFState::hasTreeEdit(Vec3 lo, Vec3 hi) const {
    for (const auto& v : voxelEdits)
        if (v.x + 1 >= lo.x && v.x <= hi.x && v.y + 1 >= lo.y && v.y <= hi.y && v.z + 1 >= lo.z && v.z <= hi.z)
            return true;
    for (const auto& p : primitives)
        if (p.aabbMax.x + .5f >= lo.x && p.aabbMin.x - .5f <= hi.x &&
            p.aabbMax.y + .5f >= lo.y && p.aabbMin.y - .5f <= hi.y &&
            p.aabbMax.z + .5f >= lo.z && p.aabbMin.z - .5f <= hi.z) return true;
    return false;
}

std::optional<TreeKey> SDFLandscape::pointedTree(const SDFPick& hit) const {
    if (!terrain.trees.prefabs || !hit.hit || hit.primId || hit.cutterId || !isTreeBlock(hit.material)) return {};
    const auto* c = terrain.find(hit.cellX >> 4, hit.cellZ >> 4);
    if (!c) return {};
    return treeAt(*terrain.trees.prefabs, *c, hit.cellX, hit.cellY, hit.cellZ, hit.material);
}

void SDFLandscape::mineBlock(const SDFPick& hit) {
    if (!hit.hit) return;
    VoxelEdit edit{hit.cellX, hit.cellY, hit.cellZ, AIR};
    if (auto owner = pointedTree(hit)) edit.minedTree = MinedTreeBlock{*owner, hit.material};
    applyVoxelEdit(edit);
}

void SDFLandscape::setVoxelEdit(int bx, int by, int bz, uint8_t mat) {
    applyVoxelEdit({bx, by, bz, mat});
}

void SDFLandscape::applyVoxelEdit(VoxelEdit edit) {
    const int bx = edit.x, bz = edit.z;
    int& by = edit.y;
    const uint8_t mat = edit.material;
    if (by < 1 || by >= CHUNK_HEIGHT - 1) return;

    int cx = bx >> 4, cz = bz >> 4;
    Chunk* c = terrain.find(cx, cz);
    // On non-SDF chunks, if mining a raised sloped top block whose surface rises above shapedY+1,
    // snap the mined cell down to shapedY so click 1 always removes the sloped terrain cap cleanly.
    if (mat == AIR && c && !isSDFChunk(cx, cz)) {
        int lx = bx & 15, lz = bz & 15;
        int sy = c->shapedY[lz * CHUNK_SIZE + lx];
        if (sy >= 0 && by > sy && c->get(lx, by, lz) == AIR) {
            by = sy;
        }
    }

    for (const auto& p : state.primitives) edit.afterPrimId = std::max(edit.afterPrimId, p.id);

    // Erase any prior edit at (bx,by,bz) and append at the chronological end with afterPrimId = maxPid
    auto replaced = [&](const VoxelEdit& v) {
        if (v.x != bx || v.y != by || v.z != bz) return false;
        if (v.minedTree) edit.minedTree = v.minedTree;
        return true;
    };
    state.voxelEdits.erase(std::remove_if(state.voxelEdits.begin(), state.voxelEdits.end(), replaced),
                           state.voxelEdits.end());
    state.voxelEdits.push_back(edit);
    ++treeEditRevision;

    if (c) {
        int lx = bx & 15, lz = bz & 15;
        c->set(lx, by, lz, mat);
        if (mat == AIR && c->shapedY[lz * CHUNK_SIZE + lx] == by) {
            c->shapedY[lz * CHUNK_SIZE + lx] = -1;
        }
    }
    invalidateBounds((float)bx, (float)bz, (float)(bx + 1), (float)(bz + 1));
}

bool SDFLandscape::isSDFChunk(int cx, int cz) const {
    auto it = m_byChunk.find({cx, cz});
    return it != m_byChunk.end() && !it->second.empty();
}

const SDFPrimitive* SDFLandscape::findPrimitive(int id) const {
    for (const auto& p : state.primitives)
        if (p.id == id) return &p;
    return nullptr;
}

SDFPrimitive* SDFLandscape::findPrimitive(int id) {
    for (auto& p : state.primitives)
        if (p.id == id) return &p;
    return nullptr;
}

void SDFLandscape::applyStateToWorldChunk(Chunk& c) {
    int x0 = c.cx * CHUNK_SIZE, z0 = c.cz * CHUNK_SIZE;
    for (const auto& kv : state.terrainPaint) {
        int wx = kv.first.first, wz = kv.first.second;
        if (wx >= x0 && wx < x0 + CHUNK_SIZE && wz >= z0 && wz < z0 + CHUNK_SIZE) {
            auto& finish = c.finish[(wz - z0) * CHUNK_SIZE + (wx - x0)];
            if (finish != (uint8_t)kv.second) { finish = (uint8_t)kv.second; ++c.revision; }
        }
    }
    for (const auto& ve : state.voxelEdits) {
        if (ve.x >= x0 && ve.x < x0 + CHUNK_SIZE && ve.z >= z0 && ve.z < z0 + CHUNK_SIZE &&
            ve.y >= 0 && ve.y < CHUNK_HEIGHT) {
            int lx = ve.x - x0, lz = ve.z - z0;
            c.set(lx, ve.y, lz, ve.material);
            if (ve.material == AIR && c.shapedY[lz * CHUNK_SIZE + lx] == ve.y) {
                c.shapedY[lz * CHUNK_SIZE + lx] = -1;
                ++c.revision;
            }
        }
    }
}

TerrainChunkUpload SDFLandscape::buildTerrainUpload(int cx, int cz, bool generateMissing) {
    TerrainChunkUpload up{};
    up.chunkOriginX = cx * CHUNK_SIZE;
    up.chunkOriginZ = cz * CHUNK_SIZE;
    up.enabled = true;

    // Ensure 3x3 chunk neighborhood exists for exact agreed corner heights
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (generateMissing && !terrain.find(cx + dx, cz + dz)) {
                Chunk* gen = terrain.generate(cx + dx, cz + dz);
                applyStateToWorldChunk(*gen);
            }
        }
    }

    // Fill 21x21 agreed corner heights matching World::columnShape
    for (int gz = 0; gz < TERRAIN_GRID_CORNERS; ++gz) {
        for (int gx = 0; gx < TERRAIN_GRID_CORNERS; ++gx) {
            int wx = up.chunkOriginX - TERRAIN_HALO + gx;
            int wz = up.chunkOriginZ - TERRAIN_HALO + gz;
            // Read corner height from the column owning (wx, wz)
            ColumnShape cs = terrain.columnShape(wx, wz);
            if (cs.shapedY >= 0) {
                up.cornerH[gz * TERRAIN_GRID_CORNERS + gx] = (float)cs.shapedY + cs.h[0];
            } else {
                up.cornerH[gz * TERRAIN_GRID_CORNERS + gx] = terrainHeight((float)wx, (float)wz);
            }
        }
    }

    // Fill 20x20 column materials and finishes
    for (int gz = 0; gz < TERRAIN_GRID_COLS; ++gz) {
        for (int gx = 0; gx < TERRAIN_GRID_COLS; ++gx) {
            int wx = up.chunkOriginX - TERRAIN_HALO + gx;
            int wz = up.chunkOriginZ - TERRAIN_HALO + gz;
            Chunk* c = terrain.find(wx >> 4, wz >> 4);
            int idx = gz * TERRAIN_GRID_COLS + gx;
            if (c) {
                int lx = wx & 15, lz = wz & 15;
                int sy = c->shapedY[lz * CHUNK_SIZE + lx];
                up.shapedY[idx] = (int16_t)sy;
                up.colFinish[idx] = c->finish[lz * CHUNK_SIZE + lx];
                uint8_t mat = (sy >= 0) ? c->get(lx, sy, lz) : (uint8_t)DIRT;
                up.colMat[idx] = (mat == AIR) ? (uint8_t)DIRT : mat;
            } else {
                up.shapedY[idx] = 48;
                up.colFinish[idx] = 1;
                up.colMat[idx] = DIRT;
            }
        }
    }
    return up;
}

std::vector<VoxelOpGPU> SDFLandscape::collectVoxelOps(int cx, int cz) const {
    std::vector<VoxelOpGPU> ops;
    int x0 = cx * CHUNK_SIZE - TERRAIN_HALO;
    int z0 = cz * CHUNK_SIZE - TERRAIN_HALO;
    int x1 = cx * CHUNK_SIZE + CHUNK_SIZE + TERRAIN_HALO;
    int z1 = cz * CHUNK_SIZE + CHUNK_SIZE + TERRAIN_HALO;
    for (const auto& ve : state.voxelEdits) {
        if (ve.x >= x0 && ve.x < x1 && ve.z >= z0 && ve.z < z1) {
            VoxelOpGPU op{};
            op.center = make_float3(ve.x + 0.5f, ve.y + 0.5f, ve.z + 0.5f);
            op.material = (int)ve.material;
            op.afterPrimId = ve.afterPrimId;
            ops.push_back(op);
        }
    }
    // Insertion sort (stable, O(n) on already-chronological edits, avoids MSVC aligned_storage limit on alignas(16))
    for (size_t i = 1; i < ops.size(); ++i) {
        VoxelOpGPU key = ops[i];
        size_t j = i;
        while (j > 0 && ops[j - 1].afterPrimId > key.afterPrimId) {
            ops[j] = ops[j - 1];
            --j;
        }
        ops[j] = key;
    }
    return ops;
}

std::vector<SDFPrimitive> SDFLandscape::collectChunkPrimitives(int cx, int cz) const {
    std::vector<SDFPrimitive> out;
    auto it = m_byChunk.find({cx, cz});
    if (it == m_byChunk.end()) return out;
    out.reserve(it->second.size());
    for (int idx : it->second) {
        out.push_back(state.primitives[idx]);
    }
    return out;
}

void SDFLandscape::mesh(const Chunk& chunk, std::vector<Vertex>& outVerts, std::vector<uint32_t>& outIndices,
                        bool computeMetrics) {
    // Ensure paint & voxel edits are reflected on chunk before meshing
    applyStateToWorldChunk(const_cast<Chunk&>(chunk));

    if (!isSDFChunk(chunk.cx, chunk.cz)) {
        TerrainMesh::meshChunk(terrain, chunk, outVerts, outIndices);
        return;
    }

    TerrainChunkUpload tf = buildTerrainUpload(chunk.cx, chunk.cz);
    std::vector<VoxelOpGPU> vOps = collectVoxelOps(chunk.cx, chunk.cz);
    std::vector<SDFPrimitive> prims = collectChunkPrimitives(chunk.cx, chunk.cz);

    // Compute tight Y bounds covering terrain surface + overlapping SDFs + voxel edits
    float yMin = 1e9f, yMax = -1e9f;
    for (float h : tf.cornerH) {
        yMin = std::min(yMin, h);
        yMax = std::max(yMax, h);
    }
    for (const auto& p : prims) {
        yMin = std::min(yMin, p.aabbMin.y);
        yMax = std::max(yMax, p.aabbMax.y);
    }
    for (const auto& vo : vOps) {
        yMin = std::min(yMin, vo.center.y - 2.5f);
        yMax = std::max(yMax, vo.center.y + 2.5f);
    }
    yMin = std::max(1.0f, std::floor(yMin - 2.5f));
    yMax = std::min((float)(CHUNK_HEIGHT - 1), std::ceil(yMax + 2.5f));

    engine.meshChunk(tf, yMin, yMax, vOps, prims, refineParams, outVerts, outIndices, computeMetrics);
    m_lastBuildMs = engine.lastTimings().totalMs;
    m_lastTris = (int)(outIndices.size() / 3);

    // Append crisp voxel trees (wood/leaf blocks) that aren't swallowed or carved by any SDF primitive
    auto skipTree = [&](float wx, float wy, float wz) -> bool {
        float3 pt = make_float3(wx, wy, wz);
        for (const auto& p : prims) {
            if (distToAABB(pt, p.aabbMin, p.aabbMax) > 0.35f) continue;
            if (evalSinglePrimitive(p, pt, 0.0f) <= 0.35f) return true;
        }
        return false;
    };
    TerrainMesh::appendTreesOnly(terrain, chunk, skipTree, outVerts, outIndices);
}

// ---- Unified Raymarch + Voxel Picking --------------------------------------

SDFPick SDFLandscape::pick(Vec3 origin, Vec3 dir, float range, bool selectCut, bool loadedOnly) {
    SDFPick best{};
    float bestT = range;
    dir = normalize(dir);

    // 1. In Build mode (selectCut=true), allow clicking directly on any subtracted cutter primitive's volume
    int hitCutterId = 0;
    float cutterT = range;
    Vec3 cutterPos{}, cutterNorm{};
    if (selectCut) {
        for (const auto& p : state.primitives) {
            if (p.operation != SDF_SUBTRACT && p.operation != SDF_SUBTRACT_BLEND) continue;
            // Ray-AABB slab test
            float tMin = 0.05f, tMax = cutterT;
            const float oArr[3] = {origin.x, origin.y, origin.z};
            const float dArr[3] = {dir.x, dir.y, dir.z};
            const float bMin[3] = {p.aabbMin.x, p.aabbMin.y, p.aabbMin.z};
            const float bMax[3] = {p.aabbMax.x, p.aabbMax.y, p.aabbMax.z};
            bool hitBox = true;
            for (int a = 0; a < 3; ++a) {
                if (std::fabs(dArr[a]) < 1e-8f) {
                    if (oArr[a] < bMin[a] || oArr[a] > bMax[a]) { hitBox = false; break; }
                } else {
                    float inv = 1.0f / dArr[a];
                    float t0 = (bMin[a] - oArr[a]) * inv;
                    float t1 = (bMax[a] - oArr[a]) * inv;
                    if (t0 > t1) std::swap(t0, t1);
                    tMin = std::max(tMin, t0);
                    tMax = std::min(tMax, t1);
                    if (tMin > tMax) { hitBox = false; break; }
                }
            }
            if (!hitBox) continue;

            // Sphere trace inside this cutter's AABB
            float t = tMin;
            for (int step = 0; step < 48 && t <= tMax; ++step) {
                float3 pt = toF3(origin + dir * t);
                float d = evalSinglePrimitive(p, pt, 0.0f);
                if (d < 0.015f) {
                    // Only count if we're not starting deep inside it and it's nearer than prior hits
                    if (t < cutterT) {
                        cutterT = t;
                        hitCutterId = p.id;
                        cutterPos = toV3(pt);
                        // Finite-diff normal of cutter
                        const float eps = 0.01f;
                        float gx = evalSinglePrimitive(p, pt + make_float3(eps, 0, 0), 0) - evalSinglePrimitive(p, pt - make_float3(eps, 0, 0), 0);
                        float gy = evalSinglePrimitive(p, pt + make_float3(0, eps, 0), 0) - evalSinglePrimitive(p, pt - make_float3(0, eps, 0), 0);
                        float gz = evalSinglePrimitive(p, pt + make_float3(0, 0, eps), 0) - evalSinglePrimitive(p, pt - make_float3(0, 0, eps), 0);
                        cutterNorm = normalize({gx, gy, gz});
                    }
                    break;
                }
                t += std::max(0.02f, d * 0.85f);
            }
        }
    }

    // 2. Sphere-trace / step through unified terrain + SDFs + tree voxels
    // Cache current chunk's TerrainChunkUpload & active primitives as ray moves across chunks
    int curCX = INT32_MAX, curCZ = INT32_MAX;
    TerrainChunkUpload curTF{};
    std::vector<VoxelOpGPU> curVO;
    std::vector<SDFPrimitive> curPrims;
    SDFSceneGPU curScene{};

    auto loadChunkFor = [&](float x, float z) {
        int cx = floorToInt(x) >> 4;
        int cz = floorToInt(z) >> 4;
        if (cx == curCX && cz == curCZ) return;
        curCX = cx; curCZ = cz;
        curTF = buildTerrainUpload(cx, cz, !loadedOnly);
        curVO = collectVoxelOps(cx, cz);
        curPrims = collectChunkPrimitives(cx, cz);
        curScene.terrain.chunkOriginX = curTF.chunkOriginX;
        curScene.terrain.chunkOriginZ = curTF.chunkOriginZ;
        curScene.terrain.enabled = 1;
        curScene.terrain.d_cornerH = curTF.cornerH;
        curScene.terrain.d_colMat = curTF.colMat;
        curScene.terrain.d_colFinish = curTF.colFinish;
        curScene.terrain.d_shapedY = curTF.shapedY;
        curScene.d_voxelOps = curVO.empty() ? nullptr : curVO.data();
        curScene.numVoxelOps = (unsigned int)curVO.size();
        curScene.d_primitives = curPrims.empty() ? nullptr : curPrims.data();
        curScene.numPrimitives = (unsigned int)curPrims.size();
        curScene.time = 0.0f;
    };

    float t = 0.08f;
    for (int step = 0; step < 1200 && t < bestT; ++step) {
        Vec3 pos = origin + dir * t;
        if (loadedOnly) {
            const auto* c = terrain.find(floorToInt(pos.x) >> 4, floorToInt(pos.z) >> 4);
            if (!c || (!c->mesh && !c->terrainResident)) { t += .25f; continue; }
        }
        loadChunkFor(pos.x, pos.z);

        int bx = floorToInt(pos.x), by = floorToInt(pos.y), bz = floorToInt(pos.z);
        uint8_t vox = terrain.getBlock(bx, by, bz);

        // On ordinary (non-SDF) chunks, pick directly against exact voxel grid + shaped terrain cap
        // so deep mining/tunnelling never stalls on heightfield residuals or voxel boundaries.
        if (curPrims.empty()) {
            const Chunk* ch = terrain.find(curCX, curCZ);
            int sy = ch ? ch->shapedY[(bz & 15) * CHUNK_SIZE + (bx & 15)] : -1;
            bool hitOrdinary = false;
            Vec3 hitPos = pos;
            Vec3 hitN{0, 1, 0};
            uint8_t hitMat = vox;
            int hitCellY = by;

            if (sy >= 0 && by >= sy) {
                int tMat = 0, tFin = 0;
                float dTerr = evalTerrainHeightfield(toF3(pos), curScene.terrain, tMat, tFin);
                if (dTerr <= 0.015f) {
                    hitOrdinary = true;
                    hitMat = (uint8_t)std::clamp(tMat, 0, (int)BLOCK_COUNT - 1);
                    hitCellY = sy;
                    // Estimate surface normal from heightfield gradient
                    const float eps = 0.02f;
                    int dm, df;
                    float dx = evalTerrainHeightfield(toF3(pos + Vec3{eps,0,0}), curScene.terrain, dm, df) -
                               evalTerrainHeightfield(toF3(pos - Vec3{eps,0,0}), curScene.terrain, dm, df);
                    float dy = evalTerrainHeightfield(toF3(pos + Vec3{0,eps,0}), curScene.terrain, dm, df) -
                               evalTerrainHeightfield(toF3(pos - Vec3{0,eps,0}), curScene.terrain, dm, df);
                    float dz = evalTerrainHeightfield(toF3(pos + Vec3{0,0,eps}), curScene.terrain, dm, df) -
                               evalTerrainHeightfield(toF3(pos - Vec3{0,0,eps}), curScene.terrain, dm, df);
                    hitN = normalize({dx, dy, dz});
                } else if (vox != AIR && by > sy) {
                    hitOrdinary = true;
                }
            } else if (vox != AIR) {
                hitOrdinary = true;
            }

            if (hitOrdinary) {
                if (vox != AIR && (sy < 0 || by != sy)) {
                    // Refine entry onto voxel face using previous step
                    Vec3 prev = origin + dir * std::max(0.0f, t - 0.04f);
                    Vec3 rel = {prev.x - (bx + 0.5f), prev.y - (by + 0.5f), prev.z - (bz + 0.5f)};
                    float ax = std::fabs(rel.x), ay = std::fabs(rel.y), az = std::fabs(rel.z);
                    if (ax >= ay && ax >= az) hitN = {rel.x > 0 ? 1.f : -1.f, 0, 0};
                    else if (ay >= az)        hitN = {0, rel.y > 0 ? 1.f : -1.f, 0};
                    else                      hitN = {0, 0, rel.z > 0 ? 1.f : -1.f};
                    hitMat = vox;
                    hitCellY = by;
                }
                best = {true, hitPos, hitN, 0, 0, hitMat, bx, hitCellY, bz};
                bestT = t;
                break;
            }
            // Step fast through open air (<= 0.45 blk never skips a 1x1x1 placed block), fine near/below surface
            int dm, df;
            float dTerr = evalTerrainHeightfield(toF3(pos), curScene.terrain, dm, df);
            float adv = (dTerr > 2.5f) ? std::min(dTerr * 0.6f, 0.45f) : 0.04f;
            t += adv;
            continue;
        }

        // On SDF chunks: check crisp tree voxel hit (logs/leaves, placed or generated)
        if (isWoodBlock(vox) || isLeafBlock(vox)) {
            bool swallowed = false;
            float3 ptC = make_float3(bx + 0.5f, by + 0.5f, bz + 0.5f);
            for (const auto& p : curPrims) {
                if (evalSinglePrimitive(p, ptC, 0.0f) <= 0.35f) { swallowed = true; break; }
            }
            if (!swallowed) {
                Vec3 rel = {pos.x - (bx + 0.5f), pos.y - (by + 0.5f), pos.z - (bz + 0.5f)};
                Vec3 n{0, 1, 0};
                float ax = std::fabs(rel.x), ay = std::fabs(rel.y), az = std::fabs(rel.z);
                if (ax >= ay && ax >= az) n = {rel.x > 0 ? 1.f : -1.f, 0, 0};
                else if (ay >= az)        n = {0, rel.y > 0 ? 1.f : -1.f, 0};
                else                      n = {0, 0, rel.z > 0 ? 1.f : -1.f};
                best = {true, pos, n, 0, 0, vox, bx, by, bz};
                bestT = t;
                break;
            }
        }

        SDFEvalResult r = evalUnifiedSDF(toF3(pos), curScene);
        if (r.dist < 0.012f) {
            float lo = std::max(0.0f, t - 0.12f), hi = t;
            for (int b = 0; b < 5; ++b) {
                float mid = 0.5f * (lo + hi);
                Vec3 mp = origin + dir * mid;
                loadChunkFor(mp.x, mp.z);
                if (evalUnifiedSDF(toF3(mp), curScene).dist < 0.0f) hi = mid;
                else lo = mid;
            }
            float tHit = 0.5f * (lo + hi);
            Vec3 hitPos = origin + dir * tHit;
            loadChunkFor(hitPos.x, hitPos.z);
            SDFEvalResult hr = evalUnifiedSDF(toF3(hitPos), curScene);
            float3 gn = evalSDFGradient(toF3(hitPos), curScene, 0.008f);
            Vec3 hitN = toV3(gn);
            Vec3 inPt = hitPos - hitN * 0.08f;
            best = {true, hitPos, hitN, hr.primID > 0 ? hr.primID : 0, 0,
                    (uint8_t)std::clamp(hr.material, 0, (int)BLOCK_COUNT - 1),
                    floorToInt(inPt.x), floorToInt(inPt.y), floorToInt(inPt.z)};
            if (best.primId > 0) {
                const SDFPrimitive* hp = findPrimitive(best.primId);
                if (hp && (hp->operation == SDF_SUBTRACT || hp->operation == SDF_SUBTRACT_BLEND)) {
                    best.cutterId = hp->id;
                }
            }
            bestT = tHit;
            break;
        }

        float adv = std::clamp(r.dist * 0.8f, 0.025f, 0.45f);
        t += adv;
    }

    // If we hit a cutter opening closer than (or nearly flush with) the solid behind it, surface cutterId!
    if (selectCut && hitCutterId > 0 && cutterT < bestT + 0.05f) {
        if (!best.hit || cutterT < bestT - 0.02f) {
            best.hit = true;
            best.position = cutterPos;
            best.normal = cutterNorm;
            best.cutterId = hitCutterId;
            best.primId = hitCutterId;
        } else {
            best.cutterId = hitCutterId;
        }
    }

    return best;
}
