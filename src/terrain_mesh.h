#pragma once

#include "sdf/SDFTypes.cuh"
#include "vertex.h"
#include "world.h"
#include <functional>
#include <vector>

// Fast CPU mesher for heightmapped voxel terrain chunks (non-SDF chunks)
// and for crisp tree/foliage voxels inside SDF-affected chunks.
namespace TerrainMesh {

// Mesh an entire ordinary (non-SDF) chunk: heightmapped terrain + trees + mined/placed voxels.
void meshChunk(const World& world, const Chunk& chunk,
               std::vector<Vertex>& outVerts,
               std::vector<uint32_t>& outIndices);

// Mesh generated bark and canopy separately from resident GPU terrain.
void meshGeneratedTrees(const World& world, const Chunk& chunk,
                        std::vector<Vertex>& outVerts, std::vector<uint32_t>& outIndices);

// Append only tree blocks (wood / leaf blocks) in an SDF-affected chunk, skipping any block
// whose center is swallowed or carved by SDF primitives (skipFn returns true).
void appendTreesOnly(const World& world, const Chunk& chunk,
                     const std::function<bool(float x, float y, float z)>& skipFn,
                     std::vector<Vertex>& outVerts,
                     std::vector<uint32_t>& outIndices);

} // namespace TerrainMesh
