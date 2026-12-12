"""Adapt the production mesher to snapshot views and a per-column output sink.

Generated at build time: the resident renderer and benchmarks share the math
from terrain_mesh.cpp rather than maintaining a simplified CUDA algorithm.
"""
import pathlib
import re
import sys

root = pathlib.Path(__file__).resolve().parents[1]
mesh = (root / 'src/terrain_mesh.cpp').read_text()
helpers = mesh[mesh.index('inline int8_t packNorm'):mesh.index('} // namespace')]
start = mesh.index('            const int wx = ox + lx;')
# Skeleton bark and canopy are CPU/instanced meshes, outside the column loop.
body = mesh[start:mesh.index('    emitTreeBark(world, chunk, nullptr, outVerts, outIndices);', start)]
assert body.endswith('        }\n    }\n')
body = body[:-len('        }\n    }\n')]
core = helpers + '''\nvoid meshColumn(const World& world, const Chunk& chunk, int lx, int lz,
std::vector<Vertex>& outVerts, std::vector<uint32_t>& outIndices) {
const int ox = chunk.cx * CHUNK_SIZE, oz = chunk.cz * CHUNK_SIZE;
''' + body + '\n}\n'
core = core.replace('            const int wz = oz + lz;', '            const int wz = oz + lz;\n            if (!world.enabled(wx, wz)) return;')
core = core.replace('if (onChunkBorder && !emittedWall)', 'if ((onChunkBorder || world.sdfNeighbor(wx, wz, sd.dx, sd.dz)) && !emittedWall)')
core = core.replace('>> 4', '>> SHIFT').replace('& 15', '& (CHUNK_SIZE - 1)')
core = core.replace('std::vector<Vertex>', 'V').replace('std::vector<uint32_t>', 'I')
core = re.sub(r'^(inline )?(void|int|Vertex|uint32_t|int8_t|uint8_t) (\w+)\(',
              lambda m: ('template<class V, class I>\nSINK_HD' if m[3].startswith('emit') or m[3] == 'meshColumn' else 'HD') + ' inline ' + m[2] + ' ' + m[3] + '(', core, flags=re.M)
core = core.replace('static const ', 'const ')
core = re.sub(r'std::min\(\{([^}]+)\}\)', r'min4(\1)', core)
core = core.replace('std::min', 'bmin').replace('std::max', 'bmax')
core = core.replace('std::lround', 'lroundf').replace('std::fabs', 'fabsf').replace('std::cos', 'cosf').replace('std::sin', 'sinf')

vec = (root / 'src/vecmath.h').read_text().replace('SOURCE_HD ', '')
vec = vec[vec.index('struct Vec3'):vec.index('// Column-major')]
vec = re.sub(r'^(    )?(inline )?(Vec3\(|Vec3\(\)|Vec3 operator|Vec3& operator|float dot|Vec3 cross|float length|Vec3 normalize|float clampf|float lerpf|float smoothstepf|int floorToInt)', r'\1HD \3', vec, flags=re.M)
vec = vec.replace('std::sqrt', 'sqrtf').replace('std::floor', 'floorf').replace('HD Vec3() = default;', 'HD Vec3() {}')
blocks = (root / 'src/blocks.h').read_text()
blocks = blocks[blocks.index('enum Block'):].replace('inline const BlockInfo&', 'HD inline BlockInfo').replace('static const BlockInfo', 'const BlockInfo')
blocks = re.sub(r'^inline (bool|uint8_t) ', r'HD inline \1 ', blocks, flags=re.M)
world = (root / 'src/world.cpp').read_text()
shape = world[world.index('ColumnShape World::columnShape'):]
shape = shape.replace('ColumnShape World::columnShape', 'HD inline ColumnShape World::columnShape').replace('void World::blockTopHeights', 'HD inline void World::blockTopHeights')
shape = shape.replace('>> 4', '>> SHIFT').replace('& 15', '& (CHUNK_SIZE - 1)').replace('Chunk *c =', 'const Chunk *c =')
shape = shape.replace('std::min', 'bmin').replace('std::max', 'bmax')
out = '#pragma once\nnamespace Bench {\n' + vec + blocks + '\n' + (root / 'src/terrain_gpu_snapshot.inl').read_text() + shape + core + '\n}\n'
pathlib.Path(sys.argv[1]).write_text(out)
