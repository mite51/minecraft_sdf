# MineCraftSDF

A standalone C++17, **Vulkan**, and **CUDA 12.8** terrain and SDF construction sandbox that combines:

- **MineCraftBrush's** heightmapped voxel terrain, alpine mountain range, procedural trees, 4 switchable world-space material packs (Procedural, Classic 16×16, Baked 512×512, Generated 512×512), and grass/snow/moss overhang fringes.
- **SDFRefine's** GPU adaptive SDF mesher (Manifold Multi-Vertex Cells with Asymptotic Decider, FlexiCubes-style optimal quad triangulation, adaptive argmax edge splitting, Ohtake Dual–Primal QEF + edge flips, and optional Stage 3.5 Lipschitz-safe Flexi-GN polish).

## Unified Terrain + SDF Architecture (Option B)

- **Untouched chunks** mesh on CPU using the fast heightmapped voxel mesher (`src/terrain_mesh.cpp`).
- **SDF-affected chunks** (any chunk within 1.6 blocks of an SDF primitive's padded AABB) evaluate a unified GPU signed distance field (`src/sdf/SDFEval.cuh`):
  1. Exact piecewise-linear terrain heightfield matching neighboring CPU chunks triangle-for-triangle,
  2. Local mined/placed voxel overrides,
  3. Overlapping SDF primitives applied in **strict authored order** (so you can carve a hillside cave and build arches/pillars inside it).
- Each SDF chunk extracts with a horizontal halo, exports crease-split normals + upward rim-probed grass/snow/moss fringes directly into Vulkan's 32-byte `Vertex` layout (`src/mesh/VulkanExport.cu`), and clips cleanly to `[0, 16] × [0, 16]` with watertight boundary terrain snapping (`src/mesh/ChunkSDFEngine.cpp`).

## Starter Showcase

Launch `build/Release/MineCraftSDF.exe` (or run `build.bat`):

1. **Hillside Arched Stone Workshop & Grotto** (starting view): A smooth-subtracted hillside dugout, rounded-brick workshop straddling a chunk border, arched doorway with torus stone molding, editable arched window cutter, curved vaulted mossy plank roof, twisted ashlar pillar, amber glass lantern, smooth-blended mossy boulders, and a carved hillside cave tunnel.
2. **Round Watchtower & Curved Stone Arch Bridge** (press **F6** or launch with `--tower`): A hollow cylindrical ashlar watchtower on a hexagonal plinth with arched lookout openings, conical snowy spire roof, beacon lantern, and a curved stone arch bridge smoothly blended into the slope.

## Controls

| Control | Action |
|---|---|
| `WASD`, `Space` / `Shift`, `Ctrl` | Fly, rise / descend, boost speed |
| `Tab` / `I` (or `` ` `` / `F1`) | Cycle **Build / Paint / Mine** / open **SDF Inspector & GPU Engine** panel |
| Build `Left` / `Right` click | Select SDF solid or cutter opening (or drag 6 resize handles) / place SDF |
| `Alt` + drag | Slide selected SDF (`Alt+X` vertical, `Alt+Z` depth); `Esc` cancels |
| `Q` / `C` / `G` | Cycle SDF shape (13 primitives) or topper / cycle CSG op (`Union`, `Subtract`, `Smooth Union`, `Smooth Subtract`) / cycle snap grid |
| `R` / `Shift+R` / `Insert` / `Delete` | Rotate 90° Y / tilt 90° X / duplicate / remove selected SDF |
| Paint `Left` / `Right` | Apply or clear Grass / Snow / Moss topper on an SDF primitive or terrain column |
| Mine `Left` / `Right` | Mine or place a 1×1×1 block (carves both terrain and SDF structures, digs down to bedrock) |
| `1–8`, wheel, middle click | Select or sample solid material (13 materials including Cut Stone, Brick, Cloth, Gilt, Amber Glass) |
| `Ctrl+Z` / `Ctrl+Y` | Undo / redo |
| `Ctrl+S` (`F5`) / `Ctrl+L` (`F9`) | Save / load `world.sdf` |
| `O` (`F6`) | Toggle between Hillside Workshop and Watchtower & Arch Bridge overlooks |
| `F` / `T` / `V` | Toggle wireframe / cycle material packs / toggle VSync |

## Build & Verification

Requires CMake 3.20+, Visual Studio 2022 (C++17), CUDA Toolkit 12.8+, and the Vulkan SDK (`VULKAN_SDK`). GLFW, Dear ImGui, `stb_image.h`, and all material assets are bundled.

```powershell
cmake -B build
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure --verbose
.\build\Release\MineCraftSDF.exe --radius 5 --smoke 60
.\build\Release\MineCraftSDF.exe --radius 5 --benchmark
```

### Verified RTX 4090 Results
- `SDFTests` (`ctest`): **100% pass** — order-preserving terrain carving + interior solid + cutter picking, `0` topology integrity errors (`TopoErr = 0`), `RMS ≈ 0.011` blocks, Stage 3.5 Flexi-GN polish, watertight `[0, 16]` chunk clipping, and `world.sdf` round-trip.
- Vulkan + CUDA `--smoke 60` (`--radius 5`): **16.40 ms/frame** (VSync 60 Hz), 9 active SDF chunks (`3.91 ms` CUDA build for a 3,738-tri chunk).
- Live cross-chunk SDF cutter edit (`--benchmark --radius 5`): **median 33.47 ms / p95 34.98 ms** through full two-chunk CUDA rebuild + Vulkan GPU frame completion.
