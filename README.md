# MineCraftSDF

A standalone C++17, **Vulkan**, and **CUDA 12.8** terrain and SDF construction sandbox that combines:

- **MineCraftBrush's** heightmapped voxel terrain, alpine mountain range, procedural trees, 4 switchable world-space material packs (Procedural, Classic 16×16, Baked 512×512, Generated 512×512), and grass/snow/moss overhang fringes.
- **SDFRefine's** GPU adaptive SDF mesher (Manifold Multi-Vertex Cells with Asymptotic Decider, FlexiCubes-style optimal quad triangulation, adaptive argmax edge splitting, Ohtake Dual–Primal QEF + edge flips, and optional Stage 3.5 Lipschitz-safe Flexi-GN polish).

## Unified Terrain + SDF Architecture (Option B)

- **Ordinary terrain** meshes in batched **64×64 GPU render chunks**, using a resident CUDA source cache and CUDA/Vulkan shared vertex/index buffers (`src/terrain_gpu.cu`). Geometry stays on the GPU through rendering. `--cpu-terrain` selects the original 16-block CPU mesher and upload path for comparison.
- Voxel storage, picking and edits use 16-block source chunks. By default, CUDA jobs generate the 16×16 height and voxel fields. The CPU supplies prefab placements, CUDA stamps their baked wood and leaf cells, and finished chunks return to the CPU for editing. Use `--cpu-sources` to stamp the same variants on the CPU with the GPU terrain mesher. The render radius uses 16-block units and GPU coverage rounds outward to complete 64-block tiles.
- **SDF-affected 16-block chunks** (any chunk within 1.6 blocks of an SDF primitive's padded AABB) evaluate a unified GPU signed distance field (`src/sdf/SDFEval.cuh`):
  1. Exact piecewise-linear terrain heightfield matching the neighboring ordinary terrain's top triangles,
  2. Local mined/placed voxel overrides,
  3. Overlapping SDF primitives applied in **strict authored order** (so you can carve a hillside cave and build arches/pillars inside it).
- Each SDF chunk extracts with a horizontal halo, exports crease-split normals + upward rim-probed grass/snow/moss fringes directly into Vulkan's 32-byte `Vertex` layout (`src/mesh/VulkanExport.cu`), and clips cleanly to `[0, 16] × [0, 16]` with watertight boundary terrain snapping (`src/mesh/ChunkSDFEngine.cpp`).
- SDF partitions are masked out of the ordinary GPU meshes, with skirts retained at their boundaries. The existing adaptive SDF path still performs its clipping/readback and Vulkan upload.

See the [changelog](CHANGELOG.md) for measured performance and fixes, and [benchmark instructions](benchmarks/README.md) to reproduce the comparisons. The GPU path currently uses Windows external-memory/semaphore interop; `--cpu-terrain` is available when that interop is unsupported.

## Starter Showcase

Launch `build/Release/minecraft_sdf.exe` or run `build.bat` to explore the two scenes.

1. **Hillside Arched Stone Workshop & Grotto** (starting view): A smooth-subtracted hillside dugout, rounded-brick workshop straddling a chunk border, arched doorway with torus stone molding, editable arched window cutter, curved vaulted mossy plank roof, twisted ashlar pillar, amber glass lantern, smooth-blended mossy boulders, and a carved hillside cave tunnel.
2. **Round Watchtower & Curved Stone Arch Bridge** (press **6** or launch with `--tower`): A hollow cylindrical ashlar watchtower on a hexagonal plinth with arched lookout openings, conical snowy spire roof, beacon lantern, and a curved stone arch bridge smoothly blended into the slope.

## Controls

| Control | Action |
|---|---|
| `WASD`, `Space` / `Shift`, `Ctrl` | Fly, rise / descend, boost speed |
| `Tab` / `I` (or `` ` `` / `1`) | Cycle **Build / Paint / Mine** / open **SDF Inspector & GPU Engine** panel |
| Build `Left` / `Right` click | Select SDF solid or cutter opening (or drag 6 resize handles) / place SDF |
| `Alt` + drag | Slide selected SDF (`Alt+X` vertical, `Alt+Z` depth); `Esc` cancels |
| `Q` / `C` / `G` | Cycle SDF shape (13 primitives) or topper / cycle CSG op (`Union`, `Subtract`, `Smooth Union`, `Smooth Subtract`) / cycle snap grid |
| `R` / `Shift+R` / `Insert` / `Delete` | Rotate 90° Y / tilt 90° X / duplicate / remove selected SDF |
| Paint `Left` / `Right` | Apply or clear Grass / Snow / Moss topper on an SDF primitive or terrain column |
| Mine `Left` / `Right` | Mine or place a 1×1×1 block (carves both terrain and SDF structures, digs down to bedrock) |
| `1–8`, wheel, middle click | Select or sample solid material (13 materials including Cut Stone, Brick, Cloth, Gilt, Amber Glass) |
| `Ctrl+Z` / `Ctrl+Y` | Undo / redo |
| `Ctrl+S` (`5`) / `Ctrl+L` (`9`) | Save / load `world.sdf` |
| `O` (`6`) | Toggle between Hillside Workshop and Watchtower & Arch Bridge overlooks |
| `2` | Toggle the tree lab |
| `F` / `T` / `V` | Toggle wireframe / cycle material packs / toggle VSync |

New worlds plant all seven species, including bushes, as instances of the Tree Lab catalog. Biome rules choose each planting site, species and growth stage. The placement seed chooses one of five shapes and a quarter turn. Source generation stamps its wood and leaf cells, and the renderer groups intact trees by shared mesh and LOD as soon as their ground is ready. Mining and SDF cuts rebuild the affected placement from its surviving cells. Press **1** to see the visible shared instance and batch counts.

Saves record the tree layout. For older saves, the game checks saved voxel edits against the historical and prefab layouts and keeps the historical layout if an edit touches generated tree cells in either. Use `--procedural-trees` to select the previous species generator, `--legacy-trees` for the original block trees, or `--tree-lod clumps` for older oak/spruce prototype worlds. Use `--prefab-trees` to explicitly select the new layout.

Aim at a tree trunk or leaves and press **1** to open the Inspector. **Tree instance** shows its species, growth stage, catalog variant and recipe seed (the same values used in Tree Lab), plus the root coordinates and rotation of this placement. **Mined blocks** lists the original wood or leaves and world coordinates of each block you mined from this tree, including cells you later filled. Undo and redo update the list. Entries reconstructed from air edits in older prefab saves are marked **inferred**.

Open the Inspector with `I` and adjust **Fog distance** from **0.5x to 4x** (default **1x**) to move the fog closer or farther away. You can also launch with `--fog-distance 2` for twice the default distance. This setting applies for the current session. Increase `--radius` (2–40 chunks) to load more terrain if the terrain edge becomes visible.

The Inspector also has a **Generation distance** slider (2–40 chunks, or 32–640 blocks) that changes the terrain generation and rendering radius during play. Larger distances stream in gradually; extra neighboring chunks support seamless meshing. `--radius` sets the starting value. **RAM** shows the application's resident memory and **Private** shows its committed private memory on Windows, updated twice per second; these figures exclude GPU memory. The loaded chunk count includes the extra neighboring chunks.

## Build & Verification

Requires Python 3, CMake 3.20+, Visual Studio 2022 (C++17), CUDA Toolkit 12.8+, and the Vulkan SDK (`VULKAN_SDK`). GLFW, Dear ImGui, `stb_image.h`, and all material assets are bundled.

```powershell
cmake -B build
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure --verbose
.\build\Release\minecraft_sdf.exe --radius 5 --smoke 60
.\build\Release\minecraft_sdf.exe --radius 5 --benchmark
```

Enable `BUILD_TERRAIN_BENCHMARKS` for the full resident GPU integration suite and benchmark executables; see [benchmark instructions](benchmarks/README.md). Performance findings are recorded in [CHANGELOG.md](CHANGELOG.md).

## Tree prefab library

Press **2** on the number row to open Tree Lab, then enable **Prefab library**. Press **2** again to close Tree Lab. Pick a species, growth stage and variant. Switch between the near mesh, far mesh, occupied cells and skeleton. **Pin for comparison** keeps the current tree on the right while you browse. **Bake details** shows local bounds and tracks mesh uploads and reuse.

```powershell
.\build\Release\minecraft_sdf.exe --prefab-lab
.\build\Release\TreePrefabBake.exe --list
.\build\Release\TreePrefabBake.exe --library build/tree-prefabs/Release
.\build\Release\TreePrefabBake.exe --validate assets/prefabs/adult-oak.tree
.\build\Release\TreePrefabBake.exe --recipe assets/prefabs/adult-oak.tree build/my-oak.treebake
.\build\Release\minecraft_sdf.exe --prefab-recipe assets/prefabs/adult-oak.tree --baseline --radius 3 --smoke 12 --screenshot build/my-oak.png
```

To author a shape, copy [the oak recipe](assets/prefabs/adult-oak.tree) and edit its species, supported growth stage or unsigned 32-bit seed. The labels match those in Tree Lab. Open **Recipe file** and click **Preview recipe** after each edit. A field error keeps the last valid tree visible. For a reproducible screenshot, add `--prefab-view near|far|cells|skeleton` and `--prefab-rotation 0|90|180|270` to the launch command.

The normal build bakes five seeds per supported species and stage under `build/tree-prefabs/<configuration>`. The forest loads the catalog at startup and uploads its two mesh LODs per variant. Every placement and all four rotations reuse these meshes. Authored recipe previews in Tree Lab are separate from the built-in catalog. The [prefab plan](docs/procedural_prefab_plan.md) describes further instance editing and structure authoring.
