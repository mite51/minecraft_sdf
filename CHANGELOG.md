# Changelog

## 0.0.3 (unreleased)

- Aim at a world tree and press **1** to inspect its prefab, catalog variant and mined blocks. Prefab saves retain which instance each mined block belonged to.
- New forests place all tree species and bushes from 115 baked variants. The CPU selects placements, CUDA stamps their occupied cells, and Vulkan draws intact trees in batches as soon as their terrain is ready. Tree Lab on **2** previews the same catalog. Mining and SDF cuts give affected trees individual meshes.
- Saves now record the tree layout. Older saves with voxel edits on generated trees retain the historical layout by default.
- On the RTX 4090 radius-8 hillside, all visible tree-bearing chunks arrived in 0.60 s with VSync on, down from 3.68 s. The prefab catalog added about half a second to setup before streaming. [Benchmark details](benchmarks/README.md#prefab-forest-arrival)

## 0.0.2

### Changed

- Ordinary terrain now uses batched 64×64 GPU render chunks with resident source data and CUDA/Vulkan shared geometry buffers. Only changed source data is uploaded; vertices and indices stay on the GPU through rendering.
- `--gpu-terrain` is the default; `--cpu-terrain` retains the original 16-block CPU meshing and upload path. The resident path requires Windows CUDA/Vulkan external-memory interop on the same GPU.
- Voxel storage, editing, picking, saves and adaptive SDF partitions remain 16 blocks. The default GPU terrain path now generates 16×16 source chunks in CUDA batches. CPU tree placement and skeletons feed GPU voxelization, and finished source data returns asynchronously for editing. Use `--cpu-sources` to run the original generator with the GPU mesher. The SDF mesher retains its clipping/readback/upload path. Render radius units remain 16 blocks, with GPU coverage rounded outward to whole 64-block render chunks.
- Python 3 generates the shared terrain meshing core during builds. Windows builds copy the CUDA runtime DLL beside the executables.

### Fixed

- The resident GPU terrain input cache now grows with the loaded world when Generation distance increases, preserving cached data and existing meshes instead of failing with a cache-capacity error.
- Mining beneath a retained mountain cap now exposes the neighboring stretched rock wall. The missing-face bug existed in the CPU mesher and was inherited by the GPU path. Regression checks cover excavation, refill, all four directions, generated alpine terrain, and negative chunk boundaries.
- The GPU streamer now reports readiness after completing an urgent rebuild, allowing continuous-edit smoke benchmarks to finish.

### Verification and benchmarks

- Eight tests cover CPU/GPU source chunk parity, production CPU mesh parity, resident GPU output, input-cache growth, SDF transitions, mountain mining, streaming, topology, editing and save/load.
- Benchmark executables and runners are retained; generated logs and CSV files now default to ignored `build/benchmarks/` directories. See [benchmark instructions](benchmarks/README.md).
- In a four-run comparison at generation distance 8 on an i9-12900K and RTX 4090, the median time to the first visible terrain tile fell from 1,418 ms to 38 ms with CUDA source jobs and nearby-tile scheduling. The longest frame after moving fell from 383 ms to 37 ms. Preparing just the 36 source chunks for that tile took 139 ms on CPU and 10 ms with CUDA jobs.

Initial implementation measurements used an i9-12900K and RTX 4090 (driver 621.40), Release builds, a fixed 128×128 world area, and 960×540 rendering with VSync disabled. Two passes reversed backend order; rebuild and edit phases each measured 40 samples after three warmups. Ranges below span the two run medians, in milliseconds, including allocation, uploads, rendering and GPU completion.

| Workload | Previous CPU16 | Resident GPU64 |
|---|---:|---:|
| Hillside full rebuild | 144.88–145.98 | 2.32–2.62 |
| Mountain full rebuild | 147.80–157.09 | 3.02–3.23 |
| Mixed SDF scene full rebuild | 200.09–202.05 | 82.89–83.51 |
| Hillside edit across a 64-block boundary | 9.62–9.66 | 2.22–2.64 |
| Hillside streaming step of 64 blocks | 62.20–77.64 | 5.73–7.18 |

Streaming measured six consecutive region moves per pass, including newly generated terrain. These results preceded the mountain-wall correction. They compare the complete architectures: GPU computation, batching, fewer allocations and removal of geometry transfers all contribute. They are not kernel-only speedups or FPS predictions.

Continuous SDF cutter editing showed no established improvement: one separate VSync-enabled comparison measured 54.16 ms median / 59.43 ms p95 for CPU terrain versus 52.33 / 57.78 ms for GPU terrain. SDF extraction remains a major cost. Prototype chunk-size tests also found that larger chunks alone did not consistently improve bulk throughput; batching and residency were the important gains.

## 0.0.1

Initial terrain and SDF construction sandbox combining MineCraftBrush terrain with the SDFRefine adaptive mesher.

### Added

- Standalone C++17 application with Vulkan rendering and CUDA 12.8 adaptive SDF meshing.
- Procedural heightmapped voxel terrain, alpine mountains and trees, with CPU generation and meshing of ordinary 16-block chunks.
- A unified terrain, voxel-edit and SDF field for affected chunks, with authored-order union, subtraction and smooth blending. Adaptive extraction includes mesh refinement, optional surface polishing, crease normals and chunk-boundary clipping.
- Build, Paint and Mine tools with 13 SDF primitive types, selection and transform handles, rotation, duplication, material selection, voxel mining/placement, and grass, snow and moss finishes.
- Four material packs, terrain surface fringes, rounded tree geometry, wireframe viewing and an inspector for SDF parameters and mesh quality.
- Undo/redo and `world.sdf` save/load, plus hillside workshop/grotto and watchtower/arched bridge showcase scenes.
- Automated checks for SDF operation ordering, picking, GPU extraction, accuracy, topology, chunk clipping, deep mining and save/load round-trips.
