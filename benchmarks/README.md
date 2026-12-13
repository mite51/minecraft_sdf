# Terrain benchmarks

Performance findings and the mountain mining fix are summarized in [CHANGELOG.md](../CHANGELOG.md). Generated logs, samples and CSV files belong under ignored `build/benchmarks/` directories.

Run these commands from the repository root using the normal CUDA/Vulkan/MSVC toolchain:

```powershell
cmake -S . -B build -DBUILD_TERRAIN_BENCHMARKS=ON
cmake --build build --config Release --parallel 4
$env:MINECRAFTSDF_VALIDATION = "1"
ctest --test-dir build -C Release --output-on-failure
Remove-Item Env:MINECRAFTSDF_VALIDATION
```

If MSBuild cannot access the system temporary directory, set `TEMP` and `TMP` to a writable build subdirectory before building. Run benchmarks sequentially to avoid competing for the GPU. Disable validation for performance runs.

## Integrated renderer comparison

```powershell
./benchmarks/run_runtime.ps1 -Repetitions 40
```

This compares the existing CPU16 terrain mesher/upload path with resident batched GPU64 terrain over hillside, mountain and mixed SDF scenes. Each uses the same 128x128 world area and 960x540 uncapped Vulkan rendering. Two passes reverse backend order.

The runner prints `RESULT` summaries and writes per-case logs to `build/benchmarks/runtime/`. Each log includes raw `SAMPLE` durations, median/p95 results, and GPU transfer counters. Override `-OutputDir` if needed.

The phases measure initial world loading after renderer startup, full remeshing, ordinary terrain edits across a 64-block boundary, six streaming moves of 64 blocks, and steady rendering after those moves. Each operation completes a Vulkan frame. Rebuild, edit and steady phases have three warmups; initial loading and streaming have fewer samples. The app's normal multi-frame streaming budget is not simulated here.

For a single case:

```powershell
./build/Release/RuntimeTerrainBench.exe gpu64 hillside 40
./build/Release/RuntimeTerrainBench.exe cpu16 hillside 40
```

Substitute `mountain` or `showcase`. `RuntimeTerrainBench gpu64 mining 2 --validate` checks mountain excavations, refill, and negative 64-block boundaries. `RuntimeTerrainBench gpu64 cache 2 --validate` starts with an undersized cache, expands the loaded area, shrinks it, and moves across negative coordinates before reloading. It checks mesh preservation and unchanged-data residency during growth. Validation compares GPU geometry against the shared CPU core; `SDFTests` independently checks that the required rock faces exist. Validation durations include CPU comparisons and geometry readback and must not be used as performance measurements.

## Source generation and first visible tile

```powershell
./build/Release/RuntimeTerrainBench.exe --check-source-jobs
./build/Release/RuntimeTerrainBench.exe --bench-source-tile
./build/Release/minecraft_sdf.exe --baseline --radius 8 --stream-smoke 36 --profile-trees --cpu-sources
./build/Release/minecraft_sdf.exe --baseline --radius 8 --stream-smoke 36 --profile-trees --gpu-sources
```

The parity check compares full voxel arrays, heights, surface data and ordered tree keys. The source-only benchmark creates fresh worlds and times the 36 source chunks needed by the first hillside tile, including preparation of tree descriptors and GPU readback. Eight passes alternate order, reusing CUDA buffers.

The app benchmark measures the first presentation call containing a visible terrain tile after renderer setup, then moves the camera 64 blocks three times. Frame times span consecutive presentation calls, including loading and movement, with VSync off in a hidden window. Both paths use the resident 64×64 GPU mesher. The CPU case uses the original streaming order. The CUDA case batches work by nearby tile and spreads ordinary tree mesh creation over frames. Runs use procedural terrain and trees without authored SDF geometry.

On an i9-12900K and RTX 4090 (driver 621.40, Release, validation off), source preparation alone took 139.38 ms with the CPU generator and 10.11 ms with the CUDA jobs (eight-pass medians). The CUDA time includes CPU tree placement, descriptor transfers and assembly of editable chunks.

| Radius 8, four runs per backend | CPU sources | CUDA jobs |
|---|---:|---:|
| First visible tile, median | 1,417.75 ms | 38.43 ms |
| First visible tile, observed range | 1,367.35–1,549.95 ms | 34.85–38.79 ms |
| Longest frame after moving, across runs | 382.92 ms | 37.06 ms |
| Frames over 16.67 ms | 70 / 1,010 | 33 / 2,282 |
| Frames over 33.33 ms | 49 / 1,010 | 1 / 2,282 |

The smoke run ends after a fixed number of fully loaded frames, so total frame counts vary. First presentation also benefits from prioritizing the nearest tile and displaying ground before its tree meshes are complete.

In a separate single run per backend at radius 16, first presentation took 3,326.19 ms on the CPU path and 32.64 ms with CUDA jobs. The longest frames after movement were 316.84 and 45.84 ms respectively. Three CUDA frames exceeded 33.33 ms.

## Prefab forest arrival

Both backends use CUDA source jobs and the resident 64×64 GPU terrain mesher. The fixed-view test keeps VSync on at the default hillside camera. It records the first presented frame with one, half, and all of the final visible tree-bearing source chunks. The historical generator filled 45 such chunks and the prefab layout filled 49. Variant crown sizes also influence understory placement.

| Radius 8, Release, RTX 4090 | Previous procedural trees | Prefab instances |
|---|---:|---:|
| First visible tree-bearing chunk | 79 ms | 29 ms |
| Half of visible tree-bearing chunks | 1,098 ms | 121 ms |
| All visible tree-bearing chunks | 3,682 ms | 599 ms |
| Uncapped initial area fully ready | 1,155 ms | 295 ms |
| Worst frame after moving, across uncapped runs | 29.1 ms | 20.8 ms |
| Per-placement skeletons built on uncapped route | 2,285 | 0 |

The first three rows are medians of two fresh processes per backend in reversed order. Timing starts after renderer setup. The prefab catalog took 0.51 s to read and upload before streaming in the VSync-on runs. The uncapped route used three runs per backend with the same three 64-block moves. Seven prefab frames across those runs exceeded 16.67 ms. Neither backend exceeded 33.33 ms on that route.

```powershell
.\build\Release\minecraft_sdf.exe --baseline --radius 8 --forest-arrival --procedural-trees
.\build\Release\minecraft_sdf.exe --baseline --radius 8 --forest-arrival --prefab-trees
.\build\Release\minecraft_sdf.exe --baseline --radius 8 --stream-smoke 36 --profile-trees --procedural-trees
.\build\Release\minecraft_sdf.exe --baseline --radius 8 --stream-smoke 36 --profile-trees --prefab-trees
```

## Standalone mesher comparison

```powershell
./benchmarks/run.ps1 -Repetitions 100
./benchmarks/run.ps1 -Repetitions 100 -Sizes 64,32,16 -OutputDir build/benchmarks/prototype/reverse
Import-Csv build/benchmarks/prototype/summary-16.csv | Format-Table
```

`TerrainBench16`, `TerrainBench32`, and `TerrainBench64` compare equivalent meshing over a fixed 64x64 area and single-chunk rebuilds. Output defaults to `build/benchmarks/prototype/`, with raw samples, summary CSVs and validation logs. CPU work is single threaded. Measurements distinguish GPU-resident work, readback, complete snapshot upload/readback, CPU upload, and separate GPU dispatches. At 16 blocks, the generated core is also checked against the production CPU mesher.

This microbenchmark uses Thrust scans and scratch output rather than Vulkan rendering. The integrated implementation uses reused CUB scan storage and Vulkan-shared geometry. The shared build tool `tools/generate_terrain_core.py` and `src/terrain_gpu_snapshot.inl` supply the CPU-derived meshing core and source views; neither depends on archived experiment artifacts.
