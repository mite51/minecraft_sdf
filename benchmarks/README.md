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

Substitute `mountain` or `showcase`. `RuntimeTerrainBench gpu64 mining 2 --validate` checks mountain excavations, refill, and negative 64-block boundaries. Validation compares GPU geometry against the shared CPU core; `SDFTests` independently checks that the required rock faces exist. Validation durations include CPU comparisons and geometry readback and must not be used as performance measurements.

## Standalone mesher comparison

```powershell
./benchmarks/run.ps1 -Repetitions 100
./benchmarks/run.ps1 -Repetitions 100 -Sizes 64,32,16 -OutputDir build/benchmarks/prototype/reverse
Import-Csv build/benchmarks/prototype/summary-16.csv | Format-Table
```

`TerrainBench16`, `TerrainBench32`, and `TerrainBench64` compare equivalent meshing over a fixed 64x64 area and single-chunk rebuilds. Output defaults to `build/benchmarks/prototype/`, with raw samples, summary CSVs and validation logs. CPU work is single threaded. Measurements distinguish GPU-resident work, readback, complete snapshot upload/readback, CPU upload, and separate GPU dispatches. At 16 blocks, the generated core is also checked against the production CPU mesher.

This microbenchmark uses Thrust scans and scratch output rather than Vulkan rendering. The integrated implementation uses reused CUB scan storage and Vulkan-shared geometry. The shared build tool `tools/generate_terrain_core.py` and `src/terrain_gpu_snapshot.inl` supply the CPU-derived meshing core and source views; neither depends on archived experiment artifacts.
