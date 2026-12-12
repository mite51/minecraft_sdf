param([int]$Repetitions = 100, [string]$BuildDir = 'build', [string]$OutputDir = 'build/benchmarks/prototype', [int[]]$Sizes = @(16,32,64))
$ErrorActionPreference = 'Stop'
if ($Repetitions -lt 5) { throw 'Use at least 5 repetitions' }
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
foreach ($size in $Sizes) {
    $exe = Join-Path $BuildDir "Release/TerrainBench$size.exe"
    & $exe $Repetitions (Join-Path $OutputDir "samples-$size.csv") > (Join-Path $OutputDir "summary-$size.csv") 2> (Join-Path $OutputDir "validation-$size.log")
    if ($LASTEXITCODE -ne 0) { Get-Content (Join-Path $OutputDir "validation-$size.log"); throw "Benchmark $size failed" }
    Get-Content (Join-Path $OutputDir "validation-$size.log")
}
# Runs are sequential: concurrent timing would make the CPU/GPU compete.
