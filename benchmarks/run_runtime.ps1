param([int]$Repetitions=40, [string]$OutputDir='build/benchmarks/runtime')
$ErrorActionPreference='Stop'
New-Item -ItemType Directory -Force $OutputDir | Out-Null
# Opposite backend orders reduce systematic effects from warmup and drift.
foreach($pass in @(1,2)) {
    $order=if($pass -eq 1){@('cpu16','gpu64')}else{@('gpu64','cpu16')}
    foreach($scene in @('hillside','mountain','showcase')) {
        foreach($backend in $order) {
            $file=Join-Path $OutputDir "$scene-$backend-pass$pass.log"
            & ./build/Release/RuntimeTerrainBench.exe $backend $scene $Repetitions > $file 2>&1
            if($LASTEXITCODE -ne 0){Get-Content $file -Tail 20;throw "Runtime benchmark failed: $scene $backend"}
            Get-Content $file | Select-String '^RESULT|^COUNTERS|^PASS'
        }
    }
}
