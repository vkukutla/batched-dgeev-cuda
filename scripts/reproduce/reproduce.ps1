# Windows entry point for the reproduction of the reported results (the Linux one is scripts/reproduce/reproduce.sh).
#
#   powershell -ExecutionPolicy Bypass -File scripts\reproduce\reproduce.ps1 list
#   ... reproduce.ps1 build                  builds every CUDA program with nvcc + MSVC and the CPU tools with MinGW
#   ... reproduce.ps1 run <id> [-Lock C:\path\gpu.lock]
#   ... reproduce.ps1 verify [-Full]         the GPU-free route (needs MSYS2 UCRT64: g++, gfortran, make, bash)
#
# Ids: see 'list'. Results of this script go to results\raw (the published numbers' directory; copy it first if you
# want to keep them) -- the same as run_desktop_benchmarks.ps1. Environment: CUDA_PATH, VCVARS, MINGW_BIN (see
# scripts\build.ps1), LAPACK_REF_DIR, MATGEN_DIR, OPENBLAS_DIR, EIGEN_DIR (MSYS-style paths, e.g. /c/Users/me/lapack-build).
# Replication criteria are the same as on Linux: bitwise for correctness and bit identity, the tolerances of 'list'
# for timings. -Lock serialises GPU use across programs (the directory is created as a mutex and removed afterwards).
param([Parameter(Position = 0)][string]$Cmd = "list", [Parameter(Position = 1)][string]$Id = "", [switch]$Full, [string]$Lock = "")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path))
$mingw = if ($env:MINGW_BIN) { $env:MINGW_BIN } else { "C:\msys64\ucrt64\bin" }
$msys = Join-Path (Split-Path -Parent $mingw) "..\usr\bin"
$py = if ($env:PYTHON) { $env:PYTHON } else { "python" }

function Show-List {
  Import-Csv -Delimiter "`t" (Join-Path $root "scripts\reproduce\items.tsv") | ForEach-Object {
    "{0,-16} {1}" -f $_.id, $_."what it reproduces"
    "{0,16}   hardware: {1}; runtime: {2}" -f "", $_.hardware, $_.runtime
    "{0,16}   command:  {1}" -f "", $_."command (repository root)"
    "{0,16}   raw data: {1}" -f "", $_."committed raw data"
    "{0,16}   criterion: {1}`n" -f "", $_."replication criterion"
  }
}
function Invoke-Locked([scriptblock]$b) {
  if ($Lock) { while (-not (New-Item -ItemType Directory -Path $Lock -ErrorAction SilentlyContinue)) { Start-Sleep 5 } }
  try { & $b } finally { if ($Lock) { Remove-Item $Lock -Force -ErrorAction SilentlyContinue } }
}
function Run-Bench([string]$only) {
  Invoke-Locked { & powershell -ExecutionPolicy Bypass -File (Join-Path $root "scripts\run_desktop_benchmarks.ps1") -Only $only }
}

switch ($Cmd) {
  "list" { Show-List }
  "build" {
    foreach ($t in "bit", "fma", "global", "multigpu", "test_ea", "bench", "benchbit", "bench_ea", "examples", "cpuref") {
      & powershell -ExecutionPolicy Bypass -File (Join-Path $root "scripts\build.ps1") $t
    }
    & powershell -ExecutionPolicy Bypass -File (Join-Path $root "scripts\build_ea_rigor.ps1") all
    Write-Host "CMake alternative: cmake -S . -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES=native && cmake --build build && ctest --test-dir build"
  }
  "verify" {
    $env:PATH = "$mingw;$msys;" + $env:PATH
    $m = if ($Full) { "--full" } else { "--quick" }
    if (-not $env:TMP) { $env:TMP = $env:TEMP }
    & bash (Join-Path $root "scripts/reproduce/verify_gpu_free.sh").Replace("\", "/") $m
  }
  "run" {
    switch ($Id) {
      "verify-gpu-free" { & $PSCommandPath verify }
      "n80"        { Run-Bench "dense" }
      "gpu-sweep"  { Run-Bench "sweep" }
      "ea-timing"  { Run-Bench "ea" }
      "hybrid"     { Run-Bench "hybrid" }
      "cpu-bench"  { Run-Bench "cpu" }
      "gpu-tests"  {
        Invoke-Locked {
          $b = Join-Path $root "build\win"
          & "$b\test_gpu_vs_cpu_bit.exe" --big; & "$b\test_global_path.exe" --forced; & "$b\test_multigpu.exe" --small; & "$b\test_ea.exe" --quick
        } }
      "rigor"      {
        Invoke-Locked {
          $b = Join-Path $root "build\win"
          & "$b\test_ea_rigor.exe"; & "$b\test_ea_rigor.exe" --max-sweeps 64
          & "$b\bench_ea_rigor_bit.exe" --reps 5 --scales 1e-1,1 --ds 1,1e-4
        } }
      "timer"      { Invoke-Locked { & (Join-Path $root "build\win\timer_check.exe") } }
      "families"   { & powershell -ExecutionPolicy Bypass -File (Join-Path $root "scripts\families\run_families.ps1") -Lock $Lock }
      "figures"    { & $py (Join-Path $root "scripts\figures\make_figures.py"); & $py (Join-Path $root "scripts\figures\derive_numbers.py") }
      "ea-truth"   { & $py -I (Join-Path $root "scripts\ea_truth.py") (Join-Path $root "results\raw\ea_dump") (Join-Path $root "results\ea_truth.csv") --per-config 5 }
      "vf"         { $env:PATH = "$mingw;$msys;" + $env:PATH; & bash (Join-Path $root "scripts/vf/run_all.sh").Replace("\", "/") }
      "cpu-tests"  { $env:PATH = "$mingw;$msys;" + $env:PATH; & make -C (Join-Path $root "tests") "TMP=$env:TEMP" "TEMP=$env:TEMP" "LAPACK_REF_DIR=$env:LAPACK_REF_DIR" test }
      "dense-validation" { $env:PATH = "$mingw;$msys;" + $env:PATH; & bash (Join-Path $root "scripts/run_dense_validation.sh").Replace("\", "/") }
      "bit-variants" { Write-Host "GCC: sh scripts/dense_bit_variants.sh WORKDIR INPUT.bin...; MSVC: scripts\dense_bit_variants_msvc.bat WORKDIR LIST; GPU: tests\validation\dense_gpu_run.cu (see scripts\run_dense_validation.sh step 6)" }
      "a100-cloud" { & bash (Join-Path $root "scripts/gcp_run.sh").Replace("\", "/") }
      default      { Write-Host "unknown id '$Id'"; Show-List; exit 2 }
    }
  }
  default { Write-Host "usage: reproduce.ps1 list | build | verify [-Full] | run <id>"; exit 2 }
}
