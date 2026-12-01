# Runs every timed experiment reported in the README, one after another, and writes the raw
# output to results\raw\. Build first:
#   scripts\build.ps1 bench; scripts\build.ps1 benchbit; scripts\build.ps1 cpuref
#   scripts\build.ps1 bench_ea; scripts\build.ps1 multigpu
#   sh scripts/build_mingw.sh bench        (with LAPACK_REF_DIR, OPENBLAS_DIR, EIGEN_DIR set)
# Close other programs first; background load changes the CPU numbers by large factors.
# Total run time on an i7-12700 + RTX 4070 SUPER: about 90 minutes.
param([string]$Only = "")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$b = Join-Path $root "build\win"
$raw = Join-Path $root "results\raw"
New-Item -ItemType Directory -Force $raw | Out-Null
$cudaRoot = if ($env:CUDA_PATH) { $env:CUDA_PATH } else { "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4" }
$env:PATH += ";$cudaRoot\bin\x64;$cudaRoot\bin"
$env:OPENBLAS_NUM_THREADS = "1"
function Want($s) { return ($Only -eq "") -or ($Only -split "," -contains $s) }
function Stamp($s) {
  $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $s
  Write-Host $line
  Add-Content -Path (Join-Path $raw "progress.log") -Value $line -Encoding UTF8
}

if (Want "dense") {
  Stamp "dense N=80 tables"
  & powershell -ExecutionPolicy Bypass -File (Join-Path $root "bench\run_definitive.ps1")
  Copy-Item (Join-Path $root "bench\results\*.txt") $raw -Force
}
if (Want "sweep") {
  Stamp "GPU N sweep (library default policy)"
  & "$b\bench_gpu_eigvals_bit.exe" --sweep --auto-only --reps 3 | Tee-Object (Join-Path $raw "gpu_sweep_auto.txt")
}
if (Want "ea") {
  Stamp "Ehrlich-Aberth grid (FMA build)"
  Remove-Item (Join-Path $raw "ea_fma.csv") -ErrorAction SilentlyContinue
  & "$b\bench_ea.exe" --csv (Join-Path $raw "ea_fma.csv") --dump (Join-Path $raw "ea_dump") --dump-count 20 | Tee-Object (Join-Path $raw "ea_fma.txt")
  Stamp "Ehrlich-Aberth order sweep"
  Remove-Item (Join-Path $raw "ea_nsweep.csv") -ErrorAction SilentlyContinue
  & "$b\bench_ea.exe" --ns 16,32,64,128,256 --bands lin --scales 1e-3,1 --real-fracs 0 --csv (Join-Path $raw "ea_nsweep.csv") | Tee-Object (Join-Path $raw "ea_nsweep.txt")
}
if (Want "hybrid") {
  Stamp "multi-GPU scheduler and hybrid CPU+GPU"
  & "$b\bench_multigpu.exe" --rows single,virtual,cpu,hybrid --batches 14400,7260 --reps 5 | Tee-Object (Join-Path $raw "multigpu_hybrid.txt")
}
if (Want "cpu") {
  Stamp "CPU N sweep: ours, reference LAPACK, OpenBLAS, Eigen; 1 thread and all threads"
  $cpu = Join-Path $root "bench\build\bench_cpu.exe"
  Remove-Item (Join-Path $raw "cpu_sweep.csv") -ErrorAction SilentlyContinue
  & $cpu --ns 16,32,48,64,80,128,200,400 --flop-batch --gen dpr1_lin_s1_d1 --impl ours,ref,openblas,eigen --threads 1,0 --csv (Join-Path $raw "cpu_sweep.csv") | Tee-Object (Join-Path $raw "cpu_sweep.txt")
  Stamp "CPU N=80 random matrices"
  & $cpu --n 80 --batch 14400 --gen random --impl ours,ref,openblas,eigen --threads 1,0 --csv (Join-Path $raw "cpu_random80.csv") | Tee-Object (Join-Path $raw "cpu_random80.txt")
}
Stamp "done"
# Windows PowerShell's Tee-Object writes UTF-16; store the logs as UTF-8 so other tools can read them.
Get-ChildItem $raw -Filter *.txt | ForEach-Object {
  $t = Get-Content $_.FullName -Raw
  [System.IO.File]::WriteAllText($_.FullName, $t.Replace("`r`n", "`n"), (New-Object System.Text.UTF8Encoding $false))
}
