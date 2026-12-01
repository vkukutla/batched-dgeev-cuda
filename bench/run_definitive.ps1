# The full GPU-vs-CPU table for one N: dense GPU kernel (bit-identical and FMA builds) and the
# CPU core (MSVC build inside bench_gpu_eigvals, MinGW build in cpu_ref_bench) on the same
# matrices. Build first (scripts\build.ps1 removes C:\msys64\usr\bin from PATH for nvcc):
#   scripts\build.ps1 benchbit; scripts\build.ps1 bench; scripts\build.ps1 cpuref
# then run on a quiet machine (close heavy programs; background load changes the CPU numbers):
#   powershell -ExecutionPolicy Bypass -File bench\run_definitive.ps1 [-N 80] [-Batch 14400] [-Reps 5] [-Sust 30] [-Tag ""]
# Outputs: bench\results\n<N>_<gen><Tag>_{bitbuild_msvc_cpu,mingw_cpu,fma_gpu}.txt
param([int]$N = 80, [int]$Batch = 14400, [int]$Reps = 5, [double]$Sust = 30, [string]$Tag = "",
      [string[]]$Gens = @("dpr1", "random"))
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $here
$b = Join-Path $root "build\win"
$res = Join-Path $here "results"
New-Item -ItemType Directory -Force $res | Out-Null
$cudaRoot = if ($env:CUDA_PATH) { $env:CUDA_PATH } else { "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4" }
$env:PATH += ";$cudaRoot\bin\x64;$cudaRoot\bin"   # cuSOLVER DLLs for the looped cuSOLVER row
foreach ($gen in $Gens) {
  $dump = Join-Path $b "n${N}_${gen}.bin"
  & "$b\bench_gpu_eigvals_bit.exe" --n $N --batch $Batch --gen $gen --reps $Reps --sustained-secs $Sust --dump $dump | Tee-Object "$res\n${N}_${gen}${Tag}_bitbuild_msvc_cpu.txt"
  & "$b\cpu_ref_bench.exe" $dump --reps $Reps --sustained-secs $Sust | Tee-Object "$res\n${N}_${gen}${Tag}_mingw_cpu.txt"
  & "$b\bench_gpu_eigvals.exe" --n $N --batch $Batch --gen $gen --reps $Reps --no-cpu --cusolver-count 30 | Tee-Object "$res\n${N}_${gen}${Tag}_fma_gpu.txt"
}
