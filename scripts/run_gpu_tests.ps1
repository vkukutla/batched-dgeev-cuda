# GPU test executables (nvcc --fmad=false unless noted) with the portable generators; logs to results\gpu_tests\.
#
#   scripts\build.ps1 bit; scripts\build.ps1 fma; scripts\build.ps1 global; scripts\build.ps1 multigpu; scripts\build.ps1 test_ea
#   scripts\build_ea_rigor.ps1 all
#   powershell -ExecutionPolicy Bypass -File scripts\run_gpu_tests.ps1
#
# Takes the GPU lock. Each log is the program's stdout; the summary file lists the exit codes. test_ea_rigor is run with the default
# 16-sweep budget, with 64 sweeps (and a dump for the 50-digit check, scripts\ea_rigor_truth.py), without the backward-error stop
# (--bw-factor 0), and without symmetrisation (--no-sym), as in the Ehrlich-Aberth kernel notes.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$b = Join-Path $root "build\win"
$out = Join-Path $root "results\gpu_tests"
New-Item -ItemType Directory -Force $out | Out-Null
$env:PATH += ";C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin"
$lock = if ($env:GPU_LOCK) { $env:GPU_LOCK } else { (Join-Path $env:TEMP "gpu.lock") }
if (Test-Path $lock) { throw "GPU lock $lock is held" }
New-Item -ItemType Directory $lock | Out-Null
$summary = @()
function Run([string]$name, [string]$exe, [string[]]$a) {
  $log = Join-Path $out "$name.txt"
  $sw = [Diagnostics.Stopwatch]::StartNew()
  & (Join-Path $b $exe) @a 2>&1 | ForEach-Object { "$_" } | Set-Content $log -Encoding UTF8
  $code = $LASTEXITCODE
  $script:summary += ("{0,-34} exit {1}  {2:N1} s" -f $name, $code, $sw.Elapsed.TotalSeconds)
}
try {
  Run "gpu_vs_cpu_bit" "test_gpu_vs_cpu_bit.exe" @()
  Run "gpu_vs_cpu_fma" "test_gpu_vs_cpu_fma.exe" @()
  Run "global_path" "test_global_path.exe" @()
  Run "multigpu" "test_multigpu.exe" @()
  Run "ea" "test_ea.exe" @()
  Run "rounding_selftest" "test_rounding_selftest.exe" @()
  foreach ($k in 1..4) { Run "rounding_selftest_break$k" "test_rounding_selftest_break$k.exe" @() }
  Run "reflector_fast" "test_reflector_fast.exe" @()
  Run "ea_rigor_default" "test_ea_rigor.exe" @()
  Run "ea_rigor_sweeps64" "test_ea_rigor.exe" @("--max-sweeps", "64", "--dump", "$root\build\ea_rigor_dump.csv", "--dump-every", "6")
  Run "ea_rigor_sweeps64_nobw" "test_ea_rigor.exe" @("--max-sweeps", "64", "--bw-factor", "0")
  Run "ea_rigor_sweeps64_nosym" "test_ea_rigor.exe" @("--max-sweeps", "64", "--no-sym")
  Run "c_api" "test_c_api.exe" @()
  $summary | Set-Content (Join-Path $out "SUMMARY.txt") -Encoding UTF8
} finally {
  Remove-Item $lock -Recurse -ErrorAction SilentlyContinue
}
$summary | Write-Host
