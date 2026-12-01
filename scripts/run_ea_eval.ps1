# EA / dense / driver evaluation on the public VF relocation matrices and the synthetic families
# (bench\bench_ea_eval.cu). Writes results\ea_eval\*.csv and *.txt (stdout of every run).
#
#   scripts\build.ps1 ea_eval
#   python scripts\vf\fetch_data.py; python scripts\vf\capture.py        # data\vf\dump\*.bin (deterministic)
#   powershell -ExecutionPolicy Bypass -File scripts\run_ea_eval.ps1 [-Only vf,vfref,vfbit,families]
#
# The GPU is shared: the script takes the directory lock %TEMP%\gpu.lock for the whole
# run (set GPU_LOCK to change it) and records the CPU load before and after in results\ea_eval\load.txt.
param([string]$Only = "")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$b = Join-Path $root "build\win"
$res = Join-Path $root "results\ea_eval"
New-Item -ItemType Directory -Force $res | Out-Null
$env:PATH += ";C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin"
$lock = if ($env:GPU_LOCK) { $env:GPU_LOCK } else { (Join-Path $env:TEMP "gpu.lock") }
function Want($s) { return ($Only -eq "") -or ($Only -split "," -contains $s) }
function Load() { (Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average }

if (Test-Path $lock) { throw "GPU lock $lock is held" }
New-Item -ItemType Directory $lock | Out-Null
try {
  $loadBefore = Load
  $exe = Join-Path $b "bench_ea_eval.exe"        # default (FMA) build: the timing build
  $exeBit = Join-Path $b "bench_ea_eval_bit.exe"  # --fmad=false: bit-identical to the CPU code
  $datasets = "ieee370", "vfit3", "skrf", "synth"
  if (Want "vf") {
    $args_ = @("--reps", "5", "--csv", "$res\vf_summary.csv", "--per-matrix", "$res\vf_per_matrix.csv")
    foreach ($ds in $datasets) { foreach ($it in 1..5) { $args_ += @("--vfm", "$root\data\vf\dump\vf_${ds}_N50_it$it.bin", "--label", "vf_${ds}_it$it") } }
    Remove-Item "$res\vf_summary.csv", "$res\vf_per_matrix.csv" -ErrorAction SilentlyContinue
    & $exe @args_ | Tee-Object "$res\vf_fma.txt"
  }
  if (Want "vfref") {
    $args_ = @("--reps", "3", "--csv", "$res\vfref_summary.csv", "--per-matrix", "$res\vfref_per_matrix.csv")
    # the VFIT3 reference files are not shipped (licence); they exist only after scripts/vf/run_all.sh
    foreach ($ds in $datasets) { foreach ($it in 1, 2, 3, 5) { $f = "$root\data\vf\ref\vf_${ds}_N50_it${it}_ref.csv"; if (Test-Path $f) { $args_ += @("--vfref", $f, "--label", "ref_${ds}_it$it") } } }
    Remove-Item "$res\vfref_summary.csv", "$res\vfref_per_matrix.csv" -ErrorAction SilentlyContinue
    & $exe @args_ | Tee-Object "$res\vfref_fma.txt"
  }
  if (Want "vfbit") {
    # bit-identical build: CPU EA build agreement and timing; then with the kick disabled and 64 sweeps (bitcheck)
    foreach ($mode in "bit", "bitcheck") {
      $extra = if ($mode -eq "bitcheck") { @("--kick-sweep", "99", "--cpu-budget", "64") } else { @() }
      $args_ = @("--reps", "3", "--cpu", "--csv", "$res\vf_summary_$mode.csv") + $extra
      foreach ($ds in $datasets) { foreach ($it in 1..5) { $args_ += @("--vfm", "$root\data\vf\dump\vf_${ds}_N50_it$it.bin", "--label", "vf_${ds}_it$it") } }
      Remove-Item "$res\vf_summary_$mode.csv" -ErrorAction SilentlyContinue
      & $exeBit @args_ | Tee-Object "$res\vf_$mode.txt"
    }
  }
  if (Want "families") {
    $base = "dpr1_lin_s1_d1", "dpr1_log4_s1", "dpr1_wide7_s0.1", "dpr1_lin_s0.1_real0.5"
    $new = "dpr1_lin_s1_ht4", "dpr1_lin_s1_ht4_rf0.25", "dpr1_log4_s1_ht6", "dpr1_log4_s1_ht6_rf0.25", "dpr1_wide7_s1_ht8", "dpr1_wide7_s1_ht8_rf0.25",
           "dpr1_lin_s0.1_dsmall0.1", "dpr1_lin_s0.1_dsmall0.01", "dpr1_lin_s0.1_dsmall0.001", "dpr1_lin_s0.1_dsmall0.0001",
           "dpr1_log4_s0.1_dsmall0.1", "dpr1_log4_s0.1_dsmall0.01", "dpr1_log4_s0.1_dsmall0.001", "dpr1_log4_s0.1_dsmall0.0001",
           "dpr1_lin_unstable0.5", "dpr1_log4_unstable0.5", "dpr1_log4_unstable1", "dpr1_wide7_unstable0.5"
    Remove-Item "$res\families_summary.csv" -ErrorAction SilentlyContinue
    foreach ($n in 50, 80) {
      $args_ = @("--reps", "3", "--csv", "$res\families_summary.csv", "--dump", "$root\build\ea_dump_families", "--dump-count", "5")
      foreach ($f in ($base + $new)) { $args_ += @("--family", $f, "--n", "$n", "--batch", "2000", "--label", "${f}_n$n") }
      & $exe @args_ | Tee-Object "$res\families_fma_n$n.txt"
    }
  }
  $loadAfter = Load
  "CPU load percent (Win32_Processor average) before / after the run: $loadBefore / $loadAfter" | Set-Content "$res\load.txt"
} finally {
  Remove-Item $lock -Recurse -ErrorAction SilentlyContinue
}
