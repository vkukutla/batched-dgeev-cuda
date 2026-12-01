# EA kernel on the MPSolve "secsolve" secular test set with three sweep budgets, the single-thread CPU build of the same
# code, and MPSolve's guaranteed inclusion radii.
#
#   scripts\build.ps1 families
#   sh scripts/families/fetch_secsolve.sh            # data to build\families\secsolve (MPSolve commit 282b77c, GPL: fetched, not shipped)
#   powershell -ExecutionPolicy Bypass -File scripts\run_secular.ps1
#
# Output: results\secular\secular_sweeps<B>.csv (B = 16, 64, 256), results\secular\secular_sweeps<B>.txt, results\secular\roots_*.csv,
# results\secular\load.txt. MPSolve radii: results\secular\mpsolve\<name>.mps.csv (scripts\families\mpsolve_ref.py output, mpsolve
# -as -Gi -o15 -Of, i.e. radii at 15 requested digits; the binary is not part of the repository).
# Uses the --fmad=false build (bit-identical to the CPU code) and holds the GPU lock.
param([int[]]$Budgets = @(16, 64, 256))
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$exe = Join-Path $root "build\win\bench_families_bit.exe"
$out = Join-Path $root "results\secular"
$sec = Join-Path $root "build\families\secsolve"
$env:PATH += ";C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin"
$lock = if ($env:GPU_LOCK) { $env:GPU_LOCK } else { (Join-Path $env:TEMP "gpu.lock") }
if (Test-Path $lock) { throw "GPU lock $lock is held" }
New-Item -ItemType Directory $lock | Out-Null
try {
  Remove-Item "$out\secular_sweeps*.csv", "$out\roots_sweeps*.csv" -ErrorAction SilentlyContinue
  foreach ($b in $Budgets) {
    $log = "$out\secular_sweeps$b.txt"
    Remove-Item $log -ErrorAction SilentlyContinue
    foreach ($s in Get-ChildItem $sec -Filter *.sec | Sort-Object Name) {
      $base = $s.BaseName
      $a = @("--secular", $s.FullName, "--batch", "1000", "--max-sweeps", "$b", "--cpu-ea", "--csv", "$out\secular_sweeps$b.csv", "--roots-csv", "$out\roots_sweeps$b.csv")
      $ref = Join-Path $sec "$base.ref.csv"
      if (Test-Path $ref) { $a += @("--ref", $ref) }
      $mps = Join-Path $out "mpsolve\$base.mps.csv"
      if (Test-Path $mps) { $a += @("--mps", $mps) }
      & $exe @a | Tee-Object -FilePath $log -Append
    }
  }
  "done" | Set-Content "$out\load.txt"
} finally {
  Remove-Item $lock -Recurse -ErrorAction SilentlyContinue
}
