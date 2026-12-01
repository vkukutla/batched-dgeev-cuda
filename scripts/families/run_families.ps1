# Windows run of the family benchmarks (after scripts\build.ps1 families and the generators).
#   powershell -ExecutionPolicy Bypass -File scripts\families\run_families.ps1 [-Build bit|fma] [-Lock C:\path\gpu.lock]
# Writes results\families\dense_<build>_<family>.txt, families_dense_<build>.csv and families_secular_<build>.csv.
param([string]$Build = "bit", [string]$Lock = "")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path))
$exe = Join-Path $root "build\win\bench_families$(if ($Build -eq 'bit') { '_bit' } else { '' }).exe"
$ref = Join-Path $root "build\win\families_ref.exe"
$out = Join-Path $root "results\families"
New-Item -ItemType Directory -Force $out | Out-Null
$mingw = if ($env:MINGW_BIN) { $env:MINGW_BIN } else { "C:\msys64\ucrt64\bin" }
if ($Lock) { while (-not (New-Item -ItemType Directory -Path $Lock -ErrorAction SilentlyContinue)) { Start-Sleep 5 } }
try {
  $csv = Join-Path $out "families_dense_$Build.csv"
  Remove-Item $csv -ErrorAction SilentlyContinue
  foreach ($f in "power_kundur", "power_ieee14", "power_ieee39fix", "combustion_gri30") {
    $bin = Join-Path $root "data\families\$f.bin"
    if (-not (Test-Path $bin)) { Write-Host "skip $f (generate it with scripts\families\gen_*.py)"; continue }
    $r = Join-Path $root "build\win\$f.ref"
    if (-not (Test-Path $r)) {
      $env:PATH = "$mingw;" + $env:PATH
      & $ref $bin $r --cond 50 | Tee-Object -FilePath (Join-Path $out "ref_$f.txt")
    }
    & $exe --dense $bin --ref $r --name $f --csv $csv --eig (Join-Path $root "build\win\$f.$Build.eig") | Tee-Object -FilePath (Join-Path $out "dense_${Build}_$f.txt")
  }
  $csv2 = Join-Path $out "families_secular_$Build.csv"
  Remove-Item $csv2 -ErrorAction SilentlyContinue
  $sec = Join-Path $root "build\families\secsolve"
  if (Test-Path $sec) {
    $log = Join-Path $out "secular_$Build.txt"
    Remove-Item $log -ErrorAction SilentlyContinue
    foreach ($s in Get-ChildItem $sec -Filter *.sec) {
      $refcsv = [System.IO.Path]::ChangeExtension($s.FullName, ".ref.csv")
      $refcsv = $s.FullName -replace "\.sec$", ".ref.csv"
      $a = @("--secular", $s.FullName, "--batch", "1000", "--csv", $csv2)
      if (Test-Path $refcsv) { $a += @("--ref", $refcsv) }
      & $exe @a | Tee-Object -FilePath $log -Append
    }
  }
} finally {
  if ($Lock) { Remove-Item $Lock -Force -ErrorAction SilentlyContinue }
}
