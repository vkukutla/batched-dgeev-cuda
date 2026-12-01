# Convergence / robustness survey of the dense path per generator mix (tests\validation\convergence_survey.cpp).
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_survey.ps1 [-PerFamily 20000] [-PerFamily160 3000]
#   powershell -ExecutionPolicy Bypass -File scripts\run_survey.ps1 -Large 1000   # only n = 200, 300, 400, 1000 per family
#
# Needs reference LAPACK 3.12 (LAPACK_REF_DIR, default %USERPROFILE%\lapack-ref-build) and MinGW g++/gfortran.
# CPU only; uses every hardware thread (run it on a quiet machine, not together with timing runs).
# Output: results\survey\survey_n<N>.csv (one row per family and order), survey_nvf50.csv (VF relocation matrices),
#         results\survey\survey_n<N>.txt (stdout).
param([int]$PerFamily = 20000, [int]$PerFamily160 = 3000, [int]$Large = 0)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$mingw = if ($env:MINGW_BIN) { $env:MINGW_BIN } else { "C:\msys64\ucrt64\bin" }
$ref = if ($env:LAPACK_REF_DIR) { $env:LAPACK_REF_DIR } else { "$env:USERPROFILE/lapack-ref-build" }
$env:PATH = "$mingw;" + $env:PATH
$out = Join-Path $root "results\survey"
New-Item -ItemType Directory -Force $out | Out-Null
New-Item -ItemType Directory -Force (Join-Path $root "build") | Out-Null
$exe = Join-Path $root "build\convergence_survey.exe"
& "$mingw\g++.exe" -std=c++17 -O2 -ffp-contract=off -D__USE_MINGW_ANSI_STDIO=1 -pthread "-I$root\include" "-I$root\tests\common" "-I$root\bench" `
  -o $exe "$root\tests\validation\convergence_survey.cpp" "$ref/lib/liblapack.a" "$ref/lib/libblas.a" -lgfortran
if ($LASTEXITCODE -ne 0) { throw "build failed" }
$ErrorActionPreference = "Continue"   # the survey reports progress on stderr
$cfgs = if ($Large -gt 0) { @(@(200, $Large), @(300, $Large), @(400, $Large)) } else { @(@(64, $PerFamily), @(80, $PerFamily), @(160, $PerFamily160)) }
foreach ($cfg in $cfgs) {
  $n = $cfg[0]; $cnt = $cfg[1]
  & $exe --ns $n --per-family $cnt --csv "$out\survey_n$n.csv" 2>$null | Tee-Object "$out\survey_n$n.txt"
}
if ($Large -gt 0) { exit 0 }
$vf = @()
foreach ($ds in "ieee370", "vfit3", "skrf", "synth") { foreach ($it in 1..5) { $vf += @("--vfm", "$root\data\vf\dump\vf_${ds}_N50_it$it.bin") } }
& $exe --no-families --no-ea-adv --csv "$out\survey_nvf50.csv" @vf 2>$null | Tee-Object "$out\survey_nvf50.txt"
