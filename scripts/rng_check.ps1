# Portable-generator check: builds tests\validation\rng_dump.cpp with MinGW GCC (several flag sets) and MSVC
# (/fp:strict, /fp:precise, /Od) and compares the dumps byte for byte.
#
#   powershell -ExecutionPolicy Bypass -File scripts\rng_check.ps1
#
# Output: build\rng\*.bin and the table printed at the end (also saved to results\portable_rng\rng_check.txt).
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$out = Join-Path $root "build\rng"
New-Item -ItemType Directory -Force $out | Out-Null
$mingw = if ($env:MINGW_BIN) { $env:MINGW_BIN } else { "C:\msys64\ucrt64\bin" }
$vcvars = if ($env:VCVARS) { $env:VCVARS } else { "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" }
$src = Join-Path $root "tests\validation\rng_dump.cpp"
$inc = @("-I$root\include", "-I$root\tests\common", "-I$root\bench")
$env:PATH = "$mingw;" + $env:PATH
$variants = @{}

function Gcc([string]$tag, [string[]]$flags) {
  & "$mingw\g++.exe" -std=c++17 @flags -D__USE_MINGW_ANSI_STDIO=1 -pthread @inc -o "$out\rng_dump_$tag.exe" $src
  if ($LASTEXITCODE -ne 0) { throw "g++ failed for $tag" }
  & "$out\rng_dump_$tag.exe" "$out\$tag.bin" | Out-Null
  $variants[$tag] = "$out\$tag.bin"
}
Gcc "gcc_O0" @("-O0", "-ffp-contract=off")
Gcc "gcc_O2" @("-O2", "-ffp-contract=off")
Gcc "gcc_O3_native" @("-O3", "-march=native", "-ffp-contract=off")
Gcc "gcc_O3_nocontract_default" @("-O3")   # x86-64 baseline has no FMA: nothing to contract
Gcc "NEGATIVE_CONTROL_gcc_O3_native_contract_fast" @("-O3", "-march=native", "-ffp-contract=fast")  # must differ

function Msvc([string]$tag, [string]$flags) {
  $bat = Join-Path $out "build_$tag.bat"
  $cmdline = "@echo off`r`ncall `"$vcvars`" >nul`r`ncl /nologo /std:c++17 $flags /EHsc /wd4819 /I`"$root\include`" /I`"$root\tests\common`" /I`"$root\bench`" /Fe:`"$out\rng_dump_$tag.exe`" /Fo:`"$out\\$tag.obj`" `"$src`"`r`n"
  Set-Content -Path $bat -Value $cmdline -Encoding ASCII
  $savedPath = $env:PATH
  $env:PATH = (($env:PATH -split ';') | Where-Object { $_ -and ($_ -notmatch '\\msys64\\usr\\bin') }) -join ';'
  cmd /c $bat | Out-Null
  $code = $LASTEXITCODE
  $env:PATH = $savedPath
  if ($code -ne 0) { throw "cl failed for $tag" }
  & "$out\rng_dump_$tag.exe" "$out\$tag.bin" | Out-Null
  $variants[$tag] = "$out\$tag.bin"
}
Msvc "msvc_O2_strict" "/O2 /fp:strict"
Msvc "msvc_Od_strict" "/Od /fp:strict"
Msvc "msvc_O2_precise" "/O2 /fp:precise"
Msvc "msvc_O2_strict_avx2" "/O2 /fp:strict /arch:AVX2"

$ref = Get-FileHash $variants["gcc_O2"] -Algorithm SHA256
$lines = @()
$lines += "reference: gcc_O2 sha256 $($ref.Hash) ($((Get-Item $variants['gcc_O2']).Length) bytes)"
foreach ($k in ($variants.Keys | Sort-Object)) {
  $h = Get-FileHash $variants[$k] -Algorithm SHA256
  $lines += ("{0,-28} {1}  {2}" -f $k, $h.Hash, $(if ($h.Hash -eq $ref.Hash) { "identical" } else { "DIFFERS" }))
}
$lines | Write-Host
New-Item -ItemType Directory -Force (Join-Path $root "results\portable_rng") | Out-Null
$lines | Set-Content -Path (Join-Path $root "results\portable_rng\rng_check.txt") -Encoding UTF8
