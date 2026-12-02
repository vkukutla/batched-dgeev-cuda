# Windows build (nvcc + MSVC) of the rigorous-EA / driver / C-binding targets.
#
#   powershell -ExecutionPolicy Bypass -File scripts\build_ea_rigor.ps1 <target> [-Arch sm_89]
#
# Targets (outputs in build\win\):
#   test_ea_rigor  tests\gpu\test_ea_rigor.cu (--fmad=false)       -> test_ea_rigor.exe
#   test_c_api     tests\c\test_c_api.c (MSVC /TC) + library        -> test_c_api.exe
#   bench          bench\bench_ea_rigor.cu, FMA and --fmad=false    -> bench_ea_rigor.exe, bench_ea_rigor_bit.exe
#   all            test_ea_rigor test_c_api bench
# Same configuration variables as build.ps1 (CUDA_PATH, VCVARS).
param([Parameter(Position = 0)][string]$Target = "all", [string]$Arch = "sm_89")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$out = Join-Path $root "build\win"
New-Item -ItemType Directory -Force $out | Out-Null
$cudaRoot = if ($env:CUDA_PATH) { $env:CUDA_PATH } else { "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4" }
$cudaBin = Join-Path $cudaRoot "bin"
$vcvars = if ($env:VCVARS) { $env:VCVARS } else { "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" }
$inc = @("-I`"$root\include`"", "-I`"$root\tests\common`"", "-I`"$root\tests\gpu`"", "-I`"$root\cuda`"", "-I`"$root\bench`"")
$host_flags = "-Xcompiler `"/fp:strict /O2 /EHsc /wd4819`""
$lib = "`"$root\cuda\dgeev_eigvals_batched.cu`" `"$root\cuda\dpr1_eigvals_ea.cu`" `"$root\cuda\dpr1_eigvals_driver.cu`" `"$root\cuda\lapack_cpp_c.cu`" `"$root\cuda\dgeev_eigvals_pipeline.cu`""

function Invoke-Shell([string]$cmdline) {
  $savedPath = $env:PATH
  $env:PATH = (($env:PATH -split ';') | Where-Object { $_ -and ($_ -notmatch '\\msys64\\usr\\bin') }) -join ';'
  $cmd = "call `"$vcvars`" >nul 2>&1 && $cmdline"
  $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
  cmd /c $cmd 2>&1 | ForEach-Object { "$_" }
  $code = $LASTEXITCODE
  $ErrorActionPreference = $old
  $env:PATH = $savedPath
  if ($code -ne 0) { throw "failed: $cmdline" }
}
function Invoke-Nvcc([string]$args_) {
  Write-Host "nvcc $args_"
  Invoke-Shell "`"$cudaBin\nvcc.exe`" -arch=$Arch -std=c++17 -O2 $($inc -join ' ') $host_flags $args_"
}

function Build-Target([string]$t) {
  switch ($t) {
    "test_ea_rigor" { Invoke-Nvcc "--fmad=false -DBENCH_BITBUILD -o `"$out\test_ea_rigor.exe`" `"$root\tests\gpu\test_ea_rigor.cu`" $lib" }
    "test_ea_rigor_fma" { Invoke-Nvcc "-o `"$out\test_ea_rigor_fma.exe`" `"$root\tests\gpu\test_ea_rigor.cu`" $lib" }
    "test_c_api" {
      Write-Host "cl /TC test_c_api.c"
      Invoke-Shell "cl /nologo /TC /O2 /W3 /I`"$root\cuda`" /c `"$root\tests\c\test_c_api.c`" /Fo`"$out\test_c_api.obj`""
      Invoke-Nvcc "--fmad=false -o `"$out\test_c_api.exe`" `"$out\test_c_api.obj`" $lib"
    }
    "bench" {
      $legacy = "`"$root\bench\legacy\dpr1_eigvals_ea_legacy.cu`""
      $b = "`"$root\bench\bench_ea_rigor.cu`""
      Invoke-Nvcc "-o `"$out\bench_ea_rigor.exe`" $b $lib $legacy"
      Invoke-Nvcc "--fmad=false -DBENCH_BITBUILD -o `"$out\bench_ea_rigor_bit.exe`" $b $lib $legacy"
    }
    "all" { foreach ($x in "test_ea_rigor", "test_c_api", "bench") { Build-Target $x } }
    default { throw "unknown target $t" }
  }
}
Build-Target $Target
