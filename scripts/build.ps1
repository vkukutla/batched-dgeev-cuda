# Windows build of the CUDA targets with nvcc + MSVC (and MinGW for the CPU-only tools).
#
#   powershell -ExecutionPolicy Bypass -File scripts\build.ps1 <target> [-Arch sm_89]
#
# Targets (outputs in build\win\):
#   bit        tests\gpu\test_gpu_vs_cpu.cu, kernel --fmad=false, bit-identity mode -> test_gpu_vs_cpu_bit.exe
#   fma        the same test in tolerance mode, default (FMA) build              -> test_gpu_vs_cpu_fma.exe
#   fake       harness proof: CPU core behind the GPU interface (must PASS)     -> test_gpu_vs_cpu_fake.exe
#   corrupt    the same with deliberate corruption (must FAIL)                  -> test_gpu_vs_cpu_corrupt.exe
#   global     tests\gpu\test_global_path.cu (--fmad=false)                     -> test_global_path.exe
#   multigpu   tests\gpu\test_multigpu.cu and bench\bench_multigpu.cu (--fmad=false)
#   splitbatch tests\gpu\test_split_batch.cu (--fmad=false): one batch split CPU/GPU, digests -> test_split_batch.exe
#   pipeline   tests\gpu\test_pipeline.cu + bench\bench_overlap.cu (--fmad=false)  -> test_pipeline.exe, bench_overlap.exe
#   launchplan tests\gpu\test_launch_plan.cu (--fmad=false) -> test_launch_plan.exe
#   hybrid     tests\gpu\test_hybrid_probe.cu + bench\bench_hybrid_probe.cu (--fmad=false) -> test_hybrid_probe.exe, bench_hybrid_probe.exe
#   test_ea    tests\gpu\test_ea.cu (--fmad=false)                              -> test_ea.exe
#   rounding   tests\gpu\test_rounding_selftest.cu and its four negative controls -> test_rounding_selftest[_breakK].exe
#   bench      bench\bench_gpu_eigvals.cu, default (FMA) build, + cuSOLVER     -> bench_gpu_eigvals.exe
#   benchbit   the same with --fmad=false (bit-identical kernel)               -> bench_gpu_eigvals_bit.exe
#   bench_ea   bench\bench_ea.cu, both builds                                   -> bench_ea.exe, bench_ea_bit.exe
#   ea         test_ea + bench_ea
#   ea_eval    bench\bench_ea_eval.cu, both builds -> bench_ea_eval.exe, bench_ea_eval_bit.exe (VF / family evaluation)
#   families   bench\bench_families.cu, both builds -> bench_families.exe, bench_families_bit.exe, and (MinGW + reference
#              LAPACK, needs LAPACK_REF_DIR) bench\families_ref.cpp -> families_ref.exe
#   examples   examples\example_gpu.cu, examples\example_ea.cu (nvcc) and examples\example_cpu.cpp (MinGW)
#   timer      bench\timer_check.cu (validation of the benchmark timers)         -> timer_check.exe
#   cpuref     bench\cpu_ref_bench.cpp (MinGW g++ -O2 -ffp-contract=off)    -> cpu_ref_bench.exe
#   dump       tests\gpu\dump_cpu_cases.cpp (MinGW + reference LAPACK), then writes build\win\cases.bin
#   vendor     bench\bench_vendor_gpu.cu (--fmad=false) + cuSOLVER: Xgeev multi-stream, XsyevBatched -> bench_vendor_gpu.exe
#   fallback   bench\bench_fallback.cu (--fmad=false; host DGEEV loaded at run time, --lapack DLL:SYMBOL) -> bench_fallback.exe
#   sar        vendor fallback multigpu
#   all        bit fma global multigpu test_ea bench benchbit bench_ea examples cpuref timer
#
# Configuration (environment variables; defaults in brackets):
#   CUDA_PATH       CUDA toolkit root [C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4]
#   VCVARS          vcvars64.bat of MSVC [VS 2022 BuildTools]
#   MINGW_BIN       MinGW-w64 UCRT64 bin directory with g++/gfortran [C:\msys64\ucrt64\bin]
#   LAPACK_REF_DIR  reference LAPACK 3.12 build with lib\liblapack.a, lib\libblas.a (target dump only)
#
# Host flags: /fp:strict and no /arch:AVX2, so MSVC never contracts a*b+c into an FMA and the host
# CPU core equals the MinGW -ffp-contract=off build bit for bit. MSYS's C:\msys64\usr\bin must not
# be on PATH while nvcc runs (its tools shadow the MSVC ones); this script removes it.
param([Parameter(Position = 0)][string]$Target = "all", [string]$Arch = "sm_89")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$out = Join-Path $root "build\win"
New-Item -ItemType Directory -Force $out | Out-Null
$cudaRoot = if ($env:CUDA_PATH) { $env:CUDA_PATH } else { "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4" }
$cudaBin = Join-Path $cudaRoot "bin"
$vcvars = if ($env:VCVARS) { $env:VCVARS } else { "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" }
$mingw = if ($env:MINGW_BIN) { $env:MINGW_BIN } else { "C:\msys64\ucrt64\bin" }
$inc = @("-I`"$root\include`"", "-I`"$root\tests\common`"", "-I`"$root\tests\gpu`"", "-I`"$root\cuda`"", "-I`"$root\bench`"")
$host_flags = "-Xcompiler `"/fp:strict /O2 /EHsc /wd4819`""
$kern = "`"$root\cuda\dgeev_eigvals_batched.cu`""
$multi = "`"$root\cuda\dgeev_eigvals_multigpu.cu`""
$pipe = "`"$root\cuda\dgeev_eigvals_pipeline.cu`""
$ea = "`"$root\cuda\dpr1_eigvals_ea.cu`" `"$root\cuda\dpr1_eigvals_driver.cu`""

function Invoke-Nvcc([string]$args_) {
  $savedPath = $env:PATH
  $env:PATH = (($env:PATH -split ';') | Where-Object { $_ -and ($_ -notmatch '\\msys64\\usr\\bin') }) -join ';'
  $cmd = "call `"$vcvars`" >nul && `"$cudaBin\nvcc.exe`" -arch=$Arch -std=c++17 -O2 $($inc -join ' ') $host_flags $args_"
  Write-Host "nvcc $args_"
  $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
  cmd /c $cmd 2>&1 | ForEach-Object { "$_" }
  $code = $LASTEXITCODE
  $ErrorActionPreference = $old
  $env:PATH = $savedPath
  if ($code -ne 0) { throw "nvcc failed: $args_" }
}

function Invoke-Gxx([string[]]$gargs) {
  $savedPath = $env:PATH
  $env:PATH = "$mingw;" + $env:PATH
  Write-Host "g++ $($gargs -join ' ')"
  & "$mingw\g++.exe" @gargs
  $code = $LASTEXITCODE
  $env:PATH = $savedPath
  if ($code -ne 0) { throw "g++ failed" }
}

function Build-Target([string]$t) {
  switch ($t) {
    "bit"      { Invoke-Nvcc "--fmad=false -DGPU_TEST_EXPECT_BITS -o `"$out\test_gpu_vs_cpu_bit.exe`" `"$root\tests\gpu\test_gpu_vs_cpu.cu`" $kern" }
    { $_ -in "fma", "tol" } { Invoke-Nvcc "-o `"$out\test_gpu_vs_cpu_fma.exe`" `"$root\tests\gpu\test_gpu_vs_cpu.cu`" $kern" }
    "fake"     { Invoke-Nvcc "-DGPU_TEST_FAKE -DGPU_TEST_EXPECT_BITS -o `"$out\test_gpu_vs_cpu_fake.exe`" `"$root\tests\gpu\test_gpu_vs_cpu.cu`"" }
    "corrupt"  { Invoke-Nvcc "-DGPU_TEST_FAKE -DGPU_TEST_FAKE_CORRUPT -DGPU_TEST_EXPECT_BITS -o `"$out\test_gpu_vs_cpu_corrupt.exe`" `"$root\tests\gpu\test_gpu_vs_cpu.cu`"" }
    "global"   { Invoke-Nvcc "--fmad=false -o `"$out\test_global_path.exe`" `"$root\tests\gpu\test_global_path.cu`" $kern" }
    "multigpu" {
      Invoke-Nvcc "--fmad=false -o `"$out\test_multigpu.exe`" `"$root\tests\gpu\test_multigpu.cu`" $multi $kern"
      Invoke-Nvcc "--fmad=false -o `"$out\bench_multigpu.exe`" `"$root\bench\bench_multigpu.cu`" $multi $kern"
    }
    "splitbatch" { Invoke-Nvcc "--fmad=false -o `"$out\test_split_batch.exe`" `"$root\tests\gpu\test_split_batch.cu`" $multi $kern" }
    "pipeline" {
      Invoke-Nvcc "--fmad=false -DGPU_TEST_EXPECT_BITS -o `"$out\test_pipeline.exe`" `"$root\tests\gpu\test_pipeline.cu`" $pipe $kern"
      Invoke-Nvcc "--fmad=false -DBENCH_BITBUILD -o `"$out\bench_overlap.exe`" `"$root\bench\bench_overlap.cu`" $pipe $kern"
    }
    "hybrid" {
      Invoke-Nvcc "--fmad=false -DGPU_TEST_EXPECT_BITS -o `"$out\test_hybrid_probe.exe`" `"$root\tests\gpu\test_hybrid_probe.cu`" $multi $kern"
      Invoke-Nvcc "--fmad=false -DBENCH_BITBUILD -o `"$out\bench_hybrid_probe.exe`" `"$root\bench\bench_hybrid_probe.cu`" $multi $kern"
    }
    "launchplan" { Invoke-Nvcc "--fmad=false -o `"$out\test_launch_plan.exe`" `"$root\tests\gpu\test_launch_plan.cu`" $kern" }
    "test_ea"  { Invoke-Nvcc "--fmad=false -o `"$out\test_ea.exe`" `"$root\tests\gpu\test_ea.cu`" $ea $kern" }
    "bench"    { Invoke-Nvcc "-o `"$out\bench_gpu_eigvals.exe`" `"$root\bench\bench_gpu_eigvals.cu`" $kern -lcusolver" }
    "benchbit" { Invoke-Nvcc "--fmad=false -DBENCH_BITBUILD -o `"$out\bench_gpu_eigvals_bit.exe`" `"$root\bench\bench_gpu_eigvals.cu`" $kern -lcusolver" }
    "bench_ea" {
      Invoke-Nvcc "-o `"$out\bench_ea.exe`" `"$root\bench\bench_ea.cu`" $ea $kern"
      Invoke-Nvcc "--fmad=false -DBENCH_BITBUILD -o `"$out\bench_ea_bit.exe`" `"$root\bench\bench_ea.cu`" $ea $kern"
    }
    "ea_eval"  {
      Invoke-Nvcc "-o `"$out\bench_ea_eval.exe`" `"$root\bench\bench_ea_eval.cu`" $ea $multi $kern"
      Invoke-Nvcc "--fmad=false -DBENCH_BITBUILD -o `"$out\bench_ea_eval_bit.exe`" `"$root\bench\bench_ea_eval.cu`" $ea $multi $kern"
    }
    "reflector" { Invoke-Nvcc "--fmad=false -DLAPACK_CPP_TEST_REFLECTOR -o `"$out\test_reflector_fast.exe`" `"$root\tests\gpu\test_reflector_fast.cu`" $kern" }
    "rounding" {
      Invoke-Nvcc "--fmad=false -o `"$out\test_rounding_selftest.exe`" `"$root\tests\gpu\test_rounding_selftest.cu`" `"$root\cuda\dpr1_eigvals_ea.cu`""
      foreach ($k in 1, 2, 3, 4) {
        Invoke-Nvcc "--fmad=false -DLAPACK_CPP_TEST_BREAK_ROUNDING=$k -o `"$out\test_rounding_selftest_break$k.exe`" `"$root\tests\gpu\test_rounding_selftest.cu`" `"$root\cuda\dpr1_eigvals_ea.cu`""
      }
    }
    "ea"       { Build-Target "test_ea"; Build-Target "bench_ea" }
    "families" {
      Invoke-Nvcc "-o `"$out\bench_families.exe`" `"$root\bench\bench_families.cu`" $ea $kern"
      Invoke-Nvcc "--fmad=false -DBENCH_BITBUILD -o `"$out\bench_families_bit.exe`" `"$root\bench\bench_families.cu`" $ea $kern"
      if ($env:LAPACK_REF_DIR) {
        $ref = $env:LAPACK_REF_DIR
        Invoke-Gxx @("-std=c++17", "-O2", "-ffp-contract=off", "-D__USE_MINGW_ANSI_STDIO=1", "-pthread", "-I$root\include", "-I$root\tests\common", "-I$root\bench",
                     "-o", "$out\families_ref.exe", "$root\bench\families_ref.cpp", "$ref\lib\liblapack.a", "$ref\lib\libblas.a", "-lgfortran")
      }
    }
    "examples" {
      Invoke-Nvcc "-o `"$out\example_gpu.exe`" `"$root\examples\example_gpu.cu`" $kern"
      Invoke-Nvcc "-o `"$out\example_ea.exe`" `"$root\examples\example_ea.cu`" $ea $kern"
      Invoke-Gxx @("-std=c++17", "-O2", "-ffp-contract=off", "-pthread", "-I$root\include", "-o", "$out\example_cpu.exe", "$root\examples\example_cpu.cpp")
    }
    "timer"    { Invoke-Nvcc "-o `"$out\timer_check.exe`" `"$root\bench\timer_check.cu`"" }
    "vendor"   { Invoke-Nvcc "--fmad=false -DBENCH_BITBUILD -o `"$out\bench_vendor_gpu.exe`" `"$root\bench\bench_vendor_gpu.cu`" $kern -lcusolver" }
    "fallback" { Invoke-Nvcc "--fmad=false -DBENCH_BITBUILD -o `"$out\bench_fallback.exe`" `"$root\bench\bench_fallback.cu`" $pipe $kern" }
    "sar"      { foreach ($x in "vendor", "fallback", "multigpu") { Build-Target $x } }
    "cpuref"   { Invoke-Gxx @("-std=c++17", "-O2", "-static", "-ffp-contract=off", "-I$root\include", "-I$root\bench", "-o", "$out\cpu_ref_bench.exe", "$root\bench\cpu_ref_bench.cpp") }
    "dump"     {
      if (-not $env:LAPACK_REF_DIR) { throw "set LAPACK_REF_DIR to a reference LAPACK build (lib\liblapack.a, lib\libblas.a)" }
      $ref = $env:LAPACK_REF_DIR
      Invoke-Gxx @("-std=c++17", "-O2", "-ffp-contract=off", "-I$root\include", "-I$root\tests\common", "-I$root\tests\gpu",
                   "-o", "$out\dump_cpu_cases.exe", "$root\tests\gpu\dump_cpu_cases.cpp", "$ref\lib\liblapack.a", "$ref\lib\libblas.a", "-lgfortran")
      $savedPath = $env:PATH; $env:PATH = "$mingw;" + $env:PATH
      & "$out\dump_cpu_cases.exe" "$out\cases.bin" 80
      $code = $LASTEXITCODE; $env:PATH = $savedPath
      if ($code -ne 0) { throw "dump_cpu_cases failed" }
    }
    "all"      { foreach ($x in "bit", "fma", "global", "multigpu", "pipeline", "hybrid", "test_ea", "bench", "benchbit", "bench_ea", "examples", "cpuref", "timer") { Build-Target $x } }
    default    { throw "unknown target $t (see the header of scripts\build.ps1)" }
  }
}

Build-Target $Target
