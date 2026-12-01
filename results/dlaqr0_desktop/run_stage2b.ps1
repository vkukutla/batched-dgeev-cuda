# Stage 2b: full CPU timing, n = 80, 128, 200, 400, then an MKL row.
# Run from the repository root with nothing else running. Build first:
#   sh scripts/build_mingw.sh bench     (LAPACK_REF_DIR, OPENBLAS_DIR, EIGEN_DIR set)
#   mingw32-make -C bench MKL_DIR=<mkl venv>/Library/bin build/bench_cpu_mkl.exe      (optional)
# Single-thread rows are pinned to logical CPU 2 (a P core); all-thread rows are not pinned.
param([string]$MklDir = "<home>\Documents\batched-dgeev-deps\mkl-venv\Library\bin")
$ErrorActionPreference = "Stop"
$root = (Get-Location).Path
$out = Join-Path $root "results\dlaqr0_desktop"
$cpu = Join-Path $root "bench\build\bench_cpu.exe"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
$csv = Join-Path $out "stage2b.csv"
$log = Join-Path $out "stage2b.txt"
$load = Join-Path $out "stage2b_load_samples.txt"
Remove-Item $csv, $log, $load -ErrorAction SilentlyContinue

# keep Windows from sleeping while this process lives (ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
$k = Add-Type -Name Power -Namespace Stage2b -PassThru -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void]$k::SetThreadExecutionState([uint32]"0x80000001")

function Say($s) { $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $s; Write-Host $line; Add-Content $log $line -Encoding utf8 }

$cim = Get-CimInstance Win32_Processor
Say ("date {0}" -f (Get-Date -Format "yyyy-MM-dd"))
Say ("cpu {0}, {1} cores, {2} logical" -f $cim.Name.Trim(), $cim.NumberOfCores, $cim.NumberOfLogicalProcessors)
Say ((powercfg /getactivescheme) -join " ")
Say ("git {0}" -f (git rev-parse HEAD))
Say ((& g++ --version) | Select-Object -First 1)
Say ("total CPU load before: {0} %" -f ($cim.LoadPercentage))

$sampler = Start-Job -ArgumentList $load -ScriptBlock {
  param($f)
  while ($true) {
    $v = (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average
    Add-Content $f ("{0} {1}" -f (Get-Date -Format "HH:mm:ss"), $v)
    Start-Sleep -Seconds 30
  }
}

$me = Get-Process -Id $PID
$all = [int64]$me.ProcessorAffinity
try {
  foreach ($gen in "dpr1_log4_jitter", "random") {
    foreach ($t in 1, 0) {
      if ($t -eq 1) { $me.ProcessorAffinity = [IntPtr]0x4 } else { $me.ProcessorAffinity = [IntPtr]$all }
      Say ("gen {0}, threads {1}, process affinity mask 0x{2:X} (inherited by bench_cpu)" -f $gen, $t, [int64]$me.ProcessorAffinity)
      & $cpu --ns 80,128,200,400 --flop-batch --gen $gen --impl "ref,ours,ours_laqr0,openblas,openblas_lahqr,eigen" `
        --threads $t --reps 5 --warmup 1 --csv $csv | ForEach-Object { Write-Host $_; Add-Content $log $_ -Encoding utf8 }
      if ($LASTEXITCODE -ne 0) { throw "bench_cpu exit $LASTEXITCODE" }
    }
  }
  $mkl = Join-Path $root "bench\build\bench_cpu_mkl.exe"
  if (Test-Path $mkl) {
    # No reference LAPACK in this binary: its accuracy columns are relative to "ours". MKL runs sequential.
    $env:PATH = "$MklDir;" + $env:PATH
    $env:MKL_NUM_THREADS = "1"; $env:MKL_THREADING_LAYER = "SEQUENTIAL"
    $mklcsv = Join-Path $out "stage2b_mkl.csv"
    Remove-Item $mklcsv -ErrorAction SilentlyContinue
    foreach ($gen in "dpr1_log4_jitter", "random") {
      foreach ($t in 1, 0) {
        if ($t -eq 1) { $me.ProcessorAffinity = [IntPtr]0x4 } else { $me.ProcessorAffinity = [IntPtr]$all }
        Say ("MKL: gen {0}, threads {1}" -f $gen, $t)
        & $mkl --ns 80,128,200,400 --flop-batch --gen $gen --impl "ours,ours_laqr0,mkl,mkl_lahqr" `
          --threads $t --reps 5 --warmup 1 --csv $mklcsv | ForEach-Object { Write-Host $_; Add-Content $log $_ -Encoding utf8 }
        if ($LASTEXITCODE -ne 0) { Say "bench_cpu_mkl exit $LASTEXITCODE" }
      }
    }
  } else { Say "no bench_cpu_mkl.exe: MKL row skipped" }
  Say "done"
} finally {
  $me.ProcessorAffinity = [IntPtr]$all
  Stop-Job $sampler; Remove-Job $sampler
  [void]$k::SetThreadExecutionState([uint32]"0x80000000")
}
