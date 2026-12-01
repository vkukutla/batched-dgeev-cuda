# Stage 2a: first CPU timing of the multishift path (ours_laqr0) against the other implementations.
# Run from the repository root with nothing else running. Build bench_cpu first:
#   sh scripts/build_mingw.sh bench     (LAPACK_REF_DIR, OPENBLAS_DIR, EIGEN_DIR set)
# Single-thread rows are pinned to logical CPU 2 (a P core of the i7-12700); all-thread rows are not
# pinned. Total CPU load is sampled every 30 s into load_samples.txt for the whole run.
$ErrorActionPreference = "Stop"
$root = (Get-Location).Path
$out = Join-Path $root "results\dlaqr0_desktop"
$cpu = Join-Path $root "bench\build\bench_cpu.exe"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
$csv = Join-Path $out "stage2a.csv"
$log = Join-Path $out "stage2a.txt"
$load = Join-Path $out "stage2a_load_samples.txt"
Remove-Item $csv, $log, $load -ErrorAction SilentlyContinue

# keep Windows from sleeping while this process lives (ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
$k = Add-Type -Name Power -Namespace Stage2a -PassThru -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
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
      & $cpu --ns 80,128 --flop-batch --gen $gen --impl "ref,ours,ours_laqr0,openblas,openblas_lahqr,eigen" `
        --threads $t --reps 5 --warmup 1 --csv $csv | ForEach-Object { Write-Host $_; Add-Content $log $_ -Encoding utf8 }
      if ($LASTEXITCODE -ne 0) { throw "bench_cpu exit $LASTEXITCODE" }
    }
  }
  Say "done"
} finally {
  $me.ProcessorAffinity = [IntPtr]$all
  Stop-Job $sampler; Remove-Job $sampler
  [void]$k::SetThreadExecutionState([uint32]"0x80000000")
}
