# Reruns every timed experiment (scripts\run_desktop_benchmarks.ps1) while holding the shared-GPU lock, records the
# CPU load of the machine during the run, and then regenerates the derived data of the EA / conditioning results
# (50-digit truth of the dumped matrices, dense conditioning, scatter data).
#
#   build first (see scripts\run_desktop_benchmarks.ps1), then
#   powershell -ExecutionPolicy Bypass -File scripts\run_desktop_all.ps1 [-Only dense,sweep,ea,hybrid,cpu]
#
# Outputs: results\raw\* (as before), results\raw\load_samples.txt (total CPU load every 30 s during the run; other users of the
# machine show up there), results\ea_truth.csv, results\dense_validation\dpr1_conditioning.csv, dpr1_scatter.csv, dpr1_scatter_summary.txt.
param([string]$Only = "")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$raw = Join-Path $root "results\raw"
New-Item -ItemType Directory -Force $raw | Out-Null
$lock = if ($env:GPU_LOCK) { $env:GPU_LOCK } else { (Join-Path $env:TEMP "gpu.lock") }
if (Test-Path $lock) { throw "GPU lock $lock is held" }
New-Item -ItemType Directory $lock | Out-Null
$sampler = $null
try {
  $samples = Join-Path $raw "load_samples.txt"
  "# total CPU load percent (Win32_Processor average), one sample per 30 s, taken by a background job during scripts\run_desktop_all.ps1" | Set-Content $samples
  $sampler = Start-Job -ScriptBlock {
    param($path)
    while ($true) {
      $l = (Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average
      "{0} {1}" -f (Get-Date -Format "HH:mm:ss"), $l | Add-Content $path
      Start-Sleep 30
    }
  } -ArgumentList $samples
  $extra = if ($Only -ne "") { @("-Only", $Only) } else { @() }
  & powershell -ExecutionPolicy Bypass -File (Join-Path $root "scripts\run_desktop_benchmarks.ps1") @extra
} finally {
  if ($sampler) { Stop-Job $sampler; Remove-Job $sampler }
  Remove-Item $lock -Recurse -ErrorAction SilentlyContinue
}
