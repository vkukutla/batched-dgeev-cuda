# Clean source archive for deposit (Zenodo / Software Heritage): tracked files only, no build directories, logs,
# binaries or internal notes, fixed timestamps, SHA-256 manifest inside.
#   powershell -ExecutionPolicy Bypass -File scripts\make_release.ps1 [-Out OUT.zip] [-Version 1.0.0]
param([string]$Out = "", [string]$Version = "1.0.0")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$py = if ($env:PYTHON) { $env:PYTHON } elseif (Get-Command python -ErrorAction SilentlyContinue) { "python" } else { "py" }
$a = @("$root\scripts\release_tool.py", "release", "--version", $Version)
if ($Out) { $a += @("--out", $Out) }
& $py @a
exit $LASTEXITCODE
