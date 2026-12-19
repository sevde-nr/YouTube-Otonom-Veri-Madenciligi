# ONE start command: (1) registers the hourly wake-up task for 17-20 Dec slots, (2) produces and uploads
# today's videos now (PRIVATE, within today's limit). Re-running it never exceeds the daily limit.
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_autonomy.ps1
param([string]$Python = '', [int]$Count = 2)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $Python) { $Python = (Get-Command python -ErrorAction Stop).Source }
& (Join-Path $PSScriptRoot 'register_autopilot_task.ps1') -Python $Python
& (Join-Path $PSScriptRoot 'run_autopilot.ps1') -Count $Count -Python $Python
exit $LASTEXITCODE
