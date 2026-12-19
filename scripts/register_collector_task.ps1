# Registers the 4-hourly Task Scheduler job. Run ONLY after the first manual run succeeded.
# Battery: runs are allowed on battery and not stopped when switching to battery.
# Check an existing task without re-registering:
#   $s=(Get-ScheduledTask -TaskName YouTubeOtonom_Collector).Settings; $s.DisallowStartIfOnBatteries; $s.StopIfGoingOnBatteries
#   Get-ScheduledTaskInfo -TaskName YouTubeOtonom_Collector | Format-List LastRunTime,LastTaskResult,NextRunTime
# Collection itself stops in code at collection_end_utc (2026-12-18 23:59 TSI): later runs make
# no API call and only purge expired data (30-day retention), so the task stays until 2027-01-18.
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_collector_task.ps1
#   Hide the console window of the EXISTING task (only the action changes; trigger/settings untouched):
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_collector_task.ps1 -HiddenAction
param([string]$Python = '', [switch]$HiddenAction)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $Python) { $Python = (Get-Command python -ErrorAction Stop).Source }
$name = 'YouTubeOtonom_Collector'
if ($HiddenAction) {
    $t = Get-ScheduledTask -TaskName $name -ErrorAction Stop
    $vbs = Join-Path $root 'scripts\run_collector_hidden.vbs'
    if (-not (Test-Path $vbs)) { throw "$vbs yok." }
    $old = $t.Actions[0]
    Write-Host "Eski eylem: $($old.Execute) $($old.Arguments)"
    $a = "//B //Nologo `"$vbs`" -Command run -Python `"$Python`""
    $action = New-ScheduledTaskAction -Execute 'wscript.exe' -Argument $a -WorkingDirectory $root
    Set-ScheduledTask -TaskName $name -Action $action | Out-Null
    $n = (Get-ScheduledTask -TaskName $name).Actions[0]
    Write-Host "Yeni eylem: $($n.Execute) $($n.Arguments)"
    Write-Host 'Tetikleyici ve ayarlar degismedi. Geri almak icin eski eylemi Set-ScheduledTask ile geri yazin.'
    exit 0
}
if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) { throw "$name zaten var; once kontrol edin." }
$script = Join-Path $root 'scripts\run_collector.ps1'
$arg = "-NoProfile -ExecutionPolicy Bypass -File `"$script`" -Command run -Python `"$Python`""
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $arg -WorkingDirectory $root
$start = (Get-Date).AddMinutes(5)
$trigger = New-ScheduledTaskTrigger -Once -At $start -RepetitionInterval (New-TimeSpan -Hours 4) -RepetitionDuration (New-TimeSpan -Days 34)
$trigger.EndBoundary = '2027-01-18T23:59:00'
# Laptop: the default settings skip runs on battery (first 01:20 trigger did not fire while these were True).
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 2) -WakeToRun -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Description 'Prospektif YouTube toplayici (salt okunur API). Kod 2026-12-18 23:59 TSI sonra API cagirmaz; yalniz saklama temizligi yapar.' | Out-Null
$t = Get-ScheduledTask -TaskName $name
$s = $t.Settings
Write-Host "Dogrulama: DisallowStartIfOnBatteries=$($s.DisallowStartIfOnBatteries) StopIfGoingOnBatteries=$($s.StopIfGoingOnBatteries) StartWhenAvailable=$($s.StartWhenAvailable) WakeToRun=$($s.WakeToRun)"
if ($s.DisallowStartIfOnBatteries -or $s.StopIfGoingOnBatteries) { throw 'Pil ayarlari beklenen degerde degil.' }
Write-Host "Gorev kaydedildi: $name, ilk calisma $start, 4 saatte bir. Kaldirmak: Unregister-ScheduledTask -TaskName $name"
