# Registers / updates / disables the autopilot wake-up tasks (separate from YouTubeOtonom_Collector, never touched here).
#  - YouTubeOtonom_Autopilot       : wakes every N minutes (default upload_queue.offline_retry_minutes = 20).
#  - YouTubeOtonom_Autopilot_Logon : at user logon (+2 min), passes -Startup (connectivity checked at once).
# Python decides everything: today's due slots (10:00/14:00/18:00 TSI, same-day missed slots made up, earlier days
# never), queue first, daily limit, authorization window (ends 2026-12-20 23:59 TSI), STOP/revoke, lock.
# A wake with nothing due exits at once: no network, no API, no ComfyUI/GPU.
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_autopilot_task.ps1            # first time
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_autopilot_task.ps1 -Update    # replace old hourly task
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\register_autopilot_task.ps1 -Disable
# Default action: wscript.exe scripts\run_hidden.vbs (no console window). -Visible: old powershell.exe action.
param([string]$Python = '', [int]$IntervalMinutes = 0, [switch]$Update, [switch]$Disable, [switch]$Visible)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$names = @('YouTubeOtonom_Autopilot', 'YouTubeOtonom_Autopilot_Logon')
if ($Disable) {
    foreach ($n in $names) {
        if (Get-ScheduledTask -TaskName $n -ErrorAction SilentlyContinue) { Disable-ScheduledTask -TaskName $n | Out-Null; Write-Host "$n devre disi." }
        else { Write-Host "$n kayitli degil." }
    }
    exit 0
}
$existing = @($names | Where-Object { Get-ScheduledTask -TaskName $_ -ErrorAction SilentlyContinue })
if ($existing.Count -gt 0 -and -not $Update) {
    foreach ($n in $existing) { Enable-ScheduledTask -TaskName $n | Out-Null }
    Write-Host ("Zaten kayitli, etkinlestirildi: " + ($existing -join ', ') + ". Yeni ayarlarla degistirmek icin -Update ekleyin.")
    exit 0
}
if ($IntervalMinutes -le 0) {
    $IntervalMinutes = 20
    try {
        $pol = Get-Content -Raw -Encoding UTF8 (Join-Path $root 'config\upload_policy.json') | ConvertFrom-Json
        if ($pol.upload_queue.offline_retry_minutes) { $IntervalMinutes = [int]$pol.upload_queue.offline_retry_minutes }
    } catch { }
}
if ($IntervalMinutes -lt 5) { throw 'IntervalMinutes en az 5 olmali.' }
if (-not $Python) { $Python = (Get-Command python -ErrorAction Stop).Source }
$script = Join-Path $root 'scripts\run_autopilot.ps1'
$end = [datetime]'2026-12-21T00:00:00'
$now = Get-Date
if ($now -ge $end) { throw 'Yetki penceresi bitti; gorev kaydedilmedi.' }
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 3) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$settings.StartWhenAvailable = $false

$vbs = Join-Path $root 'scripts\run_hidden.vbs'
function New-WakeAction([string]$extra) {
    if ($Visible) {
        $a = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`" -Scheduled $extra -Python `"$Python`""
        return New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $a -WorkingDirectory $root
    }
    $a = "`"$vbs`" -Scheduled $extra -Python `"$Python`""
    return New-ScheduledTaskAction -Execute 'wscript.exe' -Argument $a -WorkingDirectory $root
}

# 1) periodic wake
$action = New-WakeAction ''
$start = $now.Date.AddHours($now.Hour + 1)
if ($start -ge $end) { $start = $now.AddMinutes(1) }
$trigger = New-ScheduledTaskTrigger -Once -At $start -RepetitionInterval (New-TimeSpan -Minutes $IntervalMinutes) -RepetitionDuration ($end - $start)
$trigger.EndBoundary = $end.ToString('s')
Register-ScheduledTask -TaskName $names[0] -Action $action -Trigger $trigger -Settings $settings -Force `
    -Description "YouTube Otonom: $IntervalMinutes dk'da bir uyanir; Python yalniz bekleyen slot/kuyruk varsa calisir. PRIVATE, 2026-12-20 23:59 TSI sonra yukleme yok." | Out-Null

# 2) logon wake (connectivity + same-day catch-up checked immediately)
$actionL = New-WakeAction '-Startup'
$triggerL = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
$triggerL.Delay = 'PT2M'
$triggerL.EndBoundary = $end.ToString('s')
Register-ScheduledTask -TaskName $names[1] -Action $actionL -Trigger $triggerL -Settings $settings -Force `
    -Description 'YouTube Otonom: oturum acilisinda bekleyen kuyruk ve bugunun kacan slotlari icin kontrol.' | Out-Null

Write-Host "Kaydedildi: $($names[0]) (ilk uyanma $start, her $IntervalMinutes dk, bitis $end)"
Write-Host "Kaydedildi: $($names[1]) (oturum acilisi + 2 dk, -Startup)"
Write-Host 'Veri toplayici gorevi (YouTubeOtonom_Collector) degistirilmedi. Kapatmak: -Disable'
