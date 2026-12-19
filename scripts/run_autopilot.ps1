# Unattended PRIVATE production + upload, started by Task Scheduler (or by start_autonomy.ps1).
# All rules (authorization window, daily TSI limit, slot times, STOP/revoke, lock, ComfyUI start/stop,
# non-interactive OAuth) are enforced in Python; this wrapper only logs and shows a local toast on problems.
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_autopilot.ps1 -Scheduled
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_autopilot.ps1 -Count 2
#   -Startup (oturum acilisi tetigi): baglanti 20 dk beklemeden kontrol edilir, bugunun kacan slotlari telafi edilir.
param([switch]$Scheduled, [switch]$Startup, [int]$Count = 0, [string]$Python = '')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $Python) { $Python = (Get-Command python -ErrorAction Stop).Source }
$logDir = Join-Path $root 'outputs\automation\logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir ('autopilot_' + (Get-Date -Format 'yyyyMMdd') + '.log')
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
$pyArgs = @((Join-Path $root 'auto_shorts.py'), 'autopilot')
if ($Scheduled) { $pyArgs += '--scheduled' }
if ($Startup) { $pyArgs += '--startup' }
if ($Count -gt 0) { $pyArgs += @('--count', "$Count") }
Push-Location $root
try {
    "=== $(Get-Date -Format o) autopilot $($pyArgs[1..($pyArgs.Count-1)] -join ' ')" | Add-Content -Path $log -Encoding UTF8
    $ErrorActionPreference = 'Continue'  # PowerShell 5.1 turns redirected native stderr into errors
    & $Python @pyArgs 2>&1 | ForEach-Object { $line = "$_"; Write-Host $line; Add-Content -Path $log -Value $line -Encoding UTF8 }
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
} finally { Pop-Location }
"=== exit $code" | Add-Content -Path $log -Encoding UTF8
if ($code -ne 0) {
    $msg = @{2 = 'Uretim/yukleme hatasi'; 3 = 'OAuth yeniden yetki gerekli (youtube-auth)'; 4 = 'Otonom calisma durduruldu'; 5 = 'ComfyUI hazir olmadi'; 6 = 'Sistemik hata/on kontrol: yeni konu denenmedi'; 7 = 'Donanim guvenligi (GPU sicakligi) durdurdu'}[$code]
    if (-not $msg) { $msg = "Cikis kodu $code" }
    try {
        [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
        $xml = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02)
        $t = $xml.GetElementsByTagName('text')
        $t.Item(0).AppendChild($xml.CreateTextNode('YouTube Otonom')) | Out-Null
        $t.Item(1).AppendChild($xml.CreateTextNode("$msg - outputs\automation\ATTENTION.txt")) | Out-Null
        $appId = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe'
        [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($appId).Show([Windows.UI.Notifications.ToastNotification]::new($xml))
    } catch { }
}
exit $code
