# Stores the YouTube Data API key encrypted with Windows DPAPI (current user + this PC only).
# The key is typed into a hidden prompt: it never appears on screen, in PowerShell history,
# in the project folder, in Git, in logs or in MCP. Run once:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\set_youtube_api_key.ps1
$ErrorActionPreference = 'Stop'
$dir = Join-Path $env:LOCALAPPDATA 'YouTubeOtonom'
$file = Join-Path $dir 'youtube_api_key.dpapi'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
if (Test-Path $file) {
    $answer = Read-Host 'Kayitli anahtar var. Degistirmek icin EVET yazin'
    if ($answer -ne 'EVET') { Write-Host 'Degisiklik yapilmadi.'; exit 0 }
}
$secure = Read-Host 'YouTube Data API anahtari (gizli giris)' -AsSecureString
if ($secure.Length -lt 20) { throw 'Anahtar cok kisa gorunuyor; kaydedilmedi.' }
$secure | ConvertFrom-SecureString | Set-Content -Path $file -Encoding ascii
# Restrict the file to the current user only.
$acl = Get-Acl $file
$acl.SetAccessRuleProtection($true, $false)
$rule = New-Object System.Security.AccessControl.FileSystemAccessRule($env:USERNAME, 'FullControl', 'Allow')
$acl.SetAccessRule($rule)
Set-Acl -Path $file -AclObject $acl
Remove-Variable secure
Write-Host "Anahtar DPAPI ile sifrelenip kaydedildi: $file (yalniz bu kullanici ve bu bilgisayar cozebilir)."
