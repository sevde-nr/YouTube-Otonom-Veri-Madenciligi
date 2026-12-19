# Runs the prospective collector. For 'run' the DPAPI-protected key is decrypted into an
# environment variable of THIS process only and removed afterwards; it is never printed.
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_collector.ps1 -Command plan
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_collector.ps1 -Command run
param(
    [ValidateSet('run', 'plan', 'status', 'quality', 'purge', 'export')]
    [string]$Command = 'run',
    [string]$Python = ''
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $Python) { $Python = (Get-Command python -ErrorAction Stop).Source }
$keyFile = Join-Path $env:LOCALAPPDATA 'YouTubeOtonom\youtube_api_key.dpapi'
$code = 1
try {
    if ($Command -eq 'run') {
        if (-not (Test-Path $keyFile)) { throw "Anahtar dosyasi yok. Once scripts\set_youtube_api_key.ps1 calistirin." }
        $secure = Get-Content -Path $keyFile | ConvertTo-SecureString
        $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
        try { $env:YOUTUBE_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr) }
        finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
    }
    Push-Location $root
    try {
        & $Python (Join-Path $root 'src\20_prospective_collector.py') $Command
        $code = $LASTEXITCODE
    } finally { Pop-Location }
} finally {
    Remove-Item Env:YOUTUBE_API_KEY -ErrorAction SilentlyContinue
}
exit $code
