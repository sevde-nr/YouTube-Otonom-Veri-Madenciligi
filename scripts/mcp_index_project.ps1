# Codebase Memory MCP: restrict CBM_ALLOWED_ROOT to the active project and index its safe source.
# Stops automatically (before any change) if a sensitive file is found outside the ignored folders,
# if a required .cbmignore rule is missing, or if auto-index / watcher / hooks / UI look enabled.
# Prints only names and safety-relevant fields, never env values other than CBM_ALLOWED_ROOT.
#   Step 1: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\mcp_index_project.ps1 -ListServers
#   Step 2: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\mcp_index_project.ps1 -ServerName "<name>"
param(
    [switch]$ListServers,
    [string]$ServerName = '',
    [string]$Config = "$env:LOCALAPPDATA\Claude-Data\claude_pzs8sxrjxfjjc\claude_desktop_config.json",
    [string]$Exe = 'D:\MCP_Tools\codebase-memory-mcp\installed\codebase-memory-mcp.exe'
)
$ErrorActionPreference = 'Stop'
$proj = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path -LiteralPath $Config)) { throw "Config bulunamadi: $Config" }
$j = Get-Content -LiteralPath $Config -Raw | ConvertFrom-Json
$names = @($j.mcpServers.PSObject.Properties.Name)
if ($ListServers -or -not $ServerName) { Write-Host 'MCP sunuculari:'; $names | ForEach-Object { Write-Host "  $_" }; exit 0 }
if ($names -notcontains $ServerName) { throw "Sunucu adi bulunamadi: $ServerName" }
$srv = $j.mcpServers.$ServerName

# 1) Required ignore rules
$ignore = Get-Content -LiteralPath (Join-Path $proj '.cbmignore') | ForEach-Object { $_.Trim() }
$required = @('secrets/', '.env', '.env.*', 'data/', 'outputs/', '_backups/', 'logs/', '.git/', '*.zip', '*.sqlite', '*.csv',
              '*.gguf', '*.safetensors', '*.onnx', '*.bin', '*.dpapi', '*.joblib', '.venv-tts/', 'models/')
$missing = $required | Where-Object { $ignore -notcontains $_ }
if ($missing) { throw ".cbmignore eksik kural: $($missing -join ', ') -- DURDURULDU" }
Write-Host ".cbmignore: gerekli $($required.Count) kural mevcut."

# 2) Sensitive files outside ignored folders (tracked or untracked)
$skip = '\\(\.git|data|outputs|_backups|logs|\.venv|\.venv-tts|venv|models|secrets|__pycache__)(\\|$)'
$pattern = '(^\.env)|token|secret|oauth|\.csv$|\.zip$|\.sqlite|\.onnx$|\.bin$|\.gguf$|\.safetensors$|\.joblib$|\.dpapi$|\.log$|\.tar\.gz$|\.pem$|\.key$'
$hits = Get-ChildItem -LiteralPath $proj -Recurse -File -Force |
    Where-Object { $_.FullName.Substring($proj.Length) -notmatch $skip -and $_.Name -match $pattern }
if ($hits) { $hits | ForEach-Object { Write-Host "HASSAS: $($_.FullName)" }; throw 'Hassas dosya bulundu -- indeksleme DURDURULDU, config degistirilmedi.' }
Write-Host 'Hassas dosya taramasi: temiz.'

# 3) Auto-index / watcher / hooks / UI must not be enabled (names only + their values)
$flags = @()
foreach ($p in $srv.PSObject.Properties) { if ($p.Name -match '(?i)auto|watch|hook|ui') { $flags += "$($p.Name)=$($p.Value)" } }
if ($srv.env) { foreach ($p in $srv.env.PSObject.Properties) { if ($p.Name -match '(?i)auto|watch|hook|(^|_)ui') { $flags += "env.$($p.Name)=$($p.Value)" } } }
$enabled = $flags | Where-Object { $_ -match '=(?i)(true|1|on|yes|enabled)$' }
Write-Host "Ilgili ayarlar: $(if ($flags) { $flags -join '; ' } else { 'tanimli degil (varsayilan)' })"
if ($enabled) { throw "Acik gorunen ayar: $($enabled -join '; ') -- DURDURULDU" }
Write-Host "command: $($srv.command)"
Write-Host "env anahtarlari (yalniz adlar): $(if ($srv.env) { ($srv.env.PSObject.Properties.Name) -join ', ' } else { '-' })"

# 4) Backup (never overwrite) and write CBM_ALLOWED_ROOT
$bak = "$Config.bak_" + (Get-Date -Format 'yyyyMMdd_HHmmss')
if (Test-Path -LiteralPath $bak) { throw "Yedek zaten var: $bak" }
Copy-Item -LiteralPath $Config -Destination $bak
if ((Get-FileHash -LiteralPath $Config).Hash -ne (Get-FileHash -LiteralPath $bak).Hash) { throw 'Yedek dogrulanamadi.' }
Write-Host "Config yedegi: $bak"
if (-not $srv.env) { $srv | Add-Member -NotePropertyName env -NotePropertyValue ([pscustomobject]@{}) }
$srv.env | Add-Member -NotePropertyName CBM_ALLOWED_ROOT -NotePropertyValue $proj -Force
[IO.File]::WriteAllText($Config, ($j | ConvertTo-Json -Depth 20), (New-Object Text.UTF8Encoding $false))
$check = (Get-Content -LiteralPath $Config -Raw | ConvertFrom-Json).mcpServers.$ServerName.env.CBM_ALLOWED_ROOT
if ($check -ne $proj) { Copy-Item -LiteralPath $bak -Destination $Config -Force; throw 'Config dogrulamasi basarisiz; yedek geri yuklendi.' }
Write-Host "Config dogrulandi: CBM_ALLOWED_ROOT = $check"

# 5) Index with a temporary process-level CBM_ALLOWED_ROOT, always restored
$hadOld = Test-Path Env:CBM_ALLOWED_ROOT
$old = $env:CBM_ALLOWED_ROOT
try {
    $env:CBM_ALLOWED_ROOT = $proj
    $out = & $Exe cli --json index_repository --repo-path $proj --mode fast --async false --doc-candidates false 2>&1
    $code = $LASTEXITCODE
    $out | Select-Object -First 40 | ForEach-Object { Write-Host $_ }
    if ($code) { throw "Indeksleme hata kodu: $code" }
} finally {
    if ($hadOld) { $env:CBM_ALLOWED_ROOT = $old } else { Remove-Item Env:CBM_ALLOWED_ROOT -ErrorAction SilentlyContinue }
    Write-Host "Gecici CBM_ALLOWED_ROOT geri yuklendi (onceden tanimli: $hadOld)."
}
Write-Host 'Bitti. Claude Desktop yeniden baslatilmali; dogrulama list_projects ve kod sorgusuyla yapilacak.'
Write-Host "Geri alma: Copy-Item -LiteralPath '$bak' -Destination '$Config' -Force"
