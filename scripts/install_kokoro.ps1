# Isolated Kokoro TTS environment (.venv-tts in the project). The system Python and its
# data-mining packages are NOT modified: the venv sees them read-only (--system-site-packages)
# and installs only what is missing. Model files come from the official kokoro-onnx GitHub
# release and are SHA256-verified.
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install_kokoro.ps1
param([string]$Python = '')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $Python) { $Python = (Get-Command python -ErrorAction Stop).Source }
$venv = Join-Path $root '.venv-tts'
if (-not (Test-Path (Join-Path $venv 'Scripts\python.exe'))) { & $Python -m venv --system-site-packages $venv }
$vpy = Join-Path $venv 'Scripts\python.exe'
& $vpy -m pip install --disable-pip-version-check "kokoro-onnx==0.6.1" "onnxruntime==1.32.0" "espeakng-loader==0.2.4"
if ($LASTEXITCODE) { throw 'pip kurulumu basarisiz.' }
& $vpy -c "import kokoro_onnx, onnxruntime, soundfile, numpy; print('kokoro_onnx OK, onnxruntime', onnxruntime.__version__, 'numpy', numpy.__version__)"
$models = Join-Path $root 'models\kokoro'
New-Item -ItemType Directory -Force -Path $models | Out-Null
$base = 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0'
$files = @{
    'kokoro-v1.0.int8.onnx' = '6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb'
    'voices-v1.0.bin'       = 'bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d'
}
foreach ($name in $files.Keys) {
    $target = Join-Path $models $name
    if (-not (Test-Path $target)) { Invoke-WebRequest -Uri "$base/$name" -OutFile $target -UseBasicParsing }
    $hash = (Get-FileHash -Algorithm SHA256 $target).Hash.ToLower()
    if ($hash -ne $files[$name]) { throw "$name SHA256 uyusmuyor ($hash). Dosyayi kullanmayin." }
    Write-Host "$name SHA256 OK"
}
& $Python (Join-Path $root 'src\26_voiceover.py') check
