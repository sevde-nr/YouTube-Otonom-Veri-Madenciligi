# API anahtari, Kokoro ve MCP: guvenlik ve kurulum notlari

## 1. YouTube API anahtari (DPAPI)
- Konum: `%LOCALAPPDATA%\YouTubeOtonom\youtube_api_key.dpapi`
  (ornek: `C:\Users\<kullanici>\AppData\Local\YouTubeOtonom\`). Proje klasorunun DISINDA; Git, MCP indeksi
  (`*.dpapi` ayrica `.cbmignore` ve `.gitignore` icinde) ve teslim ZIP'i bu dosyayi icermez.
- Icerik: `ConvertFrom-SecureString` ciktisi. Windows DPAPI ile yalniz ayni Windows kullanicisi, ayni bilgisayarda cozebilir.
  Dosya baska bilgisayara kopyalansa da cozulemez.
- Erisim izni: betik dosyanin kalitimini kapatir ve yalniz mevcut kullaniciya FullControl verir.
  Kontrol: `Get-Acl "$env:LOCALAPPDATA\YouTubeOtonom\youtube_api_key.dpapi" | Format-List Access`
- Giris: `Read-Host -AsSecureString` (ekranda gorunmez, PowerShell gecmisine yazilmaz).
- Kullanim: `scripts\run_collector.ps1 -Command run` anahtari yalniz o PowerShell isleminin ortam degiskenine cozer,
  Python alt islemi okur, is bitince degisken silinir. Toplayici anahtari loglamaz; hata metinlerinde `key=***` olarak maskelenir.
- Degistirme: `scripts\set_youtube_api_key.ps1` tekrar calistirilir ve `EVET` yazilir.
- Silme (proje bitince): `Remove-Item "$env:LOCALAPPDATA\YouTubeOtonom\youtube_api_key.dpapi"`; gerekirse anahtar
  Google Cloud Console > APIs & Services > Credentials altinda iptal edilir veya yenilenir.

## 2. Kokoro TTS (izole ortam)
- Ortam: proje kokunde `.venv-tts` (`python -m venv --system-site-packages`). Sistem Python'unun paketleri yalniz
  okunur; eksik paketler yalniz `.venv-tts` icine kurulur. Kaldirma: `.venv-tts` klasoru ve `models\kokoro` silinir.
- Paketler: kokoro-onnx 0.6.1 (MIT), onnxruntime 1.32.0 (MIT), espeakng-loader 0.2.4 (espeak-ng GPL-3.0 icerir),
  phonemizer 3.6.0 (GPL-3.0; kokoro-onnx bagimliligi olarak, kullanici onayi 2026-12-15) ve kucuk bagimliliklar
  (yaklasik 41 MB). `phonemizer-fork` KURULMAZ: ayni `phonemizer` modul adini kullandigi icin cakisir.
- Model: kokoro-v1.0.int8.onnx (92.361.271 bayt) ve voices-v1.0.bin (28.214.398 bayt),
  kaynak: https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0 ; model lisansi Apache-2.0 (Kokoro-82M).
- SHA256 NOTU: `scripts\install_kokoro.ps1` icindeki degerler RESMI OLARAK YAYIMLANMIS degerler degildir.
  Claude bu dosyalari 2026-12-15'te ayni resmi URL'den indirip hesaplamistir:
  - kokoro-v1.0.int8.onnx `6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb`
  - voices-v1.0.bin `bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d`
  Bu yalniz iki indirmenin ayni oldugunu gosterir; kaynagin butunlugu GitHub release'ine guvene dayanir.
- GPL-3.0 bilesenleri yerel kullanimda sorun yaratmaz; teslim ZIP'ine bu paketler konulmaz (yalniz kurulum betigi).

## 3. Whisper
- Yeni indirme yok. FFmpeg'in yerlesik `whisper` filtresi (kullanici dogruladi) ve mevcut `ggml-base.en.bin`
  (147.964.211 bayt) kullanilir. Yol `config/voice.json` icinde proje-goreli (`models/whisper/ggml-base.en.bin`);
  baska konumdaki model `YTO_WHISPER_MODEL` ortam degiskeniyle verilir (teslim paketi mutlak yola bagli degil).

## 4. MCP (Codebase Memory)
- `scripts\mcp_index_project.ps1`: once `-ListServers`, sonra `-ServerName`. Degisiklikten ONCE: zorunlu
  `.cbmignore` kurallari, proje genelinde (izlenmeyen dosyalar dahil) hassas dosya taramasi ve auto-index/watcher/hook/UI
  kontrolu; herhangi biri basarisizsa durur ve config'e dokunmaz. Config yedegi zaman damgali yeni dosyadir,
  yazimdan sonra tekrar okunarak dogrulanir; gecici CBM_ALLOWED_ROOT her durumda geri yuklenir.
