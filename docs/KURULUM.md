# Kurulum ve Çalıştırma

## 1. Gereksinimler

| Bileşen | Kullanım | Not |
|---|---|---|
| Windows 10/11 | Nihai sistemin çalıştığı ortam | DPAPI, Görev Zamanlayıcısı ve PowerShell betikleri Windows'a özgüdür. Testler Linux'ta da çalışır. |
| Python 3.12+ | Ana ortam | Paket Python 3.13 ile de test edildi. |
| Git | Kaynak takibi | |
| FFmpeg / ffprobe | Video birleştirme ve kalite kontrolü | `PATH` üzerinde olmalıdır. |
| ComfyUI (127.0.0.1:8188) | Görsel ve hareket üretimi | `workflows/` dosyalarını kullanır. |
| Modeller (depoda yok) | `flux1-schnell-Q3_K_S.gguf`, `ltxv-2b-0.9.6-distilled-04-25.safetensors`, Wan2.1 (isteğe bağlı), whisper.cpp `ggml-base.en.bin`, Kokoro ONNX | Her model kendi lisansıyla indirilmelidir. |
| NVIDIA GPU (≥6 GiB VRAM) | Yerel üretim | Geliştirmede RTX 3050 6 GiB kullanıldı. |

## 2. Python ortamları

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Seslendirme ayrı bir ortamda çalışır:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install_kokoro.ps1   # .venv-tts + requirements-tts.txt sürümleri
```

## 3. Yapılandırma

`config/*.example.json` dosyaları gerçek yapılandırmaların güvenli kopyalarıdır. Kimlik ve onay alanları maskelenmiş; API toplama (`collector.compliance.real_api_runs_approved`), private yükleme (`upload_policy.*.enabled`) ve öğrenen karar modu (`decision.learned_mode = shadow`) kapalıdır.

```powershell
Get-ChildItem config\*.example.json | ForEach-Object { Copy-Item $_ ($_.FullName -replace '\.example','') }
```

Gerçek kullanımda aşağıdakiler yalnız açık kullanıcı onayıyla yerel `config/*.json` dosyalarında değiştirilir. Bu dosyalar depoya eklenmemelidir.

- `upload_policy.json`: `enabled`, `authorized_by`, `authorized_at`, `expected_channel_id`, tarih pencereleri.
- `collector.json`: `real_api_runs_approved`, `collection_end_utc`.
- `data_sources.json`: `derived_metrics_allowed` yalnız YouTube ek politikası resmî olarak kabul edilmişse `true` yapılabilir.

## 4. Kimlik bilgileri

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\set_youtube_api_key.ps1   # API anahtarı, DPAPI
python auto_shorts.py youtube-auth                                                    # OAuth (private yükleme kapsamı)
```

Anahtar ve belirteçler `%LOCALAPPDATA%\YouTubeOtonom\` altında şifreli tutulur; proje klasörüne yazılmaz.

## 5. Bileşenleri çalıştırma

| Amaç | Komut |
|---|---|
| Ortam kontrolü | `python auto_shorts.py preflight`, `python auto_shorts.py comfyui-check`, `python auto_shorts.py hw-status` |
| İleriye dönük veri toplama (onay gerekir) | `powershell -File scripts\run_collector.ps1` · görev kaydı: `scripts\register_collector_task.ps1` |
| Saklama denetimi | `python src/21_data_retention_audit.py` |
| Nihai veri madenciliği | `python src/37_real_dm.py --source real` (gerçek veri, akademik izin kaydı gerekir) · `--source synthetic` (sentetik veriyle akış testi) |
| Karar simülasyonu (gölge) | `python src/38_learned_decision.py --help` |
| Tek video hazırlama → birleştirme | `python auto_shorts.py prepare` → `images` → `motion` → `compose` → `review` |
| Private yükleme (onay gerekir) | `python auto_shorts.py upload-private` |
| Otonom döngü | `python auto_shorts.py autopilot` · görev kaydı: `scripts\register_autopilot_task.ps1` |
| İzleme paneli | `streamlit run app/streamlit_app.py` |

İlk aşama betikleri (`initial_data_mining/`) Ekim 2026 verisi için yazılmıştır. Bu veri 30 günlük saklama süresini aştığı için yeniden çalıştırılmamalıdır.

## 6. Testler (çevrimdışı)

```powershell
python -m unittest discover -s tests
```

- Testler ağ erişimi gerektirmez. API, ComfyUI ve YouTube çağrıları sahte nesnelerle (mock) sınanır.
- Örnek yapılandırmayla 3 test bilerek başarısız olur: yükleme yetki penceresi, tek seferlik private entegrasyon testi ve kanal kimliği doğrulaması. Bu testler yerel onaylı `upload_policy.json` gerektirir.
- 1 test, eğitilmiş model paketi (`outputs/experiments/real_dm_*`) olmadığında atlanır.
- `test_dashboard` testleri Git deposu içinde çalıştırılmalıdır (`git_head`).

## 7. Güvenlik

Gerçek API erişimi, veri toplama, zamanlanmış görevler ve video yükleme, yerel yapılandırma ve açık yetkilendirme olmadan başlatılmaz. Ayrıntı: `docs/GUVENLIK_VE_KURULUM.md`, `docs/VERI_POLITIKASI_VE_ENVANTER.md`.
