# YouTube Kısa Videolarında Veri Madenciliği Tabanlı Performans Tahmini ve Otonom İçerik Üretim Sistemi

Afyon Kocatepe Üniversitesi · Mühendislik Fakültesi · Bilgisayar Mühendisliği Bölümü
Veri Madenciliği dersi proje teslimi · Öğretim Elemanı: Dr. Öğr. Üyesi Kerem GENCER · Aralık 2026

Proje ekibi: Sevde Nur KOÇ, Sahranur TUNA, Esra ZARİÇ

Depo: https://github.com/sevde-nr/YouTube-Otonom-Veri-Madenciligi

## Projenin amacı

YouTube kısa videolarının yayın sonrası yaklaşık 24 saatlik (h24) izlenme performansını, yalnızca yayın öncesinde bilinebilen içerik özellikleriyle tahmin etmek; bu tahmini bir içerik karar motoruna bağlamak ve seçilen içeriği yerel yapay zekâ araçlarıyla otomatik olarak videoya dönüştürüp **private** olarak yüklemek.

## Klasör yapısı ve sürüm ayrımı

| Klasör | Aşama | İçerik |
|---|---|---|
| `initial_data_mining/` | **1. aşama (Ekim 2026)** | İlk veri madenciliği betikleri (00 birleştirme → 06 büyüme EDA), özgün hâli. |
| `src/00–08_*.py` | 1. aşamanın nihai kopyası | Aynı betiklerin veri kaynağı kapısı (`data_sources.require_usable`) eklenmiş sürümü ile ilk modelleme (05), büyüme modellemesi (07) ve literatür ablasyonu (08). Süresi dolmuş veride çalışmayı bilinçli olarak reddeder. |
| `legacy/` | **Önceki sistem (v4) ve deneyler** | `legacy/src/`: eski üretim hattı sürümleri; `legacy/experiments/`: WAN/LTX video üretim deney betikleri; `legacy/run_pipeline.py`: v4 kademeli başlatıcı (arşiv). |
| `src/20–38_*.py`, `src/*.py` | **Nihai sistem (v5)** | İleriye dönük veri toplayıcı (20), saklama denetimi (21), veri madenciliği çekirdeği (22, 37), karar motorları (27, 38), üretim hattı (10–13, 17–18, 24–30), yükleme ve zamanlama (14, 19, `autopilot.py`), donanım koruması (`hw_guard.py`). |
| `app/` | Nihai sistem | Salt okunur Streamlit izleme paneli. |
| `auto_shorts.py` | Nihai sistem | Ana komut satırı giriş noktası. |
| `workflows/` | Nihai sistem | ComfyUI iş akışları (FLUX görsel, LTX ve WAN görselden videoya). |
| `content/` | Nihai sistem | Yapılandırılmış içerik kütüphanesi. |
| `config/` | Nihai sistem | `*.example.json`: güvenli örnek yapılandırmalar (kimlik ve onay alanları maskeli, API toplama, yükleme ve öğrenen mod kapalı). |
| `scripts/` | Nihai sistem | Windows Görev Zamanlayıcısı, DPAPI anahtar kaydı, Kokoro kurulumu. |
| `tests/` | Nihai sistem | 315 birim ve entegrasyon testi (unittest). |
| `docs/` | | Kurulum, güvenlik, içerik mimarisi, veri politikası. |

Teslim paketinden yalnızca birebir mükerrer ve yedek dosyalar çıkarılmıştır: `legacy/src/00–06` (`initial_data_mining/` ile aynı), `legacy/src/11_video_renderer.py` (`src/` ile aynı), `*_OLD.py`, `*_backup.py`.

## Hızlı başlangıç

Ayrıntılar: [`docs/KURULUM.md`](docs/KURULUM.md).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Get-ChildItem config\*.example.json | ForEach-Object { Copy-Item $_ ($_.FullName -replace '\.example','') }
python -m unittest discover -s tests
python auto_shorts.py --help
```

## Test durumu

- Özgün geliştirme ortamında (Windows, gerçek yerel yapılandırma) 20 Aralık 2026: **315 testin 315'i başarılı** (`Ran 315 tests in 535.736s, OK`).
- Bu teslim paketinde temiz Linux ortamında, ağ erişimi kapalıyken ve yalnız örnek yapılandırmalarla: **311 başarılı, 3 başarısız, 1 atlandı.** 3 başarısız test (`test_authorization_window_stop_revoke`, `test_single_private_test_upload_recorded_and_not_repeatable`, `test_public_requires_policy_and_verified`), yerel olarak onaylanmış gerçek yükleme yetkisini ve kanal kimliğini doğrular. Örnek yapılandırmada yükleme kapalı olduğundan bu testlerin başarısız olması beklenen sonuçtur. Atlanan test eğitilmiş model paketini gerektirir; model paketleri depoya konmaz.

## Güvenlik ve veri politikası

- API anahtarı ve OAuth belirteçleri depoda değildir. Windows DPAPI ile kullanıcı profilinde şifreli tutulur (`scripts/set_youtube_api_key.ps1`).
- Ham ve işlenmiş veri setleri, SQLite veritabanı, model ağırlıkları, model paketleri, üretilen videolar ve türetilmiş deney çıktıları depoya eklenmez (`.gitignore`, `.cbmignore`).
- YouTube API verileri 30 gün saklama kuralıyla yönetilir. Türetilmiş metrik izni (`derived_metrics_allowed`) **false** durumundadır. Gerçek API verisiyle yapılan modelleme yalnız yerel akademik ders deneyi kapsamındadır ve resmî YouTube izni yerine geçmez.
- Otomatik yüklemeler yalnızca **private** görünürlükle yapılır. Herkese açık yayımlama manueldir.

## Lisans

Depoya bir lisans dosyası eklenmemiştir. Lisans seçimi proje ekibine aittir.
