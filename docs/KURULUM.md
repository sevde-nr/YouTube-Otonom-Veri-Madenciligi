# Kurulum ve Çalıştırma

## Gereksinimler

- Windows 10 veya Windows 11
- Python 3.12
- Git
- FFmpeg
- ComfyUI
- Uyumlu yapay zekâ modelleri
- YouTube Data API erişimi
- YouTube OAuth yetkilendirmesi

## Python ortamı

Proje klasöründe:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

## Yapılandırma

config klasöründeki example.json dosyaları,
gerçek yapılandırmaların üst düzey alan şablonlarıdır.

Bu dosyalar çalıştırılabilir hazır ayarlar değildir.
Alanların uygun değerlerle ve gerekli alt alanlarla
yerel ortamda doldurulması gerekir.

API anahtarları ve OAuth bilgileri depoya eklenmemelidir.

## Veri setleri

Ham ve işlenmiş veri setleri bu kaynak kodu
teslimine dahil edilmemiştir.

Veri toplama ve kullanma işlemleri gerekli izinler
ve YouTube platform politikaları kapsamında yapılmalıdır.

## Sistem komutları

Ana giriş noktası auto_shorts.py dosyasıdır.

    python auto_shorts.py --help

## Testler

Özgün geliştirme ortamında 20 Aralık 2026 tarihinde
315 regresyon testi başarıyla tamamlanmıştır.

Bu teslim paketinin bağımsız kurulumu ve tüm testlerinin
yeniden çalıştırılması ayrıca doğrulanmalıdır.

## Video üretim deneyleri

WAN ve LTX deneylerinin kaynak kodları
legacy/experiments klasöründe bulunmaktadır.

## Güvenlik

Gerçek API erişimi, veri toplama, zamanlanmış görevler
ve video yükleme işlemleri gerekli yerel yapılandırma
ve yetkilendirme olmadan başlatılmamalıdır.
