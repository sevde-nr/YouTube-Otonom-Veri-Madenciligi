# YouTube Veri Madenciligi ve Otonom Icerik Uretim Sistemi

Afyon Kocatepe Universitesi
Bilgisayar Muhendisligi
Veri Madenciligi Dersi - 2026

## Projenin Amaci

YouTube kisa videolarinin performansini tahmin etmek,
icerik kararlarini desteklemek ve video uretimini
otomatiklestirmek.

## Proje Modulleri

- Veri toplama ve temizleme
- Kesifsel veri analizi
- Ozellik muhendisligi
- Siniflandirma ve regresyon
- Icerik karar motoru
- Senaryo ve sahne planlama
- Video uretimi
- Seslendirme ve altyazi
- Kalite kontrolu
- Otomatik ozel video yukleme
- Donanim guvenligi
- Streamlit izleme paneli

## Klasor Yapisi

- initial_data_mining: Ilk veri madenciligi
- legacy: Onceki sistem ve deneyler
- src: Nihai sistem
- app: Streamlit arayuzu
- scripts: Otomasyon betikleri
- tests: Yazilim testleri
- config: Ornek yapilandirmalar
- docs: Teknik dokumantasyon

## Testler

Yerel gelistirme ortaminda 315 regresyon testi
basariyla tamamlanmistir.

## Guvenlik

API anahtarlari, erisim bilgileri, veri setleri
ve model agirliklari depoya dahil edilmemektedir.

## Kurulum ve Teknik Dokümantasyon

Ayrıntılı kurulum açıklamaları docs/KURULUM.md dosyasındadır.

WAN ve LTX video üretim deneyleri legacy/experiments
klasöründe yer almaktadır.

Config dosyaları güvenlik amacıyla yalnızca alan
şablonları biçiminde paylaşılmıştır.
