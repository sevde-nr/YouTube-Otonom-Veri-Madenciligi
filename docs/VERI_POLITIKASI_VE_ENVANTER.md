# Veri Politikası, Eski Veri Durumu ve Toplama Kodu Envanteri

Tarih: 2026-12-15. Bu belge hukuki görüş değildir. Kaynak olarak yalnızca resmi sayfalar kullanıldı. Akademik muafiyet varsayılmadı. Silme veya değişiklik yapılmadı.

Kaynaklar:
- YouTube API Services Developer Policies: https://developers.google.com/youtube/terms/developer-policies (son güncelleme 2026-11-06)
- Additional policies for derived metrics and data storage: https://developers.google.com/youtube/terms/derived-metrics-policy (son güncelleme 2026-09-14)
- YouTube Researcher Program: https://research.youtube.com/how-it-works ve https://research.youtube.com/policies/terms

Etiketler:
- [Doğrulandı]: resmi sayfada okundu veya kodda ya da veride çalıştırılarak görüldü.
- [Yorum]: metnin uygulamaya yorumu.
- [Belirsiz]: metin konuyu açıkça düzenlemiyor.

## 1. Politika özeti

| Konu | Kural | Durum |
|---|---|---|
| Yetkisiz veri (Non-Authorized) | Kullanıcı kimlik bilgisi olmadan erişilen API verisi: başka kanalların herkese açık verisi. Bu veriden alınan istatistikler 30 günden uzun saklanamaz (III.E.4). | [Doğrulandı] |
| Yetkili veri (Authorized) | Kullanıcının OAuth ile açıkça izin verdiği veri, örneğin kendi kanalımız. 30 gün sonra silinmeli ya da yenilenmeli (III.E.4). | [Doğrulandı] |
| Tutarlılık | Saklanan veri güncel veriyle tutarlı tutulmaya çalışılmalı (III.E.4). Silme talebinde silme 7 gün içinde yapılır. | [Doğrulandı] |
| Türetilmiş metrik | API verisinden yeni ya da türetilmiş veri veya metrik üretmek yasak (III.E.4.h). Örnek: beğeni sayısından başka metrik hesaplamak. | [Doğrulandı] |
| Birleştirme | API verisi yalnız kanal düzeyinde birleştirilebilir. YouTube'un kullanımı veya işi hakkında içgörü üretilemez. Farklı içerik sahiplerinin verisi birleştirilemez (III.E.2). | [Doğrulandı] |
| Ek izin (III.L, 1 Haziran 2026'dan itibaren) | Yalnız denetimden geçmiş ve analitik kullanım senaryosu olan geliştiriciler için geçerli. Ek metrik, uzun istatistik saklama ya da ikisi için açıkça başvurmuş olmak gerekir. | [Doğrulandı] |
| Ek iznin kapsamı | İstatistik metrikleri (görüntülenme, beğeni, abone, yorum sayısı) ve izinli türetilmiş metrikler 36 takvim ayına kadar saklanabilir. Başlık, kanal adı, açıklama ve yorum metni 30 gün kuralına bağlı kalır. | [Doğrulandı] |
| İzinli türetilmiş metrik örnekleri | Kanal skoru ve oranları; üçüncü taraf tahmini olarak gösterilen finansal projeksiyon; YouTube kategorilerinden ayrı içerik etiketleme; toplu veriden duygu analizi; liderlik tablosu ve tarihsel karşılaştırma; marka uygunluğu planlaması. Bu metrikler API'den gelen metriklerden ayrı gösterilmeli ve hizmet "YouTube üzerinde analitik kullanım" yansıtmalı. | [Doğrulandı] |
| Ek izne başvuru | yt_api_form → "Section 5: Use Cases, API Integration, and Feature Implementation" → "Analytics & Reporting". Değişikliği kabul etmek ve denetimden geçmek gerekir. | [Doğrulandı] |
| ML ve model eğitimi | Developer Policies ve derived-metrics sayfası ML eğitimini açıkça düzenlemiyor. Metin, API verisi üzerinde ek hak olmadığını söylüyor. | [Belirsiz] |
| Researcher Program | Öğrenciler başvurabilir (akreditasyonlu, kâr amacı gütmeyen kurum gerekir). Türetilmiş metrik ve yayın serbest. Veri 30 günde bir yenilenir ve analiz için sabitlenebilir. Program verisi "kişisel araştırma kullanımı" dışında hiçbir uygulamada kullanılamaz. Türkiye'nin uygunluğu sayfada belirtilmemiş. | [Doğrulandı] |

**Sonuç [Yorum]:** Ek izin olmadan, başka kanalların istatistikleriyle büyüme oranı, viral etiketi ve ML modeli üretmek III.E.4.h ile çatışma riski taşıyor.

- **Ek izin:** Yalnız "analitik kullanım senaryosu" olan ve denetimden geçen geliştiriciye veriliyor. Otomatik içerik üretim sisteminin bu tanıma girip girmediği belirsiz. Karar YouTube'un.
- **Researcher Program:** Akademik analiz ve rapor için uygun bir yol. Ancak program verisinin otonom yayın sistemine (bir "uygulama") beslenmesi programın şartlarıyla çatışıyor.

## 2. Faaliyet bazında değerlendirme

Sütunlar:
- **Ek izin yok:** strict_30d modu.
- **Ek izin var:** amendment_36m modu.
- **RP:** Researcher Program.

| Faaliyet | Ek izin yok | Ek izin var | RP | Not |
|---|---|---|---|---|
| 1. Rakip video istatistiği toplama | 30 günü aşmadan geçici saklama mümkün. Farklı içerik sahiplerinin verisini birleştirmek riskli. | İstatistik 36 aya kadar saklanabilir. Metadata 30 gün. | Araştırma için uygun. | Toplayıcı her çalışmada silme yapar. |
| 2. Geçmiş görüntülenmeleri saklama | En fazla 30 gün. | 36 aya kadar. | Sabitlenmiş anlık görüntü olarak saklanabilir. | Yenileme eski ölçümün ömrünü uzatmaz. |
| 3. Büyüme oranı | Türetilmiş metrik; yasak riski yüksek. | "Oran ve skor" olarak muhtemelen izinli; API metriklerinden ayrı gösterilmeli. | İzinli. | |
| 4. Viral tahmin | Türetilmiş skor; yasak riski yüksek. | Belirsiz: "custom score" kapsamına girebilir. | Araştırmada izinli; uygulamada kullanılamaz. | |
| 5. ML eğitimi | Belirsiz, temkinli okumayla yasak. | Belirsiz; ML metinde yok. | Araştırma modeli olabilir; uygulamaya giremez. | Model dosyası türetilmiş artefakt sayılır ve kaynak verinin süresi dolunca silinir (kayıt mekanizması kuruldu). |
| 6. Konu keşfi / sınıflandırma | Başlık metni üzerinde türetilmiş etiket; risk orta. | "İçerik kategorizasyonu" açıkça örnek olarak sayılmış; YouTube kategorilerinden ayrı olmalı. | İzinli. | Başlıklar her durumda 30 gün. |
| 7. Yayın saati tahmini | Türetilmiş birleştirme; risk yüksek. | Belirsiz. | Araştırmada izinli. | |
| 8. Kendi kanal verisi (OAuth) | 30 gün; sonra yenile veya sil. Türetilmiş metrik yasağı burada da geçerli. | 36 aya kadar istatistik. | Gerekmez. | YouTube Analytics API ayrıca incelenmedi [Belirsiz]. Studio'dan dışa aktarım API verisi değildir, ancak YouTube ToS'a tabidir; ayrıca doğrulanmalı. |
| 9. Otomatik geri besleme öğrenmesi | Kendi verisi ve 30 günlük kayan pencereyle, model de 30 günde silinirse en düşük risk; yine de türetme riski var. | Uygulanabilir. | Uygun değil (uygulama yasağı). | |

## 3. Eski veri setleri ([Doğrulandı], `src/21_data_retention_audit.py`, 2026-12-15)

**Süresi geçmiş: 13 dosya.** Hepsinin en eski toplama tarihi 66–70 gün önce.
- `data/batches/raw_batch_3/4/5.csv`: 2026-10-07, 10-08 ve 10-10.
- `data/raw/youtube_dataset_all_raw.csv`: 5.907 video; toplama 10-06 ile 10-10 arası.
- `data/processed/` altındaki 7 CSV.
- `data/snapshots/video_growth_analysis_2026-10-17.csv`: ölçüm 2026-10-16.
- `outputs/growth_eda/missing_second_measurement.csv`

**Türetilmiş veya API alanı taşıyan: 19 dosya.**
- `outputs/eda/*`, `outputs/strategy/*` (içinde `strategy_report.json`), `outputs/modeling/*`, `outputs/literature_ablation/*`.
  - `holdout_predictions.csv` 1.522 video ID'si içeriyor.
- `outputs/growth_eda/*`, `outputs/growth_modeling/*`, `outputs/figures/*.png`.
- `outputs/growth_eda/negative_growth_videos.csv` istatistik içeriyor.
- Kaydedilmiş model dosyası (pkl/joblib) yok.

**Süresi yaklaşan:**
- `outputs/automation/research.json`: canlı API, 2026-11-24 tarihli. Süresi 2026-12-24'te doluyor.

**Kopyalar ve yedekler:**
- `_backups/v5_baseline_20261215.tar.gz`: yukarıdaki 32 CSV'yi içeriyor.
- **Yerel git geçmişi:** baseline commit f41f2a9, `data/` ve `outputs/` altında 58 dosyayı izliyor. Dosyalar silinse de geçmişte kalır. Uzak depo yok.
- Kullanıcının kendi zip'i: konumu bilinmiyor.
- Claude kapsayıcısındaki yüklenmiş zip ve açılmış kopya: `/mnt/user-data/uploads/...zip` ve `/tmp/yt_loKF`.

**Yenilenebilirlik:**
- 5.907 video ID'si ile `videos.list` yaklaşık 119 birim tutar. Ama yalnız **bugünkü** değerleri döndürür.
- Kurtarılamaz olanlar:
  - 2026-10 tarihli ilk görüntülenmeler,
  - ilk kanal abone sayıları,
  - 10-16 tarihli ikinci ölçüm,
  - büyüme farkları.
- Videolar artık 2–15 aylık; sabit ufuk (24/72/168 saat) etiketi bu videolar için hiçbir zaman üretilemez.
- Politikada video ID'leri için ayrı bir süre istisnası olduğunu doğrulamadım. Temkinli olarak ID de API verisi sayıldı [Belirsiz].

**Etkilenen kod yolu:**
- `09_content_strategy_engine.py` ve `auto_shorts.py prepare` hâlâ `youtube_dataset_model_ready_growth.csv` dosyasını, yani süresi geçmiş veriyi kullanıyor.
- `16_live_youtube_research.py --live` olmayan modda da aynı dosyayı okuyor.

### Güncelleme planı (öneri; çalıştırılmadı)
1. Dondur: eski veriyle yeni EDA, konu keşfi veya eğitim yapılmasın.
   - 09 ve 16'nın eski veri okumasına bir kapı eklenmesi önerilir.
   - Bu kapı `prepare` komutunu yeni veri gelene kadar durdurur; karar kullanıcıda.
2. Yasal yol seçimi: kullanıcı ve ekip kararı.
   - (a) Ek izin başvurusu.
   - (b) Researcher Program; rapor ve analiz için, otonom sisteme beslenmez.
   - (c) Yalnız kendi kanal verisi ve 30 günlük kayan pencere.
   - (d) Bunlar gelene kadar sentetik veri ile yöntem geliştirme.
3. Yeni veri yalnız `20_prospective_collector.py` ile toplansın.
   - Kullanıcı onayı ve `real_api_runs_approved=true` gerekir.
   - Model eğitimi için dışa aktarım yalnız `derived_metrics_allowed=true` ise kullanılsın.
4. Akademik raporda eski sonuçlar "tarihsel, politika süresi geçmiş veri" notuyla ve yeniden üretilmeden anılabilir mi? Bu, ders sorumlusuna danışılmalı [Belirsiz].

### Silme planı (öneri; HİÇBİR ŞEY SİLİNMEDİ; her adım açık onay ister)
1. Yalnız kod ve yapılandırma içeren yeni bir yedek oluştur: `data/`, `outputs/` ve CSV'ler hariç. SHA ile doğrula.
2. Bölüm 3'teki 13 süresi geçmiş dosyayı ve 19 türetilmiş dosyayı sil. `research.json` 2026-12-24'ten önce silinmeli ya da yenilenmeli.
3. `_backups/v5_baseline_20261215.tar.gz` dosyasını sil. 1. adımdaki yedek onun yerini alır.
4. Yerel git geçmişi: `data/` ve `outputs/` dosyalarını geçmişten çıkar. Bu geçmişi yeniden yazmak demek; geri alınamaz. Alternatif: `.git` dizinini yeniden başlatmak.
5. Claude kapsayıcısındaki zip ve `/tmp` kopyası. Kullanıcının bilgisayarındaki ve paylaştığı diğer zip kopyaları kullanıcının sorumluluğunda.
6. Silme sonrası `21_data_retention_audit.py` tekrar çalıştırılır ve sonuç boş olmalı.

## 4. Toplama kodu envanteri

| İşlev | Mevcut dosya | Durum |
|---|---|---|
| İlk keşif (search.list, relevance sıralı, short, en) | — | **EKSİK.** `raw_batch_1..5` dosyalarını üreten betik pakette yok. 21 sütunlu şema ve 69 sorgu yalnız veride görülüyor. |
| Batch 1–2 verisi | — | **EKSİK.** `raw_batch_1.csv` ve `raw_batch_2.csv` yok. İçerikleri 2026-10-06 tarihinde 1.709 satır olarak `all_raw` içinde. |
| Batch birleştirme ve ID çakışma kontrolü | `00_merge_raw_batches.py` | Var (all_raw + batch 3–5). |
| API bağlantısı (anahtar) | `07_video_snapshot_collector.py`, `20_prospective_collector.py` | Var; anahtar yalnız `YOUTUBE_API_KEY` ortam değişkeninden. |
| API bağlantısı (OAuth) | `15_youtube_channel.py`, `16_live_youtube_research.py` | Var. |
| Sorgu ve kategori tanımı | `config/collector.json` (yeni) | Eski sorgu/konu tanım dosyası **EKSİK**. |
| İstatistik güncelleme | `07_video_snapshot_collector.py` | Var: 50'lik batch, yeniden deneme, ekleme sırasında tekrar ayıklama. Çıktısı `video_statistics_history.csv` hiç oluşmamış. |
| 2026-10-17 ikinci ölçüm | — | **EKSİK.** `video_growth_analysis_2026-10-17.csv` dosyasını üreten betik pakette yok; şeması 07'den farklı. |
| Büyüme hedefi | `05_growth_target.py`, `08_growth_target_builder.py` | Var. |
| Temizleme, tekrar ayıklama, ≤60 sn | `01_data_cleaning.py` | Var. |
| İçerik ve dil filtresi | `02_content_filtering.py` | Var (langdetect). |
| Özellik mühendisliği | `03_feature_engineering.py` | Var. |
| Kota ve hata yönetimi | `07` (yeniden deneme), `16` (önbellek, 3 arama), `20` (bütçe, PT günü, kota durdurma) | Eski batch toplayıcının kota mantığı bilinmiyor. |
| Saklama, yenileme, silme | `20` (yeni), `21` (denetim) | Var. |

**Kullanıcıdan istenen eski kodlar:**
- batch 1–5 toplayıcı betik ve onun sorgu/konu listesi,
- 2026-10-17 anlık görüntü betiği,
- varsa `all_raw` dosyasını ilk oluşturan betik.

Bunlar dokümantasyon ve tekrarlanabilirlik için gerekli. Yeni toplama 20 ile yapılacak, çünkü relevance sıralama sonuca göre seçim yanlılığı üretir.

## 5. Toplayıcı (v2) özeti [Doğrulandı: sahte API testleri; gerçek API çalıştırılmadı]

- **Uyum modları:**
  - `strict_30d` (varsayılan): istatistik ve metadata ≤30 gün; türetilmiş kullanım kapalı.
  - `amendment_36m`: kabul tarihi girilmeden kullanılamaz; istatistik ≤1080 gün, metadata 30 gün.
- **Yenileme:** Metadata süresi dolmadan 5 gün önce `videos.list` ile yenilenir. Eski istatistikler yenilenmez ve kendi `measured_at` tarihine göre silinir.
- **Silinen veya gizli video:** Tüm verisi silinir. Yalnız ID, neden ve yaş tutulur (`removed_videos`); bu kayıt da 30 günde silinir. Bu videolar yeniden kaydedilmez.
- **Türetilmiş artefaktlar:** Dışa aktarım ve model gibi dosyalar `derived_artifacts` tablosuna kaydedilir. Kaynak verinin süresi dolunca yalnız izinli dizinlerdeki dosyalar silinir.
- **Veri kalitesi:** Ufuk kapsamı, eksik ölçüm, tolerans ihlali, monoton olmayan görüntülenme serisi, boş başlık, kanal anlık görüntü gecikmesi kontrol edilir. Her çalışmada `runs.quality_json` alanına yazılır.
- **Diğer:** Döner dosyalı log (`logs/collector.log`, anahtar içermez), çakışma kilidi, şema v1 → v2 geçişi.
- **Gerçek API kapısı:** `compliance.real_api_runs_approved=false` iken `run` komutu reddedilir.
- **`plan` komutu:**
  - yöntem: search.list(date) → videos.list → channels.list → ufuk videos.list;
  - günde 72 arama (limit 90/100),
  - birim tahmini ve örneklem tahmini.
  - Gerçek çalıştırma öncesinde bu çıktı kullanıcıya sunulacak.

### Zamanlama (kaydedilmedi; onay ister)

`runs_per_day=6` için 4 saatte bir çalışır; ±6 saat ufuk toleransını karşılar. `YOUTUBE_API_KEY` kullanıcı düzeyinde ortam değişkeni olarak zaten tanımlı olmalı.

```powershell
schtasks /Create /TN "YouTubeOtonom\ProspectiveCollector" /SC HOURLY /MO 4 /RL LIMITED `
  /TR "\"C:\Users\<kullanici>\AppData\Local\Programs\Python\Python312\python.exe\" \"C:\Users\<kullanici>\Desktop\YouTube_Otonom_v5_Entegre\src\20_prospective_collector.py\" run"
```

## 6. Codebase Memory MCP 0.13.0 indeksleme (çalıştırılmadı; onay ister)

```powershell
$proj = 'C:\Users\<kullanici>\Desktop\YouTube_Otonom_v5_Entegre'
$cbm  = 'D:\MCP_Tools\codebase-memory-mcp\installed\codebase-memory-mcp.exe'

# 1) Hassas dosya ön kontrolü (salt okunur). Beklenen: çıktı yok.
Get-ChildItem -LiteralPath $proj -Recurse -Force -File -ErrorAction SilentlyContinue |
  Where-Object { $_.FullName -notmatch '\\(\.git|_backups)\\' -and (
    $_.Name -match '\.(pem|key|pfx|p12|ckpt|pt|pth|env)$' -or $_.Name -eq '.env' -or
    $_.Name -match '(token|client_secret|oauth).*\.json$') } | Select-Object FullName

# 2) İndekse girebilecek, .cbmignore dışı dosya türleri (beklenen: py, md, json, txt, toml ...)
Get-ChildItem -LiteralPath $proj -Recurse -File |
  Where-Object { $_.FullName -notmatch '\\(\.git|_backups|data|outputs|venv|\.venv|__pycache__|secrets)\\' } |
  Group-Object Extension | Sort-Object Count -Descending | Select-Object Count, Name

# 3) Yalnız bu oturum için ve yalnız bu proje kökü (kalıcı ortam değişkeni değil)
$env:CBM_ALLOWED_ROOT = $proj
& $cbm cli --json index_repository --repo-path $proj --mode fast --persistence false --async false --doc-candidates false
Remove-Item Env:CBM_ALLOWED_ROOT
```

Notlar:
- `--persistence false` ile yapılan CLI indeksi kalıcı değil. Desktop'taki MCP sunucusunun bu indeksi görmeyeceği varsayılıyor [Belirsiz]. MCP içinden kalıcı kullanım için MCP yapılandırmasının izinli kökü kullanıcı tarafından projeye ayarlanmalı.
- 1. adımın çıktısı boş değilse indeksleme yapılmaz.
