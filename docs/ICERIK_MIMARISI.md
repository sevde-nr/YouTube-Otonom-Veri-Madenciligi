# İçerik üretim mimarisi: tekrar önleme ve sahne bazlı motor seçimi

Durum: 2026-12-16. Uygulanan kısım Linux'ta test edildi; Windows'ta gerçek üretimle doğrulanmadı.
Etiketler: [Uygulandı] kodda var ve testli; [Planlandı] henüz yok.

## 1. Sorun
- Kuratörlü kısa senaryolar (`10_script_generation.SHORT_SCRIPTS`) 6 kategoride birer metin içerir. Karar motoru aynı konuyu seçerse aynı video tekrar üretilir.
- İlk Ay videosunda sahneler birbirine benzedi (koyu arka planda tek Ay). Bilimsel geometri gerektiren sahnelerde (yörünge, yeni ay, tutulma, evre döngüsü) görüntü modeli yanlış veya belirsiz sonuç verdi (sahne 4 güneş tutulmasına benzedi).

## 2. Sahne bazlı motor seçimi [Uygulandı]
- Her beat'in görsel tanımı isteğe bağlı `engine` ve `procedural` alanı taşır. `12` bunları sahneye kopyalar; prompt metni değişmez (mevcut uyumlu varlıklar korunur).
- `procedural` (`src/29_procedural_engine.py`): NumPy + FFmpeg, CPU, VRAM kullanmaz. Şablonlar: `lit_sphere`, `orbit_top` (merkezde gezegen veya yıldız), `lineup` (yıldız–uydu–gezegen yan görünüm; yeni ay), `eclipse` (gölge konisi + bakır renk), `phase_view` (evre veya dönen gezegen), `signal_fronts` (dalga cepheleri).
- Gerçek nesne hareketi, Lambert aydınlatması ve fiziksel olarak tutarlı ışık yönü kullanılır. Durağan resme zoom yapılmaz. Kamera hareketi (dolly/roll) yalnız nesne hareketine eklenir.
- Kural: geometri, yörünge, gölge veya evre anlatan beat'te `procedural`; doğa, insan, mekân ve atmosfer gibi gerçekçi sahnelerde FLUX → LTX (varsayılan motor `ltx_i2v` değişmedi).
- Seçim kategoriye bağlı değildir: Space (5 sahne), Technology (sinyal cepheleri), General Knowledge (Güneş çevresinde yörünge), Geography (dönen Dünya).
- Ders uygunluğu kesinleşmedi. Prosedürel sahneler raporda motor adıyla ayrıca gösterilir.

## 3. Kalite döngüsü [Uygulandı]
1. FLUX görseli üretildikten hemen sonra ön kontrol (`visual_quality.image_precheck`) çalışır:
   - Koyu arka planlı görselde ana nesne alanı ölçülür. Yalnız ortalama parlaklığa bakılmaz.
   - Başarısız görsel arşive taşınır; en fazla 2 kez kompozisyon ekiyle yeniden üretilir.
   - Yine geçmezse LTX o sahne için hiç çalışmaz (`image_rejected`).
2. Klip QA eşikleri düşürülmedi.
   - Koyu sahne yalnız her karede büyük (alan ≥ 0,04) ve parlak (≥ 120) bir nesne varsa kabul edilir.
   - Yeni kontrol: kaynak görsele göre aşırı ışık değişimi (luma farkı > 20). LTX'in siyah gökyüzünü aydınlatması bu kontrolle yakalanır.
3. Sebep tabanlı kurtarma: başarısız denemenin nedenine göre bir sonraki deneme değişir. Deneme sınırı 3'te kaldı.

   | Neden | Sonraki denemede yapılan |
   |---|---|
   | Statik / donmuş | Hareket ifadesi eklenir; LTX `img_compression` 45, sonra 55 |
   | Karanlık | Kaynak görselin gamma ile aydınlatılmış kopyası (1,3, sonra 1,5) kullanılır; orijinal görsel değişmez |
   | Işık sapması / titreme | Sabit pozlama ifadesi eklenir |
   | Yakın kopya sahne | Farklı kompozisyon ifadesi; prosedürel sahnede sınırlı düzen değişimi (ayna yalnız evre yönünü bozmayan şablonda, sistem döndürme, palet) |

   Palet başına farklı konumda geniş ışık alanı vardır; ardışık prosedürel sahneler aynı karanlık düzeni paylaşmaz. Ay videosunun 5 prosedürel sahnesi arasında en küçük imza mesafesi 19,2'dir (eşik 15; kapsayıcı ölçümü).

## 4. Tekrar önleme [Kısmen uygulandı]
- [Uygulandı] `outputs/automation/production_history.jsonl`: her `prepare` konu, başlık, senaryo hash'i ve karar türünü ekler (yalnız ekleme). Aynı senaryo veya son 3 işte aynı konu varsa uyarı basar.
- [Uygulandı] `auto_shorts.py replan`: konuşulan metin aynıysa yalnız görsel planı yeniler; ses izi ve altyazı yeniden üretilmez, eski plan arşivlenir.
- [Planlandı] İçerik kütüphanesi `config/content_library/<kategori>.json`:
  - Kategori başına çok sayıda konu; her konu için doğrulanacak iddia kartları (iddia, kaynak URL, durum NOT_VERIFIED/VERIFIED, doğrulayan, tarih) ve 2–3 açılış (hook) varyantı.
  - Beat'ler kartlardan şablonla kurulur (LLM yok).
  - `VERIFIED` olmayan iddia yayın kapısını kapatır.
- [Planlandı] Seçim:
  1. Karar motoru (27) kategori/süre bandını verir.
  2. Geçmişte üretilmiş script hash'leri ve son N konu dışlanır.
  3. Kalan konulardan, kanıt varsa DM skoruyla, yoksa keşif (heuristic_exploration) etiketiyle seçilir.
  4. Kütüphane tükenirse üretim durur ve "yeni konu kartı gerekli" uyarısı verir; aynı video yeniden üretilmez.
- [Planlandı] Görsel çeşitlilik: ardışık sahnede aynı palet veya şablon olmaması, aynı videoda en az iki farklı motor/kompozisyon türü olması için plan denetimi.

## 5. Sınırlar
- Prosedürel çizimler stilize eğitim görselleridir; fotogerçekçi değildir.
- Bilimsel doğruluk kontrolü insan onayına bağlıdır. Prosedürel geometri, yorumlarla belgelenen basit modele dayanır: Güneş −x yönünde; 0° dolunay, 180° yeni ay.
- Eşikler küçük örneklemle (7 görsel, 20 klip) ayarlandı; insan görsel onayı zorunlu kalır.
