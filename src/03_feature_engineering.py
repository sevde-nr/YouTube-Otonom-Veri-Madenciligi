from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# DOSYA YOLLARI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
import sys as _ds_sys; _ds_sys.path.insert(0, str(Path(__file__).resolve().parent)); from data_sources import require_usable, require_derived_allowed  # veri kaynagi kapisi

INPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "youtube_dataset_clean_step2.csv"
)

OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "youtube_dataset_model_ready.csv"
)


# ============================================================
# VERİYİ OKU
# ============================================================

require_usable(INPUT_PATH, 'derived')
df = pd.read_csv(INPUT_PATH)

initial_count = len(df)

print("=" * 60)
print("FEATURE ENGINEERING")
print("=" * 60)

print(f"\nBaşlangıçtaki video sayısı: {initial_count}")


# ============================================================
# 1. TARİH SÜTUNLARINI DÖNÜŞTÜR
# ============================================================

df["published_at"] = pd.to_datetime(
    df["published_at"],
    errors="coerce",
    utc=True
)

df["collected_at"] = pd.to_datetime(
    df["collected_at"],
    errors="coerce",
    utc=True
)

print(
    "\nGeçersiz published_at:",
    df["published_at"].isna().sum()
)

print(
    "Geçersiz collected_at:",
    df["collected_at"].isna().sum()
)


# ============================================================
# 2. YAYIN ZAMANI ÖZELLİKLERİ
# ============================================================

df["publish_hour"] = (
    df["published_at"].dt.hour
)

df["publish_day"] = (
    df["published_at"].dt.day_name()
)

df["publish_day_number"] = (
    df["published_at"].dt.dayofweek
)

# Pazartesi = 0
# ...
# Cumartesi = 5
# Pazar = 6

df["is_weekend"] = (
    df["publish_day_number"]
    .isin([5, 6])
    .astype(int)
)


# ============================================================
# 3. VİDEO YAŞI
# ============================================================

age_difference = (
    df["collected_at"]
    - df["published_at"]
)

df["video_age_hours"] = (
    age_difference.dt.total_seconds()
    / 3600
)

df["video_age_days"] = (
    df["video_age_hours"]
    / 24
)


# Negatif veya 0 yaş mantıksız olduğundan NaN yapıyoruz.
df.loc[
    df["video_age_hours"] <= 0,
    ["video_age_hours", "video_age_days"]
] = np.nan


# ============================================================
# 4. VIEW VELOCITY
# ============================================================

# Video yaşının çok küçük olması durumunda
# aşırı değer oluşmaması için saat bazlı hesaplıyoruz.
# NOT:
# views_per_day ve bundan türetilen log_views_per_day,
# videonun mevcut toplam görüntülenmesini yaşına bölerek
# hesaplanan yaşam boyu ortalama hız göstergeleridir.
#
# Bu değişkenler sabit bir zaman aralığındaki gerçek büyümeyi
# (örneğin ilk 7 gündeki görüntülenme artışını) temsil etmez.
# Bu nedenle nihai model hedefi olarak kullanılıp
# kullanılmayacağı modelleme aşamasında ayrıca test edilecektir.

df["views_per_hour"] = (
    df["view_count"]
    / df["video_age_hours"]
)

df["views_per_day"] = (
    df["view_count"]
    / df["video_age_days"]
)


# ============================================================
# 5. ETKİLEŞİM ORANLARI
# ============================================================

# view_count = 0 olduğunda bölme yapmıyoruz.

valid_views = (
    df["view_count"] > 0
)

df["like_rate"] = np.nan
df["comment_rate"] = np.nan
df["engagement_rate"] = np.nan


df.loc[
    valid_views,
    "like_rate"
] = (
    df.loc[valid_views, "like_count"]
    / df.loc[valid_views, "view_count"]
)


df.loc[
    valid_views,
    "comment_rate"
] = (
    df.loc[valid_views, "comment_count"]
    / df.loc[valid_views, "view_count"]
)


df.loc[
    valid_views,
    "engagement_rate"
] = (
    (
        df.loc[valid_views, "like_count"]
        + df.loc[valid_views, "comment_count"]
    )
    / df.loc[valid_views, "view_count"]
)


# ============================================================
# KANAL SNAPSHOT DEĞERLERİ HAKKINDA ÖNEMLİ NOT
# ============================================================

# channel_subscriber_count, channel_video_count ve
# channel_total_view_count değerleri videonun yayınlandığı
# tarihe ait tarihsel değerler değildir.
#
# Bu değerler API üzerinden veri toplama anındaki güncel
# kanal durumunu temsil eder.
#
# Bu nedenle aşağıda bu sütunlardan türetilen özellikler
# analiz amacıyla veri setinde tutulmaktadır; ancak modelleme
# aşamasında yayın öncesi özellikler olarak doğrudan kabul
# edilmemelidir.
#
# Modelleme aşamasında bu özelliklerin dahil edildiği ve
# edilmediği modeller ayrı ayrı karşılaştırılmalıdır.

# ============================================================
# 6. KANAL BÜYÜKLÜĞÜNE GÖRE GÖRÜNTÜLENME
# ============================================================

valid_subscribers = (
    df["channel_subscriber_count"] > 0
)

df["views_per_subscriber"] = np.nan

df.loc[
    valid_subscribers,
    "views_per_subscriber"
] = (
    df.loc[valid_subscribers, "view_count"]
    / df.loc[
        valid_subscribers,
        "channel_subscriber_count"
    ]
)


# ============================================================
# 7. KANALIN ORTALAMA VİDEO GÖRÜNTÜLENMESİ
# ============================================================

valid_channel_video_count = (
    df["channel_video_count"] > 0
)

df["channel_avg_views_per_video"] = np.nan

df.loc[
    valid_channel_video_count,
    "channel_avg_views_per_video"
] = (
    df.loc[
        valid_channel_video_count,
        "channel_total_view_count"
    ]
    / df.loc[
        valid_channel_video_count,
        "channel_video_count"
    ]
)


# ============================================================
# 8. VİDEONUN KANAL ORTALAMASINA GÖRE PERFORMANSI
# ============================================================

valid_channel_average = (
    df["channel_avg_views_per_video"] > 0
)

df["relative_view_performance"] = np.nan

df.loc[
    valid_channel_average,
    "relative_view_performance"
] = (
    df.loc[
        valid_channel_average,
        "view_count"
    ]
    / df.loc[
        valid_channel_average,
        "channel_avg_views_per_video"
    ]
)

# ============================================================
# 9. LOG DÖNÜŞÜMLÜ ÖZELLİKLER
# ============================================================

# YouTube verilerinde görüntülenme ve kanal büyüklüğü gibi
# değişkenler oldukça sağa çarpık dağılım gösterebilir.
# Log1p dönüşümü büyük değerlerin etkisini azaltırken
# 0 değerlerini de güvenli şekilde dönüştürür.

df["log_view_count"] = np.log1p(
    df["view_count"]
)

df["log_views_per_day"] = np.log1p(
    df["views_per_day"]
)

df["log_channel_subscribers"] = np.log1p(
    df["channel_subscriber_count"]
)

df["log_views_per_subscriber"] = np.log1p(
    df["views_per_subscriber"]
)

df["log_relative_view_performance"] = np.log1p(
    df["relative_view_performance"]
)
# ============================================================
# 10. BAŞLIK UZUNLUĞU
# ============================================================

df["title_length_chars"] = (
    df["title"]
    .fillna("")
    .astype(str)
    .str.len()
)

df["title_word_count"] = (
    df["title"]
    .fillna("")
    .astype(str)
    .str.split()
    .str.len()
)


# ============================================================
# 11. AÇIKLAMA / TAG VAR MI?
# ============================================================

df["has_description"] = (
    df["description"]
    .fillna("")
    .astype(str)
    .str.strip()
    .ne("")
    .astype(int)
)

df["has_tags"] = (
    df["tags"]
    .fillna("")
    .astype(str)
    .str.strip()
    .ne("")
    .astype(int)
)


# ============================================================
# 12. SON KONTROLLER
# ============================================================

feature_columns = [
    "publish_hour",
    "publish_day",
    "publish_day_number",
    "is_weekend",
    "video_age_hours",
    "video_age_days",
    "views_per_hour",
    "views_per_day",
    "like_rate",
    "comment_rate",
    "engagement_rate",
    "views_per_subscriber",
    "channel_avg_views_per_video",
    "relative_view_performance",

    "log_view_count",
    "log_views_per_day",
    "log_channel_subscribers",
    "log_views_per_subscriber",
    "log_relative_view_performance",

    "title_length_chars",
    "title_word_count",
    "has_description",
    "has_tags"
]


# Sonsuz değer varsa NaN yap
df[feature_columns] = (
    df[feature_columns]
    .replace(
        [np.inf, -np.inf],
        np.nan
    )
)


# ============================================================
# 13. MODELLEMEYE HAZIR DOSYAYI KAYDET
# ============================================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# ÖZET
# ============================================================

print("\n" + "=" * 60)
print("FEATURE ENGINEERING ÖZETİ")
print("=" * 60)

print(
    f"Başlangıç video sayısı : {initial_count}"
)

print(
    f"Son video sayısı        : {len(df)}"
)

print(
    f"Eklenen özellik sayısı  : {len(feature_columns)}"
)

print("\nOluşturulan özellikler:")

for column in feature_columns:
    missing = df[column].isna().sum()

    print(
        f"{column:<30} "
        f"Eksik: {missing}"
    )


print("\nModellemeye hazır veri kaydedildi:")
print(OUTPUT_PATH)

print("\n03_feature_engineering.py tamamlandı.")