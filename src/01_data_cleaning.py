from pathlib import Path
import pandas as pd
import re


# ============================================================
# DOSYA YOLLARI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
import sys as _ds_sys; _ds_sys.path.insert(0, str(Path(__file__).resolve().parent)); from data_sources import require_usable, require_derived_allowed  # veri kaynagi kapisi

RAW_DATA_PATH = (
    BASE_DIR / "data" / "raw" / "youtube_dataset_all_raw.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "data" / "processed" / "youtube_dataset_clean_step1.csv"
)


# ============================================================
# YOUTUBE SÜRESİNİ SANİYEYE ÇEVİR
# ============================================================

def duration_to_seconds(duration):
    """
    YouTube ISO 8601 süre formatını saniyeye çevirir.

    Örnek:
    PT28S   -> 28
    PT1M5S  -> 65
    """

    if pd.isna(duration):
        return None

    duration = str(duration)

    pattern = r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$"
    match = re.match(pattern, duration)

    if not match:
        return None

    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    seconds = int(match.group(3) or 0)

    return hours * 3600 + minutes * 60 + seconds


# ============================================================
# VERİYİ OKU
# ============================================================

require_usable(RAW_DATA_PATH, 'derived')
df = pd.read_csv(RAW_DATA_PATH)

initial_count = len(df)

print("=" * 60)
print("YOUTUBE VERİ TEMİZLEME")
print("=" * 60)

print(f"\nBaşlangıçtaki video sayısı: {initial_count}")


# ============================================================
# 1. DUPLICATE TEMİZLİĞİ
# ============================================================

duplicate_count = df.duplicated(
    subset=["video_id"]
).sum()

df = df.drop_duplicates(
    subset=["video_id"],
    keep="first"
).copy()

print(f"Tekrarlanan video sayısı: {duplicate_count}")


# ============================================================
# 2. SÜRE DÖNÜŞÜMÜ
# ============================================================

df["duration_seconds"] = (
    df["duration"].apply(duration_to_seconds)
)

invalid_duration_count = (
    df["duration_seconds"].isna().sum()
)

print(
    f"Süresi dönüştürülemeyen video: "
    f"{invalid_duration_count}"
)


# ============================================================
# 3. KISA VİDEO FİLTRESİ
# Araştırma kapsamı: 1-60 saniye
# ============================================================

before_duration_filter = len(df)

df = df[
    (df["duration_seconds"] > 0)
    & (df["duration_seconds"] <= 60)
].copy()

duration_removed = (
    before_duration_filter - len(df)
)

print(
    f"Süre filtresiyle çıkarılan video: "
    f"{duration_removed}"
)


# ============================================================
# 4. EKSİK METİN DEĞERLERİ
# ============================================================

df["title"] = df["title"].fillna("")
df["description"] = df["description"].fillna("")
df["tags"] = df["tags"].fillna("")

# like_count ve comment_count bilinçli olarak
# doldurulmuyor. Eksik bilgi ile gerçek 0 değeri
# birbirinden farklıdır.


# ============================================================
# 5. VERİ TİPLERİ
# ============================================================

numeric_columns = [
    "view_count",
    "like_count",
    "comment_count",
    "channel_subscriber_count",
    "channel_video_count",
    "channel_total_view_count",
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# ============================================================
# 6. SONUCU KAYDET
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
print("TEMİZLEME ÖZETİ")
print("=" * 60)

print(f"Başlangıç kayıt sayısı : {initial_count}")
print(f"Duplicate çıkarılan    : {duplicate_count}")
print(f"Süre nedeniyle çıkarılan: {duration_removed}")
print(f"Son kayıt sayısı       : {len(df)}")

print(f"\nEksik like_count       : {df['like_count'].isna().sum()}")
print(f"Eksik comment_count    : {df['comment_count'].isna().sum()}")

print("\nTemiz veri kaydedildi:")
print(OUTPUT_PATH)

print("\n01_data_cleaning.py tamamlandı.")