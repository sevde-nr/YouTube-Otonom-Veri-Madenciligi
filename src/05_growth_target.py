from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# DOSYA YOLLARI
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys as _ds_sys; _ds_sys.path.insert(0, str(Path(__file__).resolve().parent)); from data_sources import require_usable, require_derived_allowed  # veri kaynagi kapisi

MODEL_READY_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "youtube_dataset_model_ready.csv"
)

SNAPSHOT_PATH = (
    PROJECT_ROOT
    / "data"
    / "snapshots"
    / "video_growth_analysis_2026-10-17.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "youtube_dataset_model_ready_growth.csv"
)


# ============================================================
# VERİLERİ OKU
# ============================================================

require_usable(MODEL_READY_PATH, 'derived')
model_df = pd.read_csv(MODEL_READY_PATH)
require_usable(SNAPSHOT_PATH, 'derived')
growth_df = pd.read_csv(SNAPSHOT_PATH)

print("=" * 65)
print("GROWTH TARGET HAZIRLAMA")
print("=" * 65)

print(f"\nModel-ready kayıt sayısı : {len(model_df)}")
print(f"Snapshot kayıt sayısı    : {len(growth_df)}")


# ============================================================
# TEMEL KONTROLLER
# ============================================================

if "video_id" not in model_df.columns:
    raise ValueError("Model-ready dosyasında video_id bulunamadı.")

if "video_id" not in growth_df.columns:
    raise ValueError("Snapshot dosyasında video_id bulunamadı.")

model_duplicates = model_df["video_id"].duplicated().sum()
growth_duplicates = growth_df["video_id"].duplicated().sum()

print(f"\nModel-ready duplicate video_id : {model_duplicates}")
print(f"Snapshot duplicate video_id    : {growth_duplicates}")

if model_duplicates > 0:
    raise ValueError("Model-ready dosyasında duplicate video_id var.")

if growth_duplicates > 0:
    raise ValueError("Snapshot dosyasında duplicate video_id var.")


# ============================================================
# SNAPSHOT'TAN GEREKLİ SÜTUNLARI SEÇ
# ============================================================

required_growth_columns = [
    "video_id",
    "current_view_count",
    "days_between_measurements",
    "view_delta",
    "view_delta_per_day",
]

missing_columns = [
    col for col in required_growth_columns
    if col not in growth_df.columns
]

if missing_columns:
    raise ValueError(
        f"Snapshot dosyasında gerekli sütunlar eksik: {missing_columns}"
    )


# İkinci ölçüm tarihi varsa onu da koru.
optional_date_columns = [
    col
    for col in [
        "second_collected_at",
        "current_collected_at",
        "snapshot_collected_at",
    ]
    if col in growth_df.columns
]

growth_columns = required_growth_columns + optional_date_columns

growth_selected = growth_df[growth_columns].copy()


# ============================================================
# MODEL-READY + GROWTH BİRLEŞTİR
# ============================================================

merged_df = model_df.merge(
    growth_selected,
    on="video_id",
    how="left",
    validate="one_to_one",
)


# ============================================================
# BİRLEŞTİRME SONRASI KONTROLLER
# ============================================================

if len(merged_df) != len(model_df):
    raise ValueError(
        "Birleştirme sonrası satır sayısı değişti. İşlem durduruldu."
    )

matched_count = merged_df["current_view_count"].notna().sum()
missing_growth_count = merged_df["current_view_count"].isna().sum()

print("\n" + "=" * 65)
print("EŞLEŞME SONUÇLARI")
print("=" * 65)

print(f"Model-ready toplam video       : {len(model_df)}")
print(f"İkinci ölçümü bulunan video    : {matched_count}")
print(f"İkinci ölçümü bulunmayan video : {missing_growth_count}")


# ============================================================
# GROWTH VERİ KALİTESİ
# ============================================================

valid_growth = merged_df["view_delta_per_day"].notna().sum()

negative_growth = (
    merged_df["view_delta"].dropna() < 0
).sum()

zero_growth = (
    merged_df["view_delta"].dropna() == 0
).sum()

positive_growth = (
    merged_df["view_delta"].dropna() > 0
).sum()

invalid_days = (
    merged_df["days_between_measurements"].dropna() <= 0
).sum()

infinite_growth = np.isinf(
    merged_df["view_delta_per_day"]
    .dropna()
    .to_numpy()
).sum()

print("\n" + "=" * 65)
print("GROWTH VERİ KALİTESİ")
print("=" * 65)

print(f"Geçerli view_delta_per_day : {valid_growth}")
print(f"Pozitif view_delta         : {positive_growth}")
print(f"Sıfır view_delta           : {zero_growth}")
print(f"Negatif view_delta         : {negative_growth}")
print(f"Geçersiz ölçüm süresi      : {invalid_days}")
print(f"Sonsuz growth değeri       : {infinite_growth}")


# ============================================================
# MODELLEME İÇİN TARGET
# ============================================================

# Ham büyüme değerini koruyoruz.
# Negatif küçük sayaç düzeltmelerini burada silmiyoruz.
#
# Log target oluştururken negatif değerler log1p için sorun
# çıkarabileceğinden yalnızca >= 0 değerlerde hesaplıyoruz.

merged_df["log_view_delta_per_day"] = np.where(
    merged_df["view_delta_per_day"] >= 0,
    np.log1p(merged_df["view_delta_per_day"]),
    np.nan,
)


# ============================================================
# DOSYAYI KAYDET
# ============================================================

merged_df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig",
)

print("\n" + "=" * 65)
print("KAYIT TAMAMLANDI")
print("=" * 65)

print(f"Çıktı dosyası : {OUTPUT_PATH}")
print(f"Satır sayısı   : {len(merged_df)}")
print(f"Sütun sayısı   : {len(merged_df.columns)}")

print("\nEski youtube_dataset_model_ready.csv değiştirilmedi.")