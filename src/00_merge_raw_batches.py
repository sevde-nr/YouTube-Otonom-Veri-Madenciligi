from pathlib import Path
import pandas as pd


# ============================================================
# AYARLAR
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
import sys as _ds_sys; _ds_sys.path.insert(0, str(Path(__file__).resolve().parent)); from data_sources import require_usable, require_derived_allowed  # veri kaynagi kapisi

OLD_RAW_PATH = BASE_DIR / "data" / "raw" / "youtube_dataset_all_raw.csv"

BATCH_3_PATH = BASE_DIR / "data" / "batches" / "raw_batch_3.csv"
BATCH_4_PATH = BASE_DIR / "data" / "batches" / "raw_batch_4.csv"
BATCH_5_PATH = BASE_DIR / "data" / "batches" / "raw_batch_5.csv"


# ============================================================
# VERİLERİ OKU
# ============================================================

require_usable(OLD_RAW_PATH, 'derived')
old_raw = pd.read_csv(OLD_RAW_PATH)
require_usable(BATCH_3_PATH, 'derived')
batch_3 = pd.read_csv(BATCH_3_PATH)
require_usable(BATCH_4_PATH, 'derived')
batch_4 = pd.read_csv(BATCH_4_PATH)
require_usable(BATCH_5_PATH, 'derived')
batch_5 = pd.read_csv(BATCH_5_PATH)


print("Eski raw :", old_raw.shape)
print("Batch 3  :", batch_3.shape)
print("Batch 4  :", batch_4.shape)
print("Batch 5  :", batch_5.shape)

# ============================================================
# GÜVENLİK KONTROLLERİ
# ============================================================

datasets = {
    "Eski raw": old_raw,
    "Batch 3": batch_3,
    "Batch 4": batch_4,
    "Batch 5": batch_5,
}

print("\n--- SÜTUN KONTROLÜ ---")

reference_columns = list(old_raw.columns)

for name, df in datasets.items():
    same_columns = list(df.columns) == reference_columns
    print(f"{name}: sütunlar aynı mı? {same_columns}")


print("\n--- VIDEO_ID KONTROLÜ ---")

for name, df in datasets.items():
    missing_ids = df["video_id"].isna().sum()
    duplicate_ids = df["video_id"].duplicated().sum()
    unique_ids = df["video_id"].nunique()

    print(
        f"{name}: "
        f"kayıt={len(df)}, "
        f"benzersiz={unique_ids}, "
        f"eksik_id={missing_ids}, "
        f"duplicate={duplicate_ids}"
    )

    # ============================================================
# DATASETLER ARASI ORTAK VIDEO_ID KONTROLÜ
# ============================================================

print("\n--- DATASETLER ARASI ORTAK VIDEO KONTROLÜ ---")

dataset_list = list(datasets.items())

for i in range(len(dataset_list)):
    name_1, df_1 = dataset_list[i]

    for j in range(i + 1, len(dataset_list)):
        name_2, df_2 = dataset_list[j]

        common_ids = set(df_1["video_id"]) & set(df_2["video_id"])

        print(
            f"{name_1} <-> {name_2}: "
            f"ortak video = {len(common_ids)}"
        )

        # ============================================================
# DATASETLERİ BİRLEŞTİR
# ============================================================

print("\n--- BİRLEŞTİRME ---")

combined_df = pd.concat(
    [old_raw, batch_3, batch_4, batch_5],
    ignore_index=True
)

print(f"Birleşmiş kayıt sayısı   : {len(combined_df)}")
print(f"Benzersiz video_id       : {combined_df['video_id'].nunique()}")
print(f"Duplicate video_id       : {combined_df['video_id'].duplicated().sum()}")
print(f"Sütun sayısı             : {combined_df.shape[1]}")


# ============================================================
# GEÇİCİ DOSYAYI KAYDET
# ============================================================

TEMP_OUTPUT_PATH = (
    BASE_DIR / "data" / "raw" / "youtube_dataset_all_raw_merged_temp.csv"
)

combined_df.to_csv(
    TEMP_OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print(f"\nGeçici birleşmiş dosya kaydedildi:")
print(TEMP_OUTPUT_PATH)

# ============================================================
# KAYDEDİLEN DOSYAYI TEKRAR OKUYARAK DOĞRULA
# ============================================================

print("\n--- KAYIT SONRASI DOĞRULAMA ---")

require_usable(TEMP_OUTPUT_PATH, 'derived')
check_df = pd.read_csv(TEMP_OUTPUT_PATH)

print(f"Dosyadan okunan kayıt    : {len(check_df)}")
print(f"Dosyadan okunan sütun    : {check_df.shape[1]}")
print(f"Benzersiz video_id       : {check_df['video_id'].nunique()}")
print(f"Duplicate video_id       : {check_df['video_id'].duplicated().sum()}")