from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# DOSYA YOLLARI
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys as _ds_sys; _ds_sys.path.insert(0, str(Path(__file__).resolve().parent)); from data_sources import require_usable, require_derived_allowed  # veri kaynagi kapisi

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "youtube_dataset_model_ready_growth.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "growth_eda"
FIGURE_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# VERİYİ OKU
# ============================================================

require_usable(INPUT_PATH, 'derived')
df = pd.read_csv(INPUT_PATH)

print("=" * 70)
print("GROWTH TARGET EDA")
print("=" * 70)

print(f"\nToplam kayıt : {len(df)}")
print(f"Sütun sayısı : {len(df.columns)}")


# ============================================================
# 1. TARGET KALİTE KONTROLÜ
# ============================================================

target = "view_delta_per_day"

valid_target = df[target].notna().sum()
missing_target = df[target].isna().sum()

positive = (df[target] > 0).sum()
zero = (df[target] == 0).sum()
negative = (df[target] < 0).sum()

print("\n" + "=" * 70)
print("1. TARGET KALİTE KONTROLÜ")
print("=" * 70)

print(f"Geçerli target : {valid_target}")
print(f"Eksik target   : {missing_target}")
print(f"Pozitif        : {positive}")
print(f"Sıfır          : {zero}")
print(f"Negatif        : {negative}")


# ============================================================
# 2. ÖLÇÜM SÜRESİ
# ============================================================

days = df["days_between_measurements"].dropna()

print("\n" + "=" * 70)
print("2. İKİ ÖLÇÜM ARASINDAKİ SÜRE")
print("=" * 70)

print(days.describe())


# ============================================================
# 3. GROWTH DAĞILIMI
# ============================================================

growth = df[target].dropna()

print("\n" + "=" * 70)
print("3. VIEW DELTA PER DAY DAĞILIMI")
print("=" * 70)

print(growth.describe())

print("\nPercentile değerleri:")
print(
    growth.quantile(
        [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    )
)


# ============================================================
# 4. NEGATİF GROWTH KAYITLARI
# ============================================================

negative_df = df[df[target] < 0].copy()

negative_columns = [
    col
    for col in [
        "video_id",
        "title",
        "topic",
        "view_count",
        "current_view_count",
        "view_delta",
        "days_between_measurements",
        "view_delta_per_day",
    ]
    if col in negative_df.columns
]

negative_df[negative_columns].to_csv(
    OUTPUT_DIR / "negative_growth_videos.csv",
    index=False,
    encoding="utf-8-sig",
)

print("\n" + "=" * 70)
print("4. NEGATİF GROWTH KAYITLARI")
print("=" * 70)

if len(negative_df) == 0:
    print("Negatif growth kaydı yok.")
else:
    print(negative_df[negative_columns].to_string(index=False))


# ============================================================
# 5. İKİNCİ ÖLÇÜMÜ OLMAYAN KAYITLAR
# ============================================================

missing_df = df[df[target].isna()].copy()

missing_columns = [
    col
    for col in [
        "video_id",
        "title",
        "topic",
        "view_count",
        "published_at",
        "collected_at",
    ]
    if col in missing_df.columns
]

missing_df[missing_columns].to_csv(
    OUTPUT_DIR / "missing_second_measurement.csv",
    index=False,
    encoding="utf-8-sig",
)

print("\n" + "=" * 70)
print("5. İKİNCİ ÖLÇÜMÜ OLMAYAN KAYITLAR")
print("=" * 70)

print(f"Toplam: {len(missing_df)}")


# ============================================================
# 6. TOPIC BAZINDA GROWTH
# ============================================================

topic_growth = (
    df.dropna(subset=[target])
    .groupby("topic", observed=True)
    .agg(
        video_count=("video_id", "count"),
        median_growth=(target, "median"),
        mean_growth=(target, "mean"),
    )
    .sort_values("median_growth", ascending=False)
)

topic_growth.to_csv(
    OUTPUT_DIR / "topic_growth_summary.csv",
    encoding="utf-8-sig",
)

print("\n" + "=" * 70)
print("6. TOPIC BAZINDA GROWTH")
print("=" * 70)

print(topic_growth)


# ============================================================
# 7. SÜRE GRUPLARINA GÖRE GROWTH
# ============================================================

duration_bins = [0, 15, 30, 45, 60]

duration_labels = [
    "1-15 sec",
    "16-30 sec",
    "31-45 sec",
    "46-60 sec",
]

df["growth_duration_group"] = pd.cut(
    df["duration_seconds"],
    bins=duration_bins,
    labels=duration_labels,
    include_lowest=True,
)

duration_growth = (
    df.dropna(subset=[target])
    .groupby("growth_duration_group", observed=True)
    .agg(
        video_count=("video_id", "count"),
        median_growth=(target, "median"),
        mean_growth=(target, "mean"),
    )
)

duration_growth.to_csv(
    OUTPUT_DIR / "duration_growth_summary.csv",
    encoding="utf-8-sig",
)

print("\n" + "=" * 70)
print("7. SÜRE GRUPLARINA GÖRE GROWTH")
print("=" * 70)

print(duration_growth)


# ============================================================
# 8. ESKİ VIEWS/DAY İLE YENİ GROWTH İLİŞKİSİ
# ============================================================

comparison_df = df[
    ["views_per_day", "view_delta_per_day"]
].dropna()

spearman_corr = comparison_df.corr(
    method="spearman"
).iloc[0, 1]

pearson_corr = comparison_df.corr(
    method="pearson"
).iloc[0, 1]

print("\n" + "=" * 70)
print("8. ESKİ VE YENİ PERFORMANS METRİĞİ")
print("=" * 70)

print(
    f"Spearman korelasyonu : {spearman_corr:.4f}"
)

print(
    f"Pearson korelasyonu  : {pearson_corr:.4f}"
)


# ============================================================
# 9. VİDEO YAŞI İLE YENİ GROWTH İLİŞKİSİ
# ============================================================

age_growth_df = df[
    ["video_age_days", target]
].dropna()

age_spearman = age_growth_df.corr(
    method="spearman"
).iloc[0, 1]

print("\n" + "=" * 70)
print("9. VİDEO YAŞI VE YENİ GROWTH")
print("=" * 70)

print(
    f"Spearman korelasyonu : {age_spearman:.4f}"
)


# ============================================================
# 10. GRAFİK - LOG GROWTH DAĞILIMI
# ============================================================

plot_growth = df.loc[
    df[target] >= 0,
    "log_view_delta_per_day",
].dropna()

plt.figure(figsize=(9, 5))

plt.hist(
    plot_growth,
    bins=50,
)

plt.xlabel("log(1 + view_delta_per_day)")
plt.ylabel("Video sayısı")
plt.title("Günlük Görüntülenme Artışı - Log Dağılım")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "01_growth_log_distribution.png",
    dpi=200,
)

plt.close()


# ============================================================
# 11. GRAFİK - TOPIC MEDYAN GROWTH
# ============================================================

plt.figure(figsize=(10, 5))

topic_plot = topic_growth.sort_values(
    "median_growth",
    ascending=True,
)

plt.barh(
    topic_plot.index,
    topic_plot["median_growth"],
)

plt.xlabel("Medyan view_delta_per_day")
plt.ylabel("Topic")
plt.title("Topic Bazında Gerçek Günlük Görüntülenme Artışı")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "02_topic_median_growth.png",
    dpi=200,
)

plt.close()


# ============================================================
# 12. GRAFİK - SÜRE MEDYAN GROWTH
# ============================================================

plt.figure(figsize=(8, 5))

plt.bar(
    duration_growth.index.astype(str),
    duration_growth["median_growth"],
)

plt.xlabel("Video süresi")
plt.ylabel("Medyan view_delta_per_day")
plt.title("Video Süresine Göre Günlük Görüntülenme Artışı")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "03_duration_median_growth.png",
    dpi=200,
)

plt.close()


# ============================================================
# 13. GRAFİK - ESKİ METRİK VS YENİ TARGET
# ============================================================

scatter_df = df[
    (df["views_per_day"] > 0)
    & (df[target] > 0)
][
    ["views_per_day", target]
].dropna()

plt.figure(figsize=(7, 6))

plt.scatter(
    np.log1p(scatter_df["views_per_day"]),
    np.log1p(scatter_df[target]),
    alpha=0.25,
)

plt.xlabel("log(1 + views_per_day)")
plt.ylabel("log(1 + view_delta_per_day)")
plt.title("Eski Performans Metriği vs Gerçek Growth")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "04_old_vs_new_metric.png",
    dpi=200,
)

plt.close()


# ============================================================
# SONUÇ
# ============================================================

print("\n" + "=" * 70)
print("GROWTH EDA TAMAMLANDI")
print("=" * 70)

print(f"Çıktılar: {OUTPUT_DIR}")
print(f"Grafikler: {FIGURE_DIR}")

print("\nAna veri dosyasında herhangi bir değişiklik yapılmadı.")