from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. DOSYA YOLLARI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
import sys as _ds_sys; _ds_sys.path.insert(0, str(Path(__file__).resolve().parent)); from data_sources import require_usable, require_derived_allowed  # veri kaynagi kapisi

INPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "youtube_dataset_model_ready.csv"
)

FIGURES_DIR = BASE_DIR / "outputs" / "figures"
EDA_OUTPUT_DIR = BASE_DIR / "outputs" / "eda"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
EDA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. VERİYİ OKU
# ============================================================

require_usable(INPUT_PATH, 'derived')
df = pd.read_csv(INPUT_PATH)

print("=" * 70)
print("EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 70)

print(f"\nToplam video    : {len(df)}")
print(f"Benzersiz video : {df['video_id'].nunique()}")
print(f"Sütun sayısı    : {len(df.columns)}")


# ============================================================
# 3. YARDIMCI FONKSİYONLAR
# ============================================================

def save_figure(filename):
    """Grafiği kaydeder ve açık figürü kapatır."""

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def print_section(title):
    """Terminal çıktılarında bölüm başlığı oluşturur."""

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# 4. VERİ KALİTESİ KONTROLÜ
# ============================================================

print_section("VERİ KALİTESİ KONTROLÜ")

duplicate_count = df.duplicated(
    subset=["video_id"]
).sum()

print(f"Tekrarlanan video_id : {duplicate_count}")

missing = (
    df.isna()
    .sum()
)

missing = missing[
    missing > 0
].sort_values(ascending=False)

print("\nEksik değerler:")

if missing.empty:

    print("Eksik değer bulunamadı.")

else:

    for column, count in missing.items():

        percentage = count / len(df) * 100

        print(
            f"{column:<30}"
            f"{count:>5} "
            f"(%{percentage:.2f})"
        )


# Sonsuz değer kontrolü

numeric_df = df.select_dtypes(
    include=[np.number]
)

infinite_count = (
    np.isinf(numeric_df)
    .sum()
    .sum()
)

print(
    f"\nToplam sonsuz değer : {infinite_count}"
)


# Mantıksal kontroller

logical_checks = {
    "duration_seconds <= 0":
        (df["duration_seconds"] <= 0).sum(),

    "duration_seconds > 60":
        (df["duration_seconds"] > 60).sum(),

    "view_count < 0":
        (df["view_count"] < 0).sum(),

    "like_count < 0":
        (df["like_count"] < 0).sum(),

    "comment_count < 0":
        (df["comment_count"] < 0).sum(),

    "video_age_days <= 0":
        (df["video_age_days"] <= 0).sum(),

    "like_rate > 1":
        (df["like_rate"] > 1).sum(),

    "comment_rate > 1":
        (df["comment_rate"] > 1).sum(),

    "engagement_rate > 1":
        (df["engagement_rate"] > 1).sum()
}

print("\nMantıksal hata kontrolleri:")

for check, count in logical_checks.items():

    print(
        f"{check:<35}: {count}"
    )


# ============================================================
# 5. KATEGORİLER VE SÜRE GRUPLARI
# ============================================================

DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

DURATION_LABELS = [
    "1-15 sec",
    "16-30 sec",
    "31-45 sec",
    "46-60 sec"
]

df["duration_group"] = pd.cut(
    df["duration_seconds"],
    bins=[0, 15, 30, 45, 60],
    labels=DURATION_LABELS,
    include_lowest=True
)


# ============================================================
# 6. TOPIC DAĞILIMI
# ============================================================

topic_counts = (
    df["topic"]
    .value_counts()
)

print_section("TOPIC DAĞILIMI")

print(topic_counts)

plt.figure(figsize=(10, 6))

plot_data = topic_counts.sort_values()

plt.barh(
    plot_data.index,
    plot_data.values
)

plt.title("Video Distribution by Topic")
plt.xlabel("Number of Videos")
plt.ylabel("Topic")

save_figure(
    "01_topic_distribution.png"
)


# ============================================================
# 7. VİDEO SÜRESİ DAĞILIMI
# ============================================================

plt.figure(figsize=(9, 6))

plt.hist(
    df["duration_seconds"],
    bins=20
)

plt.title("Distribution of Video Duration")
plt.xlabel("Duration (Seconds)")
plt.ylabel("Number of Videos")

save_figure(
    "02_duration_distribution.png"
)


# ============================================================
# 8. GÖRÜNTÜLENME DAĞILIMLARI
# ============================================================

plt.figure(figsize=(9, 6))

plt.hist(
    df["log_view_count"],
    bins=30
)

plt.title(
    "Distribution of Video Views (Log Scale)"
)

plt.xlabel(
    "log(1 + View Count)"
)

plt.ylabel(
    "Number of Videos"
)

save_figure(
    "03_view_distribution_log.png"
)


plt.figure(figsize=(9, 6))

plt.hist(
    df["log_views_per_day"],
    bins=30
)

plt.title(
    "Distribution of Daily View Performance (Log Scale)"
)

plt.xlabel(
    "log(1 + Views Per Day)"
)

plt.ylabel(
    "Number of Videos"
)

save_figure(
    "04_views_per_day_distribution.png"
)


# ============================================================
# 9. TOPIC BAZINDA PERFORMANS
# ============================================================

topic_performance = (
    df.groupby("topic")
    .agg(
        video_count=(
            "video_id",
            "count"
        ),

        median_views_per_day=(
            "views_per_day",
            "median"
        ),

        median_engagement_rate=(
            "engagement_rate",
            "median"
        ),

        median_relative_performance=(
            "relative_view_performance",
            "median"
        )
    )
    .sort_values(
        "median_views_per_day",
        ascending=False
    )
)

print_section(
    "TOPIC BAZINDA PERFORMANS"
)

print(
    topic_performance.round(4)
)


plt.figure(figsize=(10, 6))

plot_data = (
    topic_performance[
        "median_views_per_day"
    ]
    .sort_values()
)

plt.barh(
    plot_data.index,
    plot_data.values
)

plt.title(
    "Median Daily Views by Topic"
)

plt.xlabel(
    "Median Views Per Day"
)

plt.ylabel("Topic")

save_figure(
    "05_topic_views_per_day.png"
)


# ============================================================
# 10. SÜRE BAZINDA PERFORMANS
# ============================================================

duration_performance = (
    df.groupby(
        "duration_group",
        observed=True
    )["views_per_day"]
    .median()
    .reindex(DURATION_LABELS)
)

plt.figure(figsize=(9, 6))

plt.bar(
    duration_performance.index.astype(str),
    duration_performance.values
)

plt.title(
    "Median Daily Views by Video Duration"
)

plt.xlabel(
    "Video Duration"
)

plt.ylabel(
    "Median Views Per Day"
)

save_figure(
    "06_duration_performance.png"
)


# ============================================================
# 11. YAYIN GÜNÜ ANALİZİ
# ============================================================

day_analysis = (
    df.groupby("publish_day")
    .agg(
        video_count=(
            "video_id",
            "count"
        ),

        median_views_per_day=(
            "views_per_day",
            "median"
        )
    )
    .reindex(DAY_ORDER)
)

print_section(
    "YAYIN GÜNÜ ANALİZİ"
)

print(
    day_analysis.round(2)
)


plt.figure(figsize=(10, 6))

plt.bar(
    day_analysis.index,
    day_analysis["median_views_per_day"]
)

plt.title(
    "Median Daily Views by Publish Day"
)

plt.xlabel(
    "Publish Day (UTC)"
)

plt.ylabel(
    "Median Views Per Day"
)

plt.xticks(rotation=30)

save_figure(
    "07_publish_day_performance.png"
)


# ============================================================
# 12. YAYIN SAATİ ANALİZİ
# ============================================================

hour_analysis = (
    df.groupby("publish_hour")
    .agg(
        video_count=(
            "video_id",
            "count"
        ),

        median_views_per_day=(
            "views_per_day",
            "median"
        )
    )
    .reindex(range(24))
)

print_section(
    "YAYIN SAATİ ANALİZİ"
)

print(
    hour_analysis.round(2)
)


plt.figure(figsize=(11, 6))

plt.plot(
    hour_analysis.index,
    hour_analysis["median_views_per_day"],
    marker="o"
)

plt.title(
    "Median Daily Views by Publish Hour"
)

plt.xlabel(
    "Publish Hour (UTC)"
)

plt.ylabel(
    "Median Views Per Day"
)

plt.xticks(range(24))

save_figure(
    "08_publish_hour_performance.png"
)


# ============================================================
# 13. ENGAGEMENT RATE DAĞILIMI
# ============================================================

plt.figure(figsize=(9, 6))

plt.hist(
    df["engagement_rate"].dropna(),
    bins=30
)

plt.title(
    "Distribution of Engagement Rate"
)

plt.xlabel(
    "Engagement Rate"
)

plt.ylabel(
    "Number of Videos"
)

save_figure(
    "09_engagement_distribution.png"
)


# ============================================================
# 14. KANAL BÜYÜKLÜĞÜ × PERFORMANS
# ============================================================

plt.figure(figsize=(9, 6))

plt.scatter(
    df["log_channel_subscribers"],
    df["log_views_per_day"],
    alpha=0.5
)

plt.title(
    "Channel Size vs Daily Video Performance"
)

plt.xlabel(
    "log(1 + Channel Subscribers)"
)

plt.ylabel(
    "log(1 + Views Per Day)"
)

save_figure(
    "10_channel_size_vs_performance.png"
)


# ============================================================
# 15. YAYIN SAATİ ÖRNEK SAYILARI
# ============================================================

plt.figure(figsize=(11, 6))

plt.bar(
    hour_analysis.index,
    hour_analysis["video_count"]
)

plt.title(
    "Number of Videos by Publish Hour"
)

plt.xlabel(
    "Publish Hour (UTC)"
)

plt.ylabel(
    "Number of Videos"
)

plt.xticks(range(24))

save_figure(
    "11_publish_hour_video_count.png"
)


# ============================================================
# 16. SPEARMAN KORELASYON ANALİZİ
# ============================================================

correlation_columns = [
    "duration_seconds",
    "publish_hour",
    "video_age_days",
    "log_view_count",
    "log_views_per_day",
    "like_rate",
    "comment_rate",
    "engagement_rate",
    "log_channel_subscribers",
    "log_views_per_subscriber",
    "log_relative_view_performance",
    "title_word_count"
]

correlation_matrix = (
    df[correlation_columns]
    .corr(method="spearman")
)

print_section(
    "SPEARMAN KORELASYON MATRİSİ"
)

print(
    correlation_matrix.round(3)
)


plt.figure(figsize=(12, 10))

plt.imshow(
    correlation_matrix,
    aspect="auto"
)

plt.colorbar(
    label="Spearman Correlation"
)

plt.xticks(
    range(len(correlation_columns)),
    correlation_columns,
    rotation=90
)

plt.yticks(
    range(len(correlation_columns)),
    correlation_columns
)

plt.title(
    "Spearman Correlation Matrix"
)

save_figure(
    "12_correlation_matrix.png"
)


# ============================================================
# 17. TOPIC × SÜRE PERFORMANSI
# ============================================================

topic_duration_performance = (
    df.groupby(
        ["topic", "duration_group"],
        observed=True
    )["views_per_day"]
    .median()
    .unstack()
    .reindex(columns=DURATION_LABELS)
)

print_section(
    "TOPIC × SÜRE - MEDYAN VIEWS PER DAY"
)

print(
    topic_duration_performance.round(2)
)


plt.figure(figsize=(10, 7))

plt.imshow(
    topic_duration_performance,
    aspect="auto"
)

plt.colorbar(
    label="Median Views Per Day"
)

plt.xticks(
    range(
        len(topic_duration_performance.columns)
    ),
    topic_duration_performance.columns
)

plt.yticks(
    range(
        len(topic_duration_performance.index)
    ),
    topic_duration_performance.index
)

plt.title(
    "Median Daily Views by Topic and Video Duration"
)

plt.xlabel(
    "Video Duration"
)

plt.ylabel(
    "Topic"
)

save_figure(
    "13_topic_duration_performance.png"
)


# ============================================================
# 18. TOPIC × SÜRE ÖRNEK SAYILARI
# ============================================================

topic_duration_counts = (
    df.groupby(
        ["topic", "duration_group"],
        observed=True
    )
    .size()
    .unstack(fill_value=0)
    .reindex(columns=DURATION_LABELS)
)

print_section(
    "TOPIC × SÜRE - VİDEO SAYILARI"
)

print(
    topic_duration_counts
)


plt.figure(figsize=(10, 7))

plt.imshow(
    topic_duration_counts,
    aspect="auto"
)

plt.colorbar(
    label="Number of Videos"
)

plt.xticks(
    range(
        len(topic_duration_counts.columns)
    ),
    topic_duration_counts.columns
)

plt.yticks(
    range(
        len(topic_duration_counts.index)
    ),
    topic_duration_counts.index
)

plt.title(
    "Number of Videos by Topic and Video Duration"
)

plt.xlabel(
    "Video Duration"
)

plt.ylabel(
    "Topic"
)

save_figure(
    "14_topic_duration_video_count.png"
)


# ============================================================
# VİDEO YAŞI × VIEWS PER DAY ANALİZİ
# ============================================================

AGE_LABELS = [
    "<1 day",
    "1-7 days",
    "7-30 days",
    "30-90 days",
    "90-365 days",
    "1-2 years",
    ">2 years"
]

df["video_age_group"] = pd.cut(
    df["video_age_days"],
    bins=[
        0,
        1,
        7,
        30,
        90,
        365,
        730,
        np.inf
    ],
    labels=AGE_LABELS,
    include_lowest=True,
    right=False
)

age_performance = (
    df.groupby(
        "video_age_group",
        observed=True
    )
    .agg(
        video_count=(
            "video_id",
            "count"
        ),
        median_views_per_day=(
            "views_per_day",
            "median"
        )
    )
    .reindex(AGE_LABELS)
)

print_section(
    "VİDEO YAŞI × VIEWS PER DAY"
)

print(
    age_performance.round(2)
)

plt.figure(figsize=(11, 6))

plt.bar(
    age_performance.index.astype(str),
    age_performance["median_views_per_day"]
)

plt.title(
    "Median Daily Views by Video Age"
)

plt.xlabel(
    "Video Age"
)

plt.ylabel(
    "Median Views Per Day"
)

plt.xticks(
    rotation=30
)

save_figure(
    "15_video_age_vs_views_per_day.png"
)

age_performance.to_csv(
    EDA_OUTPUT_DIR
    / "video_age_performance.csv",
    encoding="utf-8-sig"
)

# ============================================================
# 19. SEARCH QUERY KONTROLÜ
# ============================================================

query_counts = (
    df["search_query"]
    .value_counts()
)

topic_query_counts = (
    df.groupby("topic")["search_query"]
    .nunique()
    .sort_values(ascending=False)
)

print_section(
    "SEARCH QUERY KONTROLÜ"
)

print(
    f"Toplam benzersiz query: "
    f"{df['search_query'].nunique()}"
)

print("\nTopic başına query sayısı:")

print(
    topic_query_counts
)


# ============================================================
# 20. EDA ÖZET TABLOSU
# ============================================================

eda_summary = (
    df.groupby("topic")
    .agg(
        video_count=(
            "video_id",
            "count"
        ),

        median_duration=(
            "duration_seconds",
            "median"
        ),

        median_views_per_day=(
            "views_per_day",
            "median"
        ),

        median_engagement_rate=(
            "engagement_rate",
            "median"
        ),

        median_relative_performance=(
            "relative_view_performance",
            "median"
        )
    )
    .sort_values(
        "median_views_per_day",
        ascending=False
    )
)


# ============================================================
# 21. EDA TABLOLARINI KAYDET
# ============================================================

eda_summary.to_csv(
    EDA_OUTPUT_DIR
    / "eda_topic_summary.csv",
    encoding="utf-8-sig"
)

topic_duration_counts.to_csv(
    EDA_OUTPUT_DIR
    / "topic_duration_counts.csv",
    encoding="utf-8-sig"
)

topic_duration_performance.to_csv(
    EDA_OUTPUT_DIR
    / "topic_duration_performance.csv",
    encoding="utf-8-sig"
)

hour_analysis.to_csv(
    EDA_OUTPUT_DIR
    / "publish_hour_analysis.csv",
    encoding="utf-8-sig"
)

day_analysis.to_csv(
    EDA_OUTPUT_DIR
    / "publish_day_analysis.csv",
    encoding="utf-8-sig"
)

correlation_matrix.to_csv(
    EDA_OUTPUT_DIR
    / "spearman_correlation_matrix.csv",
    encoding="utf-8-sig"
)

query_counts.to_csv(
    EDA_OUTPUT_DIR
    / "search_query_counts.csv",
    encoding="utf-8-sig"
)


# ============================================================
# 22. EDA SONUCU
# ============================================================

print_section(
    "EDA TAMAMLANDI"
)

print(f"""
Toplam video          : {len(df)}
Benzersiz video       : {df['video_id'].nunique()}
Topic sayısı          : {df['topic'].nunique()}
Search query sayısı   : {df['search_query'].nunique()}
Duplicate video       : {duplicate_count}
Sonsuz değer          : {infinite_count}

Grafik sayısı         : 15

Grafikler:
{FIGURES_DIR}

EDA tabloları:
{EDA_OUTPUT_DIR}
""")