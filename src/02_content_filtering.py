from pathlib import Path

import pandas as pd

import re

from langdetect import detect, DetectorFactory, LangDetectException





# ============================================================

# AYARLAR

# ============================================================



DetectorFactory.seed = 42



BASE_DIR = Path(__file__).resolve().parent.parent
import sys as _ds_sys; _ds_sys.path.insert(0, str(Path(__file__).resolve().parent)); from data_sources import require_usable, require_derived_allowed  # veri kaynagi kapisi



INPUT_PATH = (

    BASE_DIR

    / "data"

    / "processed"

    / "youtube_dataset_clean_step1.csv"

)



REVIEW_OUTPUT_PATH = (

    BASE_DIR

    / "data"

    / "processed"

    / "youtube_dataset_content_review.csv"

)



FINAL_OUTPUT_PATH = (

    BASE_DIR

    / "data"

    / "processed"

    / "youtube_dataset_clean_step2.csv"

)

MANUAL_REVIEW_PATH = (

    BASE_DIR

    / "data"

    / "processed"

    / "youtube_dataset_manual_review.csv"

)



# ============================================================

# VERİYİ OKU

# ============================================================



require_usable(INPUT_PATH, 'derived')
df = pd.read_csv(INPUT_PATH)



df["title"] = df["title"].fillna("")

df["description"] = df["description"].fillna("")

df["tags"] = df["tags"].fillna("")



initial_count = len(df)



print("=" * 60)

print("İÇERİK FİLTRELEME")

print("=" * 60)



print(f"\nBaşlangıçtaki video sayısı: {initial_count}")





# ============================================================

# METİN NORMALİZASYONU

# ============================================================



def normalize_text(text):



    text = str(text).lower()



    # Fazla boşlukları temizle

    text = re.sub(r"\s+", " ", text)



    return text.strip()





df["combined_text"] = (

    df["title"].astype(str)

    + " "

    + df["description"].astype(str)

    + " "

    + df["tags"].astype(str)

).apply(normalize_text)





# ============================================================

# DİL TESPİTİ

# ============================================================



def detect_language(text):



    if len(text.strip()) < 20:

        return "unknown"



    try:

        return detect(text)



    except LangDetectException:

        return "unknown"





print("\nDil tespiti yapılıyor...")



df["detected_language"] = (

    df["combined_text"].apply(detect_language)

)





# ============================================================

# AÇIKÇA HEDEF DIŞI İÇERİKLER

# ============================================================



# Bu ifadeler tek başına kesin silme nedeni değildir.

# Birden fazla güçlü sinyal olduğunda değerlendirilir.



STRONG_IRRELEVANT_PATTERNS = {



    "shopping": [

        "amazon haul",

        "temu haul",

        "buy now",

        "shop now",

        "discount code",

        "affiliate link"

    ],



    "unboxing": [

        "unboxing",

        "unbox"

    ],



    "gaming": [

        "gameplay",

        "gaming montage",

        "gaming highlights",

        "let's play"

    ],



    "music": [

        "official music video",

        "official lyric video",

        "lyrics video",

        "music video"

    ],



    "children_entertainment": [

        "cocomelon",

        "nursery rhyme",

        "nursery rhymes",

        "kids song",

        "baby song",

        "toddler song",

        "planet song"

    ],



    "meme_entertainment": [

        "animation meme",

        "funny ai video",

        "ai funny video"

    ]

}





# ============================================================

# HEDEF KONUYU DESTEKLEYEN SİNYALLER

# ============================================================



TARGET_KEYWORDS = [



    # SPACE

    "space",

    "nasa",

    "astronomy",

    "universe",

    "planet",

    "solar system",

    "black hole",

    "galaxy",

    "telescope",

    "asteroid",

    "moon",

    "mars",

    "star",



    # SCIENCE

    "science",

    "physics",

    "chemistry",

    "biology",

    "scientist",

    "experiment",

    "cell",

    "human body",



    # TECHNOLOGY

    "technology",

    "tech",

    "robot",

    "robotics",

    "innovation",

    "computer",



    # AI

    "artificial intelligence",

    "machine learning",

    "deep learning",

    "generative ai",

    " ai ",



    # GEOGRAPHY

    "geography",

    "country",

    "countries",

    "continent",

    "world map",

    "earth",



    # GENERAL KNOWLEDGE

    "fact",

    "facts",

    "knowledge",

    "did you know",

    "quiz"

]





# ============================================================

# HEDEF KONU SİNYALİ

# ============================================================



def has_target_signal(text):



    padded_text = f" {text} "



    for keyword in TARGET_KEYWORDS:



        if keyword in padded_text:

            return True



    return False





df["has_target_signal"] = (

    df["combined_text"].apply(has_target_signal)

)





# ============================================================

# GÜÇLÜ ALAKASIZLIK SİNYALLERİ

# ============================================================



def find_irrelevant_reasons(text):



    reasons = []



    for category, patterns in STRONG_IRRELEVANT_PATTERNS.items():



        for pattern in patterns:



            if pattern in text:

                reasons.append(category)

                break



    return reasons





df["irrelevant_reasons"] = (

    df["combined_text"].apply(find_irrelevant_reasons)

)





df["irrelevant_signal_count"] = (

    df["irrelevant_reasons"].apply(len)

)





# ============================================================

# İÇERİK DURUMU

# ============================================================



def determine_status(row):



    reasons = row["irrelevant_reasons"]



    # --------------------------------------------------------

    # ÇOK GÜÇLÜ HEDEF DIŞI KATEGORİLER

    # --------------------------------------------------------



    strong_remove_categories = {

        "music",

        "children_entertainment",

        "meme_entertainment"

    }



    if any(

        reason in strong_remove_categories

        for reason in reasons

    ):

        return "REMOVE"





    # --------------------------------------------------------

    # ALIŞVERİŞ / UNBOXING / GAMING

    #

    # Hedef konuyla hiçbir ilişkisi yoksa çıkar.

    # Hedef konuyla ilişkiliyse incelemeye bırak.

    # --------------------------------------------------------



    if len(reasons) > 0:



        if row["has_target_signal"]:

            return "REVIEW"



        return "REMOVE"





    # --------------------------------------------------------

    # DİL

    #

    # langdetect kısa metinlerde hata yapabildiği için

    # İngilizce dışı sonuçları doğrudan silmiyoruz.

    # --------------------------------------------------------



    if row["detected_language"] not in [

        "en",

        "unknown"

    ]:

        return "REVIEW"





    # --------------------------------------------------------

    # NORMAL İÇERİK

    # --------------------------------------------------------



    return "KEEP"





df["content_status"] = df.apply(

    determine_status,

    axis=1

)





# ============================================================

# FİLTRE NEDENİNİ OLUŞTUR

# ============================================================



def create_filter_reason(row):



    reasons = []



    if len(row["irrelevant_reasons"]) > 0:



        reasons.append(

            ",".join(row["irrelevant_reasons"])

        )



    if row["detected_language"] not in [

        "en",

        "unknown"

    ]:



        reasons.append(

            f"language:{row['detected_language']}"

        )



    if not reasons:

        return "none"



    return " | ".join(reasons)





df["filter_reason"] = df.apply(

    create_filter_reason,

    axis=1

)





# ============================================================

# DURUM DAĞILIMI

# ============================================================



print("\n" + "=" * 60)

print("İÇERİK DURUMU")

print("=" * 60)



status_counts = (

    df["content_status"].value_counts()

)



for status, count in status_counts.items():



    percentage = count / len(df) * 100



    print(

        f"{status:<10}"

        f"{count:>5} "

        f"(%{percentage:.2f})"

    )





# ============================================================

# REMOVE ÖRNEKLERİ

# ============================================================



print("\n" + "=" * 60)

print("REMOVE ÖRNEKLERİ")

print("=" * 60)



remove_df = df[

    df["content_status"] == "REMOVE"

]



for _, row in remove_df.head(30).iterrows():



    print(

        f"[{row['filter_reason']}] "

        f"{row['title']}"

    )





# ============================================================

# REVIEW ÖRNEKLERİ

# ============================================================



print("\n" + "=" * 60)

print("REVIEW ÖRNEKLERİ")

print("=" * 60)



review_df = df[

    df["content_status"] == "REVIEW"

]



for _, row in review_df.head(40).iterrows():



    print(

        f"[{row['filter_reason']}] "

        f"{row['title']}"

    )





# ============================================================

# KONTROL DOSYASINI KAYDET

# ============================================================



REVIEW_OUTPUT_PATH.parent.mkdir(

    parents=True,

    exist_ok=True

)



df.to_csv(

    REVIEW_OUTPUT_PATH,

    index=False,

    encoding="utf-8-sig"

)

# ============================================================
# MANUEL İNCELEME KARARLARI
# ============================================================
#
# REVIEW kararları kodun içine video ID listesi olarak yazılmaz.
# Kararlar youtube_dataset_manual_review.csv dosyasında saklanır.
# Eski kararlar video_id üzerinden korunur; yeni REVIEW kayıtları
# boş manual_decision ile eklenir.
# ============================================================

review_df = df[df["content_status"] == "REVIEW"].copy()

previous_decisions = {}

if MANUAL_REVIEW_PATH.exists():
    require_usable(MANUAL_REVIEW_PATH, 'derived')
    old_manual_df = pd.read_csv(MANUAL_REVIEW_PATH)

    if {"video_id", "manual_decision"}.issubset(old_manual_df.columns):
        old_manual_df["manual_decision"] = (
            old_manual_df["manual_decision"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.upper()
        )

        valid_old = old_manual_df[
            old_manual_df["manual_decision"].isin(["KEEP", "REMOVE"])
        ].copy()

        previous_decisions = dict(
            zip(valid_old["video_id"], valid_old["manual_decision"])
        )


manual_review_df = review_df.copy()

manual_review_df["manual_decision"] = (
    manual_review_df["video_id"]
    .map(previous_decisions)
    .fillna("")
)


valid_decisions = {"", "KEEP", "REMOVE"}

invalid_mask = ~manual_review_df["manual_decision"].isin(valid_decisions)

if invalid_mask.any():
    invalid_values = sorted(
        manual_review_df.loc[
            invalid_mask,
            "manual_decision"
        ].astype(str).unique()
    )

    raise ValueError(
        "Geçersiz manual_decision değeri bulundu: "
        + ", ".join(invalid_values)
        + ". Yalnızca KEEP veya REMOVE kullanılabilir."
    )


MANUAL_REVIEW_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

manual_review_df.to_csv(
    MANUAL_REVIEW_PATH,
    index=False,
    encoding="utf-8-sig"
)


manual_keep_ids = set(
    manual_review_df.loc[
        manual_review_df["manual_decision"] == "KEEP",
        "video_id"
    ]
)

manual_remove_ids = set(
    manual_review_df.loc[
        manual_review_df["manual_decision"] == "REMOVE",
        "video_id"
    ]
)


df.loc[
    df["video_id"].isin(manual_keep_ids),
    "content_status"
] = "KEEP"

df.loc[
    df["video_id"].isin(manual_remove_ids),
    "content_status"
] = "REMOVE"


manual_keep_count = len(manual_keep_ids)
manual_remove_count = len(manual_remove_ids)
manual_pending_count = (
    manual_review_df["manual_decision"] == ""
).sum()


print("\nManuel incelenen video sayısı:", len(manual_review_df))
print("Manuel KEEP:", manual_keep_count)
print("Manuel REMOVE:", manual_remove_count)
print("Karar bekleyen:", manual_pending_count)


# ============================================================
# NİHAİ TEMİZ VERİ SETİ
# ============================================================

# Yalnızca KEEP kayıtları modelleme verisine alınır.
# REVIEW kayıtları karar verilene kadar temiz sete dahil edilmez.
clean_df = df[
    df["content_status"] == "KEEP"
].copy()


clean_df = clean_df.drop(
    columns=["combined_text"]
)


FINAL_OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

clean_df.to_csv(
    FINAL_OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# ÖZET
# ============================================================

removed_count = (
    df["content_status"] == "REMOVE"
).sum()

review_count = (
    df["content_status"] == "REVIEW"
).sum()

keep_count = (
    df["content_status"] == "KEEP"
).sum()


print("\n" + "=" * 60)
print("İÇERİK FİLTRELEME ÖZETİ")
print("=" * 60)

print(f"Başlangıç kayıt sayısı : {initial_count}")
print(f"KEEP                    : {keep_count}")
print(f"Kesin çıkarılan         : {removed_count}")
print(f"İnceleme işaretli       : {review_count}")
print(f"Temiz veri seti         : {len(clean_df)}")

print("\nManuel inceleme dosyası:")
print(MANUAL_REVIEW_PATH)

print("\nKontrol dosyası:")
print(REVIEW_OUTPUT_PATH)

print("\nTemiz veri seti:")
print(FINAL_OUTPUT_PATH)

print("\n02_content_filtering.py tamamlandı.")

if review_count > 0:
    print(
        "\nUYARI:"
        f" {review_count} REVIEW kaydı hâlâ karar bekliyor."
        "\nBu kayıtlar temiz veri setine henüz dahil edilmedi."
        "\nKararları youtube_dataset_manual_review.csv içindeki"
        " manual_decision sütununa KEEP veya REMOVE olarak yazıp"
        " 02_content_filtering.py dosyasını tekrar çalıştır."
    )
else:
    print("\nTüm REVIEW kayıtları karara bağlandı.")
