"""Automatic narration, subtitle generation and motion-video assembly."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DRAFT = ROOT / "outputs" / "content_generation" / "video_script_draft.json"

CLIPS = ROOT / "outputs" / "visual_assets" / "motion_clips"

DEST = ROOT / "outputs" / "video_render" / "shorts_draft.mp4"

REPORT = ROOT / "outputs" / "video_render" / "motion_render_report.json"

VOICEOVER = ROOT / "outputs" / "content_generation" / "voiceover.wav"

CAPTIONS = ROOT / "outputs" / "content_generation" / "captions.srt"

WHISPER_TIMING = (
    ROOT
    / "outputs"
    / "content_generation"
    / "whisper_timing.json"
)

AUDIO_QA = (
    ROOT
    / "outputs"
    / "content_generation"
    / "audio_subtitle_qa.json"
)

WHISPER_MODEL = (
    ROOT
    / "models"
    / "whisper"
    / "ggml-base.en.bin"
)


# ============================================================
# EXISTING VIDEO HELPER
# ============================================================

def video_helpers():

    spec = importlib.util.spec_from_file_location(
        "existing_renderer",
        ROOT / "src" / "11_video_renderer.py"
    )

    mod = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(mod)

    return mod


# ============================================================
# VIDEO PROBE
# ============================================================

def probe(path):

    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    data = json.loads(result.stdout)

    videos = [
        stream
        for stream in data.get("streams", [])
        if stream.get("codec_type") == "video"
    ]

    audios = [
        stream
        for stream in data.get("streams", [])
        if stream.get("codec_type") == "audio"
    ]

    if not videos:
        raise ValueError(
            "Video akisi yok: " + str(path)
        )

    return (
        float(data["format"]["duration"]),
        videos[0],
        bool(audios),
    )


# ============================================================
# SCRIPT VALIDATION
# ============================================================

def validate_draft(draft):

    required = [
        "title",
        "narration",
        "scenes",
    ]

    missing = [
        field
        for field in required
        if not draft.get(field)
    ]

    if missing:

        raise ValueError(
            "Script JSON icinde eksik alanlar: "
            + ", ".join(missing)
        )

    if not isinstance(draft["scenes"], list):

        raise ValueError(
            "Script JSON scenes alani liste olmali."
        )

    if len(draft["scenes"]) == 0:

        raise ValueError(
            "Script JSON icinde sahne bulunamadi."
        )


# ============================================================
# AUTOMATIC TTS
# ============================================================

def prepare_audio(draft, helper):

    VOICEOVER.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    narration = draft.get(
        "narration",
        ""
    ).strip()

    if not narration:

        raise ValueError(
            "Script icinde narration bulunamadi."
        )

    print(
        "Otomatik Ingilizce seslendirme olusturuluyor..."
    )

    helper.windows_speech(
        narration,
        VOICEOVER,
        0,
    )

    duration = helper.duration_of(
        VOICEOVER
    )

    if duration <= 0:

        raise RuntimeError(
            "Voiceover suresi gecersiz."
        )

    print(
        "Voiceover:",
        VOICEOVER,
    )

    print(
        "Gercek ses suresi:",
        round(duration, 2),
        "sn",
    )

    return duration


# ============================================================
# WHISPER REAL AUDIO TIMING
# ============================================================

def generate_whisper_timing():

    if not WHISPER_MODEL.is_file():

        raise RuntimeError(
            "Whisper modeli bulunamadi: "
            + str(WHISPER_MODEL)
        )

    if not VOICEOVER.is_file():

        raise RuntimeError(
            "Voiceover bulunamadi: "
            + str(VOICEOVER)
        )

    print(
        "Whisper ile gercek ses zamanlamasi analiz ediliyor..."
    )

    # Windows C: yolu FFmpeg filter syntax'inda sorun cikardigi
    # icin ROOT'a gore relative path kullaniyoruz.

    model_path = (
        WHISPER_MODEL
        .relative_to(ROOT)
        .as_posix()
    )

    timing_path = (
        WHISPER_TIMING
        .relative_to(ROOT)
        .as_posix()
    )

    filter_arg = (
        f"whisper="
        f"model='{model_path}':"
        f"language=en:"
        f"destination='{timing_path}':"
        f"format=json:"
        f"max_len=45"
    )

    result = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(VOICEOVER),
            "-af",
            filter_arg,
            "-f",
            "null",
            "NUL",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if (
        result.returncode != 0
        or not WHISPER_TIMING.is_file()
    ):

        raise RuntimeError(
            "Whisper zamanlama hatasi:\n"
            + (
                result.stderr
                or result.stdout
            )[-2500:]
        )

    print(
        "Whisper zamanlama dosyasi:",
        WHISPER_TIMING,
    )


# ============================================================
# SUBTITLE HELPERS
# ============================================================

def caption_chunks(
    narration,
    words_per_chunk=7,
):

    words = narration.strip().split()

    return [
        " ".join(
            words[
                i:
                i + words_per_chunk
            ]
        )
        for i
        in range(
            0,
            len(words),
            words_per_chunk,
        )
    ]


def srt_stamp(seconds):

    ms = max(
        0,
        round(
            seconds * 1000
        ),
    )

    h, ms = divmod(
        ms,
        3600000,
    )

    m, ms = divmod(
        ms,
        60000,
    )

    s, ms = divmod(
        ms,
        1000,
    )

    return (
        f"{h:02d}:"
        f"{m:02d}:"
        f"{s:02d},"
        f"{ms:03d}"
    )


# ============================================================
# CREATE SRT
# ============================================================

def create_aligned_srt(draft):
    """
    Whisper'in gercek ses segment zamanlarini kullanir.
    Altyazi metni her zaman video_script_draft.json icindeki
    orijinal narration'dan gelir.

    Whisper'in yanlis transkripsiyonu altyazi metni olarak kullanilmaz.
    """

    if not WHISPER_TIMING.is_file():
        raise RuntimeError(
            "Whisper zamanlama dosyasi bulunamadi."
        )

    narration = draft.get(
        "narration",
        ""
    ).strip()

    if not narration:
        raise ValueError(
            "Narration bos."
        )

    # --------------------------------------------------------
    # 1. WHISPER SEGMENTLERINI OKU
    # --------------------------------------------------------

    whisper_segments = []

    for line in WHISPER_TIMING.read_text(
        encoding="utf-8"
    ).splitlines():

        line = line.strip()

        if not line:
            continue

        try:
            row = json.loads(line)

        except json.JSONDecodeError:
            continue

        if (
            "start" not in row
            or "end" not in row
        ):
            continue

        start = int(row["start"]) / 1000.0
        end = int(row["end"]) / 1000.0

        text = str(
            row.get(
                "text",
                ""
            )
        ).strip()

        # Whisper bazen 0 ms segment uretiyor.
        if end <= start:
            continue

        word_count = max(
            1,
            len(
                text.split()
            )
        )

        whisper_segments.append(
            {
                "start": start,
                "end": end,
                "word_count": word_count,
            }
        )

    if not whisper_segments:
        raise RuntimeError(
            "Whisper gecerli zamanlama uretmedi."
        )

    # --------------------------------------------------------
    # 2. HER WHISPER SEGMENTINDEN KELIME ZAMANLARI URET
    # --------------------------------------------------------
    #
    # Whisper elimizde kelime bazli degil segment bazli zaman veriyor.
    # Bu nedenle segment icindeki kelimelere zaman dagitiyoruz.
    # Segmentler arasindaki gercek sessizlikler korunuyor.
    # --------------------------------------------------------

    word_timings = []

    for segment in whisper_segments:

        start = segment["start"]
        end = segment["end"]

        count = segment["word_count"]

        segment_duration = (
            end - start
        )

        word_duration = (
            segment_duration
            / count
        )

        for index in range(count):

            word_start = (
                start
                + index * word_duration
            )

            word_end = (
                start
                + (index + 1)
                * word_duration
            )

            word_timings.append(
                (
                    word_start,
                    word_end,
                )
            )

    # --------------------------------------------------------
    # 3. ORIJINAL NARRATION KELIMELERI
    # --------------------------------------------------------

    original_words = (
        narration.split()
    )

    if not original_words:
        raise RuntimeError(
            "Narration kelimeleri bulunamadi."
        )

    # Whisper bazen bir kelimeyi iki kelime olarak algilayabilir
    # veya tam tersini yapabilir.
    #
    # Bu nedenle Whisper zamanlarini orijinal narration
    # kelime sayisina yeniden ornekliyoruz.

    source_count = len(
        word_timings
    )

    target_count = len(
        original_words
    )

    aligned_word_timings = []

    for index in range(
        target_count
    ):

        source_position = (
            index
            * source_count
            / target_count
        )

        source_index = min(
            int(source_position),
            source_count - 1,
        )

        next_position = (
            (index + 1)
            * source_count
            / target_count
        )

        next_index = min(
            max(
                int(next_position),
                source_index + 1,
            ),
            source_count,
        )

        start = (
            word_timings[
                source_index
            ][0]
        )

        end = (
            word_timings[
                next_index - 1
            ][1]
        )

        aligned_word_timings.append(
            (
                start,
                end,
            )
        )

    # --------------------------------------------------------
    # 4. ORIJINAL METNI 7 KELIMELIK ALTYAZILARA BOL
    # --------------------------------------------------------

    words_per_caption = 7

    captions = []

    for start_index in range(
        0,
        target_count,
        words_per_caption,
    ):

        end_index = min(
            start_index
            + words_per_caption,
            target_count,
        )

        text = " ".join(
            original_words[
                start_index:
                end_index
            ]
        )

        caption_start = (
            aligned_word_timings[
                start_index
            ][0]
        )

        caption_end = (
            aligned_word_timings[
                end_index - 1
            ][1]
        )

        captions.append(
            {
                "text": text,
                "start": caption_start,
                "end": caption_end,
            }
        )

    # --------------------------------------------------------
    # 5. COK KISA SON ALTYAZIYI DUZELT
    # --------------------------------------------------------
    #
    # Son caption tek kelime kalirsa 0.4 sn gibi sacma bir
    # goruntulenme suresi olmasin.
    # --------------------------------------------------------

    if len(captions) >= 2:

        last = captions[-1]

        last_duration = (
            last["end"]
            - last["start"]
        )

        last_word_count = len(
            last["text"].split()
        )

        if (
            last_word_count <= 2
            or last_duration < 1.0
        ):

            previous = captions[-2]

            previous["text"] = (
                previous["text"]
                + " "
                + last["text"]
            )

            previous["end"] = (
                last["end"]
            )

            captions.pop()

    # --------------------------------------------------------
    # 6. SRT OLUSTUR
    # --------------------------------------------------------

    srt_lines = []

    for index, caption in enumerate(
        captions,
        1,
    ):

        start = caption["start"]
        end = caption["end"]

        # Minimum okunabilir sure.
        if end - start < 0.80:
            end = start + 0.80

        # Son zaman ses dosyasini gecmesin.
        final_audio_end = (
            whisper_segments[-1]["end"]
        )

        end = min(
            end,
            final_audio_end,
        )

        srt_lines.append(
            f"{index}\n"
            f"{srt_stamp(start)}"
            f" --> "
            f"{srt_stamp(end)}\n"
            f"{caption['text']}\n"
        )

    CAPTIONS.write_text(
        "\n".join(
            srt_lines
        ),
        encoding="utf-8",
    )

    subtitle_start = (
        captions[0]["start"]
    )

    subtitle_end = (
        captions[-1]["end"]
    )

    print(
        "Hizalanmis altyazi:",
        CAPTIONS,
    )

    print(
        "Altyazi parca sayisi:",
        len(captions),
    )

    print(
        "Zamanlama yontemi: "
        "Whisper gercek ses segmentleri + "
        "orijinal narration"
    )

    return (
        len(captions),
        subtitle_start,
        subtitle_end,
    )


# ============================================================
# AUDIO + SUBTITLE QA
# ============================================================

def write_audio_qa(
    draft,
    duration,
    subtitle_count,
    subtitle_start,
    subtitle_end,
):

    end_drift = abs(
        duration
        - subtitle_end
    )

    metadata = draft.get(
        "metadata",
        {},
    )

    qa = {

        "voiceover": str(
            VOICEOVER
        ),

        "captions": str(
            CAPTIONS
        ),

        "whisper_timing": str(
            WHISPER_TIMING
        ),

        "audio_duration_seconds": round(
            duration,
            3,
        ),

        "subtitle_start_seconds": round(
            subtitle_start,
            3,
        ),

        "subtitle_end_seconds": round(
            subtitle_end,
            3,
        ),

        "subtitle_end_drift_seconds": round(
            end_drift,
            3,
        ),

        "subtitle_count": (
            subtitle_count
        ),

        "title": draft.get(
            "title",
            "",
        ),

        "description": metadata.get(
            "description",
            "",
        ),

        "hashtags": metadata.get(
            "hashtags",
            [],
        ),

        "fact_check_status": draft.get(
            "fact_check_status",
            "NOT_VERIFIED",
        ),

        "subtitle_text_source":
            "video_script_draft.json narration",

        "subtitle_timing_source":
            "Whisper audio timing",

        "audio_exists":
            VOICEOVER.is_file(),

        "captions_exist":
            CAPTIONS.is_file(),

    }

    if (
        qa["audio_exists"]
        and qa["captions_exist"]
        and duration > 0
        and subtitle_count > 0
        and end_drift <= 1.5
    ):

        qa["status"] = "PASS"

    else:

        qa["status"] = "WARN"

    AUDIO_QA.write_text(
        json.dumps(
            qa,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "Audio/subtitle QA:",
        AUDIO_QA,
    )

    print(
        "QA durumu:",
        qa["status"],
    )

    return qa


# ============================================================
# PREPARE AUDIO + SUBTITLES
# ============================================================

def prepare_audio_and_subtitles():

    if (
        not shutil.which("ffmpeg")
        or not shutil.which("ffprobe")
    ):

        raise RuntimeError(
            "ffmpeg / ffprobe PATH icinde bulunamadi."
        )

    if os.name != "nt":

        raise RuntimeError(
            "Mevcut seslendirme modulu "
            "Windows SAPI kullaniyor."
        )

    if not DRAFT.is_file():

        raise RuntimeError(
            "Script JSON bulunamadi: "
            + str(DRAFT)
        )

    draft = json.loads(
        DRAFT.read_text(
            encoding="utf-8-sig"
        )
    )

    validate_draft(
        draft
    )

    helper = (
        video_helpers()
    )

    # 1. Narration -> TTS

    duration = prepare_audio(
        draft,
        helper,
    )

    # 2. Voiceover -> Whisper timing

    generate_whisper_timing()

    # 3. Script narration + timing -> SRT

    (
        subtitle_count,
        subtitle_start,
        subtitle_end,
    ) = create_aligned_srt(
        draft
    )

    # 4. QA

    qa = write_audio_qa(
        draft,
        duration,
        subtitle_count,
        subtitle_start,
        subtitle_end,
    )

    return (
        draft,
        helper,
        duration,
        qa,
    )


# ============================================================
# FINAL MOTION ASSEMBLY
# ============================================================

def assemble(
    preview_loop=False,
):

    (
        draft,
        helper,
        duration,
        qa,
    ) = prepare_audio_and_subtitles()

    scenes = draft["scenes"]

    videos = [
        CLIPS
        / f"scene_{i:02}.mp4"

        for i
        in range(
            1,
            len(scenes) + 1,
        )
    ]

    absent = [
        str(path)
        for path
        in videos
        if not path.is_file()
    ]

    if absent:

        raise RuntimeError(
            "Ses ve altyazi basariyla hazirlandi.\n"
            "Final montaj icin hareketli sahne "
            "MP4 dosyalari eksik:\n"
            + "\n".join(absent)
        )

    DEST.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Sahne surelerini sahne narration
    # kelime sayilarina gore dagit.

    scene_weights = []

    for scene in scenes:

        scene_text = scene.get(
            "narration",
            "",
        )

        if not scene_text:

            scene_text = scene.get(
                "on_screen_text",
                "",
            )

        scene_weights.append(
            max(
                1,
                len(
                    scene_text.split()
                ),
            )
        )

    total_weight = sum(
        scene_weights
    )

    scene_durations = [
        duration
        * weight
        / total_weight

        for weight
        in scene_weights
    ]

    short = []

    for clip, needed in zip(
        videos,
        scene_durations,
    ):

        (
            length,
            _,
            _,
        ) = probe(
            clip
        )

        if (
            length + 0.20
            < needed
        ):

            short.append(
                (
                    str(clip),
                    round(
                        length,
                        2,
                    ),
                    round(
                        needed,
                        2,
                    ),
                )
            )

    if (
        short
        and not preview_loop
    ):

        raise RuntimeError(
            "Klipler seslendirme icin cok kisa. "
            "Yalnizca teknik onizleme icin "
            "--allow-loop-preview kullanilabilir.\n"
            + repr(short)
        )

    with tempfile.TemporaryDirectory(
        prefix="shorts_motion_"
    ) as tmpstr:

        tmp = Path(
            tmpstr
        )

        processed = []

        for index, (
            clip,
            seconds,
        ) in enumerate(
            zip(
                videos,
                scene_durations,
            ),
            1,
        ):

            out = (
                tmp
                / f"part_{index:02}.mp4"
            )

            cmd = [
                "ffmpeg",
                "-y",
            ]

            if preview_loop:

                cmd += [
                    "-stream_loop",
                    "-1",
                ]

            cmd += [

                "-i",
                str(clip),

                "-t",
                f"{seconds:.3f}",

                "-vf",
                (
                    "scale=720:1280:"
                    "force_original_aspect_ratio=increase,"
                    "crop=720:1280,"
                    "fps=25,"
                    "format=yuv420p"
                ),

                "-an",

                "-c:v",
                "libx264",

                "-preset",
                "fast",

                "-crf",
                "22",

                "-pix_fmt",
                "yuv420p",

                str(out),
            ]

            helper.run(
                cmd
            )

            processed.append(
                out
            )

        # ------------------------------------
        # CONCAT LIST
        # ------------------------------------

        concat = (
            tmp
            / "inputs.txt"
        )

        concat.write_text(
            "".join(
                f"file '{item.name}'\n"
                for item
                in processed
            ),
            encoding="utf-8",
        )

        helper.run(
            [
                "ffmpeg",
                "-y",

                "-f",
                "concat",

                "-safe",
                "0",

                "-i",
                "inputs.txt",

                "-c",
                "copy",

                "joined.mp4",
            ],
            cwd=tmp,
        )

        # ------------------------------------
        # COPY AUDIO + SRT
        # ------------------------------------

        shutil.copyfile(
            CAPTIONS,
            tmp / "captions.srt",
        )

        shutil.copyfile(
            VOICEOVER,
            tmp / "voiceover.wav",
        )

        # ------------------------------------
        # SUBTITLE STYLE
        # ------------------------------------

        caption_filter = (

            "subtitles=captions.srt:"

            "force_style='"

            "FontName=Arial,"

            "FontSize=22,"

            "Bold=1,"

            "PrimaryColour=&H00FFFFFF,"

            "OutlineColour=&H00000000,"

            "BorderStyle=1,"

            "Outline=3,"

            "Shadow=1,"

            "Alignment=2,"

            "MarginV=175"

            "'"
        )

        # ------------------------------------
        # FINAL VIDEO
        # ------------------------------------

        helper.run(
            [
                "ffmpeg",
                "-y",

                "-i",
                "joined.mp4",

                "-i",
                "voiceover.wav",

                "-vf",
                caption_filter,

                "-map",
                "0:v:0",

                "-map",
                "1:a:0",

                "-c:v",
                "libx264",

                "-preset",
                "fast",

                "-crf",
                "21",

                "-c:a",
                "aac",

                "-b:a",
                "160k",

                "-t",
                f"{duration:.3f}",

                "-movflags",
                "+faststart",

                str(DEST),
            ],
            cwd=tmp,
        )

    # ========================================================
    # FINAL VIDEO QA
    # ========================================================

    (
        final_duration,
        video,
        has_audio,
    ) = probe(
        DEST
    )

    audio_drift = abs(
        final_duration
        - duration
    )

    if not has_audio:

        raise RuntimeError(
            "Final videoda ses bulunamadi."
        )

    if (
        video.get("width") != 720
        or video.get("height") != 1280
    ):

        raise RuntimeError(
            "Final video 720x1280 degil."
        )

    if not (
        8
        <= final_duration
        <= 180
    ):

        raise RuntimeError(
            "Final video suresi gecersiz."
        )

    report = {

        "video": str(
            DEST
        ),

        "duration_seconds": round(
            final_duration,
            3,
        ),

        "voiceover_duration_seconds": round(
            duration,
            3,
        ),

        "audio_drift_seconds": round(
            audio_drift,
            3,
        ),

        "audio_present":
            has_audio,

        "resolution":
            "720x1280",

        "scene_count":
            len(videos),

        "visual_mode": (
            "video_clips"

            if not short

            else
            "repeated_short_clips_TECHNICAL_PREVIEW"
        ),

        "preview_loop":
            preview_loop,

        "short_source_clips":
            short,

        "voiceover":
            str(VOICEOVER),

        "captions":
            str(CAPTIONS),

        "audio_subtitle_qa":
            str(AUDIO_QA),

        "title":
            draft.get(
                "title",
                "",
            ),

        "description":
            draft.get(
                "metadata",
                {},
            ).get(
                "description",
                "",
            ),

        "hashtags":
            draft.get(
                "metadata",
                {},
            ).get(
                "hashtags",
                [],
            ),

        "fact_check_status":
            draft.get(
                "fact_check_status",
                "NOT_VERIFIED",
            ),

        "human_visual_approval":
            "REQUIRED",
    }

    REPORT.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "Sesli, altyazili final video:",
        DEST,
    )

    print(
        "Final render raporu:",
        REPORT,
    )

    return report


# ============================================================
# COMMAND LINE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help=(
            "Sadece otomatik TTS, "
            "Whisper zamanlama, SRT "
            "ve audio QA uretir."
        ),
    )

    parser.add_argument(
        "--allow-loop-preview",
        action="store_true",
        help=(
            "Kisa MP4 klipleri tekrarlar. "
            "Sadece teknik onizleme icindir."
        ),
    )

    args = parser.parse_args()

    if args.prepare_only:

        prepare_audio_and_subtitles()

        print()
        print(
            "SES + ALTYAZI HAZIRLAMA TAMAMLANDI."
        )

        print(
            "Voiceover:",
            VOICEOVER,
        )

        print(
            "Captions:",
            CAPTIONS,
        )

        print(
            "QA:",
            AUDIO_QA,
        )

    else:

        assemble(
            args.allow_loop_preview
        )