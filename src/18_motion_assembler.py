"""Assemble QA-passed motion clips (LTX/Wan) into the final narrated, subtitled vertical video."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DRAFT = (
    ROOT
    / "outputs"
    / "content_generation"
    / "video_script_draft.json"
)

CLIPS = (
    ROOT
    / "outputs"
    / "visual_assets"
    / "motion_clips"
)

DEST_DIR = (
    ROOT
    / "outputs"
    / "video_render"
)

DEST = DEST_DIR / "shorts_draft.mp4"

REPORT = DEST_DIR / "motion_render_report.json"

SRT_OUTPUT = DEST_DIR / "scene_subtitles.srt"
VISUAL_PROFILES = ROOT / "config" / "visual_profiles.json"


def load_visual_profile(name: str | None = None, path: Path = VISUAL_PROFILES) -> tuple[str, dict]:
    """Active (or named) visual profile. Without the config file: the historical baseline settings."""
    if not Path(path).is_file():
        return "baseline_v1", {"grade": None, "captions": None, "export_1080x1920": False}
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    name = name or cfg["active"]
    if name not in cfg["profiles"]:
        raise ValueError(f"Bilinmeyen gorsel profil: {name}")
    return name, cfg["profiles"][name]


BASELINE_CAPTIONS = {"FontName": "Arial", "FontSize": 14, "Bold": 1, "PrimaryColour": "&H00FFFFFF",
                     "OutlineColour": "&H00000000", "BorderStyle": 1, "Outline": 2, "Shadow": 1,
                     "Alignment": 2, "MarginV": 82}


def caption_filter_for(captions: dict | None) -> str:
    style = ",".join(f"{k}={v}" for k, v in (captions or BASELINE_CAPTIONS).items())
    return "subtitles=captions.srt:force_style='" + style + "'"


def video_filter(profile: dict, overlay_chain: str = "") -> str:
    """Grade first (all scenes get the same look), then captions and overlays (text is not graded)."""
    parts = [profile.get("grade")] if profile.get("grade") else []
    parts.append(caption_filter_for(profile.get("captions")))
    if overlay_chain:
        parts.append(overlay_chain)
    return ",".join(parts)


def export_1080(src: Path, dest: Path) -> dict:
    """Optional 1080x1920 delivery copy. It is a Lanczos UPSCALE of the 720x1280 master: no real detail is added."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", "scale=1080:1920:flags=lanczos",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-c:a", "copy", "-movflags", "+faststart",
                    str(dest)], check=True)
    return {"path": str(dest), "sha256": file_sha256(dest), "method": "lanczos_upscale_from_720x1280",
            "adds_real_detail": False, "uploaded": False,
            "note": "Basit buyutme; gercek detay artisi DEGILDIR. Yuklenen ana dosya 720x1280 master'dir."}

SCENE_QA_REPORT = ROOT / "outputs" / "visual_assets" / "scene_qa_report.json"
PREVIEW_ONLY = False
PLAN = ROOT / "outputs" / "visual_planning" / "scene_visual_plan.json"
VOICE_TRACK = ROOT / "outputs" / "voice" / "voice_track.json"


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"{filename} yuklenemedi.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def video_helpers():
    renderer = ROOT / "src" / "11_video_renderer.py"

    spec = importlib.util.spec_from_file_location(
        "existing_renderer",
        renderer,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "11_video_renderer.py yuklenemedi."
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def run_command(
    command: list[str],
    cwd: Path | None = None,
) -> subprocess.CompletedProcess:

    result = subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Komut basarisiz:\n"
            + " ".join(command)
            + "\n\nSTDERR:\n"
            + result.stderr[-4000:]
        )

    return result


def probe(path: Path) -> dict:

    result = run_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            (
                "format=duration:"
                "stream=codec_type,width,height,r_frame_rate"
            ),
            "-of",
            "json",
            str(path),
        ]
    )

    data = json.loads(result.stdout)

    streams = data.get(
        "streams",
        [],
    )

    video_streams = [
        s
        for s in streams
        if s.get("codec_type") == "video"
    ]

    audio_streams = [
        s
        for s in streams
        if s.get("codec_type") == "audio"
    ]

    if not video_streams:
        raise ValueError(
            f"Video akisi yok: {path}"
        )

    return {
        "duration": float(
            data["format"]["duration"]
        ),
        "video": video_streams[0],
        "has_audio": bool(
            audio_streams
        ),
    }


def timestamp(seconds: float) -> str:

    milliseconds = round(
        max(0.0, seconds) * 1000
    )

    hours, remainder = divmod(
        milliseconds,
        3_600_000,
    )

    minutes, remainder = divmod(
        remainder,
        60_000,
    )

    secs, ms = divmod(
        remainder,
        1000,
    )

    return (
        f"{hours:02}:"
        f"{minutes:02}:"
        f"{secs:02},"
        f"{ms:03}"
    )


def split_subtitle_words(
    words: list[str],
) -> list[list[str]]:

    chunks: list[list[str]] = []
    current: list[str] = []

    for word in words:

        candidate = " ".join(
            current + [word]
        )

        if current and (
            len(current) >= 6
            or len(candidate) > 38
        ):
            chunks.append(
                current
            )

            current = [word]

        else:
            current.append(
                word
            )

    if current:
        chunks.append(
            current
        )

    return chunks


def two_lines(
    chunk: list[str],
) -> str:

    full = " ".join(
        chunk
    )

    if len(full) <= 22 or len(chunk) == 1:
        return full

    best_split = min(
        range(1, len(chunk)),
        key=lambda i: (
            max(
                len(" ".join(chunk[:i])),
                len(" ".join(chunk[i:])),
            ),
            abs(
                len(" ".join(chunk[:i]))
                - len(" ".join(chunk[i:]))
            ),
        ),
    )

    return (
        " ".join(chunk[:best_split])
        + "\n"
        + " ".join(chunk[best_split:])
    )


def create_compact_srt(
    path: Path,
    narration: str,
    duration: float,
) -> int:

    words = narration.strip().split()

    if not words:
        raise ValueError(
            "Altyazi icin anlatim metni bos."
        )

    chunks = split_subtitle_words(
        words
    )

    total_words = len(
        words
    )

    elapsed_words = 0

    entries: list[str] = []

    for index, chunk in enumerate(
        chunks,
        start=1,
    ):

        start = (
            duration
            * elapsed_words
            / total_words
        )

        elapsed_words += len(
            chunk
        )

        end = (
            duration
            * elapsed_words
            / total_words
        )

        entries.append(
            f"{index}\n"
            f"{timestamp(start)} --> {timestamp(end)}\n"
            f"{two_lines(chunk)}\n"
        )

    path.write_text(
        "\n".join(entries),
        encoding="utf-8",
    )

    return len(
        chunks
    )


def make_pingpong_clip(
    source: Path,
    output: Path,
    needed_duration: float,
) -> dict:

    source_info = probe(
        source
    )

    source_duration = source_info[
        "duration"
    ]

    if source_duration <= 0.2:
        raise RuntimeError(
            f"Kaynak klip cok kisa: {source}"
        )

    #
    # Kaynagi:
    #
    # ileri -> geri
    #
    # seklinde tek bir ping-pong dongusune
    # donusturuyoruz.
    #
    # Ardindan bu donguyu gerekli sahne
    # suresine kadar tekrar ediyoruz.
    #
    # Bu, normal loop'taki sert sona->basa
    # atlamayi azaltir.
    #

    with tempfile.TemporaryDirectory(
        prefix="wan_pingpong_"
    ) as temp_string:

        temp = Path(
            temp_string
        )

        forward = (
            temp / "forward.mp4"
        )

        reverse = (
            temp / "reverse.mp4"
        )

        cycle = (
            temp / "cycle.mp4"
        )

        concat_file = (
            temp / "concat.txt"
        )

        common_filter = (
            "scale=720:1280:"
            "force_original_aspect_ratio=increase,"
            "crop=720:1280,"
            "fps=25,"
            "format=yuv420p"
        )

        run_command(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(source),
                "-an",
                "-vf",
                common_filter,
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                str(forward),
            ]
        )

        run_command(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(forward),
                "-an",
                "-vf",
                "reverse",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                str(reverse),
            ]
        )

        concat_file.write_text(
            "file 'forward.mp4'\n"
            "file 'reverse.mp4'\n",
            encoding="utf-8",
        )

        run_command(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                "concat.txt",
                "-c",
                "copy",
                "cycle.mp4",
            ],
            cwd=temp,
        )

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        run_command(
            [
                "ffmpeg",
                "-y",
                "-stream_loop",
                "-1",
                "-i",
                str(cycle),
                "-t",
                f"{needed_duration:.3f}",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                str(output),
            ]
        )

    output_info = probe(
        output
    )

    return {
        "source_duration": round(
            source_duration,
            3,
        ),
        "target_duration": round(
            needed_duration,
            3,
        ),
        "output_duration": round(
            output_info["duration"],
            3,
        ),
        "extension_mode": "ping_pong_repeat",
    }


DEFAULT_MAX_SLOWDOWN = 1.15
SCALE_FILTER = (
    "scale=720:1280:"
    "force_original_aspect_ratio=increase,"
    "crop=720:1280,"
    "fps=25,"
    "format=yuv420p"
)


def plan_extension(
    source_duration: float,
    needed_duration: float,
    max_slowdown: float = DEFAULT_MAX_SLOWDOWN,
    allow_loop_preview: bool = False,
) -> dict:
    """Decide how a clip fills its scene WITHOUT repeating frames.

    trim      : clip is long enough, use its first part.
    slowdown  : clip is slightly short, slow it by <= max_slowdown (no repeated content).
    ping_pong_repeat : only for an explicitly requested, upload-blocked preview.
    """
    if source_duration <= 0.2 or needed_duration <= 0:
        raise ValueError("Gecersiz klip veya sahne suresi.")
    ratio = needed_duration / source_duration
    if ratio <= 1.0:
        mode = "trim"
    elif ratio <= max_slowdown:
        mode = "slowdown"
    elif allow_loop_preview:
        mode = "ping_pong_repeat"
    else:
        mode = "too_short"
    return {"mode": mode, "loop_ratio": round(ratio, 3)}


def make_fitted_clip(source: Path, output: Path, needed_duration: float, plan: dict) -> dict:
    """Trim or mildly slow down one clip to the scene length (never loops)."""
    if plan["mode"] not in ("trim", "slowdown"):
        raise ValueError(f"make_fitted_clip desteklemiyor: {plan['mode']}")
    source_duration = probe(source)["duration"]
    vf = SCALE_FILTER
    if plan["mode"] == "slowdown":
        vf = f"setpts={plan['loop_ratio']:.4f}*PTS," + vf
    output.parent.mkdir(parents=True, exist_ok=True)
    run_command([
        "ffmpeg", "-y", "-i", str(source), "-an", "-vf", vf,
        "-t", f"{needed_duration:.3f}", "-c:v", "libx264", "-preset", "fast",
        "-crf", "20", "-pix_fmt", "yuv420p", str(output),
    ])
    output_duration = probe(output)["duration"]
    return {
        "source_duration": round(source_duration, 3),
        "target_duration": round(needed_duration, 3),
        "output_duration": round(output_duration, 3),
        "extension_mode": plan["mode"],
        "loop_ratio": plan["loop_ratio"],
    }


def file_sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def black_frame_analysis(
    video_path: Path,
) -> dict:

    #
    # FFmpeg blackdetect:
    # pix_th=0.10 -> pikselin siyah kabul edilme esigi
    # pic_th=0.98 -> karenin %98'i siyahsa siyah kare
    # d=0.10 -> en az 0.10 saniyelik siyah bolge
    #

    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(video_path),
            "-vf",
            (
                "blackdetect="
                "d=0.10:"
                "pix_th=0.10:"
                "pic_th=0.98"
            ),
            "-an",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )

    stderr = result.stderr or ""

    black_lines = [
        line.strip()
        for line in stderr.splitlines()
        if "black_start:" in line
    ]

    return {
        "detected": bool(
            black_lines
        ),
        "event_count": len(
            black_lines
        ),
        "events": black_lines,
    }


def assemble(allow_loop_preview: bool = False, max_slowdown: float = DEFAULT_MAX_SLOWDOWN,
             skip_scene_qa: bool = False, profile_name: str | None = None) -> dict:
    profile_name, profile = load_visual_profile(profile_name)

    if not shutil.which(
        "ffmpeg"
    ):
        raise RuntimeError(
            "ffmpeg PATH icinde bulunamadi."
        )

    if not shutil.which(
        "ffprobe"
    ):
        raise RuntimeError(
            "ffprobe PATH icinde bulunamadi."
        )

    if not DRAFT.exists():
        raise RuntimeError(
            f"Script draft bulunamadi: {DRAFT}"
        )

    draft = json.loads(
        DRAFT.read_text(
            encoding="utf-8-sig"
        )
    )

    scenes = draft.get(
        "scenes",
        [],
    )

    if not scenes:
        raise RuntimeError(
            "Script draft icinde sahne yok."
        )

    audio_first = bool(draft.get("audio_first"))
    plan = None
    if audio_first:
        fingerprint_mod = load_module("asset_fingerprint", "asset_fingerprint.py")
        if not PLAN.is_file():
            raise RuntimeError(f"Sahne plani yok: {PLAN}")
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        if plan.get("script_sha256") != fingerprint_mod.script_hash(draft):
            raise RuntimeError("Sahne plani mevcut senaryoya ait degil; prepare yeniden calistirilmali.")
        if (draft.get("production_gate") or {}).get("status") != "audio_passed":
            raise RuntimeError("Uretim kapisi (ses suresi/hizalama) gecilmemis; montaj engellendi.")
        scenes = plan["scenes"]

    videos = [
        CLIPS / f"scene_{i:02d}.mp4"
        for i in range(
            1,
            len(scenes) + 1,
        )
    ]

    missing = [
        str(path)
        for path in videos
        if not path.is_file()
    ]

    if missing:
        raise RuntimeError(
            "Eksik Wan MP4:\n"
            + "\n".join(missing)
        )

    hashes = [file_sha256(path) for path in videos]
    duplicates = sorted({str(videos[i].name) for i, h in enumerate(hashes) if hashes.count(h) > 1})
    if duplicates:
        raise RuntimeError(
            "Ayni klip birden fazla sahnede kullanilmis (tekrar eden sahne): " + ", ".join(duplicates)
        )

    scene_qa = load_module("scene_qa", "25_scene_qa.py")
    voice = load_module("voiceover", "26_voiceover.py")
    voice_cfg = voice.load_config()
    if audio_first:
        engines_mod = load_module("video_engines", "24_video_engines.py")
        engines_cfg = engines_mod.load_config()
        qa_engine = (json.loads(SCENE_QA_REPORT.read_text(encoding="utf-8")).get("engine")
                     if SCENE_QA_REPORT.is_file() else None) or engines_cfg["default_engine"]
        scene_qa_problems = scene_qa.gate(
            videos, SCENE_QA_REPORT,
            video_key=hashlib.sha256(PLAN.read_bytes()).hexdigest()[:16],
            fingerprints=scene_qa.expected_fingerprints(
                plan, engines_cfg, qa_engine, CLIPS.parent / "images", report_path=SCENE_QA_REPORT,
                video_key=hashlib.sha256(PLAN.read_bytes()).hexdigest()[:16]),
        )
        audio_mod = load_module("audio_first", "28_audio_first.py")
        stored_track = json.loads(VOICE_TRACK.read_text(encoding="utf-8")) if VOICE_TRACK.is_file() else {}
        track_problems = audio_mod.check_track(stored_track, draft, voice_cfg) if stored_track else ["ses izi yok"]
        if track_problems:
            raise RuntimeError("Olculmus ses izi kullanilamaz: " + "; ".join(track_problems))
    else:
        scene_qa_problems = scene_qa.gate(videos, SCENE_QA_REPORT)
    if scene_qa_problems and not skip_scene_qa:
        raise RuntimeError(
            "Sahne QA kapisi: once 25_scene_qa.py calistirin "
            "(--skip-scene-qa yalnizca yuklenemez onizleme icindir):\n" + "\n".join(scene_qa_problems)
        )

    DEST_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix="shorts_final_"
    ) as temp_string:

        temp = Path(
            temp_string
        )

        if audio_first:
            # Reuse the measured, gate-checked narration; scene spans come from the timed plan.
            shutil.copyfile(stored_track["wav"], temp / "narration.wav")
            shutil.copyfile(stored_track["srt"], temp / "captions.srt")
            track = {"duration": float(stored_track["duration_seconds"]), "srt": temp / "captions.srt",
                     "subtitle_count": stored_track["subtitle_count"], "tts": stored_track["tts"],
                     "timing": stored_track["timing"], "span_source": "measured_tts_whisper",
                     "spans": [(float(s["start_seconds"]), float(s["end_seconds"])) for s in scenes]}
            draft_for_overlays = dict(draft, scenes=[{"overlay_text": s.get("overlay_text")} for s in scenes])
        else:
            track = voice.build_voice_track(draft, temp, voice_cfg)
            draft_for_overlays = draft
        narration_duration = track["duration"]
        print("Seslendirme:", track["tts"]["engine_used"], round(narration_duration, 2), "sn;",
              "zamanlama:", track["timing"]["source"])
        scene_durations = [end - start for start, end in track["spans"]]
        if len(scene_durations) != len(videos):
            raise RuntimeError("Sahne sureleri ile klip sayisi uyusmuyor.")
        subtitle_count = track["subtitle_count"]
        shutil.copyfile(track["srt"], SRT_OUTPUT)
        overlays = voice.plan_overlays(draft_for_overlays, track["spans"], voice_cfg)
        overlay_chain = voice.overlay_filter(overlays, temp, voice_cfg)

        processed: list[Path] = []
        scene_report: list[dict] = []

        source_durations = [probe(path)["duration"] for path in videos]
        plans = [
            plan_extension(src, need, max_slowdown, allow_loop_preview)
            for src, need in zip(source_durations, scene_durations)
        ]
        too_short = [
            f"sahne {i}: klip {src:.2f} sn, gereken {need:.2f} sn"
            for i, (src, need, plan) in enumerate(zip(source_durations, scene_durations, plans), start=1)
            if plan["mode"] == "too_short"
        ]
        if too_short:
            raise RuntimeError(
                "Klipler sahne suresinden kisa; ileri-geri tekrar yayin icin yasak. "
                "Daha uzun klip uretin veya sahneleri bolun (--allow-loop-preview yalnizca "
                "yuklenemez onizleme icindir):\n" + "\n".join(too_short)
            )

        for index, (source, required_duration, plan) in enumerate(
            zip(videos, scene_durations, plans), start=1
        ):
            print(f"Sahne {index}: {required_duration:.2f} sn ({plan['mode']})...")
            output = temp / f"part_{index:02d}.mp4"
            if plan["mode"] == "ping_pong_repeat":
                info = make_pingpong_clip(source, output, required_duration)
                info["loop_ratio"] = plan["loop_ratio"]
            else:
                info = make_fitted_clip(source, output, required_duration, plan)
            info["scene_number"] = index
            info["source"] = str(source)
            info["source_sha256"] = hashes[index - 1]
            scene_report.append(info)
            processed.append(output)

        concat_file = (
            temp / "inputs.txt"
        )

        concat_file.write_text(
            "".join(
                f"file '{path.name}'\n"
                for path in processed
            ),
            encoding="utf-8",
        )

        joined = (
            temp / "joined.mp4"
        )

        run_command(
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
            cwd=temp,
        )

        caption_filter = caption_filter_for(profile.get("captions"))

        print(
            "Final video render ediliyor..."
        )

        run_command(
            [
                "ffmpeg",
                "-y",
                "-i",
                "joined.mp4",
                "-i",
                "narration.wav",
                "-vf",
                video_filter(profile, overlay_chain),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-t",
                f"{narration_duration:.3f}",
                "-movflags",
                "+faststart",
                str(DEST),
            ],
            cwd=temp,
        )

    final_info = probe(
        DEST
    )

    final_duration = final_info[
        "duration"
    ]

    video_stream = final_info[
        "video"
    ]

    has_audio = final_info[
        "has_audio"
    ]

    if not has_audio:
        raise RuntimeError(
            "Final QA: ses akisi bulunamadi."
        )

    if (
        video_stream.get("width") != 720
        or video_stream.get("height") != 1280
    ):
        raise RuntimeError(
            "Final QA: video 720x1280 degil."
        )

    if not (
        8 <= final_duration <= 180
    ):
        raise RuntimeError(
            "Final QA: video suresi gecersiz."
        )

    black_result = black_frame_analysis(
        DEST
    )

    preview_loop = any(s["extension_mode"] == "ping_pong_repeat" for s in scene_report)
    qa_failures = []
    if preview_loop:
        qa_failures.append("ping_pong_repeat kullanildi (onizleme)")
    if black_result["detected"]:
        qa_failures.append(f"siyah kare/bolge: {black_result['event_count']}")
    if abs(final_duration - narration_duration) > 0.5:
        qa_failures.append("video ve ses suresi uyusmuyor")
    hard_max = (draft.get("production_constraint") or {}).get("hard_max_seconds")
    if hard_max is not None and final_duration > float(hard_max):
        qa_failures.append(f"nihai MP4 suresi {final_duration:.3f} sn > uretim siniri {float(hard_max):g} sn (ffprobe)")
    if scene_qa_problems:
        qa_failures.append("sahne QA atlandi/gecmedi (onizleme): " + "; ".join(scene_qa_problems))
    warnings = []
    if track["tts"]["fallback_used"]:
        warnings.append(f"TTS yedegi kullanildi: {track['tts']['engine_used']} ({track['tts']['skipped']})")
    if track["timing"]["source"] != "whisper_aligned":
        warnings.append(f"Altyazi/sahne zamanlamasi oransal: {track['timing']['reason']}")

    report = {
        "schema_version": "2.0",
        "video": str(DEST),
        "video_sha256": file_sha256(DEST),
        "visual_mode": "video_clips",
        "preview_loop": preview_loop,
        "qa_passed": not qa_failures,
        "qa_failures": qa_failures,
        "qa_scope": "Automated technical checks only; aesthetic and factual review are not automated.",
        "duration_seconds": round(final_duration, 3),
        "hard_max_seconds": hard_max,
        "audio_first": audio_first,
        "narration_seconds": round(narration_duration, 2),
        "audio_present": has_audio,
        "resolution": "720x1280",
        "scene_count": len(videos),
        "subtitle_count": subtitle_count,
        "voice": {"tts": track["tts"], "timing": track["timing"], "scene_span_source": track["span_source"]},
        "overlays": [{k: v for k, v in o.items()} for o in overlays],
        "scene_qa_problems": scene_qa_problems,
        "warnings": warnings,
        "max_loop_ratio": max(s["loop_ratio"] for s in scene_report),
        "black_frame_analysis": black_result,
        "scenes": scene_report,
        "human_visual_approval": "REQUIRED",
        "fact_check_status": draft.get("fact_check_status", "NOT_VERIFIED"),
        "visual_profile": profile_name,
        "preview_only": PREVIEW_ONLY,
    }
    if profile.get("export_1080x1920"):
        report["export_1080x1920"] = export_1080(DEST, DEST.with_name(DEST.stem + "_1080x1920.mp4"))

    REPORT.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print(
        "=== FINAL VIDEO RAPORU ==="
    )

    print(
        "Video:",
        DEST,
    )

    print(
        "Sure:",
        round(
            final_duration,
            2,
        ),
        "sn",
    )

    print(
        "Cozunurluk: 720x1280"
    )

    print(
        "Ses: VAR"
    )

    print(
        "Altyazi parcasi:",
        subtitle_count,
    )

    if black_result["detected"]:

        print(
            "UYARI: Siyah kare/bolge tespit edildi."
        )

        print(
            "Olay sayisi:",
            black_result[
                "event_count"
            ],
        )

    else:

        print(
            "Siyah kare kontrolu: TEMIZ"
        )

    print(
        "Rapor:",
        REPORT,
    )

    print()
    print(
        "Final video manuel izleme onayi "
        "olmadan YouTube'a yuklenmemelidir."
    )

    return report


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Wan motion clips + narration + subtitles "
            "-> final vertical video"
        )
    )

    parser.add_argument(
        "--allow-loop-preview",
        action="store_true",
        help="Kisa klipleri ileri-geri tekrarlayan ONIZLEME uret; bu video yuklenemez.",
    )
    parser.add_argument("--max-slowdown", type=float, default=DEFAULT_MAX_SLOWDOWN)
    parser.add_argument(
        "--skip-scene-qa",
        action="store_true",
        help="Sahne QA kapisini atla; cikti qa_passed=false olur ve yuklenemez (onizleme).",
    )
    parser.add_argument("--profile", default=None, help="Gorsel profil (varsayilan: config/visual_profiles.json active)")
    parser.add_argument("--preview-dir", type=Path, default=None,
                        help="Onizleme: cikti bu klasore yazilir, uretim videosu/raporu degismez, yuklenemez.")
    args = parser.parse_args()
    if not 1.0 <= args.max_slowdown <= 1.5:
        parser.error("--max-slowdown 1.0 ile 1.5 arasinda olmali.")
    if args.preview_dir:
        target = args.preview_dir.resolve()
        if target == DEST_DIR.resolve():
            parser.error("--preview-dir uretim klasoru olamaz.")
        target.mkdir(parents=True, exist_ok=True)
        DEST, REPORT, SRT_OUTPUT = target / "preview.mp4", target / "preview_report.json", target / "preview_subtitles.srt"
        PREVIEW_ONLY = True

    result = assemble(args.allow_loop_preview, args.max_slowdown, args.skip_scene_qa, args.profile)
    if not result["qa_passed"]:
        print("HATA: otomatik QA basarisiz, yayin engellendi:", "; ".join(result["qa_failures"]))
        raise SystemExit(1)
