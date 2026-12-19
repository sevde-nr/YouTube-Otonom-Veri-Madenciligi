import argparse
import csv
import io
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception as e:
    print("Pillow gerekli. Kurmak için: python -m pip install Pillow")
    raise

try:
    import requests
except Exception:
    requests = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "outputs" / "visual_planning" / "scene_visual_plan.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "visual_assets"


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def wrap_text(text: str, width: int = 34) -> List[str]:
    words = text.split()
    lines = []
    current = []
    count = 0
    for w in words:
        extra = len(w) + (1 if current else 0)
        if count + extra <= width:
            current.append(w)
            count += extra
        else:
            lines.append(" ".join(current))
            current = [w]
            count = len(w)
    if current:
        lines.append(" ".join(current))
    return lines


def get_font(size: int):
    candidates = [
        "arial.ttf",
        "Arial.ttf",
        "DejaVuSans.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_placeholder(scene: Dict[str, Any], out_path: Path, width: int = 1080, height: int = 1920) -> None:
    img = Image.new("RGB", (width, height), (14, 18, 28))
    draw = ImageDraw.Draw(img)

    # Simple layered rectangles for a cleaner vertical card
    draw.rectangle((40, 40, width - 40, height - 40), outline=(80, 120, 255), width=3)
    draw.rounded_rectangle((70, 90, width - 70, 300), radius=24, fill=(25, 33, 52), outline=(100, 150, 255), width=2)
    draw.rounded_rectangle((70, 340, width - 70, height - 220), radius=24, fill=(20, 24, 36), outline=(70, 90, 130), width=2)
    draw.rounded_rectangle((70, height - 180, width - 70, height - 80), radius=20, fill=(28, 40, 64), outline=(100, 150, 255), width=2)

    title_font = get_font(54)
    meta_font = get_font(30)
    body_font = get_font(36)
    small_font = get_font(26)

    scene_no = scene.get("scene_number", scene.get("scene_id", scene.get("id", "?")))
    title = scene.get("title") or f"Scene {scene_no}"
    prompt = scene.get("visual_prompt") or scene.get("image_prompt") or "No visual prompt"
    motion = scene.get("camera_motion", "static")
    onscreen = scene.get("on_screen_text") or scene.get("subtitle") or ""
    duration = scene.get("duration_seconds", scene.get("duration", "?"))

    draw.text((110, 120), f"SCENE {scene_no}", font=meta_font, fill=(170, 200, 255))
    draw.text((110, 165), title, font=title_font, fill=(255, 255, 255))

    y = 380
    draw.text((110, y), "Visual prompt", font=meta_font, fill=(170, 200, 255))
    y += 55
    for line in wrap_text(prompt, 34):
        draw.text((110, y), line, font=body_font, fill=(235, 235, 240))
        y += 46
        if y > height - 420:
            break

    footer = f"Duration: {duration}s   |   Camera: {motion}"
    draw.text((110, height - 155), footer, font=body_font, fill=(255, 255, 255))

    if onscreen:
        draw.text((110, height - 265), "On-screen text", font=small_font, fill=(170, 200, 255))
        y2 = height - 230
        for line in wrap_text(onscreen, 44)[:2]:
            draw.text((110, y2), line, font=small_font, fill=(240, 240, 240))
            y2 += 32

    img.save(out_path)


def normalize_scenes(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    scenes = data.get("scenes") or data.get("scene_plan") or []
    normalized = []
    for idx, s in enumerate(scenes, start=1):
        normalized.append({
            "scene_number": s.get("scene_number", s.get("scene_id", idx)),
            "title": s.get("title") or s.get("scene_title") or f"Scene {idx}",
            "duration_seconds": round(float(s.get("duration_seconds", s.get("duration", 5))), 2),
            "visual_prompt": s.get("image_prompt_en") or s.get("visual_prompt") or s.get("image_prompt") or s.get("visual_description") or s.get("video_prompt") or "",
            "video_prompt": s.get("video_prompt_en") or s.get("video_prompt") or s.get("visual_prompt") or "",
            "negative_prompt": s.get("negative_prompt_en") or s.get("negative_prompt") or "low quality, blurry, distorted text, extra limbs, watermark",
            "camera_motion": s.get("camera_motion") or s.get("movement") or "slow zoom in",
            "on_screen_text": s.get("narration_segment") or s.get("on_screen_text") or s.get("subtitle") or s.get("caption") or "",
            "source_text": s.get("source_text") or s.get("narration") or "",
        })
    return normalized


def write_manifest_csv(records: List[Dict[str, Any]], path: Path) -> None:
    if not records:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def comfyui_generate(scene: Dict[str, Any], out_path: Path, server: str, workflow: Dict[str, Any] = None, timeout: int = 300) -> str:
    if requests is None:
        raise RuntimeError("requests gerekli. Kurmak için: python -m pip install requests")

    client_id = str(uuid.uuid4())

    if workflow is None:
        # Minimal default workflow is not trivial without a full ComfyUI graph.
        # Therefore require a user workflow for real generation.
        raise RuntimeError(
            "ComfyUI için workflow JSON gerekli. Bir workflow dosyası ver veya provider=placeholder kullan."
        )

    # Simple template replacement if placeholder keys exist in workflow JSON.
    workflow_text = json.dumps(workflow, ensure_ascii=False)
    workflow_text = workflow_text.replace("{{PROMPT}}", scene["visual_prompt"])
    workflow_text = workflow_text.replace("{{NEGATIVE_PROMPT}}", scene["negative_prompt"])
    workflow = json.loads(workflow_text)

    payload = {"prompt": workflow, "client_id": client_id}
    r = requests.post(f"{server.rstrip('/')}/prompt", json=payload, timeout=60)
    r.raise_for_status()
    prompt_id = r.json()["prompt_id"]

    start = time.time()
    history = None
    while time.time() - start < timeout:
        hr = requests.get(f"{server.rstrip('/')}/history/{prompt_id}", timeout=30)
        hr.raise_for_status()
        data = hr.json()
        if prompt_id in data:
            history = data[prompt_id]
            break
        time.sleep(2)

    if history is None:
        raise TimeoutError("ComfyUI üretimi zaman aşımına uğradı.")

    outputs = history.get("outputs", {})
    images = []
    for node_id, node_output in outputs.items():
        for img in node_output.get("images", []):
            images.append(img)

    if not images:
        raise RuntimeError("ComfyUI çıktı görseli bulunamadı.")

    img_meta = images[0]
    params = {
        "filename": img_meta["filename"],
        "subfolder": img_meta.get("subfolder", ""),
        "type": img_meta.get("type", "output"),
    }
    vr = requests.get(f"{server.rstrip('/')}/view", params=params, timeout=60)
    vr.raise_for_status()
    out_path.write_bytes(vr.content)
    return "generated"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=str(DEFAULT_INPUT), help="scene_visual_plan.json yolu")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT), help="çıktı klasörü")
    parser.add_argument("--provider", choices=["placeholder", "comfyui"], default="placeholder")
    parser.add_argument("--comfyui-server", type=str, default="http://127.0.0.1:8188")
    parser.add_argument("--workflow-json", type=str, default="", help="ComfyUI workflow JSON yolu")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    ensure_dir(output_dir / "images")

    if not input_path.exists():
        print(f"HATA: Girdi dosyası bulunamadı: {input_path}")
        sys.exit(1)

    data = load_json(input_path)
    topic = data.get("topic", "Unknown")
    target_duration = data.get("target_duration_seconds", data.get("target_duration", "?"))
    scenes = normalize_scenes(data)

    if not scenes:
        print("HATA: Sahne bulunamadı.")
        sys.exit(1)

    workflow = None
    if args.provider == "comfyui":
        wf = Path(args.workflow_json) if args.workflow_json else None
        if not wf or not wf.exists():
            print("HATA: ComfyUI provider için --workflow-json gerekli.")
            sys.exit(1)
        workflow = load_json(wf)

    manifest = []
    ok_count = 0
    for scene in scenes:
        scene_no = scene["scene_number"]
        file_name = f"scene_{int(scene_no):02d}.png"
        image_path = output_dir / "images" / file_name
        status = "planned"
        error = ""
        try:
            if args.provider == "placeholder":
                draw_placeholder(scene, image_path)
                status = "placeholder_generated"
            elif args.provider == "comfyui":
                status = comfyui_generate(scene, image_path, args.comfyui_server, workflow=workflow)
            ok_count += 1
        except Exception as e:
            error = str(e)
            status = "failed"

        manifest.append({
            "scene_number": scene_no,
            "title": scene["title"],
            "duration_seconds": scene["duration_seconds"],
            "camera_motion": scene["camera_motion"],
            "status": status,
            "image_path": str(image_path),
            "visual_prompt": scene["visual_prompt"],
            "negative_prompt": scene["negative_prompt"],
            "error": error,
        })

    manifest_json = {
        "topic": topic,
        "provider": args.provider,
        "target_duration_seconds": target_duration,
        "scene_count": len(scenes),
        "generated_count": ok_count,
        "items": manifest,
    }

    json_path = output_dir / "visual_asset_manifest.json"
    csv_path = output_dir / "visual_asset_manifest.csv"
    report_path = output_dir / "visual_asset_report.json"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(manifest_json, f, ensure_ascii=False, indent=2)

    write_manifest_csv(manifest, csv_path)

    report = {
        "topic": topic,
        "provider": args.provider,
        "scene_count": len(scenes),
        "generated_count": ok_count,
        "output_dir": str(output_dir),
        "images_dir": str(output_dir / "images"),
        "manifest_json": str(json_path),
        "manifest_csv": str(csv_path),
        "notes": [
            "placeholder provider gerçek AI görsel üretmez; sahne akışını test etmek için kart üretir.",
            "comfyui provider gerçek AI görsel üretebilir; bunun için çalışan bir ComfyUI sunucusu ve workflow JSON gerekir.",
        ],
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Konu: {topic}")
    print(f"Sahne: {len(scenes)}")
    print(f"Provider: {args.provider}")
    print(f"Uretilen varlik: {ok_count}")
    print(f"Cikti klasoru: {output_dir}")
    print(f"Manifest: {json_path}")
    if args.provider == "placeholder":
        print("Not: Bunlar placeholder kartlardir. Gercek AI gorsel icin ComfyUI entegrasyonu kullanilabilir.")


if __name__ == "__main__":
    main()
