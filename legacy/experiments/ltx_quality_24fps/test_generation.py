import importlib.util
import json
import time
from pathlib import Path

ROOT = Path.cwd()
TEST = ROOT / "experiments" / "ltx_quality_24fps"
SERVER = "http://127.0.0.1:8188"

spec = importlib.util.spec_from_file_location(
    "motion_batch",
    ROOT / "src" / "17_comfy_motion_batch.py"
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

workflow = module.load_json(TEST / "workflow.json")

plan = module.load_json(module.PLAN)
scene = plan["scenes"][0]

scene_number = int(
    scene.get("scene_id", scene.get("scene_number", 1))
)

image = module.IMAGES / f"scene_{scene_number:02d}.png"
output = TEST / f"scene_{scene_number:02d}_121frames.mp4"

positive = (
    scene.get("video_prompt_en")
    or scene.get("image_prompt_en")
    or ""
).strip()

negative = (scene.get("negative_prompt_en") or "").strip()

if not positive:
    raise RuntimeError("Video prompt bulunamadi.")

if not image.exists():
    raise FileNotFoundError(image)

print("=== LTX DIKEY 121 KARE TESTI ===", flush=True)
print("Model: LTX 2B Distilled", flush=True)
print("Cozunurluk: 576x1024", flush=True)
print("Kare: 121", flush=True)
print("FPS: 24", flush=True)
print("Steps: 8", flush=True)
print("Giris:", image, flush=True)
print("Cikti:", output, flush=True)

start = time.perf_counter()

report = {
    "model": "LTX-Video 2B 0.9.6 Distilled",
    "width": 576,
    "height": 1024,
    "frames": 121,
    "fps": 24,
    "steps": 8,
    "cfg": 1.0,
    "seed": 42,
    "status": "running",
    "positive_prompt": positive,
    "negative_prompt": negative
}

try:
    print("1/4 Gorsel yukleniyor...", flush=True)

    uploaded_image = module.upload_image(
        server=SERVER,
        image_path=image
    )

    workflow["5"]["inputs"]["image"] = uploaded_image
    workflow["3"]["inputs"]["text"] = positive
    workflow["4"]["inputs"]["text"] = negative

    print("2/4 Workflow gonderiliyor...", flush=True)

    prompt_id = module.submit_workflow(
        server=SERVER,
        workflow=workflow
    )

    report["prompt_id"] = prompt_id

    print("Prompt ID:", prompt_id, flush=True)
    print("3/4 Video uretiliyor...", flush=True)

    video_info = module.wait_for_video(
        server=SERVER,
        prompt_id=prompt_id,
        timeout=7200
    )

    print("4/4 Video indiriliyor...", flush=True)

    module.download_video(
        server=SERVER,
        video_info=video_info,
        output_path=output
    )

    report["status"] = "success"
    report["output"] = str(output)
    report["file_size_bytes"] = output.stat().st_size

except Exception as exc:
    report["status"] = "failed"
    report["error"] = str(exc)
    raise

finally:
    report["generation_seconds"] = round(
        time.perf_counter() - start, 2
    )

    (TEST / "test_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=2), flush=True)

print("TEST TAMAMLANDI", flush=True)
