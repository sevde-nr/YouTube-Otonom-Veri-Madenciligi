import importlib.util
import json
import time
from pathlib import Path

ROOT = Path.cwd()
TEST = ROOT / "experiments" / "wan_81frames"
SERVER = "http://127.0.0.1:8188"

spec = importlib.util.spec_from_file_location(
    "motion_batch",
    ROOT / "src" / "17_comfy_motion_batch.py"
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

workflow = module.load_json(TEST / "workflow.json")
module.validate_workflow(workflow)

plan = module.load_json(module.PLAN)
scene = plan["scenes"][0]

scene_number = int(
    scene.get("scene_id", scene.get("scene_number", 1))
)

image = module.IMAGES / f"scene_{scene_number:02d}.png"
output = TEST / f"scene_{scene_number:02d}_81frames.mp4"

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

print("=== WAN 81 KARE TESTI ===")
print("Kare:", workflow["50"]["inputs"]["length"])
print("FPS:", workflow["55"]["inputs"]["fps"])
print("Giris:", image)
print("Cikti:", output)

start = time.perf_counter()

result = module.run_scene(
    server=SERVER,
    template=workflow,
    image_path=image,
    output_path=output,
    positive_prompt=positive,
    negative_prompt=negative,
    scene_number=scene_number,
    timeout=7200,
)

result["generation_seconds"] = round(
    time.perf_counter() - start, 2
)

(TEST / "test_report.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print(json.dumps(result, indent=2))
print("TEST TAMAMLANDI")
