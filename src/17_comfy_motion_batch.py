"""Generate motion clips from existing scene images with Wan 2.1 I2V via ComfyUI.

Pipeline:
scene_XX.png
    -> upload to ComfyUI
    -> Wan 2.1 Image-to-Video
    -> SaveVideo
    -> scene_XX.mp4
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from security_utils import require_local_url  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]

IMAGES = ROOT / "outputs" / "visual_assets" / "images"

CLIPS = ROOT / "outputs" / "visual_assets" / "motion_clips"

PLAN = ROOT / "outputs" / "visual_planning" / "scene_visual_plan.json"

# Workflow is passed explicitly (--workflow); no video model is a hidden default.

DEFAULT_SERVER = "http://127.0.0.1:8188"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def validate_workflow(workflow: dict[str, Any]) -> None:

    if not isinstance(workflow, dict):
        raise ValueError("Workflow JSON bir nesne olmali.")

    if "nodes" in workflow:
        raise ValueError(
            "Editor-format workflow verildi. "
            "ComfyUI API-format JSON gerekli."
        )

    required_classes = {
        "LoadImage",
        "CLIPTextEncode",
        "WanImageToVideo",
        "KSampler",
        "VAEDecode",
        "CreateVideo",
        "SaveVideo",
        "UnetLoaderGGUF",
    }

    classes = {
        node.get("class_type")
        for node in workflow.values()
        if isinstance(node, dict)
    }

    missing = required_classes - classes

    if missing:
        raise ValueError(
            "Wan workflow eksik node iceriyor: "
            + ", ".join(sorted(missing))
        )

    clip_nodes = [
        node_id
        for node_id, node in workflow.items()
        if node.get("class_type") == "CLIPTextEncode"
    ]

    if len(clip_nodes) != 2:
        raise ValueError(
            "Wan workflow icinde tam 2 CLIPTextEncode "
            f"bekleniyor. Bulunan: {clip_nodes}"
        )


def find_single_node(
    workflow: dict[str, Any],
    class_type: str,
) -> str:

    matches = [
        node_id
        for node_id, node in workflow.items()
        if node.get("class_type") == class_type
    ]

    if len(matches) != 1:
        raise ValueError(
            f"{class_type} icin tam 1 node bekleniyor. "
            f"Bulunan: {matches}"
        )

    return matches[0]


def find_prompt_nodes(
    workflow: dict[str, Any],
) -> tuple[str, str]:

    positive_id = None
    negative_id = None

    for node_id, node in workflow.items():

        if node.get("class_type") != "CLIPTextEncode":
            continue

        title = (
            node.get("_meta", {})
            .get("title", "")
            .lower()
        )

        if "positive" in title:
            positive_id = node_id

        elif "negative" in title:
            negative_id = node_id

    # Export edilen mevcut Wan workflow'umuzda
    # node 6 positive, node 7 negative.
    if positive_id is None and "6" in workflow:
        if workflow["6"].get("class_type") == "CLIPTextEncode":
            positive_id = "6"

    if negative_id is None and "7" in workflow:
        if workflow["7"].get("class_type") == "CLIPTextEncode":
            negative_id = "7"

    if positive_id is None or negative_id is None:
        raise ValueError(
            "Pozitif ve negatif CLIPTextEncode node'lari "
            "belirlenemedi."
        )

    return positive_id, negative_id


def upload_image(
    server: str,
    image_path: Path,
) -> str:

    with image_path.open("rb") as f:

        response = requests.post(
            f"{server}/upload/image",
            files={
                "image": (
                    image_path.name,
                    f,
                    "image/png",
                )
            },
            data={
                "overwrite": "true",
                "type": "input",
            },
            timeout=120,
        )

    response.raise_for_status()

    data = response.json()

    uploaded_name = data.get("name")

    if not uploaded_name:
        raise RuntimeError(
            "ComfyUI yuklenen gorselin adini dondurmedi."
        )

    return uploaded_name


def prepare_workflow(
    template: dict[str, Any],
    uploaded_image: str,
    positive_prompt: str,
    negative_prompt: str,
    scene_number: int,
) -> dict[str, Any]:

    workflow = copy.deepcopy(template)

    load_image_id = find_single_node(
        workflow,
        "LoadImage",
    )

    sampler_id = find_single_node(
        workflow,
        "KSampler",
    )

    save_video_id = find_single_node(
        workflow,
        "SaveVideo",
    )

    positive_id, negative_id = find_prompt_nodes(
        workflow
    )

    workflow[load_image_id]["inputs"]["image"] = (
        uploaded_image
    )

    workflow[positive_id]["inputs"]["text"] = (
        positive_prompt
    )

    # Planimizda negatif prompt varsa onu kullaniyoruz.
    # Yoksa workflow'taki test edilmis Wan negatif promptu korunur.
    if negative_prompt.strip():
        workflow[negative_id]["inputs"]["text"] = (
            negative_prompt
        )

    # Her sahne farkli seed ile uretilsin.
    workflow[sampler_id]["inputs"]["seed"] = random.randint(
        0,
        2**63 - 1,
    )

    workflow[save_video_id]["inputs"][
        "filename_prefix"
    ] = f"video/AutoShorts_Wan_scene_{scene_number:02d}"

    return workflow


def submit_workflow(
    server: str,
    workflow: dict[str, Any],
) -> str:

    client_id = str(uuid.uuid4())

    response = requests.post(
        f"{server}/prompt",
        json={
            "prompt": workflow,
            "client_id": client_id,
        },
        timeout=60,
    )

    response.raise_for_status()

    result = response.json()

    node_errors = result.get("node_errors")

    if node_errors:
        raise RuntimeError(
            "ComfyUI workflow dogrulama hatasi: "
            + repr(node_errors)[:2000]
        )

    prompt_id = result.get("prompt_id")

    if not prompt_id:
        raise RuntimeError(
            "ComfyUI prompt_id dondurmedi."
        )

    return prompt_id


def find_video_output(
    history: dict[str, Any],
) -> dict[str, Any] | None:

    for node_output in history.get(
        "outputs",
        {},
    ).values():

        # Yeni ComfyUI SaveVideo ciktilari farkli
        # surumlerde bu alanlardan birinde bulunabilir.
        for key in (
            "videos",
            "files",
            "gifs",
            "images",
        ):

            items = node_output.get(key, [])

            if not isinstance(items, list):
                continue

            for item in items:

                if not isinstance(item, dict):
                    continue

                filename = str(
                    item.get("filename", "")
                )

                if filename.lower().endswith(
                    (
                        ".mp4",
                        ".webm",
                        ".mov",
                        ".mkv",
                    )
                ):
                    return item

    return None


def wait_for_video(
    server: str,
    prompt_id: str,
    timeout: int,
) -> dict[str, Any]:

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        response = requests.get(
            f"{server}/history/{prompt_id}",
            timeout=30,
        )

        response.raise_for_status()

        record = response.json().get(
            prompt_id
        )

        if not record:
            time.sleep(3)
            continue

        status = record.get(
            "status",
            {},
        )

        if status.get("status_str") == "error":

            messages = status.get(
                "messages",
                [],
            )

            raise RuntimeError(
                "ComfyUI Wan uretim hatasi: "
                + repr(messages)[:2000]
            )

        video = find_video_output(
            record
        )

        if video is not None:
            return video

        # History kaydi olustu ama video henuz yoksa
        # hemen hata vermiyoruz. Wan agir model.
        time.sleep(3)

    raise TimeoutError(
        "Wan video uretimi zaman asimina ugradi: "
        + prompt_id
    )


def download_video(
    server: str,
    video_info: dict[str, Any],
    output_path: Path,
) -> None:

    filename = video_info.get(
        "filename"
    )

    if not filename:
        raise RuntimeError(
            "ComfyUI video filename bilgisi eksik."
        )

    params = {
        "filename": filename,
        "subfolder": video_info.get(
            "subfolder",
            "",
        ),
        "type": video_info.get(
            "type",
            "output",
        ),
    }

    response = requests.get(
        f"{server}/view",
        params=params,
        timeout=300,
    )

    response.raise_for_status()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_bytes(
        response.content
    )

    if output_path.stat().st_size < 8000:

        output_path.unlink(
            missing_ok=True
        )

        raise RuntimeError(
            "Indirilen video beklenenden kucuk veya bos."
        )


def run_scene(
    server: str,
    template: dict[str, Any],
    image_path: Path,
    output_path: Path,
    positive_prompt: str,
    negative_prompt: str,
    scene_number: int,
    timeout: int,
) -> dict[str, Any]:

    uploaded_image = upload_image(
        server,
        image_path,
    )

    workflow = prepare_workflow(
        template=template,
        uploaded_image=uploaded_image,
        positive_prompt=positive_prompt,
        negative_prompt=negative_prompt,
        scene_number=scene_number,
    )

    prompt_id = submit_workflow(
        server,
        workflow,
    )

    print(
        f"Sahne {scene_number}: Wan uretimi basladi "
        f"(prompt_id={prompt_id})"
    )

    video_info = wait_for_video(
        server,
        prompt_id,
        timeout,
    )

    download_video(
        server,
        video_info,
        output_path,
    )

    return {
        "scene_number": scene_number,
        "prompt_id": prompt_id,
        "input_image": str(image_path),
        "output_video": str(output_path),
        "bytes": output_path.stat().st_size,
        "status": "generated",
    }


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Existing FLUX scene images -> "
            "Wan 2.1 I2V -> motion clips"
        )
    )

    parser.add_argument(
        "--workflow",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--server",
        default=DEFAULT_SERVER,
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=1800,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Sadece ilk N sahneyi uret.",
    )

    args = parser.parse_args()

    server = require_local_url(args.server, "ComfyUI")

    if not PLAN.exists():
        raise SystemExit(
            f"Sahne plani bulunamadi: {PLAN}"
        )

    if not args.workflow.exists():
        raise SystemExit(
            f"Wan workflow bulunamadi: {args.workflow}"
        )

    template = load_json(
        args.workflow
    )

    validate_workflow(
        template
    )

    plan = load_json(
        PLAN
    )

    scenes = plan.get(
        "scenes",
        [],
    )

    if not scenes:
        raise SystemExit(
            "Sahne plani bos."
        )

    if args.limit is not None:
        scenes = scenes[:args.limit]

    CLIPS.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "ComfyUI baglantisi kontrol ediliyor..."
    )

    requests.get(
        f"{server}/system_stats",
        timeout=10,
    ).raise_for_status()

    print(
        "ComfyUI hazir."
    )

    records: list[dict[str, Any]] = []

    for index, scene in enumerate(
        scenes,
        start=1,
    ):

        scene_number = int(
            scene.get(
                "scene_id",
                scene.get(
                    "scene_number",
                    index,
                ),
            )
        )

        image_path = (
            IMAGES
            / f"scene_{scene_number:02d}.png"
        )

        output_path = (
            CLIPS
            / f"scene_{scene_number:02d}.mp4"
        )

        if not image_path.exists():
            raise SystemExit(
                "Eksik FLUX giris gorseli: "
                + str(image_path)
            )

        if (
            output_path.exists()
            and not args.overwrite
        ):

            print(
                f"Sahne {scene_number}: mevcut video korunuyor."
            )

            records.append(
                {
                    "scene_number": scene_number,
                    "status": "existing",
                    "input_image": str(
                        image_path
                    ),
                    "output_video": str(
                        output_path
                    ),
                    "bytes": output_path.stat().st_size,
                    "prompt_id": "",
                }
            )

            continue

        positive_prompt = (
            scene.get("video_prompt_en")
            or scene.get("image_prompt_en")
            or ""
        ).strip()

        negative_prompt = (
            scene.get("negative_prompt_en")
            or ""
        ).strip()

        if not positive_prompt:
            raise SystemExit(
                f"Sahne {scene_number}: video prompt yok."
            )

        try:

            info = run_scene(
                server=server,
                template=template,
                image_path=image_path,
                output_path=output_path,
                positive_prompt=positive_prompt,
                negative_prompt=negative_prompt,
                scene_number=scene_number,
                timeout=args.timeout,
            )

            records.append(
                info
            )

            print(
                f"Sahne {scene_number}: TAMAM -> {output_path}"
            )

        except Exception as exc:

            error = str(exc)

            records.append(
                {
                    "scene_number": scene_number,
                    "status": "failed",
                    "input_image": str(
                        image_path
                    ),
                    "output_video": str(
                        output_path
                    ),
                    "bytes": 0,
                    "prompt_id": "",
                    "error": error,
                }
            )

            print(
                f"Sahne {scene_number}: HATA -> {error}"
            )

            break

    manifest_path = (
        CLIPS
        / "wan_motion_manifest.json"
    )

    manifest = {
        "generator": "Wan 2.1 I2V 14B GGUF via ComfyUI",
        "workflow": str(
            args.workflow
        ),
        "scene_count": len(
            scenes
        ),
        "generated_count": sum(
            r.get("status") == "generated"
            for r in records
        ),
        "existing_count": sum(
            r.get("status") == "existing"
            for r in records
        ),
        "failed_count": sum(
            r.get("status") == "failed"
            for r in records
        ),
        "items": records,
    }

    manifest_path.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    review_file = (
        CLIPS
        / "REVIEW_REQUIRED.txt"
    )

    review_file.write_text(
        (
            "Wan video uretimi tamamlandi.\n"
            "Final montajdan once tum sahneler hareket, "
            "geometri, bozulma ve siyah kare acisindan "
            "kontrol edilmelidir.\n"
        ),
        encoding="utf-8",
    )

    print()
    print("=== WAN VIDEO URETIM RAPORU ===")
    print(
        f"Islenen sahne: {len(scenes)}"
    )
    print(
        f"Yeni uretilen: {manifest['generated_count']}"
    )
    print(
        f"Mevcut korunan: {manifest['existing_count']}"
    )
    print(
        f"Basarisiz: {manifest['failed_count']}"
    )
    print(
        f"Klip klasoru: {CLIPS}"
    )
    print(
        f"Manifest: {manifest_path}"
    )

    if manifest["failed_count"]:
        sys.exit(1)


if __name__ == "__main__":
    main()