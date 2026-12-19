from __future__ import annotations

import argparse
import copy
import csv
import json
import re
import random
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from security_utils import require_local_url  # noqa: E402
from visual_quality import image_precheck  # noqa: E402
import hw_guard  # noqa: E402
from asset_fingerprint import (  # noqa: E402
    check_asset, image_fingerprint, script_hash, sha256_file, supersede, workflow_identity,
)


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PLAN = (
    ROOT / "outputs" / "visual_planning" / "scene_visual_plan.json"
)

# Workflow is passed explicitly (--workflow).

DEFAULT_OUTPUT = (
    ROOT / "outputs" / "visual_assets" / "images"
)

DEFAULT_SERVER = "http://127.0.0.1:8188"
DEFAULT_DRAFT = ROOT / "outputs" / "content_generation" / "video_script_draft.json"


def image_engine_defaults() -> dict[str, Any]:
    cfg = json.loads((ROOT / "config" / "video_engines.json").read_text(encoding="utf-8"))
    return cfg.get("image_engine", {})


# Composition-focused prompt recovery when the pre-check rejects an image (bounded, generic).
PRECHECK_RECOVERY = [
    " The main subject is large and close to the camera, filling at least half of the frame. "
    "Bright, well exposed scene with visible detail in the background; no large black empty areas.",
    " Tight framing: the main subject fills most of the frame. Vivid, well lit, colorful environment; "
    "avoid dark or empty backgrounds.",
]


# Cause-based recovery (2026-12-17, Fireflies s5/s7): appending "bright" to a prompt that still says "night" kept
# FLUX dark; a tiny subject stayed tiny. The prompt itself is rewritten according to the measured failure.
DARK_REWRITES = [
    (re.compile(r"\bpitch[- ]black\b", re.I), "softly lit"),
    (re.compile(r"\bblack (velvet )?background\b", re.I), "softly lit neutral background"),
    (re.compile(r"\b(at|in the) night\b", re.I), "at dusk"),
    (re.compile(r"\bnight(time)?\b", re.I), "dusk"),
    (re.compile(r"\bmidnight\b", re.I), "dusk"),
    (re.compile(r"\bfaint moonlight\b", re.I), "soft blue dusk light"),
    (re.compile(r"\bdark(ened)?\b", re.I), "dim"),
]
SHOT_PREFIX = re.compile(r"^(Extreme close-up of|Close-up of|Medium shot of|Wide cinematic shot of|High aerial view of|Macro shot of)\s+",
                         re.I)


def brighten(text: str) -> str:
    for pattern, repl in DARK_REWRITES:
        text = pattern.sub(repl, text)
    return text


def recovery_prompt(base: str, failures: list[str], level: int) -> str:
    """Prompt for retry `level` (1..) rewritten for the measured cause: dark -> no night/dark words and fill light;
    small subject -> extreme close-up / macro framing. Generic recovery text is still appended."""
    text = base
    joined = " ".join(failures).lower()
    if "karanlik" in joined or "duz/bos" in joined:
        text = brighten(text) + (" The subject is clearly lit by soft warm fill light; its body, shape and texture are "
                                 "plainly visible against a softly lit background.")
    if "kucuk" in joined:
        text = SHOT_PREFIX.sub("Extreme macro close-up of ", text, count=1)
        text += (" Only ONE main subject, very close to the lens, filling most of the frame; anything else is a soft "
                 "out-of-focus background.")
    return text + PRECHECK_RECOVERY[min(level, len(PRECHECK_RECOVERY)) - 1]


def load_quality_config() -> dict[str, Any]:
    path = ROOT / "config" / "scene_qa.json"
    return json.loads(path.read_text(encoding="utf-8")).get("image_precheck", {}) if path.is_file() else {}


def procedural_engines() -> set[str]:
    cfg = json.loads((ROOT / "config" / "video_engines.json").read_text(encoding="utf-8"))
    return {name for name, e in cfg.get("engines", {}).items() if e.get("type") == "procedural"}


def check_plan_matches_draft(plan: dict[str, Any], draft_path: Path) -> None:
    """A plan built for another script must never drive generation (stale scene files)."""
    draft = load_json(draft_path) if draft_path.is_file() else None
    if draft is None:
        if plan.get("audio_first"):
            raise SystemExit(f"Taslak bulunamadi: {draft_path}")
        return
    if (plan.get("audio_first") or draft.get("audio_first")) and plan.get("script_sha256") != script_hash(draft):
        raise SystemExit(
            "Sahne plani mevcut senaryoya ait degil (script hash uyusmuyor). "
            "Once `python auto_shorts.py prepare` calistirin."
        )


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def validate_api_workflow(workflow: dict[str, Any]) -> None:
    if not isinstance(workflow, dict):
        raise ValueError("Workflow JSON bir nesne olmali.")

    if "nodes" in workflow:
        raise ValueError(
            "Bu editor-format workflow. "
            "ComfyUI'den 'Disa Aktar (API)' ile kaydedilen JSON gerekli."
        )

    required_classes = {
        "UnetLoaderGGUF",
        "DualCLIPLoader",
        "CLIPTextEncodeFlux",
        "KSampler",
        "VAELoader",
        "VAEDecode",
        "SaveImage",
    }

    classes = {
        node.get("class_type")
        for node in workflow.values()
        if isinstance(node, dict)
    }

    missing = required_classes - classes

    if missing:
        raise ValueError(
            "FLUX workflow eksik node iceriyor: "
            + ", ".join(sorted(missing))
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


def prepare_workflow(
    template: dict[str, Any],
    prompt: str,
    scene_number: int,
    width: int,
    height: int,
) -> dict[str, Any]:

    workflow = copy.deepcopy(template)

    prompt_node_id = find_single_node(
        workflow,
        "CLIPTextEncodeFlux",
    )

    latent_node_id = find_single_node(
        workflow,
        "EmptySD3LatentImage",
    )

    sampler_node_id = find_single_node(
        workflow,
        "KSampler",
    )

    save_node_id = find_single_node(
        workflow,
        "SaveImage",
    )

    # FLUX iki metin encoder kullanir.
    # Ayni sahne promptunu CLIP-L ve T5XXL'e veriyoruz.
    workflow[prompt_node_id]["inputs"]["clip_l"] = prompt
    workflow[prompt_node_id]["inputs"]["t5xxl"] = prompt

    # Goruntu boyutu.
    workflow[latent_node_id]["inputs"]["width"] = width
    workflow[latent_node_id]["inputs"]["height"] = height
    workflow[latent_node_id]["inputs"]["batch_size"] = 1

    # Her sahnede farkli ama kaydedilebilir seed.
    workflow[sampler_node_id]["inputs"]["seed"] = random.randint(
        0,
        2**63 - 1,
    )

    # ComfyUI tarafinda sahneye ozel cikti adi.
    workflow[save_node_id]["inputs"][
        "filename_prefix"
    ] = f"AutoShorts_FLUX_scene_{scene_number:02d}"

    return workflow


def check_server(server: str) -> None:
    response = requests.get(
        f"{server}/system_stats",
        timeout=10,
    )
    response.raise_for_status()


def submit_prompt(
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

    data = response.json()

    if data.get("node_errors"):
        raise RuntimeError(
            "ComfyUI workflow dogrulama hatasi: "
            + repr(data["node_errors"])
        )

    prompt_id = data.get("prompt_id")

    if not prompt_id:
        raise RuntimeError(
            "ComfyUI prompt_id dondurmedi."
        )

    return prompt_id


def wait_for_image(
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

        history = response.json().get(prompt_id)

        if not history:
            time.sleep(2)
            continue

        status = history.get("status", {})

        if status.get("status_str") == "error":
            raise RuntimeError(
                "ComfyUI uretim hatasi: "
                + repr(status.get("messages", []))[:1500]
            )

        images: list[dict[str, Any]] = []

        for node_output in history.get(
            "outputs",
            {},
        ).values():

            for image in node_output.get(
                "images",
                [],
            ):
                images.append(image)

        if not images:
            raise RuntimeError(
                "ComfyUI tamamlandi fakat "
                "SaveImage ciktisi bulunamadi."
            )

        return images[-1]

    raise TimeoutError(
        f"ComfyUI goruntu uretimi zaman asimi: {prompt_id}"
    )


def download_image(
    server: str,
    image_info: dict[str, Any],
    output_path: Path,
) -> None:

    params = {
        "filename": image_info["filename"],
        "subfolder": image_info.get(
            "subfolder",
            "",
        ),
        "type": image_info.get(
            "type",
            "output",
        ),
    }

    response = requests.get(
        f"{server}/view",
        params=params,
        timeout=120,
    )

    response.raise_for_status()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_bytes(
        response.content
    )

    if output_path.stat().st_size < 5000:
        output_path.unlink(
            missing_ok=True
        )
        raise RuntimeError(
            "Olusan PNG beklenenden kucuk veya bos."
        )


def generate_scene(
    server: str,
    template: dict[str, Any],
    scene: dict[str, Any],
    output_path: Path,
    width: int,
    height: int,
    timeout: int,
) -> dict[str, Any]:

    scene_number = int(
        scene.get(
            "scene_id",
            scene.get(
                "scene_number",
                0,
            ),
        )
    )

    prompt = (
        scene.get("image_prompt_en")
        or scene.get("visual_prompt")
        or scene.get("visual_description")
        or ""
    ).strip()

    if not prompt:
        raise ValueError(
            f"Sahne {scene_number} icin image prompt yok."
        )

    workflow = prepare_workflow(
        template=template,
        prompt=prompt,
        scene_number=scene_number,
        width=width,
        height=height,
    )

    seed = workflow[find_single_node(workflow, "KSampler")]["inputs"]["seed"]
    started = time.time()
    prompt_id = submit_prompt(
        server,
        workflow,
    )

    print(
        f"Sahne {scene_number}: FLUX uretimi basladi "
        f"(prompt_id={prompt_id})"
    )

    image_info = wait_for_image(
        server,
        prompt_id,
        timeout,
    )

    download_image(
        server,
        image_info,
        output_path,
    )

    return {
        "scene_number": scene_number,
        "prompt_id": prompt_id,
        "prompt": prompt,
        "output": str(output_path),
        "bytes": output_path.stat().st_size,
        "status": "generated",
        "seed": seed,
        "generation_seconds": round(time.time() - started, 2),
    }


def write_manifest_csv(
    records: list[dict[str, Any]],
    path: Path,
) -> None:

    if not records:
        return

    fieldnames = [
        "scene_number",
        "status",
        "output",
        "bytes",
        "prompt_id",
        "prompt",
        "error",
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for record in records:
            writer.writerow(
                {
                    key: record.get(
                        key,
                        "",
                    )
                    for key in fieldnames
                }
            )


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "scene_visual_plan.json -> "
            "FLUX Schnell GGUF -> scene_XX.png"
        )
    )

    parser.add_argument(
        "--plan",
        type=Path,
        default=DEFAULT_PLAN,
    )

    parser.add_argument(
        "--workflow",
        type=Path,
        default=ROOT / image_engine_defaults().get("workflow", "workflows/flux_schnell_t2i.json"),
    )
    parser.add_argument(
        "--draft",
        type=Path,
        default=DEFAULT_DRAFT,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--server",
        default=DEFAULT_SERVER,
    )

    parser.add_argument(
        "--width",
        type=int,
        default=int(image_engine_defaults().get("width", 576)),
    )

    parser.add_argument(
        "--height",
        type=int,
        default=int(image_engine_defaults().get("height", 1024)),
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    parser.add_argument(
        "--precheck-retries",
        type=int,
        default=len(PRECHECK_RECOVERY),
        help="On kontrolden gecemeyen gorsel icin kompozisyon duzeltmeli en fazla yeniden uretim sayisi.",
    )

    parser.add_argument(
        "--scene",
        type=int,
        action="append",
        help="Yalniz bu sahne(ler)i uret (tek sahne denemesi icin).",
    )

    args = parser.parse_args()

    server = require_local_url(args.server, "ComfyUI")

    if not args.plan.exists():
        raise SystemExit(
            f"Sahne plani bulunamadi: {args.plan}"
        )

    if not args.workflow.exists():
        raise SystemExit(
            f"FLUX API workflow bulunamadi: {args.workflow}"
        )

    plan = load_json(args.plan)
    check_plan_matches_draft(plan, args.draft)
    wf_identity = workflow_identity(args.workflow)

    scenes = plan.get("scenes", [])

    if args.scene:
        scenes = [
            s for s in scenes
            if int(s.get("scene_id", s.get("scene_number", 0))) in args.scene
        ]

    if not scenes:
        raise SystemExit(
            "scene_visual_plan.json icinde sahne yok."
        )

    template = load_json(
        args.workflow
    )

    validate_api_workflow(
        template
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "ComfyUI baglantisi kontrol ediliyor..."
    )

    check_server(
        server
    )

    print(
        "ComfyUI hazir."
    )

    records: list[dict[str, Any]] = []
    procedural_set = procedural_engines()
    quality_cfg = load_quality_config()
    precheck_failed = 0
    fallback_planned = 0
    abort_rest = False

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

        output_path = (
            args.output_dir
            / f"scene_{scene_number:02d}.png"
        )

        if scene.get("engine") in procedural_set:
            print(f"Sahne {scene_number}: prosedurel motor; kaynak gorsel gerekmez (FLUX atlandi).")
            records.append({"scene_number": scene_number, "status": "procedural_no_image", "output": "",
                            "bytes": 0, "prompt_id": "", "prompt": "", "error": "",
                            "engine": scene.get("engine")})
            continue

        sidecar = output_path.with_suffix(".json")
        expected = image_fingerprint(plan, dict(scene, scene_id=scene_number), wf_identity,
                                     args.width, args.height)
        problems = check_asset(output_path, sidecar, expected)
        if output_path.exists() and not problems and not args.overwrite:
            print(
                f"Sahne {scene_number}: uyumlu mevcut PNG korunuyor (fingerprint eslesti) -> "
                f"{output_path}"
            )
            records.append(
                {
                    "scene_number": scene_number,
                    "status": "existing",
                    "output": str(output_path),
                    "bytes": output_path.stat().st_size,
                    "prompt_id": "",
                    "prompt": scene.get("image_prompt_en", ""),
                    "error": "",
                }
            )
            continue
        if abort_rest:
            # an earlier scene failed every pre-check attempt and has no alternative: the job cannot pass, so no
            # more GPU time is spent on this topic (the autopilot moves on to another topic)
            print(f"Sahne {scene_number}: atlandi (onceki sahne kurtarilamadi; GPU harcanmadi)")
            records.append({"scene_number": scene_number, "status": "skipped_after_unrecoverable", "output": "",
                            "bytes": 0, "prompt_id": "", "prompt": scene.get("image_prompt_en", ""), "error": ""})
            continue
        if output_path.exists() or sidecar.exists():
            reason = "--overwrite" if args.overwrite and not problems else "; ".join(problems)
            moved = supersede([output_path, sidecar], args.output_dir / "superseded",
                              f"sahne {scene_number}: {reason}")
            print(f"Sahne {scene_number}: eski/uyumsuz PNG arsive tasindi ({reason}) -> {moved[0]}")

        try:
            checks = []
            for level in range(max(0, args.precheck_retries) + 1):
                effective = dict(scene)
                if level:
                    effective["image_prompt_en"] = recovery_prompt(scene.get("image_prompt_en", ""),
                                                                   checks[-1]["failures"] if checks else [], level)
                hw_guard.wait_if_paused()  # thermal pause/emergency from the autopilot monitor (no-op otherwise)
                result = generate_scene(
                    server=server,
                    template=template,
                    scene=effective,
                    output_path=output_path,
                    width=args.width,
                    height=args.height,
                    timeout=args.timeout,
                )
                check = image_precheck(output_path, quality_cfg)
                checks.append({"level": level, "seed": result["seed"], "generation_seconds": result["generation_seconds"],
                               "metrics": check["metrics"], "failures": check["failures"]})
                if check["passed"]:
                    break
                print(f"Sahne {scene_number}: on kontrol basarisiz ({'; '.join(check['failures'])})")
                if level < args.precheck_retries:
                    supersede([output_path], args.output_dir / "superseded",
                              f"sahne {scene_number}: on kontrol: {'; '.join(check['failures'])}")

            result["error"] = ""
            result["generation_seconds_total"] = round(sum(c["generation_seconds"] for c in checks), 2)
            result["precheck_passed"] = check["passed"]
            if not check["passed"]:
                result["error"] = "on kontrol: " + "; ".join(check["failures"])
                if scene.get("fallback_procedural"):
                    # Curated scene-appropriate alternative exists: 25 renders it procedurally (same clip QA).
                    result["status"] = "precheck_failed_fallback_planned"
                    fallback_planned += 1
                else:
                    precheck_failed += 1
                    result["status"] = "precheck_failed"
                    abort_rest = bool(quality_cfg.get("fail_fast_unrecoverable", True))
            sidecar.write_text(
                json.dumps(
                    {
                        "fingerprint": expected,
                        "sha256": sha256_file(output_path),
                        "seed": result["seed"],
                        "prompt_id": result["prompt_id"],
                        "generation_seconds": result["generation_seconds"],
                        "effective_prompt": result["prompt"],
                        "precheck": checks,
                        "precheck_passed": check["passed"],
                        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            records.append(
                result
            )

            print(
                f"Sahne {scene_number}: {'TAMAM' if check['passed'] else ('ON KONTROL BASARISIZ -> alternatif prosedurel sahne planlandi (25)' if scene.get('fallback_procedural') else 'ON KONTROL BASARISIZ (insan incelemesi)')} -> {output_path}"
            )

        except Exception as exc:

            error = str(exc)

            records.append(
                {
                    "scene_number": scene_number,
                    "status": "failed",
                    "output": str(
                        output_path
                    ),
                    "bytes": 0,
                    "prompt_id": "",
                    "prompt": scene.get(
                        "image_prompt_en",
                        "",
                    ),
                    "error": error,
                }
            )

            print(
                f"Sahne {scene_number}: HATA -> {error}"
            )

            # Bir sahne bozuksa digerlerine gecmeyelim.
            # Otomasyon sessizce eksik veri uretmesin.
            break

    manifest_path = (
        args.output_dir.parent
        / "visual_asset_manifest.json"
    )

    csv_path = (
        args.output_dir.parent
        / "visual_asset_manifest.csv"
    )

    # Keep items of scenes not run now, but only when they belong to the same script.
    previous = load_json(manifest_path) if manifest_path.is_file() else {}
    run_records = list(records)  # counts below describe THIS run only (merged items are history)
    run_ids = {record["scene_number"] for record in records}
    if previous.get("script_sha256") == plan.get("script_sha256"):
        records = sorted(
            [item for item in previous.get("items", []) if item.get("scene_number") not in run_ids] + records,
            key=lambda item: item.get("scene_number", 0),
        )

    manifest = {
        "script_sha256": plan.get("script_sha256"),
        "models": wf_identity["models"],
        "workflow_sha256": wf_identity["workflow_sha256"],
        "generator": "FLUX.1 Schnell GGUF via ComfyUI",
        "workflow": str(
            args.workflow
        ),
        "plan": str(
            args.plan
        ),
        "width": args.width,
        "height": args.height,
        "scene_count": len(
            scenes
        ),
        "generated_count": sum(
            record.get("status") == "generated"
            for record in run_records
        ),
        "existing_count": sum(
            record.get("status") == "existing"
            for record in run_records
        ),
        "failed_count": sum(
            record.get("status") == "failed"
            for record in run_records
        ),
        "procedural_count": sum(
            record.get("status") == "procedural_no_image"
            for record in run_records
        ),
        "generation_seconds_measured": round(sum(
            float(record.get("generation_seconds_total") or record.get("generation_seconds") or 0)
            for record in run_records if record.get("status") == "generated"
        ), 2),
        "counts_scope": "this_run",
        "precheck_failed_count": precheck_failed,
        "skipped_after_unrecoverable_count": sum(
            record.get("status") == "skipped_after_unrecoverable" for record in run_records),
        "precheck_failed_fallback_planned_count": fallback_planned,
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

    write_manifest_csv(
        records,
        csv_path,
    )

    print()
    print("=== FLUX GORSEL URETIM RAPORU ===")
    print(
        f"Planlanan sahne: {len(scenes)}"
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
        f"Prosedurel (gorsel gerekmez): {manifest['procedural_count']} | "
        f"Olculen FLUX suresi (bu calisma): {manifest['generation_seconds_measured']} sn"
    )
    print(
        f"Gorseller: {args.output_dir}"
    )
    print(
        f"Manifest: {manifest_path}"
    )

    if fallback_planned:
        print(f"On kontrolden gecemeyen ama kuratorlu prosedurel alternatifi olan sahne: {fallback_planned} "
              "(25 bu sahneleri prosedurel uretir; klip QA esikleri ayni).")
    if precheck_failed:
        print(f"On kontrolden gecemeyen sahne: {precheck_failed} (LTX bu sahneler icin calistirilmaz).")
    if manifest["failed_count"] or precheck_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()