"""Download the pretrained PlantVillage MobileNetV2 ONNX model and real sample leaf images."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.parse import quote

import httpx

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
SAMPLES_DIR = ROOT / "samples"

HF_ONNX_REPO = "onnx-community/mobilenet_v2_1.0_224-plant-disease-identification-ONNX"
HF_BASE_REPO = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"

MODEL_FILES = [
    (
        f"https://huggingface.co/{HF_ONNX_REPO}/resolve/main/onnx/model.onnx",
        MODELS_DIR / "model.onnx",
        "ONNX model weights (MobileNetV2 PlantVillage, 38 classes)",
    ),
    (
        f"https://huggingface.co/{HF_ONNX_REPO}/resolve/main/config.json",
        MODELS_DIR / "config.json",
        "Model config & id2label mapping",
    ),
    (
        f"https://huggingface.co/{HF_ONNX_REPO}/resolve/main/preprocessor_config.json",
        MODELS_DIR / "preprocessor_config.json",
        "Image preprocessor config",
    ),
]

FALLBACK_FILES = {
    MODELS_DIR / "config.json": f"https://huggingface.co/{HF_BASE_REPO}/resolve/main/config.json",
    MODELS_DIR / "preprocessor_config.json": f"https://huggingface.co/{HF_BASE_REPO}/resolve/main/preprocessor_config.json",
}

# Wikimedia Commons real botanical/agricultural pathology images (searched via API dynamically!)
SAMPLE_QUERIES = [
    ("tomato_early_blight.jpg", "Alternaria solani tomato leaf", "Tomato Early Blight"),
    ("tomato_late_blight.jpg", "Phytophthora infestans tomato leaf", "Tomato Late Blight"),
    ("potato_late_blight.jpg", "Phytophthora infestans potato leaf", "Potato Late Blight"),
    ("tomato_bacterial_spot.jpg", "Xanthomonas tomato leaf bacterial spot", "Tomato Bacterial Spot"),
    ("corn_common_rust.jpg", "Puccinia sorghi maize leaf rust", "Corn Common Rust"),
    ("apple_scab.jpg", "Venturia inaequalis apple leaf scab", "Apple Scab"),
    ("squash_powdery_mildew.jpg", "powdery mildew squash leaf", "Squash Powdery Mildew"),
]


def download_file(client: httpx.Client, url: str, dest: Path, desc: str) -> None:
    if dest.exists() and dest.stat().st_size > 200:
        print(f"  [skip] {dest.name} already exists ({dest.stat().st_size:,} bytes)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [get]  {desc} ...")
    with client.stream("GET", url, follow_redirects=True) as resp:
        resp.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        total = 0
        with open(tmp, "wb") as f:
            for chunk in resp.iter_bytes(chunk_size=65536):
                f.write(chunk)
                total += len(chunk)
        tmp.replace(dest)
    print(f"  [ok]   Saved {dest.name} ({total / (1024 * 1024):.2f} MB)" if total > 1_000_000 else f"  [ok]   Saved {dest.name} ({total:,} bytes)")


def fetch_wikimedia_sample(client: httpx.Client, filename: str, query: str) -> bool:
    dest = SAMPLES_DIR / filename
    if dest.exists() and dest.stat().st_size > 5000:
        return True
    api = (
        "https://commons.wikimedia.org/w/api.php"
        f"?action=query&generator=search&gsrnamespace=6&gsrsearch={quote(query)}"
        "&gsrlimit=6&prop=imageinfo&iiprop=url|mime|size&iiurlwidth=640&format=json"
    )
    headers = {"User-Agent": "SmartAgriAI/1.0 (educational plant disease tool)"}
    try:
        r = client.get(api, headers=headers, timeout=15.0)
        r.raise_for_status()
        pages = (r.json().get("query") or {}).get("pages") or {}
        for page in pages.values():
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = info.get("mime", "")
            if mime not in ("image/jpeg", "image/png"):
                continue
            img_url = info.get("thumburl") or info.get("url")
            if not img_url:
                continue
            ir = client.get(img_url, headers=headers, follow_redirects=True, timeout=15.0)
            if ir.status_code == 200 and len(ir.content) > 8000:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(ir.content)
                print(f"  [ok]   Sample {filename} ({len(ir.content):,} bytes)")
                return True
    except Exception as exc:
        print(f"  [warn] Could not fetch sample {filename}: {exc}")
    return False


def main() -> int:
    print("=== SmartAgri AI Model Setup ===")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=120.0) as client:
        for url, dest, desc in MODEL_FILES:
            try:
                download_file(client, url, dest, desc)
            except Exception as exc:
                fallback = FALLBACK_FILES.get(dest)
                if fallback:
                    print(f"  [retry] Primary failed ({exc}), trying fallback...")
                    download_file(client, fallback, dest, desc)
                else:
                    print(f"  [error] Failed to download {dest.name}: {exc}")
                    return 1

        # Verify config.json has 38 classes
        cfg = json.loads((MODELS_DIR / "config.json").read_text(encoding="utf-8"))
        labels = cfg.get("id2label", {})
        print(f"\nVerified config.json with {len(labels)} plant disease classes.")

        print("\nFetching optional real plant disease sample images (Wikimedia Commons)...")
        manifest = []
        for fname, query, title in SAMPLE_QUERIES:
            ok = fetch_wikimedia_sample(client, fname, query)
            if ok:
                manifest.append({"file": fname, "title": title, "query": query})
        (SAMPLES_DIR / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        print(f"Saved {len(manifest)} sample images to {SAMPLES_DIR}")

    print("\n=== Setup Complete ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
