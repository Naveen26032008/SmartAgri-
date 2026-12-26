"""Fetch 8 real PlantVillage test leaf images (bacterial, fungal, oomycete, viral, healthy) from Hugging Face."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "samples"

DATASET = "GVJahnavi/PlantVillage_dataset"

WANTED = [
    ("Tomato___Bacterial_spot", "tomato_bacterial_spot.jpg", "Tomato Bacterial Spot"),
    ("Pepper,_bell___Bacterial_spot", "pepper_bacterial_spot.jpg", "Pepper Bacterial Spot"),
    ("Tomato___Early_blight", "tomato_early_blight.jpg", "Tomato Early Blight"),
    ("Tomato___Late_blight", "tomato_late_blight.jpg", "Tomato Late Blight"),
    ("Potato___Late_blight", "potato_late_blight.jpg", "Potato Late Blight"),
    ("Apple___Apple_scab", "apple_scab.jpg", "Apple Scab"),
    ("Squash___Powdery_mildew", "squash_powdery_mildew.jpg", "Squash Powdery Mildew"),
    ("Corn_(maize)___Common_rust_", "corn_common_rust.jpg", "Corn Common Rust"),
    ("Tomato___Yellow_Leaf_Curl_Virus", "tomato_yellow_leaf_curl.jpg", "Tomato Leaf Curl Virus"),
    ("Tomato___healthy", "tomato_healthy.jpg", "Healthy Tomato Leaf"),
]


def main() -> int:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=25.0, follow_redirects=True) as client:
        info_resp = client.get(
            "https://datasets-server.huggingface.co/info",
            params={"dataset": DATASET, "config": "default"},
        )
        info_resp.raise_for_status()
        features = info_resp.json()["dataset_info"]["features"]
        label_names: list[str] = features["label"]["names"]
        print(f"Found {len(label_names)} classes in {DATASET}")

        manifest = []
        for cls_name, fname, title in WANTED:
            if cls_name not in label_names:
                print(f"  [skip] Class {cls_name} not in dataset")
                continue
            idx = label_names.index(cls_name)
            fr = client.get(
                "https://datasets-server.huggingface.co/filter",
                params={
                    "dataset": DATASET,
                    "config": "default",
                    "split": "test",
                    "where": f'"label"={idx}',
                    "offset": 1,
                    "length": 1,
                },
            )
            if fr.status_code != 200:
                print(f"  [warn] Filter failed for {cls_name}: {fr.status_code} {fr.text[:120]}")
                continue
            rows = fr.json().get("rows", [])
            if not rows:
                print(f"  [warn] No rows for {cls_name}")
                continue
            src = rows[0]["row"]["image"]["src"]
            ir = client.get(src)
            if ir.status_code == 200 and len(ir.content) > 2000:
                dest = SAMPLES_DIR / fname
                dest.write_bytes(ir.content)
                manifest.append(
                    {
                        "file": fname,
                        "title": title,
                        "ground_truth": cls_name,
                        "source": DATASET,
                    }
                )
                print(f"  [ok] {fname:32s} ({len(ir.content):,} bytes)")
            else:
                print(f"  [warn] Image failed for {fname}: {ir.status_code}")

        (SAMPLES_DIR / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        print(f"\nSaved {len(manifest)} verified real plant pathology samples to {SAMPLES_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
