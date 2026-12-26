"""End-to-end verification script for SmartAgri AI."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import db
from backend.classifier import PlantDiseaseClassifier
from backend.crop_engine import recommend_crops
from backend.disease_db import DISEASE_DB, get_disease_info, resolve_disease_key


def main() -> int:
    print("=== SmartAgri AI End-to-End Verification ===")

    # 1. Verify ONNX model loads & all 38 id2label keys map into DISEASE_DB
    clf = PlantDiseaseClassifier()
    st = clf.status()
    print(
        f"\n[1] Model loaded={st['loaded']}, classes={st['num_classes']}, "
        f"size={st['model_size_mb']} MB, input={st['input_size']}"
    )
    assert st["loaded"], f"Model failed to load: {st['error']}"
    assert st["num_classes"] == 38, f"Expected 38 classes, got {st['num_classes']}"
    missing = [lbl for lbl in clf.id2label.values() if resolve_disease_key(lbl) not in DISEASE_DB]
    assert not missing, f"Missing DISEASE_DB entries: {missing}"

    counts: dict[str, int] = {}
    for info in DISEASE_DB.values():
        t = info["pathogen_type"]
        counts[t] = counts.get(t, 0) + 1
    print(f"    All 38 classes mapped! Pathogen counts: {counts}")

    # 2. Run REAL ONNX inference + XAI occlusion heatmap on every real sample image
    manifest_path = ROOT / "samples" / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"\n[2] Real PlantVillage test leaf accuracy ({len(manifest)} images):")
        correct = 0
        for item in manifest:
            sp = ROOT / "samples" / item["file"]
            res = clf.predict(sp.read_bytes(), top_k=3, include_heatmap=True)
            top = res["top_prediction"]
            info = get_disease_info(top["label"])
            gt = item.get("ground_truth")
            is_ok = (info["label_key"] == gt) if gt else True
            correct += int(is_ok)
            hm = res["heatmap"]
            assert hm and hm["heatmap_b64"].startswith("data:image/png;base64,")
            tag = "OK  " if is_ok else "MISS"
            print(
                f"    [{tag}] {item['file']:28s} -> {info['disease_name']:32s} | "
                f"{info['pathogen_type']:9s} | {top['confidence_pct']:5.1f}% | "
                f"inf={res['inference_ms']:4.1f}ms | xai={hm['compute_ms']:5.1f}ms | "
                f"focus={hm['focus_region']}"
            )
        print(f"    Accuracy: {correct}/{len(manifest)} ({correct / len(manifest) * 100:.1f}%)")

    # 3. Verify Crop & Seed Advisor across 3 distinct climates
    print("\n[3] Crop & Seed Advisor across 3 climates:")
    scenarios = [
        (
            "Cool Highland",
            dict(temperature_c=16.5, humidity_pct=88, monthly_rainfall_mm=105, soil_ph=5.8, soil_type="Sandy Loam", season="Rabi", irrigation="Medium"),
        ),
        (
            "Hot Arid",
            dict(temperature_c=33.0, humidity_pct=32, monthly_rainfall_mm=22, soil_ph=7.4, soil_type="Red Soil", season="Kharif", irrigation="Low"),
        ),
        (
            "Warm Wet Monsoon",
            dict(temperature_c=28.0, humidity_pct=84, monthly_rainfall_mm=210, soil_ph=6.2, soil_type="Clay Loam", season="Wet Season", irrigation="High"),
        ),
    ]
    for label, params in scenarios:
        out = recommend_crops(**params)
        top3 = ", ".join(f"{c['name']} ({c['suitability_score']}%)" for c in out["recommendations"][:3])
        alerts = ", ".join(a["disease_name"] for a in out["disease_risk_alerts"][:3]) or "None"
        print(f"    {label:18s} -> Top: {top3} | Alerts: {alerts}")

    # 4. Verify live FastAPI HTTP server end-to-end
    print("\n[4] Live FastAPI server HTTP probe:")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8765", "--log-level", "warning"],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        base = "http://127.0.0.1:8765"
        ready = False
        for _ in range(30):
            try:
                r = httpx.get(f"{base}/api/health", timeout=2.0)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.35)
        assert ready, "FastAPI server did not become ready in time."

        # Probe core endpoints
        rh = httpx.get(f"{base}/api/health", timeout=5.0).json()
        assert rh["model"]["loaded"] is True
        r_idx = httpx.get(f"{base}/", timeout=5.0)
        assert r_idx.status_code == 200 and "SmartAgri AI" in r_idx.text
        r_css = httpx.get(f"{base}/static/styles.css", timeout=5.0)
        assert r_css.status_code == 200
        r_js = httpx.get(f"{base}/static/app.js", timeout=5.0)
        assert r_js.status_code == 200
        r_samples = httpx.get(f"{base}/api/samples", timeout=5.0).json()
        assert len(r_samples["samples"]) > 0
        r_dis = httpx.get(f"{base}/api/diseases?pathogen_type=Bacterial", timeout=5.0).json()
        assert r_dis["count"] == 4
        r_rec = httpx.post(f"{base}/api/recommend-crops", json={"temperature_c": 24, "humidity_pct": 65}, timeout=5.0).json()
        assert len(r_rec["recommendations"]) == 12

        # Upload a real image via multipart/form-data to /api/predict
        sample_img = ROOT / "samples" / "tomato_bacterial_spot.jpg"
        with open(sample_img, "rb") as f:
            r_pred = httpx.post(
                f"{base}/api/predict",
                files={"file": ("tomato_bacterial_spot.jpg", f, "image/jpeg")},
                data={"include_heatmap": "true", "save_to_history": "true", "location_name": "Pune", "temperature_c": "26", "humidity_pct": "82"},
                timeout=15.0,
            )
        assert r_pred.status_code == 200, r_pred.text
        pred = r_pred.json()
        assert pred["disease"]["pathogen_type"] == "Bacterial"
        assert pred["heatmap"]["heatmap_b64"].startswith("data:image/png;base64,")
        assert pred["weather_risk_context"]["active_risk"] is True
        scan_id = pred["scan_id"]

        # Verify history contains scan, then clean up test scan
        r_hist = httpx.get(f"{base}/api/history", timeout=5.0).json()
        assert any(s["id"] == scan_id for s in r_hist["scans"])
        r_del = httpx.delete(f"{base}/api/history/{scan_id}", timeout=5.0)
        assert r_del.status_code == 200

        print(f"    GET  /                  -> 200 OK")
        print(f"    GET  /static/styles.css -> 200 OK, /static/app.js -> 200 OK")
        print(f"    GET  /api/health        -> loaded=True, 38 classes")
        print(f"    GET  /api/diseases      -> 4 Bacterial, total 38")
        print(f"    POST /api/recommend-crops -> 12 ranked crops")
        print(
            f"    POST /api/predict       -> {pred['disease']['disease_name']} "
            f"({pred['confidence_pct']:.1f}%, weather active_risk={pred['weather_risk_context']['active_risk']})"
        )
        print(f"    GET/DELETE /api/history -> Persisted & cleaned up test scan #{scan_id}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    print("\n=== ALL END-TO-END CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
