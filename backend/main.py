"""FastAPI backend server for SmartAgri AI — Plant Disease Detection & Climate-Smart Crop Advisor."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import db
from backend.classifier import PlantDiseaseClassifier
from backend.crop_engine import (
    SEASONS,
    SOIL_TYPES,
    evaluate_disease_risks,
    recommend_crops,
)
from backend.disease_db import get_disease_info, list_all_diseases, list_unique_crops
from backend.weather_service import fetch_weather, search_locations

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
SAMPLES_DIR = ROOT_DIR / "samples"

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB

classifier: PlantDiseaseClassifier | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global classifier
    db.init_db()
    classifier = PlantDiseaseClassifier()
    yield


app = FastAPI(
    title="SmartAgri AI",
    description=(
        "AI-Based Plant Disease Detection (Bacterial, Fungal, Oomycete, Viral) "
        "and Climate-Smart Crop & Seed Recommendation Platform"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CropRecommendRequest(BaseModel):
    temperature_c: float = Field(24.0, ge=-10.0, le=55.0)
    humidity_pct: float = Field(65.0, ge=0.0, le=100.0)
    monthly_rainfall_mm: float = Field(75.0, ge=0.0, le=1000.0)
    soil_ph: float = Field(6.5, ge=3.5, le=9.5)
    soil_type: str = Field("Loamy")
    season: str = Field("All-Year")
    irrigation: str = Field("Medium")
    top_n: int = Field(12, ge=1, le=25)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    clf_status = classifier.status() if classifier else {"loaded": False}
    return {
        "status": "ok",
        "model": clf_status,
        "disease_classes": len(list_all_diseases()),
        "soil_types": SOIL_TYPES,
        "seasons": SEASONS,
    }


@app.post("/api/predict")
async def predict_disease(
    file: UploadFile = File(...),
    include_heatmap: bool = Form(True),
    save_to_history: bool = Form(True),
    location_name: str | None = Form(None),
    temperature_c: float | None = Form(None),
    humidity_pct: float | None = Form(None),
) -> dict[str, Any]:
    if not classifier or not classifier.loaded:
        raise HTTPException(
            status_code=503,
            detail=(
                "AI model is not loaded yet. Run `scripts/setup_model.py` to download the "
                "pretrained PlantVillage ONNX weights."
            ),
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 15 MB upload limit.")

    try:
        result = classifier.predict(content, top_k=5, include_heatmap=include_heatmap)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process image: {exc}") from exc

    return _enrich_and_persist(
        result=result,
        filename=file.filename or "uploaded_leaf.jpg",
        save_to_history=save_to_history,
        location_name=location_name,
        temperature_c=temperature_c,
        humidity_pct=humidity_pct,
    )


@app.post("/api/predict/sample/{sample_file}")
async def predict_sample(
    sample_file: str,
    location_name: str | None = Query(None),
    temperature_c: float | None = Query(None),
    humidity_pct: float | None = Query(None),
) -> dict[str, Any]:
    if not classifier or not classifier.loaded:
        raise HTTPException(status_code=503, detail="AI model is not loaded.")

    safe_name = Path(sample_file).name
    sample_path = SAMPLES_DIR / safe_name
    if not sample_path.exists() or not sample_path.is_file():
        raise HTTPException(status_code=404, detail="Sample image not found.")

    content = sample_path.read_bytes()
    result = classifier.predict(content, top_k=5, include_heatmap=True)
    return _enrich_and_persist(
        result=result,
        filename=safe_name,
        save_to_history=True,
        location_name=location_name,
        temperature_c=temperature_c,
        humidity_pct=humidity_pct,
    )


def _enrich_and_persist(
    *,
    result: dict[str, Any],
    filename: str,
    save_to_history: bool,
    location_name: str | None,
    temperature_c: float | None,
    humidity_pct: float | None,
) -> dict[str, Any]:
    top_label = result["top_prediction"]["label"]
    disease_info = get_disease_info(top_label)

    # Enrich top-5 predictions with clean display names & pathogen categories
    enriched_top5 = []
    for pred in result["top_predictions"]:
        pinfo = get_disease_info(pred["label"])
        enriched_top5.append(
            {
                **pred,
                "crop_name": pinfo["crop_name"],
                "disease_name": pinfo["disease_name"],
                "pathogen_type": pinfo["pathogen_type"],
            }
        )

    # Check whether user's weather conditions actively amplify this detected disease
    weather_match = None
    fw = disease_info.get("favorable_weather")
    if fw and temperature_c is not None and humidity_pct is not None and not disease_info["is_healthy"]:
        in_temp = fw["temp_min"] <= temperature_c <= fw["temp_max"]
        in_hum = (
            humidity_pct <= fw["humidity_min"] + 20
            if fw["humidity_min"] <= 35
            else humidity_pct >= fw["humidity_min"]
        )
        weather_match = {
            "active_risk": bool(in_temp and in_hum),
            "temperature_c": temperature_c,
            "humidity_pct": humidity_pct,
            "note": fw["note"],
            "temp_window": f"{fw['temp_min']}–{fw['temp_max']}°C",
        }

    scan_record = None
    if save_to_history:
        scan_record = db.save_scan(
            filename=filename,
            label_key=disease_info["label_key"],
            crop_name=disease_info["crop_name"],
            disease_name=disease_info["disease_name"],
            pathogen_type=disease_info["pathogen_type"],
            severity=disease_info["severity"],
            confidence=result["top_prediction"]["probability"],
            is_healthy=disease_info["is_healthy"],
            top_predictions=enriched_top5,
            thumbnail_b64=result.get("thumbnail_b64"),
            location_name=location_name,
            temperature_c=temperature_c,
            humidity_pct=humidity_pct,
        )

    return {
        "scan_id": scan_record["id"] if scan_record else None,
        "created_at": scan_record["created_at"] if scan_record else None,
        "filename": filename,
        "confidence": result["top_prediction"]["probability"],
        "confidence_pct": result["top_prediction"]["confidence_pct"],
        "confidence_band": result["confidence_band"],
        "entropy_uncertainty": result["entropy_uncertainty"],
        "inference_ms": result["inference_ms"],
        "quality": result["quality"],
        "heatmap": result["heatmap"],
        "thumbnail_b64": result.get("thumbnail_b64"),
        "disease": disease_info,
        "top_predictions": enriched_top5,
        "weather_risk_context": weather_match,
        "model_info": result["model_info"],
    }


@app.get("/api/samples")
async def list_samples() -> dict[str, Any]:
    manifest_path = SAMPLES_DIR / "manifest.json"
    if not manifest_path.exists():
        return {"samples": []}
    try:
        items = json.loads(manifest_path.read_text(encoding="utf-8"))
        valid = [i for i in items if (SAMPLES_DIR / i["file"]).exists()]
        return {"samples": valid}
    except Exception:
        return {"samples": []}


@app.get("/api/diseases")
async def get_diseases(
    pathogen_type: str | None = Query(None),
    crop: str | None = Query(None),
    search: str | None = Query(None),
) -> dict[str, Any]:
    items = list_all_diseases(pathogen_type=pathogen_type, crop=crop, search=search)
    return {
        "count": len(items),
        "crops": list_unique_crops(),
        "diseases": items,
    }


@app.get("/api/diseases/{label_key}")
async def get_disease_detail(label_key: str) -> dict[str, Any]:
    return get_disease_info(label_key)


@app.get("/api/weather/search")
async def weather_search(q: str = Query(..., min_length=2)) -> dict[str, Any]:
    try:
        results = await search_locations(q)
        return {"results": results}
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Geocoding lookup failed: {exc}",
        ) from exc


@app.get("/api/weather")
async def weather_forecast(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    name: str | None = Query(None),
) -> dict[str, Any]:
    try:
        data = await fetch_weather(lat, lon, location_name=name)
        avg_t = data["summary_7d"]["avg_temp_c"]
        avg_h = data["summary_7d"]["avg_humidity_pct"]
        rain_7d = data["summary_7d"]["total_precip_mm"]
        data["disease_risk_alerts"] = evaluate_disease_risks(avg_t, avg_h, rain_7d)
        return data
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Live weather API unavailable: {exc}",
        ) from exc


@app.post("/api/recommend-crops")
async def crop_recommendations(payload: CropRecommendRequest) -> dict[str, Any]:
    return recommend_crops(
        temperature_c=payload.temperature_c,
        humidity_pct=payload.humidity_pct,
        monthly_rainfall_mm=payload.monthly_rainfall_mm,
        soil_ph=payload.soil_ph,
        soil_type=payload.soil_type,
        season=payload.season,
        irrigation=payload.irrigation,
        top_n=payload.top_n,
    )


@app.get("/api/history")
async def history_list(
    limit: int = Query(100, ge=1, le=500),
    pathogen_type: str | None = Query(None),
    search: str | None = Query(None),
) -> dict[str, Any]:
    scans = db.list_scans(limit=limit, pathogen_type=pathogen_type, search=search)
    return {"scans": scans, "analytics": db.get_analytics()}


@app.get("/api/history/{scan_id}")
async def history_detail(scan_id: int) -> dict[str, Any]:
    rec = db.get_scan(scan_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Scan record not found.")
    rec["disease"] = get_disease_info(rec["label_key"])
    return rec


@app.delete("/api/history/{scan_id}")
async def history_delete(scan_id: int) -> dict[str, Any]:
    ok = db.delete_scan(scan_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Scan record not found.")
    return {"deleted": True, "id": scan_id}


# Mount static directories
if SAMPLES_DIR.exists():
    app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
else:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"message": "SmartAgri AI API is running. Frontend missing."})
    return FileResponse(str(index_path))
