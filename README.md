# SmartAgri AI — Plant Disease Detection & Climate-Smart Crop Advisor

An AI-powered plant pathology and agronomy web platform that detects **real bacterial, fungal, oomycete, viral, and pest/mite diseases** from uploaded leaf photos, explains its predictions visually with **occlusion-sensitivity attention heatmaps**, and recommends **suitable crops and disease-resistant seed varieties** using live weather data and climate-soil modeling.

---

## Key Features

- **Real Deep Learning Inference (Local, Offline-Ready)**
  - Runs the pretrained **`onnx-community/mobilenet_v2_1.0_224-plant-disease-identification-ONNX`** neural network (fine-tuned on the 38-class PlantVillage dataset, ~95.4% test accuracy) directly on CPU via **ONNX Runtime**.
  - Zero GPU drivers, zero cloud API fees, ~25–60 ms inference latency per image.
- **Explainable AI (XAI) Lesion Attribution**
  - Computes a real batched **6×6 occlusion-sensitivity saliency heatmap** showing which regions of the leaf caused the model's prediction.
  - Interactive `Overlay` / `Original` / `Heatmap` toggle with opacity slider.
- **Image Quality & Uncertainty Guardrails**
  - Checks resolution, brightness, sharpness, and botanical foliage coloration.
  - Computes Shannon-entropy uncertainty and flags low-confidence predictions clearly alongside Top-5 differential diagnoses.
- **Complete 38-Class Pathology Monograph Database**
  - Covers every bacterial, fungal, oomycete (water mold), viral, pest/mite, and healthy class emitted by the model.
  - Displays: **Disease Name**, **Causal Pathogen (Scientific Name)**, **Pathogen Type & Severity**, **Causes**, **Symptoms**, **Prevention Methods**, **Organic & Biological Treatments**, **Chemical & Conventional Options**, and **Disease-Resistant Seed Varieties**.
- **Live Weather & Climate-Smart Crop / Seed Advisor**
  - Integrates with **Open-Meteo Geocoding & 7-Day Forecast API** (free, no API key required) plus manual sliders for offline/future-season planning.
  - Evaluates **23 crops** using smooth multi-factor agronomic scoring (temperature, humidity, rainfall, soil pH, soil type, season, irrigation) and recommends high-yield/resistant seed varieties, seed rate, spacing, and crop duration.
  - Automatically flags **Active Bacterial & Fungal Outbreak Alerts** matching the selected weather.
- **Persistent SQLite Scan History & Analytics**
  - Stores every scan with thumbnail preview, confidence, pathogen classification, weather snapshot, KPI dashboard, SVG donut chart, search/filter, and printable field report.

---

## Quick Start

From PowerShell inside `SmartAgri`:

```powershell
.\run.ps1
```

Then open **http://127.0.0.1:8000** in your browser.

### Manual Commands

```powershell
# 1. Create venv & install packages
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Download pretrained ONNX weights + optional real Wikimedia sample photos
.\.venv\Scripts\python.exe scripts\setup_model.py

# 3. Run end-to-end verification tests
.\.venv\Scripts\python.exe scripts\verify_e2e.py

# 4. Launch server
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

---

## Project Structure

```
SmartAgri/
├── backend/
│   ├── main.py             # FastAPI REST endpoints & static SPA serving
│   ├── classifier.py       # ONNX Runtime inference, quality checks, occlusion XAI heatmap
│   ├── disease_db.py       # 38-class pathology monograph database
│   ├── crop_engine.py      # Climate-soil scoring engine & disease outbreak risk forecaster
│   ├── weather_service.py  # Open-Meteo geocoding & 7-day forecast client
│   └── db.py               # SQLite scan history & analytics
├── frontend/
│   ├── index.html          # Single-page web app shell
│   ├── styles.css          # Botanical-scientific design system + print report CSS
│   └── app.js              # Interactive frontend controller
├── models/                 # Downloaded pretrained MobileNetV2 ONNX weights & configs
├── samples/                # Optional real leaf pathology sample images
├── data/                   # SQLite database (auto-created on first run)
├── scripts/
│   ├── setup_model.py      # Model & sample image downloader
│   └── verify_e2e.py       # Automated end-to-end test suite
├── requirements.txt
└── run.ps1
```

---

## API Overview

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Server & ONNX model status |
| `POST` | `/api/predict` | Upload leaf image (`multipart/form-data`) for diagnosis + XAI heatmap |
| `POST` | `/api/predict/sample/{file}` | Run inference on a bundled sample specimen |
| `GET` | `/api/samples` | List available quick-test sample leaf images |
| `GET` | `/api/diseases` | Search & filter all 38 disease monographs |
| `GET` | `/api/diseases/{label_key}` | Fetch single disease monograph |
| `GET` | `/api/weather/search?q=` | Open-Meteo city/location geocoding |
| `GET` | `/api/weather?lat=&lon=` | Live current weather, 7-day forecast & outbreak risk alerts |
| `POST` | `/api/recommend-crops` | Ranked crop & seed recommendations for climate/soil inputs |
| `GET` | `/api/history` | Scan history list + analytics summary |
| `DELETE` | `/api/history/{id}` | Delete a scan record |

---

## Agricultural Safety Note

SmartAgri AI is designed as a rapid decision-support and educational tool. Because field diseases can overlap visually (for example, *Early Blight* vs. *Target Spot*, or *Bacterial Spot* vs. *Septoria*), always confirm high-stakes diagnoses with your local agricultural extension service or plant pathology laboratory before making large-scale chemical applications.
