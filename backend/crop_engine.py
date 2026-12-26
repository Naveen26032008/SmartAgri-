"""Climate- & weather-aware Crop and Seed Recommendation Engine + Disease Outbreak Risk Forecaster."""

from __future__ import annotations

from typing import Any

from backend.disease_db import DISEASE_DB


def _range_score(val: float, opt_min: float, opt_max: float, tol_min: float, tol_max: float) -> float:
    """Smooth agronomic suitability score in [0, 100]."""
    if opt_min <= val <= opt_max:
        return 100.0
    if val < opt_min:
        if val <= tol_min:
            return 8.0
        frac = (val - tol_min) / max(opt_min - tol_min, 1e-6)
        return round(8.0 + 92.0 * (frac ** 0.85), 1)
    if val >= tol_max:
        return 8.0
    frac = (tol_max - val) / max(tol_max - opt_max, 1e-6)
    return round(8.0 + 92.0 * (frac ** 0.85), 1)


CROPS_CATALOG: list[dict[str, Any]] = [
    {
        "name": "Tomato",
        "category": "Vegetable",
        "icon": "tomato",
        "temp_opt": (19, 28),
        "temp_tol": (10, 36),
        "humidity_opt": (50, 72),
        "humidity_tol": (25, 92),
        "rain_opt_mm": (50, 110),
        "rain_tol_mm": (15, 220),
        "ph_opt": (6.0, 6.8),
        "ph_tol": (5.2, 7.6),
        "soils": ["Loamy", "Sandy Loam", "Silt Loam"],
        "seasons": ["Kharif", "Rabi", "Zaid", "All-Year"],
        "water_need": "Medium",
        "duration_days": "75–95 days",
        "seed_rate": "150–250 g/ha (transplanted)",
        "spacing": "60 × 45 cm",
        "yield_potential": "40–70 t/ha (hybrids)",
        "seed_varieties": [
            {"name": "Arka Rakshak (F1)", "trait": "Triple resistant: TYLCV, Bacterial Wilt, Early Blight"},
            {"name": "Iron Lady (F1)", "trait": "High resistance to Late Blight & Early Blight"},
            {"name": "Mountain Merit", "trait": "Strong Late Blight, Fusarium & Verticillium tolerance"},
            {"name": "Pusa Ruby / Roma", "trait": "Open-pollinated classic; reliable across varied climates"},
        ],
        "watch_diseases": ["Late Blight", "Early Blight", "Bacterial Spot", "Leaf Mold"],
    },
    {
        "name": "Potato",
        "category": "Tuber",
        "icon": "potato",
        "temp_opt": (14, 22),
        "temp_tol": (6, 30),
        "humidity_opt": (55, 78),
        "humidity_tol": (30, 95),
        "rain_opt_mm": (45, 95),
        "rain_tol_mm": (20, 190),
        "ph_opt": (5.2, 6.2),
        "ph_tol": (4.5, 7.2),
        "soils": ["Sandy Loam", "Loamy", "Silt Loam"],
        "seasons": ["Rabi", "Cool Season"],
        "water_need": "Medium",
        "duration_days": "90–120 days",
        "seed_rate": "2.0–2.5 t/ha (certified tubers)",
        "spacing": "60 × 20 cm",
        "yield_potential": "25–40 t/ha",
        "seed_varieties": [
            {"name": "Sarpo Mira", "trait": "Exceptional genetic resistance to Late Blight"},
            {"name": "Kufri Himalini", "trait": "High-yield hill & plain tuber with blight tolerance"},
            {"name": "Yukon Gold", "trait": "Early maturing, buttery yellow flesh, scab-moderate"},
            {"name": "Kufri Jyoti", "trait": "Widely adapted, slow-blighting Indian benchmark"},
        ],
        "watch_diseases": ["Late Blight", "Early Blight"],
    },
    {
        "name": "Bell Pepper / Chili",
        "category": "Vegetable",
        "icon": "pepper",
        "temp_opt": (20, 30),
        "temp_tol": (12, 37),
        "humidity_opt": (50, 72),
        "humidity_tol": (28, 90),
        "rain_opt_mm": (45, 100),
        "rain_tol_mm": (15, 200),
        "ph_opt": (6.0, 6.8),
        "ph_tol": (5.3, 7.5),
        "soils": ["Loamy", "Sandy Loam", "Black Soil"],
        "seasons": ["Kharif", "Rabi", "Zaid", "All-Year"],
        "water_need": "Medium",
        "duration_days": "70–95 days",
        "seed_rate": "250–350 g/ha (hybrid)",
        "spacing": "50 × 40 cm",
        "yield_potential": "25–45 t/ha",
        "seed_varieties": [
            {"name": "Aristotle X3R", "trait": "Bacterial Leaf Spot races 1–3, 7–8 resistant"},
            {"name": "Indra (F1)", "trait": "High-yield glossy green capsicum; wide heat tolerance"},
            {"name": "Pusa Jwala (Chili)", "trait": "Tolerant to leaf curl virus & thrips"},
            {"name": "Revolution", "trait": "Thick-walled Phytophthora-tolerant bell pepper"},
        ],
        "watch_diseases": ["Bacterial Spot", "Anthracnose", "Leaf Curl Virus"],
    },
    {
        "name": "Rice (Paddy)",
        "category": "Cereal",
        "icon": "grain",
        "temp_opt": (24, 34),
        "temp_tol": (17, 41),
        "humidity_opt": (68, 90),
        "humidity_tol": (45, 100),
        "rain_opt_mm": (150, 320),
        "rain_tol_mm": (80, 500),
        "ph_opt": (5.5, 6.8),
        "ph_tol": (4.5, 7.8),
        "soils": ["Clay", "Clay Loam", "Silt Loam"],
        "seasons": ["Kharif", "Wet Season"],
        "water_need": "High",
        "duration_days": "110–145 days",
        "seed_rate": "20–30 kg/ha (transplanted)",
        "spacing": "20 × 15 cm",
        "yield_potential": "5.5–8.5 t/ha",
        "seed_varieties": [
            {"name": "IR64-Sub1 / Swarna-Sub1", "trait": "Submergence/flood tolerant; bacterial blight moderate"},
            {"name": "Pusa Basmati 1509", "trait": "Short-duration aromatic; saves irrigation water"},
            {"name": "Sahbhagi Dhan", "trait": "Drought-tolerant upland/rainfed paddy"},
            {"name": "Improved Samba Mahsuri", "trait": "Bacterial leaf blight resistant (Xa21, xa13, xa5)"},
        ],
        "watch_diseases": ["Bacterial Leaf Blight", "Rice Blast", "Sheath Blight"],
    },
    {
        "name": "Wheat",
        "category": "Cereal",
        "icon": "wheat",
        "temp_opt": (12, 22),
        "temp_tol": (4, 30),
        "humidity_opt": (40, 65),
        "humidity_tol": (20, 82),
        "rain_opt_mm": (30, 75),
        "rain_tol_mm": (10, 140),
        "ph_opt": (6.0, 7.5),
        "ph_tol": (5.2, 8.3),
        "soils": ["Loamy", "Clay Loam", "Silt Loam", "Black Soil"],
        "seasons": ["Rabi", "Cool Season"],
        "water_need": "Low-Medium",
        "duration_days": "115–140 days",
        "seed_rate": "100–125 kg/ha",
        "spacing": "20–22 cm row spacing",
        "yield_potential": "4.5–6.5 t/ha",
        "seed_varieties": [
            {"name": "HD-2967 / HD-3086", "trait": "Yellow & brown rust resistant benchmark wheat"},
            {"name": "PBW-725 / DBW-187", "trait": "High grain yield with lodging & stripe-rust resistance"},
            {"name": "HI-1544 (Durum)", "trait": "Heat-tolerant dryland bread/durum quality"},
        ],
        "watch_diseases": ["Stripe Rust", "Leaf Rust", "Powdery Mildew", "Fusarium Head Blight"],
    },
    {
        "name": "Maize (Corn)",
        "category": "Cereal",
        "icon": "corn",
        "temp_opt": (20, 31),
        "temp_tol": (12, 38),
        "humidity_opt": (50, 76),
        "humidity_tol": (25, 92),
        "rain_opt_mm": (60, 140),
        "rain_tol_mm": (25, 250),
        "ph_opt": (5.8, 7.2),
        "ph_tol": (5.0, 8.0),
        "soils": ["Loamy", "Sandy Loam", "Silt Loam", "Black Soil"],
        "seasons": ["Kharif", "Rabi", "Zaid", "All-Year"],
        "water_need": "Medium",
        "duration_days": "90–120 days",
        "seed_rate": "18–22 kg/ha",
        "spacing": "60 × 20 cm",
        "yield_potential": "6–10 t/ha",
        "seed_varieties": [
            {"name": "DKC-9108 / P3396", "trait": "Strong tolerance to Northern Leaf Blight & Gray Leaf Spot"},
            {"name": "DHM-117", "trait": "Drought-resilient tropical hybrid maize"},
            {"name": "HQPM-1", "trait": "Quality Protein Maize rich in lysine & tryptophan"},
            {"name": "Sugar-75 (Sweet Corn)", "trait": "High-value early sweet corn with rust tolerance"},
        ],
        "watch_diseases": ["Northern Leaf Blight", "Gray Leaf Spot", "Common Rust"],
    },
    {
        "name": "Soybean",
        "category": "Legume",
        "icon": "legume",
        "temp_opt": (20, 30),
        "temp_tol": (12, 37),
        "humidity_opt": (52, 76),
        "humidity_tol": (30, 92),
        "rain_opt_mm": (70, 140),
        "rain_tol_mm": (30, 240),
        "ph_opt": (6.0, 7.0),
        "ph_tol": (5.3, 7.9),
        "soils": ["Loamy", "Clay Loam", "Black Soil", "Silt Loam"],
        "seasons": ["Kharif", "All-Year"],
        "water_need": "Medium",
        "duration_days": "90–115 days",
        "seed_rate": "65–75 kg/ha",
        "spacing": "45 × 5–7 cm",
        "yield_potential": "2.2–3.8 t/ha",
        "seed_varieties": [
            {"name": "JS-95-60", "trait": "Extra-early 85-day soybean; avoids terminal drought"},
            {"name": "JS-20-34", "trait": "Resistant to charcoal rot & yellow mosaic virus"},
            {"name": "NRC-138", "trait": "High oil content with pod-shattering resistance"},
        ],
        "watch_diseases": ["Soybean Rust", "Bacterial Blight", "Yellow Mosaic"],
    },
    {
        "name": "Chickpea (Gram)",
        "category": "Legume",
        "icon": "legume",
        "temp_opt": (15, 25),
        "temp_tol": (7, 32),
        "humidity_opt": (30, 58),
        "humidity_tol": (15, 78),
        "rain_opt_mm": (20, 55),
        "rain_tol_mm": (5, 110),
        "ph_opt": (6.0, 7.8),
        "ph_tol": (5.5, 8.6),
        "soils": ["Loamy", "Black Soil", "Sandy Loam", "Clay Loam"],
        "seasons": ["Rabi", "Cool Season"],
        "water_need": "Low",
        "duration_days": "95–120 days",
        "seed_rate": "75–90 kg/ha",
        "spacing": "30 × 10 cm",
        "yield_potential": "1.8–2.8 t/ha",
        "seed_varieties": [
            {"name": "JG-11 / JG-14", "trait": "Wilt-resistant & strong heat tolerance for dryland Rabi"},
            {"name": "Pusa 372", "trait": "Late-sowing friendly with dry-root-rot tolerance"},
            {"name": "KAK-2 (Kabuli)", "trait": "Large bold cream seed; premium market value"},
        ],
        "watch_diseases": ["Fusarium Wilt", "Ascochyta Blight"],
    },
    {
        "name": "Groundnut (Peanut)",
        "category": "Oilseed",
        "icon": "legume",
        "temp_opt": (23, 33),
        "temp_tol": (16, 40),
        "humidity_opt": (48, 72),
        "humidity_tol": (25, 88),
        "rain_opt_mm": (55, 125),
        "rain_tol_mm": (25, 220),
        "ph_opt": (5.8, 6.8),
        "ph_tol": (5.2, 7.6),
        "soils": ["Sandy Loam", "Red Soil", "Loamy"],
        "seasons": ["Kharif", "Zaid", "All-Year"],
        "water_need": "Low-Medium",
        "duration_days": "100–125 days",
        "seed_rate": "100–120 kg/ha (kernels)",
        "spacing": "30 × 10 cm",
        "yield_potential": "2.0–3.5 t/ha",
        "seed_varieties": [
            {"name": "TAG-24", "trait": "Drought-tolerant compact variety ideal for light soils"},
            {"name": "GPBD-4", "trait": "Strong resistance to Late Leaf Spot & Rust"},
            {"name": "Kadiri Lepakshi (K-1812)", "trait": "High-yielding, aflatoxin-tolerant dryland seed"},
        ],
        "watch_diseases": ["Tikka Leaf Spot", "Rust", "Stem Rot"],
    },
    {
        "name": "Cotton",
        "category": "Fiber",
        "icon": "leaf",
        "temp_opt": (24, 35),
        "temp_tol": (16, 42),
        "humidity_opt": (42, 68),
        "humidity_tol": (20, 86),
        "rain_opt_mm": (55, 120),
        "rain_tol_mm": (25, 220),
        "ph_opt": (6.0, 8.0),
        "ph_tol": (5.5, 8.6),
        "soils": ["Black Soil", "Clay Loam", "Loamy"],
        "seasons": ["Kharif", "All-Year"],
        "water_need": "Low-Medium",
        "duration_days": "150–180 days",
        "seed_rate": "2–3 kg/ha (hybrid)",
        "spacing": "90 × 60 cm",
        "yield_potential": "2.0–3.5 t/ha (seed cotton)",
        "seed_varieties": [
            {"name": "RCH-659 BG-II", "trait": "Bollworm-protected with good leaf-curl tolerance"},
            {"name": "Suraj (Non-GMO)", "trait": "Compact high-density planting; long staple fiber"},
            {"name": "Ajeet-155", "trait": "Resilient in rainfed black-cotton soils"},
        ],
        "watch_diseases": ["Bacterial Blight", "Alternaria Leaf Spot", "Cotton Leaf Curl"],
    },
    {
        "name": "Pearl Millet (Bajra)",
        "category": "Millet",
        "icon": "grain",
        "temp_opt": (26, 36),
        "temp_tol": (18, 44),
        "humidity_opt": (25, 58),
        "humidity_tol": (10, 82),
        "rain_opt_mm": (25, 65),
        "rain_tol_mm": (8, 150),
        "ph_opt": (5.5, 7.8),
        "ph_tol": (4.8, 8.5),
        "soils": ["Sandy Loam", "Red Soil", "Loamy", "Black Soil"],
        "seasons": ["Kharif", "Zaid", "All-Year"],
        "water_need": "Low",
        "duration_days": "70–85 days",
        "seed_rate": "4–5 kg/ha",
        "spacing": "45 × 12 cm",
        "yield_potential": "2.2–3.8 t/ha",
        "seed_varieties": [
            {"name": "HHB-67 Improved", "trait": "Ultra-early 62-day maturity; downy-mildew resistant"},
            {"name": "Dhanashakti", "trait": "Biofortified high-iron & zinc open-pollinated pearl millet"},
            {"name": "MPMH-17", "trait": "Superior drought & heat survival in arid zones"},
        ],
        "watch_diseases": ["Downy Mildew", "Ergot", "Smut"],
    },
    {
        "name": "Sorghum (Jowar)",
        "category": "Millet",
        "icon": "grain",
        "temp_opt": (24, 34),
        "temp_tol": (15, 42),
        "humidity_opt": (30, 62),
        "humidity_tol": (12, 85),
        "rain_opt_mm": (35, 85),
        "rain_tol_mm": (12, 180),
        "ph_opt": (5.8, 7.8),
        "ph_tol": (5.0, 8.6),
        "soils": ["Black Soil", "Loamy", "Red Soil", "Sandy Loam"],
        "seasons": ["Kharif", "Rabi", "All-Year"],
        "water_need": "Low",
        "duration_days": "95–115 days",
        "seed_rate": "8–10 kg/ha",
        "spacing": "45 × 15 cm",
        "yield_potential": "3.0–5.0 t/ha",
        "seed_varieties": [
            {"name": "CSH-16", "trait": "Bold grain, tolerant to grain mold and charcoal rot"},
            {"name": "M-35-1 (Maldandi)", "trait": "Gold-standard drought-hardy Rabi sorghum"},
            {"name": "CSV-20", "trait": "Dual-purpose high grain and nutritious fodder"},
        ],
        "watch_diseases": ["Grain Mold", "Anthracnose", "Charcoal Rot"],
    },
    {
        "name": "Mustard (Rapeseed)",
        "category": "Oilseed",
        "icon": "sun",
        "temp_opt": (12, 22),
        "temp_tol": (4, 30),
        "humidity_opt": (35, 62),
        "humidity_tol": (18, 82),
        "rain_opt_mm": (20, 55),
        "rain_tol_mm": (8, 120),
        "ph_opt": (6.0, 7.5),
        "ph_tol": (5.4, 8.4),
        "soils": ["Loamy", "Sandy Loam", "Silt Loam", "Clay Loam"],
        "seasons": ["Rabi", "Cool Season"],
        "water_need": "Low",
        "duration_days": "105–130 days",
        "seed_rate": "4–5 kg/ha",
        "spacing": "30 × 10 cm",
        "yield_potential": "1.6–2.5 t/ha",
        "seed_varieties": [
            {"name": "Pusa Mustard 28 / 30", "trait": "Low erucic acid, high oil, white-rust tolerant"},
            {"name": "RH-749", "trait": "Bold seeds, high yield under irrigated Rabi"},
            {"name": "PM-31 (Canola quality)", "trait": "Heart-healthy double-zero canola oil profile"},
        ],
        "watch_diseases": ["White Rust", "Alternaria Blight", "Powdery Mildew"],
    },
    {
        "name": "Sunflower",
        "category": "Oilseed",
        "icon": "sun",
        "temp_opt": (20, 30),
        "temp_tol": (12, 38),
        "humidity_opt": (38, 64),
        "humidity_tol": (18, 82),
        "rain_opt_mm": (40, 90),
        "rain_tol_mm": (15, 180),
        "ph_opt": (6.0, 7.5),
        "ph_tol": (5.5, 8.4),
        "soils": ["Loamy", "Black Soil", "Sandy Loam", "Red Soil"],
        "seasons": ["Kharif", "Rabi", "Zaid", "All-Year"],
        "water_need": "Low-Medium",
        "duration_days": "85–105 days",
        "seed_rate": "5–7 kg/ha",
        "spacing": "60 × 30 cm",
        "yield_potential": "1.8–2.8 t/ha",
        "seed_varieties": [
            {"name": "KBSH-44", "trait": "High oil (40–42%); broad adaptation across seasons"},
            {"name": "DRSH-1", "trait": "Downy-mildew tolerant hybrid with deep taproot"},
            {"name": "Pro-Sun 09", "trait": "Short-duration drought-safe oilseed sunflower"},
        ],
        "watch_diseases": ["Downy Mildew", "Alternaria Leaf Blight", "Head Rot"],
    },
    {
        "name": "Squash / Cucumber",
        "category": "Vegetable",
        "icon": "squash",
        "temp_opt": (21, 31),
        "temp_tol": (14, 38),
        "humidity_opt": (48, 72),
        "humidity_tol": (25, 88),
        "rain_opt_mm": (50, 115),
        "rain_tol_mm": (18, 220),
        "ph_opt": (6.0, 7.0),
        "ph_tol": (5.5, 7.8),
        "soils": ["Sandy Loam", "Loamy", "Silt Loam"],
        "seasons": ["Zaid", "Kharif", "All-Year"],
        "water_need": "Medium",
        "duration_days": "50–75 days",
        "seed_rate": "3–5 kg/ha",
        "spacing": "100 × 50 cm",
        "yield_potential": "20–35 t/ha",
        "seed_varieties": [
            {"name": "Dunja (F1 Zucchini)", "trait": "Strong Powdery Mildew & ZYMV virus resistance"},
            {"name": "Waltham Butternut (PMR)", "trait": "Long storage squash with mildew tolerance"},
            {"name": "Marketmore 76 (Cucumber)", "trait": "Scab & Mosaic Virus resistant slicer"},
        ],
        "watch_diseases": ["Powdery Mildew", "Downy Mildew"],
    },
    {
        "name": "Strawberry",
        "category": "Fruit",
        "icon": "berry",
        "temp_opt": (15, 24),
        "temp_tol": (7, 30),
        "humidity_opt": (55, 75),
        "humidity_tol": (32, 90),
        "rain_opt_mm": (40, 85),
        "rain_tol_mm": (15, 165),
        "ph_opt": (5.5, 6.5),
        "ph_tol": (4.9, 7.2),
        "soils": ["Sandy Loam", "Loamy", "Silt Loam"],
        "seasons": ["Rabi", "Cool Season"],
        "water_need": "Medium",
        "duration_days": "90–120 days to first harvest",
        "seed_rate": "35,000–45,000 runners/ha",
        "spacing": "30 × 30 cm (raised beds)",
        "yield_potential": "18–30 t/ha",
        "seed_varieties": [
            {"name": "Albion (Day-neutral)", "trait": "Firm sweet berries; Phytophthora & Verticillium tolerant"},
            {"name": "Winter Dawn", "trait": "Top subtropical winter performer with early fruiting"},
            {"name": "Earliglow", "trait": "Classic Leaf Scorch & Red Stele resistant berry"},
        ],
        "watch_diseases": ["Leaf Scorch", "Gray Mold (Botrytis)", "Powdery Mildew"],
    },
    {
        "name": "Apple",
        "category": "Fruit",
        "icon": "apple",
        "temp_opt": (10, 21),
        "temp_tol": (-2, 27),
        "humidity_opt": (48, 70),
        "humidity_tol": (25, 86),
        "rain_opt_mm": (50, 105),
        "rain_tol_mm": (20, 190),
        "ph_opt": (6.0, 6.8),
        "ph_tol": (5.5, 7.5),
        "soils": ["Loamy", "Silt Loam", "Sandy Loam"],
        "seasons": ["Cool Season", "Perennial"],
        "water_need": "Medium",
        "duration_days": "Perennial (bears yr 3–4)",
        "seed_rate": "Grafted saplings (400–1,200/ha)",
        "spacing": "3 × 3 m to 5 × 5 m",
        "yield_potential": "15–35 t/ha (mature orchard)",
        "seed_varieties": [
            {"name": "Liberty / GoldRush", "trait": "Genetic Vf scab & cedar-apple-rust resistance"},
            {"name": "Anna / Dorsett Golden", "trait": "Low-chill cultivars for mild winters (250–350 hrs)"},
            {"name": "Honeycrisp", "trait": "Premium crisp fruit; requires balanced calcium"},
        ],
        "watch_diseases": ["Apple Scab", "Black Rot", "Cedar Apple Rust"],
    },
    {
        "name": "Grape",
        "category": "Fruit",
        "icon": "grape",
        "temp_opt": (18, 30),
        "temp_tol": (8, 38),
        "humidity_opt": (40, 65),
        "humidity_tol": (20, 84),
        "rain_opt_mm": (35, 80),
        "rain_tol_mm": (10, 160),
        "ph_opt": (6.0, 7.0),
        "ph_tol": (5.4, 8.0),
        "soils": ["Sandy Loam", "Loamy", "Red Soil", "Black Soil"],
        "seasons": ["All-Year", "Perennial"],
        "water_need": "Low-Medium",
        "duration_days": "Perennial (bears yr 2–3)",
        "seed_rate": "Grafted vines (2,200–3,300/ha)",
        "spacing": "3 × 1.5 m trellis",
        "yield_potential": "18–32 t/ha",
        "seed_varieties": [
            {"name": "Thompson Seedless / Tas-A-Ganesh", "trait": "Premier table & raisin grape for warm dry climates"},
            {"name": "Norton / Vidal Blanc", "trait": "High resistance to Black Rot & fungal foliage blight"},
            {"name": "Sharad Seedless", "trait": "High-value black seedless grape with crisp berries"},
        ],
        "watch_diseases": ["Black Rot", "Esca (Black Measles)", "Powdery Mildew"],
    },
    {
        "name": "Onion",
        "category": "Vegetable",
        "icon": "bulb",
        "temp_opt": (16, 26),
        "temp_tol": (8, 34),
        "humidity_opt": (42, 65),
        "humidity_tol": (22, 82),
        "rain_opt_mm": (30, 70),
        "rain_tol_mm": (10, 145),
        "ph_opt": (6.0, 7.2),
        "ph_tol": (5.5, 7.9),
        "soils": ["Loamy", "Sandy Loam", "Silt Loam"],
        "seasons": ["Rabi", "Kharif", "All-Year"],
        "water_need": "Medium",
        "duration_days": "110–145 days",
        "seed_rate": "8–10 kg/ha",
        "spacing": "15 × 10 cm",
        "yield_potential": "25–40 t/ha",
        "seed_varieties": [
            {"name": "Bhima Super / Bhima Kiran", "trait": "Long storage life with purple-blotch tolerance"},
            {"name": "Nasik Red (N-53)", "trait": "Classic pungent red onion adapted to warm Kharif"},
            {"name": "Agrifound Light Red", "trait": "High storability Rabi bulb; uniform size"},
        ],
        "watch_diseases": ["Purple Blotch", "Stemphylium Blight", "Downy Mildew"],
    },
    {
        "name": "Cabbage / Cauliflower",
        "category": "Vegetable",
        "icon": "leaf",
        "temp_opt": (14, 22),
        "temp_tol": (5, 29),
        "humidity_opt": (55, 78),
        "humidity_tol": (32, 92),
        "rain_opt_mm": (45, 95),
        "rain_tol_mm": (20, 175),
        "ph_opt": (6.0, 7.0),
        "ph_tol": (5.4, 7.8),
        "soils": ["Loamy", "Clay Loam", "Silt Loam"],
        "seasons": ["Rabi", "Cool Season"],
        "water_need": "Medium",
        "duration_days": "65–95 days",
        "seed_rate": "350–500 g/ha",
        "spacing": "45 × 45 cm",
        "yield_potential": "30–50 t/ha",
        "seed_varieties": [
            {"name": "Golden Acre / Pride of India", "trait": "Early compact round cabbage; dependable cool yield"},
            {"name": "Pusa Snowball K-1", "trait": "Pure-white curds; Black Rot field tolerant"},
            {"name": "Green Express (F1)", "trait": "Tight dense heads with heat & splitting tolerance"},
        ],
        "watch_diseases": ["Black Rot (Bacterial)", "Downy Mildew", "Clubroot"],
    },
    {
        "name": "Eggplant (Brinjal)",
        "category": "Vegetable",
        "icon": "eggplant",
        "temp_opt": (22, 32),
        "temp_tol": (14, 39),
        "humidity_opt": (52, 74),
        "humidity_tol": (28, 90),
        "rain_opt_mm": (50, 110),
        "rain_tol_mm": (18, 210),
        "ph_opt": (5.8, 6.8),
        "ph_tol": (5.2, 7.6),
        "soils": ["Loamy", "Sandy Loam", "Clay Loam", "Black Soil"],
        "seasons": ["Kharif", "Rabi", "Zaid", "All-Year"],
        "water_need": "Medium",
        "duration_days": "70–100 days to harvest",
        "seed_rate": "350–450 g/ha",
        "spacing": "60 × 60 cm",
        "yield_potential": "30–50 t/ha",
        "seed_varieties": [
            {"name": "Arka Navneet (F1)", "trait": "Heavy glossy oval fruits with wilt tolerance"},
            {"name": "Pusa Purple Long", "trait": "Early-fruiting, drought-resilient open-pollinated seed"},
            {"name": "VNR-212", "trait": "Bacterial-wilt tolerant vigorous cluster brinjal"},
        ],
        "watch_diseases": ["Bacterial Wilt", "Phomopsis Blight", "Little Leaf"],
    },
    {
        "name": "Citrus (Orange / Lime)",
        "category": "Fruit",
        "icon": "citrus",
        "temp_opt": (20, 32),
        "temp_tol": (10, 40),
        "humidity_opt": (48, 72),
        "humidity_tol": (22, 90),
        "rain_opt_mm": (60, 140),
        "rain_tol_mm": (25, 250),
        "ph_opt": (6.0, 7.2),
        "ph_tol": (5.4, 8.0),
        "soils": ["Sandy Loam", "Loamy", "Red Soil"],
        "seasons": ["All-Year", "Perennial"],
        "water_need": "Medium",
        "duration_days": "Perennial (bears yr 3–4)",
        "seed_rate": "Certified HLB-free budded plants (275–400/ha)",
        "spacing": "6 × 6 m",
        "yield_potential": "18–32 t/ha",
        "seed_varieties": [
            {"name": "Sugar Belle / US-942 rootstock", "trait": "Demonstrated strong field tolerance to Citrus Greening (HLB)"},
            {"name": "Nagpur Mandarin", "trait": "Iconic thin-skinned citrus for warm semi-arid plains"},
            {"name": "Kagzi Lime (Acid Lime)", "trait": "High-yielding year-round lime; tolerant of dry heat"},
        ],
        "watch_diseases": ["Huanglongbing (HLB)", "Citrus Canker (Bacterial)", "Phytophthora Gummosis"],
    },
    {
        "name": "Spinach / Leafy Greens",
        "category": "Vegetable",
        "icon": "leaf",
        "temp_opt": (12, 22),
        "temp_tol": (4, 29),
        "humidity_opt": (48, 72),
        "humidity_tol": (28, 90),
        "rain_opt_mm": (35, 80),
        "rain_tol_mm": (12, 160),
        "ph_opt": (6.2, 7.4),
        "ph_tol": (5.6, 8.1),
        "soils": ["Loamy", "Silt Loam", "Sandy Loam"],
        "seasons": ["Rabi", "Cool Season"],
        "water_need": "Medium",
        "duration_days": "35–50 days",
        "seed_rate": "15–20 kg/ha",
        "spacing": "20 × 8 cm",
        "yield_potential": "12–18 t/ha",
        "seed_varieties": [
            {"name": "All Green / Pusa Bharati", "trait": "High-yielding succulent leaves; slow bolting"},
            {"name": "Space (F1)", "trait": "Broad resistance to Downy Mildew races"},
            {"name": "Bloomsdale Long Standing", "trait": "Savoy leaf cold-hardy classic"},
        ],
        "watch_diseases": ["Downy Mildew", "Cercospora Leaf Spot"],
    },
]

SOIL_TYPES = [
    "Loamy",
    "Sandy Loam",
    "Clay Loam",
    "Silt Loam",
    "Black Soil",
    "Red Soil",
    "Clay",
]

SEASONS = ["All-Year", "Kharif", "Rabi", "Zaid", "Cool Season", "Wet Season"]


def evaluate_disease_risks(
    temperature_c: float,
    humidity_pct: float,
    rainfall_mm: float = 0.0,
) -> list[dict[str, Any]]:
    """Flag bacterial, fungal, oomycete, and viral risk conditions matching current weather."""
    alerts: list[dict[str, Any]] = []
    for key, info in DISEASE_DB.items():
        fw = info.get("favorable_weather")
        if not fw or info["is_healthy"]:
            continue
        t_min, t_max = fw["temp_min"], fw["temp_max"]
        h_min = fw["humidity_min"]

        # Temperature proximity score
        if t_min <= temperature_c <= t_max:
            t_score = 1.0
        else:
            dist = min(abs(temperature_c - t_min), abs(temperature_c - t_max))
            t_score = max(0.0, 1.0 - dist / 8.0)

        # Humidity match score (inverted for dry-loving mites/viruses if h_min <= 35)
        if h_min <= 35:
            h_score = 1.0 if humidity_pct <= h_min + 20 else max(0.0, 1.0 - (humidity_pct - (h_min + 20)) / 35.0)
        else:
            if humidity_pct >= h_min:
                h_score = 1.0
            else:
                h_score = max(0.0, 1.0 - (h_min - humidity_pct) / 28.0)

        rain_boost = 0.12 if (rainfall_mm >= 12 and h_min >= 70) else (0.06 if (rainfall_mm >= 3 and h_min >= 70) else 0.0)
        risk_idx = min(100, int(round((t_score * 0.48 + h_score * 0.52 + rain_boost) * 100)))

        if risk_idx >= 68:
            level = "High" if risk_idx >= 84 else "Elevated"
            alerts.append(
                {
                    "label_key": key,
                    "crop_name": info["crop_name"],
                    "disease_name": info["disease_name"],
                    "pathogen_type": info["pathogen_type"],
                    "risk_score": risk_idx,
                    "risk_level": level,
                    "reason": fw["note"],
                }
            )

    alerts.sort(key=lambda x: x["risk_score"], reverse=True)
    return alerts[:8]


def recommend_crops(
    *,
    temperature_c: float,
    humidity_pct: float,
    monthly_rainfall_mm: float = 75.0,
    soil_ph: float = 6.5,
    soil_type: str = "Loamy",
    season: str = "All-Year",
    irrigation: str = "Medium",
    top_n: int = 12,
) -> dict[str, Any]:
    """Rank crops & seed varieties by smooth multi-factor climate and soil suitability."""
    ranked: list[dict[str, Any]] = []
    ir_map = {"Low": 0, "Low-Medium": 1, "Medium": 2, "High": 3}
    user_water_level = ir_map.get(irrigation, 2)

    for crop in CROPS_CATALOG:
        t_score = _range_score(temperature_c, crop["temp_opt"][0], crop["temp_opt"][1], crop["temp_tol"][0], crop["temp_tol"][1])
        h_score = _range_score(humidity_pct, crop["humidity_opt"][0], crop["humidity_opt"][1], crop["humidity_tol"][0], crop["humidity_tol"][1])
        r_score = _range_score(monthly_rainfall_mm, crop["rain_opt_mm"][0], crop["rain_opt_mm"][1], crop["rain_tol_mm"][0], crop["rain_tol_mm"][1])
        ph_score = _range_score(soil_ph, crop["ph_opt"][0], crop["ph_opt"][1], crop["ph_tol"][0], crop["ph_tol"][1])

        # Soil compatibility
        if soil_type in crop["soils"]:
            s_score = 100.0
        elif "Loamy" in crop["soils"] and "Loam" in soil_type:
            s_score = 82.0
        else:
            s_score = 52.0

        # Season alignment bonus/penalty
        if season == "All-Year" or season in crop["seasons"] or "All-Year" in crop["seasons"] or "Perennial" in crop["seasons"]:
            season_score = 100.0
        else:
            season_score = 58.0

        # Irrigation buffer adjustment
        crop_water = ir_map.get(crop["water_need"], 2)
        water_gap = crop_water - user_water_level
        water_score = 100.0 if water_gap <= 0 else (76.0 if water_gap == 1 else 45.0)
        # Good irrigation softens low rainfall penalty
        effective_r_score = min(100.0, r_score + (22.0 if (monthly_rainfall_mm < crop["rain_opt_mm"][0] and user_water_level >= crop_water) else 0.0))

        overall = (
            t_score * 0.30
            + h_score * 0.17
            + effective_r_score * 0.17
            + ph_score * 0.12
            + s_score * 0.11
            + season_score * 0.08
            + water_score * 0.05
        )
        overall_rounded = int(round(max(10.0, min(99.0, overall))))

        if overall_rounded >= 84:
            fit_label = "Optimal Match"
        elif overall_rounded >= 70:
            fit_label = "Strong Match"
        elif overall_rounded >= 56:
            fit_label = "Moderate Match"
        else:
            fit_label = "Marginal Match"

        reasons = []
        if t_score >= 85:
            reasons.append(f"Ideal temperature ({temperature_c:.1f}°C)")
        if h_score >= 85:
            reasons.append(f"Favorable humidity ({humidity_pct:.0f}%)")
        if s_score >= 95:
            reasons.append(f"Thrives in {soil_type}")
        if ph_score >= 85:
            reasons.append(f"Soil pH {soil_ph:.1f} fits range")
        if not reasons:
            if t_score < 60:
                reasons.append(f"Prefers {crop['temp_opt'][0]}–{crop['temp_opt'][1]}°C")
            if water_gap >= 1:
                reasons.append(f"Needs {crop['water_need'].lower()} irrigation")

        ranked.append(
            {
                "name": crop["name"],
                "category": crop["category"],
                "icon": crop["icon"],
                "suitability_score": overall_rounded,
                "fit_label": fit_label,
                "breakdown": {
                    "temperature": int(round(t_score)),
                    "humidity": int(round(h_score)),
                    "rainfall": int(round(effective_r_score)),
                    "soil_ph": int(round(ph_score)),
                    "soil_type": int(round(s_score)),
                },
                "reasons": reasons[:3],
                "optimal_temp": f"{crop['temp_opt'][0]}–{crop['temp_opt'][1]}°C",
                "optimal_rain": f"{crop['rain_opt_mm'][0]}–{crop['rain_opt_mm'][1]} mm/mo",
                "optimal_ph": f"{crop['ph_opt'][0]}–{crop['ph_opt'][1]}",
                "seasons": crop["seasons"],
                "water_need": crop["water_need"],
                "duration_days": crop["duration_days"],
                "seed_rate": crop["seed_rate"],
                "spacing": crop["spacing"],
                "yield_potential": crop["yield_potential"],
                "seed_varieties": crop["seed_varieties"],
                "watch_diseases": crop["watch_diseases"],
            }
        )

    ranked.sort(key=lambda c: c["suitability_score"], reverse=True)
    risks = evaluate_disease_risks(temperature_c, humidity_pct, rainfall_mm=monthly_rainfall_mm / 4.3)

    return {
        "inputs": {
            "temperature_c": temperature_c,
            "humidity_pct": humidity_pct,
            "monthly_rainfall_mm": monthly_rainfall_mm,
            "soil_ph": soil_ph,
            "soil_type": soil_type,
            "season": season,
            "irrigation": irrigation,
        },
        "recommendations": ranked[: max(1, min(top_n, len(ranked)))],
        "disease_risk_alerts": risks,
        "climate_zone_summary": _climate_zone_summary(temperature_c, humidity_pct, monthly_rainfall_mm),
    }


def _climate_zone_summary(temp_c: float, hum_pct: float, rain_mm: float) -> str:
    if temp_c < 14:
        thermal = "Cool temperate"
    elif temp_c < 22:
        thermal = "Mild subtropical"
    elif temp_c < 29:
        thermal = "Warm tropical/subtropical"
    else:
        thermal = "Hot tropical/semi-arid"

    if rain_mm < 35 and hum_pct < 50:
        moisture = "arid/dry"
    elif rain_mm < 95:
        moisture = "moderate-rainfall"
    else:
        moisture = "wet/monsoonal"

    return f"{thermal}, {moisture} profile ({temp_c:.1f}°C · {hum_pct:.0f}% RH · {rain_mm:.0f} mm/mo)"
