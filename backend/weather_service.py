"""Open-Meteo live geocoding and weather forecast service (free, no API key)."""

from __future__ import annotations

from typing import Any

import httpx

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WMO_CODES: dict[int, tuple[str, str]] = {
    0: ("Clear sky", "sun"),
    1: ("Mainly clear", "sun"),
    2: ("Partly cloudy", "cloud-sun"),
    3: ("Overcast", "cloud"),
    45: ("Fog", "cloud"),
    48: ("Depositing rime fog", "cloud"),
    51: ("Light drizzle", "rain"),
    53: ("Moderate drizzle", "rain"),
    55: ("Dense drizzle", "rain"),
    56: ("Light freezing drizzle", "rain"),
    57: ("Dense freezing drizzle", "rain"),
    61: ("Slight rain", "rain"),
    63: ("Moderate rain", "rain"),
    65: ("Heavy rain", "rain"),
    66: ("Light freezing rain", "rain"),
    67: ("Heavy freezing rain", "rain"),
    71: ("Slight snowfall", "snow"),
    73: ("Moderate snowfall", "snow"),
    75: ("Heavy snowfall", "snow"),
    77: ("Snow grains", "snow"),
    80: ("Slight rain showers", "rain"),
    81: ("Moderate rain showers", "rain"),
    82: ("Violent rain showers", "rain"),
    85: ("Slight snow showers", "snow"),
    86: ("Heavy snow showers", "snow"),
    95: ("Thunderstorm", "storm"),
    96: ("Thunderstorm with slight hail", "storm"),
    99: ("Thunderstorm with heavy hail", "storm"),
}


def describe_wmo(code: int | None) -> tuple[str, str]:
    if code is None:
        return ("Unknown", "cloud")
    return WMO_CODES.get(int(code), ("Variable conditions", "cloud"))


async def search_locations(query: str, count: int = 6) -> list[dict[str, Any]]:
    q = query.strip()
    if len(q) < 2:
        return []
    params = {
        "name": q,
        "count": max(1, min(count, 10)),
        "language": "en",
        "format": "json",
    }
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(GEOCODING_URL, params=params)
        resp.raise_for_status()
        data = resp.json()

    results = []
    for item in data.get("results", []) or []:
        parts = [item.get("name")]
        if item.get("admin1"):
            parts.append(item["admin1"])
        if item.get("country"):
            parts.append(item["country"])
        results.append(
            {
                "name": item.get("name", q),
                "display_name": ", ".join(p for p in parts if p),
                "latitude": float(item["latitude"]),
                "longitude": float(item["longitude"]),
                "country": item.get("country", ""),
                "region": item.get("admin1", ""),
                "elevation": item.get("elevation"),
                "timezone": item.get("timezone", "auto"),
            }
        )
    return results


async def fetch_weather(
    latitude: float,
    longitude: float,
    location_name: str | None = None,
) -> dict[str, Any]:
    params = {
        "latitude": round(float(latitude), 4),
        "longitude": round(float(longitude), 4),
        "current": (
            "temperature_2m,relative_humidity_2m,apparent_temperature,"
            "precipitation,rain,weather_code,wind_speed_10m,cloud_cover"
        ),
        "daily": (
            "weather_code,temperature_2m_max,temperature_2m_min,"
            "precipitation_sum,precipitation_probability_max,"
            "relative_humidity_2m_mean,uv_index_max,wind_speed_10m_max"
        ),
        "timezone": "auto",
        "forecast_days": 7,
    }
    async with httpx.AsyncClient(timeout=12.0) as client:
        resp = await client.get(FORECAST_URL, params=params)
        resp.raise_for_status()
        raw = resp.json()

    current = raw.get("current", {})
    daily = raw.get("daily", {})
    cond_text, cond_icon = describe_wmo(current.get("weather_code"))

    times = daily.get("time", [])
    forecast = []
    precip_7d = 0.0
    hum_samples: list[float] = []
    temp_samples: list[float] = []
    for i, day in enumerate(times):
        t_max = _safe_idx(daily.get("temperature_2m_max"), i)
        t_min = _safe_idx(daily.get("temperature_2m_min"), i)
        rain_sum = float(_safe_idx(daily.get("precipitation_sum"), i) or 0.0)
        hum_mean = _safe_idx(daily.get("relative_humidity_2m_mean"), i)
        w_code = _safe_idx(daily.get("weather_code"), i)
        d_cond, d_icon = describe_wmo(w_code)

        precip_7d += rain_sum
        if hum_mean is not None:
            hum_samples.append(float(hum_mean))
        if t_max is not None and t_min is not None:
            temp_samples.append((float(t_max) + float(t_min)) / 2.0)

        forecast.append(
            {
                "date": day,
                "temp_max_c": round(float(t_max), 1) if t_max is not None else None,
                "temp_min_c": round(float(t_min), 1) if t_min is not None else None,
                "precip_mm": round(rain_sum, 1),
                "precip_prob_pct": _safe_idx(daily.get("precipitation_probability_max"), i),
                "humidity_mean_pct": round(float(hum_mean), 0) if hum_mean is not None else None,
                "uv_index_max": _safe_idx(daily.get("uv_index_max"), i),
                "wind_max_kmh": _safe_idx(daily.get("wind_speed_10m_max"), i),
                "condition": d_cond,
                "icon": d_icon,
            }
        )

    avg_humidity = (
        round(sum(hum_samples) / len(hum_samples), 1)
        if hum_samples
        else float(current.get("relative_humidity_2m") or 60.0)
    )
    avg_temp = (
        round(sum(temp_samples) / len(temp_samples), 1)
        if temp_samples
        else float(current.get("temperature_2m") or 24.0)
    )
    # Rough annualized rainfall projection from 7-day window (clamped gently;
    # users can refine with the slider when planning seasonal crops).
    est_monthly_rain = round(precip_7d * 4.3, 1)

    return {
        "source": "open-meteo",
        "location_name": location_name or f"{latitude:.2f}°, {longitude:.2f}°",
        "latitude": raw.get("latitude", latitude),
        "longitude": raw.get("longitude", longitude),
        "timezone": raw.get("timezone", "UTC"),
        "elevation_m": raw.get("elevation"),
        "current": {
            "temperature_c": current.get("temperature_2m"),
            "apparent_temp_c": current.get("apparent_temperature"),
            "humidity_pct": current.get("relative_humidity_2m"),
            "precipitation_mm": current.get("precipitation", 0.0),
            "rain_mm": current.get("rain", 0.0),
            "wind_speed_kmh": current.get("wind_speed_10m"),
            "cloud_cover_pct": current.get("cloud_cover"),
            "weather_code": current.get("weather_code"),
            "condition": cond_text,
            "icon": cond_icon,
            "time": current.get("time"),
        },
        "summary_7d": {
            "avg_temp_c": avg_temp,
            "avg_humidity_pct": avg_humidity,
            "total_precip_mm": round(precip_7d, 1),
            "est_monthly_precip_mm": est_monthly_rain,
        },
        "forecast": forecast,
    }


def _safe_idx(seq: list[Any] | None, idx: int) -> Any:
    if not seq or idx >= len(seq):
        return None
    return seq[idx]
