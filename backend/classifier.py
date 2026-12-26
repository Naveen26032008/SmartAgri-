"""Real ONNX Runtime Plant Disease Classifier with Explainable AI Saliency Heatmaps."""

from __future__ import annotations

import base64
import io
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter, ImageOps

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _turbo_colormap(values: np.ndarray) -> np.ndarray:
    """Smooth scientific heatmap palette (transparent cool -> amber -> hot red)."""
    v = np.clip(values, 0.0, 1.0)
    # Multi-stop RGB LUT interpolation for high contrast over green/brown leaves
    stops_x = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    stops_r = np.array([25, 45, 250, 245, 210], dtype=np.float32)
    stops_g = np.array([115, 195, 210, 115, 28], dtype=np.float32)
    stops_b = np.array([165, 185, 50, 30, 36], dtype=np.float32)
    r = np.interp(v, stops_x, stops_r).astype(np.uint8)
    g = np.interp(v, stops_x, stops_g).astype(np.uint8)
    b = np.interp(v, stops_x, stops_b).astype(np.uint8)
    # Alpha scales smoothly so low-relevance background stays transparent
    a = np.clip((v - 0.14) / 0.86, 0.0, 1.0)
    a = (np.power(a, 0.85) * 215.0).astype(np.uint8)
    return np.stack([r, g, b, a], axis=-1)


class PlantDiseaseClassifier:
    """Singleton wrapper around the pretrained MobileNetV2 PlantVillage ONNX model."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self.model_path = self._resolve_model_path()
        self.config_path = models_dir / "config.json"
        self.preproc_path = models_dir / "preprocessor_config.json"

        self.session: ort.InferenceSession | None = None
        self.input_name: str = ""
        self.output_name: str = ""
        self.id2label: dict[int, str] = {}
        self.model_name: str = "mobilenet_v2_1.0_224-plant-disease-identification"

        # Default MobileNetV2 preprocessing (overridden by preprocessor_config.json)
        self.resize_short: int = 256
        self.crop_w: int = 224
        self.crop_h: int = 224
        self.do_resize: bool = True
        self.do_center_crop: bool = True
        self.rescale_factor: float = 1.0 / 255.0
        self.image_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.image_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        self.loaded: bool = False
        self.load_error: str | None = None
        self._load()

    def _resolve_model_path(self) -> Path:
        candidates = [
            self.models_dir / "model.onnx",
            self.models_dir / "onnx" / "model.onnx",
            self.models_dir / "model_quantized.onnx",
            self.models_dir / "onnx" / "model_quantized.onnx",
        ]
        for c in candidates:
            if c.exists() and c.stat().st_size > 100_000:
                return c
        return self.models_dir / "model.onnx"

    def _load(self) -> None:
        try:
            if not self.model_path.exists():
                self.load_error = (
                    f"ONNX model not found at {self.model_path}. "
                    "Run scripts/setup_model.py to download pretrained weights."
                )
                return
            if not self.config_path.exists():
                self.load_error = f"Model config not found at {self.config_path}."
                return

            with open(self.config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            raw_id2label = cfg.get("id2label", {})
            self.id2label = {int(k): str(v) for k, v in raw_id2label.items()}
            if cfg.get("_name_or_path"):
                self.model_name = str(cfg["_name_or_path"])

            if self.preproc_path.exists():
                with open(self.preproc_path, "r", encoding="utf-8") as f:
                    pcfg = json.load(f)
                self.do_resize = bool(pcfg.get("do_resize", True))
                self.do_center_crop = bool(pcfg.get("do_center_crop", True))
                size = pcfg.get("size", 256)
                if isinstance(size, dict):
                    if "shortest_edge" in size:
                        self.resize_short = int(size["shortest_edge"])
                    elif "height" in size:
                        self.resize_short = int(size["height"])
                        self.crop_h = int(size["height"])
                        self.crop_w = int(size.get("width", size["height"]))
                elif isinstance(size, (int, float)):
                    self.resize_short = int(size)

                crop = pcfg.get("crop_size", 224)
                if isinstance(crop, dict):
                    self.crop_h = int(crop.get("height", 224))
                    self.crop_w = int(crop.get("width", 224))
                elif isinstance(crop, (int, float)):
                    self.crop_h = int(crop)
                    self.crop_w = int(crop)

                self.rescale_factor = float(pcfg.get("rescale_factor", 1.0 / 255.0))
                if "image_mean" in pcfg:
                    self.image_mean = np.array(pcfg["image_mean"], dtype=np.float32)
                if "image_std" in pcfg:
                    self.image_std = np.array(pcfg["image_std"], dtype=np.float32)

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                str(self.model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            self.loaded = True
            self.load_error = None
        except Exception as exc:
            self.loaded = False
            self.load_error = str(exc)

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self.loaded,
            "model_name": self.model_name,
            "model_path": str(self.model_path),
            "model_size_mb": round(self.model_path.stat().st_size / (1024 * 1024), 2)
            if self.model_path.exists()
            else 0.0,
            "num_classes": len(self.id2label),
            "input_size": [self.crop_w, self.crop_h],
            "provider": "ONNX Runtime (CPU)",
            "error": self.load_error,
        }

    def prepare_square_image(self, img: Image.Image) -> Image.Image:
        """Apply EXIF orientation, RGB conversion, shortest-edge resize & center crop."""
        img = ImageOps.exif_transpose(img).convert("RGB")
        if self.do_resize:
            w, h = img.size
            if self.do_center_crop:
                short = min(w, h)
                scale = self.resize_short / max(short, 1)
                new_w = max(self.crop_w, int(round(w * scale)))
                new_h = max(self.crop_h, int(round(h * scale)))
                img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
            else:
                img = img.resize((self.crop_w, self.crop_h), Image.Resampling.BILINEAR)
        if self.do_center_crop:
            w, h = img.size
            left = max(0, (w - self.crop_w) // 2)
            top = max(0, (h - self.crop_h) // 2)
            img = img.crop((left, top, left + self.crop_w, top + self.crop_h))
        if img.size != (self.crop_w, self.crop_h):
            img = img.resize((self.crop_w, self.crop_h), Image.Resampling.BILINEAR)
        return img

    def _to_tensor(self, img: Image.Image) -> np.ndarray:
        arr = np.asarray(img, dtype=np.float32) * self.rescale_factor
        arr = (arr - self.image_mean) / self.image_std
        return np.transpose(arr, (2, 0, 1))[np.newaxis, ...]

    def _batch_to_tensor(self, imgs: np.ndarray) -> np.ndarray:
        # imgs: (N, H, W, 3) uint8
        arr = imgs.astype(np.float32) * self.rescale_factor
        arr = (arr - self.image_mean) / self.image_std
        return np.transpose(arr, (0, 3, 1, 2))

    def assess_image_quality(self, original_img: Image.Image) -> dict[str, Any]:
        """Compute image quality & botanical foliage likelihood indicators."""
        img = ImageOps.exif_transpose(original_img).convert("RGB")
        w, h = img.size
        small = img.resize((128, 128), Image.Resampling.BILINEAR)
        arr = np.asarray(small, dtype=np.float32) / 255.0

        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        brightness = float(np.mean(0.299 * r + 0.587 * g + 0.114 * b))
        contrast = float(np.std(0.299 * r + 0.587 * g + 0.114 * b))

        # Approximate sharpness via Laplacian variance on grayscale
        gray = np.asarray(small.convert("L"), dtype=np.float32)
        lap = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        sharpness = float(np.var(lap))

        # Vegetation color ratio (green foliage + yellow/brown necrotic tissue)
        green_mask = (g > r * 1.02) & (g > b * 1.05) & (g > 0.14)
        earthy_mask = (r > b * 1.15) & (g > b * 1.05) & (r > 0.18) & (r < 0.92)
        foliage_ratio = float(np.mean(green_mask | earthy_mask))
        green_ratio = float(np.mean(green_mask))

        warnings: list[str] = []
        if min(w, h) < 150:
            warnings.append("Low image resolution — upload a clearer close-up photo if possible.")
        if brightness < 0.18:
            warnings.append("Image appears underexposed/dark; natural daylight improves accuracy.")
        elif brightness > 0.88:
            warnings.append("Image appears overexposed/bright; avoid harsh flash glare.")
        if sharpness < 18.0:
            warnings.append("Image looks slightly blurry; hold the camera steady over a single leaf.")
        if foliage_ratio < 0.14:
            warnings.append(
                "Low plant-foliage coloration detected — ensure the frame clearly shows a leaf."
            )

        score = 100
        if min(w, h) < 150:
            score -= 18
        if brightness < 0.18 or brightness > 0.88:
            score -= 18
        if sharpness < 18.0:
            score -= 15
        if foliage_ratio < 0.14:
            score -= 28

        return {
            "width": w,
            "height": h,
            "brightness": round(brightness, 3),
            "contrast": round(contrast, 3),
            "sharpness": round(sharpness, 1),
            "green_ratio": round(green_ratio, 3),
            "foliage_ratio": round(foliage_ratio, 3),
            "quality_score": max(15, score),
            "warnings": warnings,
        }

    def make_thumbnail_b64(self, img: Image.Image, max_size: int = 160) -> str:
        thumb = ImageOps.exif_transpose(img).convert("RGB")
        thumb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=76)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def make_data_url_png(self, img: Image.Image) -> str:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def compute_occlusion_heatmap(
        self,
        square_img: Image.Image,
        target_idx: int,
        base_prob: float,
        grid: int = 6,
    ) -> dict[str, Any]:
        """Compute Explainable AI saliency via batched occlusion sensitivity."""
        if not self.session:
            raise RuntimeError("Model not loaded")

        base_arr = np.asarray(square_img, dtype=np.uint8)
        h, w, _ = base_arr.shape
        # Neutral baseline fill = mean color of image (less artificial edge artifact than black)
        fill_color = np.mean(base_arr, axis=(0, 1)).astype(np.uint8)

        patch_h = h / grid
        patch_w = w / grid
        pad = int(round(patch_h * 0.18))  # slight overlap for smooth transitions

        occluded_batch = np.repeat(base_arr[np.newaxis, ...], grid * grid, axis=0)
        idx = 0
        coords: list[tuple[int, int, int, int]] = []
        for gy in range(grid):
            y0 = max(0, int(round(gy * patch_h)) - pad)
            y1 = min(h, int(round((gy + 1) * patch_h)) + pad)
            for gx in range(grid):
                x0 = max(0, int(round(gx * patch_w)) - pad)
                x1 = min(w, int(round((gx + 1) * patch_w)) + pad)
                occluded_batch[idx, y0:y1, x0:x1, :] = fill_color
                coords.append((gy, gx, y0, x0))
                idx += 1

        # Run in micro-batches in case ONNX runtime prefers smaller memory peaks
        probs_list = []
        batch_size = 18
        for start in range(0, len(occluded_batch), batch_size):
            chunk = occluded_batch[start : start + batch_size]
            inp = self._batch_to_tensor(chunk)
            logits = self.session.run([self.output_name], {self.input_name: inp})[0]
            probs_list.append(_softmax(logits)[:, target_idx])
        occ_probs = np.concatenate(probs_list, axis=0)

        # Importance = drop in target class confidence when region is hidden
        drops = np.maximum(0.0, base_prob - occ_probs)
        heat_grid = drops.reshape((grid, grid)).astype(np.float32)

        peak_drop = float(np.max(heat_grid))
        if peak_drop > 1e-5:
            norm_grid = heat_grid / peak_drop
        else:
            # Fallback if class is ultra-flat/invariant to single patch: use abs delta
            abs_delta = np.abs(base_prob - occ_probs).reshape((grid, grid)).astype(np.float32)
            mx = float(np.max(abs_delta))
            norm_grid = abs_delta / mx if mx > 1e-5 else np.zeros_like(heat_grid)

        # Upscale smoothly to full crop resolution
        grid_img = Image.fromarray((norm_grid * 255.0).astype(np.uint8), mode="L")
        smooth = grid_img.resize((w, h), Image.Resampling.BICUBIC).filter(
            ImageFilter.GaussianBlur(radius=9)
        )
        smooth_arr = np.asarray(smooth, dtype=np.float32) / 255.0
        # Re-normalize after blur
        sm_max = float(np.max(smooth_arr))
        if sm_max > 1e-4:
            smooth_arr = smooth_arr / sm_max

        rgba = _turbo_colormap(smooth_arr)
        heatmap_img = Image.fromarray(rgba, mode="RGBA")
        # Composite preview at 100% alpha mask baked in
        base_rgba = square_img.convert("RGBA")
        overlay_img = Image.alpha_composite(base_rgba, heatmap_img)

        # Locate peak focal region
        py, px = np.unravel_index(int(np.argmax(norm_grid)), norm_grid.shape)
        v_pos = "upper" if py < grid / 3 else ("lower" if py >= 2 * grid / 3 else "center")
        h_pos = "left" if px < grid / 3 else ("right" if px >= 2 * grid / 3 else "middle")
        focus_desc = (
            "center region"
            if (v_pos == "center" and h_pos == "middle")
            else f"{v_pos}-{h_pos} region"
        )

        return {
            "heatmap_b64": self.make_data_url_png(heatmap_img),
            "overlay_b64": self.make_data_url_png(overlay_img),
            "preview_b64": self.make_data_url_png(square_img),
            "peak_drop_pct": round(peak_drop * 100.0, 1),
            "focus_region": focus_desc,
            "grid_size": grid,
        }

    def predict(
        self,
        image_bytes: bytes,
        *,
        top_k: int = 5,
        include_heatmap: bool = True,
    ) -> dict[str, Any]:
        if not self.loaded or not self.session:
            raise RuntimeError(self.load_error or "Model is not loaded.")

        t0 = time.perf_counter()
        raw_img = Image.open(io.BytesIO(image_bytes))
        quality = self.assess_image_quality(raw_img)
        square_img = self.prepare_square_image(raw_img)
        inp = self._to_tensor(square_img)

        logits = self.session.run([self.output_name], {self.input_name: inp})[0][0]
        probs = _softmax(logits)
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        order = np.argsort(probs)[::-1]
        top_indices = order[: max(1, min(top_k, len(probs)))]
        top_preds = [
            {
                "class_id": int(i),
                "label": self.id2label.get(int(i), f"Class_{i}"),
                "probability": round(float(probs[i]), 5),
                "confidence_pct": round(float(probs[i]) * 100.0, 2),
            }
            for i in top_indices
        ]

        # Normalized Shannon entropy as uncertainty signal
        eps = 1e-12
        entropy = -float(np.sum(probs * np.log(probs + eps)))
        max_entropy = math.log(len(probs))
        norm_entropy = round(entropy / max_entropy, 4)

        best_idx = int(top_indices[0])
        best_prob = float(probs[best_idx])

        if best_prob >= 0.85:
            conf_band = "High"
        elif best_prob >= 0.55:
            conf_band = "Moderate"
        else:
            conf_band = "Low"

        heatmap = None
        if include_heatmap:
            t1 = time.perf_counter()
            heatmap = self.compute_occlusion_heatmap(square_img, best_idx, best_prob, grid=6)
            heatmap["compute_ms"] = round((time.perf_counter() - t1) * 1000.0, 1)

        return {
            "top_prediction": top_preds[0],
            "top_predictions": top_preds,
            "confidence_band": conf_band,
            "entropy_uncertainty": norm_entropy,
            "inference_ms": inference_ms,
            "quality": quality,
            "heatmap": heatmap,
            "thumbnail_b64": self.make_thumbnail_b64(raw_img),
            "model_info": {
                "name": self.model_name,
                "num_classes": len(self.id2label),
                "provider": "ONNX Runtime (CPU)",
            },
        }
