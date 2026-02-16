#!/usr/bin/env python3
"""gRun.py — Standalone detect + track + classify pipeline.

Self-contained script combining SAM3 detection (gDetect),
VLM classification (gClassify), and Hungarian tracking (gTrack2).
Self-contained — all config from gRun.json and gRun.classes.json.

Usage:
    python scripts/build/gRun.py \
        --run Run08 --classes lamp_post --start 53 --count 61 --tiles 6 \
        --checkpoint /workspace/yoyo_sam/hf_cache/.../sam3.pt \
        --output /tmp/test_grun.geojson
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import io
import json
import logging
import math
import re
import sys
import time
import threading
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import httpx
import numpy as np
import requests
import torch
from matplotlib.path import Path as MplPath
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

Image.MAX_IMAGE_PIXELS = None


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-12s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("gRun")

# ═══════════════════════════════════════════════════════════════════════════════
# Configuration from JSON
# ═══════════════════════════════════════════════════════════════════════════════

_SCRIPT_DIR = Path(__file__).resolve().parent

def _load_json(name):
    with open(_SCRIPT_DIR / name) as f:
        return json.load(f)

_CFG = _load_json("gRun.json")
_CLASSES_CFG = _load_json("gRun.classes.json")

# Simple config accessors from _CFG (replaces nw_config dependency)
class _Paths:
    runs_dir = Path(_CFG["paths"]["runs_dir"])
    output_geojson_dir = Path(_CFG["paths"]["output_geojson_dir"])
    api_keys = _CFG["paths"]["api_keys"]
    sam3_repo = Path(_CFG["paths"]["sam3_repo"])

class _Panoramic:
    image_width = _CFG["panoramic"]["image_width"]
    image_height = _CFG["panoramic"]["image_height"]
    subfolder_images = _CFG["panoramic"]["subfolder_images"]
    subfolder_import = _CFG["panoramic"]["subfolder_import"]
    image_pattern = _CFG["panoramic"]["image_pattern"]

class _Sam3:
    device = _CFG["sam3"]["device"]
    min_score = _CFG["sam3"]["min_score"]
    simplify_eps = _CFG["sam3"]["simplify_eps"]
    min_contour_area = _CFG["sam3"]["min_contour_area"]

class _Api:
    url = _CFG["api"]["url"]
    model = _CFG["api"]["model"]
    concurrent_requests = _CFG["api"]["concurrent_requests"]
    timeout = _CFG["api"]["timeout"]
    max_retries = _CFG["api"]["max_retries"]

class _Lidar:
    laz_dir = Path(_CFG["lidar"]["laz_dir"])
    crs_epsg = _CFG["lidar"]["crs_epsg"]
    max_distance = _CFG["lidar"]["max_distance"]
    outlier_sigma = _CFG["lidar"]["outlier_sigma"]
    min_points = _CFG["lidar"]["min_points"]

def _load_api_key(service):
    key = _Paths.api_keys.get(service)
    if key is None:
        raise KeyError(f"No API key for '{service}'")
    return key

# Detection config (compatible with existing code)
CLASS_CONFIG = {}
for _cls, _cc in _CLASSES_CFG.items():
    CLASS_CONFIG[_cls] = {
        "prompts": _cc["prompts"],
        "iou_dedup": _cc["iou_dedup"],
        "crop_top": _cc["crop_top"],
        "crop_bottom": _cc["crop_bottom"],
        "dedup_radius": _cc["dedup_radius"],
        "max_ray_dist": _cc["max_ray_dist"],
    }
    if "min_score" in _cc:
        CLASS_CONFIG[_cls]["min_score"] = _cc["min_score"]
    if _cc.get("az_bottom"):
        CLASS_CONFIG[_cls]["az_bottom"] = True
    CLASS_CONFIG[_cls]["positioning"] = _cc.get("positioning", "triangulation")
    if "lidar" in _cc:
        CLASS_CONFIG[_cls]["lidar"] = _cc["lidar"]
    if "building" in _cc:
        CLASS_CONFIG[_cls]["building"] = _cc["building"]

ALL_CLASSES = tuple(_CLASSES_CFG.keys())

# Classification config
SUBCLASS_CONFIG: dict[str, dict] = {}
for _cls, _cc in _CLASSES_CFG.items():
    if "classify" in _cc:
        SUBCLASS_CONFIG[_cls] = {
            "subclasses": _cc["classify"]["subclasses"],
            "prompt": _cc["classify"]["prompt"],
        }
        if "extra_fields" in _cc["classify"]:
            SUBCLASS_CONFIG[_cls]["extra_fields"] = _cc["classify"]["extra_fields"]

# Tracking overrides (derived from JSON)
DEDUP_RADIUS_OVERRIDE: dict[str, float] = {
    _cls: _cc["track_dedup_radius"]
    for _cls, _cc in _CLASSES_CFG.items()
    if "track_dedup_radius" in _cc
}

CROSS_DEDUP_RADIUS: dict[str, float] = {
    _cls: _cc["cross_dedup_radius"]
    for _cls, _cc in _CLASSES_CFG.items()
    if "cross_dedup_radius" in _cc
}

CLASSIFY_KEEP: dict[str, set[str]] = {
    _cls: set(_cc["classify"]["keep_only"])
    for _cls, _cc in _CLASSES_CFG.items()
    if "classify" in _cc and "keep_only" in _cc["classify"]
}

# General constants from gRun.json
AZ_PREDICT_TOL = _CFG["tracking"]["az_predict_tol_deg"]
ACTIVE_WINDOW  = _CFG["tracking"]["active_window"]
CAM_H          = _CFG["tracking"]["camera_height_m"]
MAX_TRI_ERROR  = _CFG["tracking"]["max_tri_error_m"]

MOSAIC_COLS      = _CFG["mosaic"]["cols"]
MOSAIC_ROWS      = _CFG["mosaic"]["rows"]
MOSAIC_TILE_SIZE = _CFG["mosaic"]["tile_size_px"]
MOSAIC_LABEL_H   = _CFG["mosaic"]["label_height_px"]

CROP_PAD     = _CFG["crop"]["pad_px"]
TARGET_H     = _CFG["crop"]["target_height_px"]
MAX_STRIP_W  = _CFG["crop"]["max_strip_width_px"]

MATCH_PROMPT = _CFG["vlm"]["match_prompt"]

del _cls, _cc  # clean up loop variables

# ═══════════════════════════════════════════════════════════════════════════════
# SAM3 Detector (self-contained)
# ═══════════════════════════════════════════════════════════════════════════════

class SAM3Detector:
    """Wraps SAM3 model for text-prompted segmentation."""

    def __init__(self, device: str | None = None, checkpoint: str | None = None,
                 use_bf16: bool = True):
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        import sam3 as _sam3_pkg

        if device is None:
            device = _Sam3.device
        print(f"Loading SAM3 model...")
        # Resolve BPE path explicitly (pkg_resources fails with editable installs)
        _bpe_candidates = [
            Path(_sam3_pkg.__path__[0]) / "assets" / "bpe_simple_vocab_16e6.txt.gz",
            _Paths.sam3_repo / "assets" / "bpe_simple_vocab_16e6.txt.gz",
        ]
        _bpe_path = next((str(p) for p in _bpe_candidates if p.exists()), None)
        if checkpoint:
            self.model = build_sam3_image_model(
                bpe_path=_bpe_path, checkpoint_path=checkpoint, load_from_HF=False,
            )
        else:
            self.model = build_sam3_image_model(bpe_path=_bpe_path)

        # BF16 autocast on supported GPUs — faster on Ampere+
        self._bf16 = use_bf16 and torch.cuda.is_bf16_supported()
        if self._bf16:
            print(f"  BF16 autocast enabled")

        self.processor = Sam3Processor(self.model)
        self.device = device
        self._cached_state = None
        self._cached_image_id = None
        dev_name = next(self.model.parameters()).device
        vram = torch.cuda.memory_allocated() / 1024**3
        print(f"  SAM3 ready on {dev_name} ({vram:.2f} GB VRAM)")

    def set_image(self, image: Image.Image) -> None:
        img_id = id(image)
        if img_id != self._cached_image_id:
            with torch.inference_mode(), torch.amp.autocast("cuda", enabled=self._bf16, dtype=torch.bfloat16):
                self._cached_state = self.processor.set_image(image)
            self._cached_image_id = img_id

    def detect_prompt(self, prompt: str, min_score: float = 0.08):
        if self._cached_state is None:
            raise RuntimeError("Call set_image() first")
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=self._bf16, dtype=torch.bfloat16):
            output = self.processor.set_text_prompt(state=self._cached_state, prompt=prompt)
        masks = output["masks"]
        boxes = output["boxes"]
        scores = output["scores"]
        if torch.is_tensor(masks):
            masks = masks.cpu().numpy()
        if torch.is_tensor(boxes):
            boxes = boxes.cpu().numpy()
        if torch.is_tensor(scores):
            scores = scores.cpu().float().numpy()
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]
        keep = scores >= min_score
        return masks[keep], boxes[keep], scores[keep]

# ═══════════════════════════════════════════════════════════════════════════════
# Image processing utilities
# ═══════════════════════════════════════════════════════════════════════════════

def mask_to_polygon(mask: np.ndarray, simplify_eps: float = 2.0,
                    min_area: int = 50) -> list[list[int]] | None:
    """Binary mask → simplified polygon via contour detection."""
    mask_u8 = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < min_area:
        return None
    contour = cv2.approxPolyDP(contour, simplify_eps, True)
    pts = contour.squeeze().tolist()
    if isinstance(pts[0], int):
        pts = [pts]
    return pts


def bbox_from_mask(mask: np.ndarray) -> list[float]:
    ys, xs = np.where(mask > 0)
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def bbox_iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compute_azimuth(bbox: list[float], img_width: int, heading: float,
                    mask_cx: float | None = None) -> float:
    """Azimuth (degrees clockwise from north) in equirectangular panorama.

    Ladybug panoramas are stored with mirrored horizontal axis,
    so we invert cx to get the correct bearing.

    If mask_cx is provided (median X of segmentation mask pixels in global
    coords), it is used instead of bbox center — much more precise for
    narrow vertical objects like poles.
    """
    cx = mask_cx if mask_cx is not None else (bbox[0] + bbox[2]) / 2.0
    return round(((img_width - cx) / img_width * 360.0 + heading) % 360.0, 1)


def nms_dedup(features: list[dict], iou_threshold: float = 0.5) -> list[dict]:
    """NMS deduplication: keep highest-confidence, remove overlapping same-class."""
    if not features:
        return features
    features = sorted(features, key=lambda f: f["properties"]["confidence"], reverse=True)
    keep = []
    for feat in features:
        bbox = feat["properties"]["bbox"]
        cls = feat["properties"]["class"]
        dup = False
        for kept in keep:
            if kept["properties"]["class"] != cls:
                continue
            if bbox_iou(bbox, kept["properties"]["bbox"]) > iou_threshold:
                dup = True
                break
        if not dup:
            keep.append(feat)
    return keep

# ═══════════════════════════════════════════════════════════════════════════════
# Panoramic tile splitting
# ═══════════════════════════════════════════════════════════════════════════════

def split_tiles(image: Image.Image, n_tiles: int, overlap_px: int,
                crop_top: float, crop_bottom: float):
    """Split equirectangular panorama into vertical tiles with vertical crop.

    Returns: list of (tile_image, x_offset, y_offset, overlap_px)
    """
    w, h = image.size
    tile_w = w // n_tiles
    y_top = int(h * crop_top)
    y_bot = int(h * crop_bottom)
    crop_h = y_bot - y_top

    tiles = []
    for i in range(n_tiles):
        x_start = i * tile_w - overlap_px
        x_end = (i + 1) * tile_w + overlap_px

        if x_start < 0 or x_end > w:
            parts = []
            if x_start < 0:
                parts.append(image.crop((w + x_start, y_top, w, y_bot)))
                parts.append(image.crop((0, y_top, x_end, y_bot)))
            else:
                parts.append(image.crop((x_start, y_top, w, y_bot)))
                parts.append(image.crop((0, y_top, x_end - w, y_bot)))
            total_w = sum(p.size[0] for p in parts)
            tile = Image.new("RGB", (total_w, crop_h))
            offset = 0
            for p in parts:
                tile.paste(p, (offset, 0))
                offset += p.size[0]
        else:
            tile = image.crop((x_start, y_top, x_end, y_bot))

        tiles.append((tile, i * tile_w, y_top, overlap_px))

    return tiles


def split_tiles_2d(image: Image.Image, tile_size: int, overlap_frac: float,
                   crop_top: float, crop_bottom: float):
    """Split panorama into a 2D grid of ~tile_size × tile_size tiles.

    Returns: list of (tile_image, x_offset, y_offset, x_overlap_px)
    Same tuple format as split_tiles so detect_image works unchanged.
    """
    w, h = image.size
    y_top = int(h * crop_top)
    y_bot = int(h * crop_bottom)
    crop_h = y_bot - y_top

    n_cols = max(1, round(w / tile_size))
    n_rows = max(1, round(crop_h / tile_size))
    stride_x = w / n_cols
    stride_y = crop_h / n_rows
    overlap_px = int(tile_size * overlap_frac)

    tiles = []
    for row in range(n_rows):
        for col in range(n_cols):
            x_origin = int(col * stride_x)
            x_end_logical = int((col + 1) * stride_x)

            y_start_local = max(0, int(row * stride_y) - overlap_px)
            y_end_local = min(crop_h, int((row + 1) * stride_y) + overlap_px)
            y_start_abs = y_top + y_start_local
            y_end_abs = y_top + y_end_local

            x_start = x_origin - overlap_px
            x_end = x_end_logical + overlap_px

            # Handle panoramic x wrapping
            if x_start < 0 or x_end > w:
                parts = []
                if x_start < 0:
                    parts.append(image.crop((w + x_start, y_start_abs, w, y_end_abs)))
                    parts.append(image.crop((0, y_start_abs, x_end, y_end_abs)))
                else:
                    parts.append(image.crop((x_start, y_start_abs, w, y_end_abs)))
                    parts.append(image.crop((0, y_start_abs, x_end - w, y_end_abs)))
                tile_h = y_end_abs - y_start_abs
                total_w = sum(p.size[0] for p in parts)
                tile = Image.new("RGB", (total_w, tile_h))
                offset = 0
                for p in parts:
                    tile.paste(p, (offset, 0))
                    offset += p.size[0]
            else:
                tile = image.crop((x_start, y_start_abs, x_end, y_end_abs))

            tiles.append((tile, x_origin, y_start_abs, overlap_px))

    return tiles

# ═══════════════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_locations(run_dir: Path) -> dict:
    """Load camera locations from import_locations.csv."""
    csv_path = run_dir / _Panoramic.subfolder_import / "import_locations.csv"
    if not csv_path.exists():
        print(f"  WARNING: {csv_path} not found")
        return {}
    locs = {}
    with open(csv_path) as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            name = row.get("Ladybug_panoramic", "").strip()
            if not name:
                continue
            try:
                locs[name + ".jpg"] = {
                    "lat": float(row["Latitude (deg)"]),
                    "lon": float(row["Longitude (deg)"]),
                    "alt": float(row["Altitude (m)"]),
                    "heading": float(row["Heading (deg)"]),
                    "pitch": float(row.get("Pitch (deg)", 0)),
                    "roll": float(row.get("Roll (deg)", 0)),
                }
            except (ValueError, KeyError):
                continue
    return locs


def find_run_dir(run_query: str) -> Path:
    """Find run directory matching query."""
    runs_dir = _Paths.runs_dir
    exact = runs_dir / run_query
    if exact.is_dir():
        return exact
    for d in sorted(runs_dir.iterdir()):
        if d.is_dir() and run_query.lower() in d.name.lower():
            return d
    raise FileNotFoundError(f"No run directory matching '{run_query}' in {runs_dir}")


def _numeric_key(name) -> int:
    m = re.search(r"(\d+)", str(name))
    return int(m.group(1)) if m else 0

def _save_geojson(path: Path, features: list[dict], metadata: dict) -> None:
    """Write a GeoJSON FeatureCollection to disk."""
    geojson = {
        "type": "FeatureCollection",
        "properties": metadata,
        "features": features,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(geojson, f)

def _prefetch_image(path: Path) -> Image.Image:
    """Load and decode a panoramic image (CPU, called from prefetch thread)."""
    return Image.open(path).convert("RGB")

# ═══════════════════════════════════════════════════════════════════════════════
# Stage 1: SAM3 Detection
# ═══════════════════════════════════════════════════════════════════════════════

def _prefetch_image(path: Path) -> Image.Image:
    """Load and decode a panoramic image (CPU, called from prefetch thread)."""
    return Image.open(path).convert("RGB")


def _fmt_time(seconds: float) -> str:
    """Format seconds as H:MM:SS or M:SS."""
    s = int(seconds)
    if s >= 3600:
        return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"
    return f"{s // 60}:{s % 60:02d}"


def _progress_bar(current: int, total: int, t_start: float,
                  det_count: int, width: int = 30) -> str:
    """Render an inline progress bar with elapsed / ETA."""
    frac = current / total if total else 0
    filled = int(width * frac)
    bar = "█" * filled + "░" * (width - filled)
    elapsed = time.time() - t_start
    if current > 0:
        eta = elapsed / current * (total - current)
        eta_str = _fmt_time(eta)
    else:
        eta_str = "—"
    return (f"\r  [{bar}] {current}/{total} "
            f"({frac*100:4.1f}%)  {det_count} det  "
            f"elapsed {_fmt_time(elapsed)}  ETA {eta_str}  ")


def detect_image(
    detector: SAM3Detector,
    img_path: Path,
    loc: dict,
    classes: list[str],
    prompts: list[dict],
    crop_top: float | None = None,
    crop_bottom: float | None = None,
    n_tiles: int = 6,
    tile_overlap: float = 0.05,
    min_score: float = 0.08,
    preloaded_image: Image.Image | None = None,
    tile_size: int | None = None,
) -> dict[str, list[dict]]:
    """Detect all classes in a single panoramic image.

    Single SAM3 pass: encode each tile once, run all prompts on it.
    When crop_top/crop_bottom are None, prompts are grouped by per-class
    crop region so each class sees only its relevant image strip.
    Returns {class_name: [features]}.
    """
    image = preloaded_image if preloaded_image is not None else _prefetch_image(img_path)
    w, h = image.size

    # Group prompts by crop region
    if crop_top is not None and crop_bottom is not None:
        crop_groups = {(crop_top, crop_bottom): prompts}
    else:
        crop_groups = defaultdict(list)
        for p in prompts:
            ct = crop_top if crop_top is not None else CLASS_CONFIG[p["class"]]["crop_top"]
            cb = crop_bottom if crop_bottom is not None else CLASS_CONFIG[p["class"]]["crop_bottom"]
            crop_groups[(ct, cb)].append(p)

    # Phase A: run all GPU inference, collect raw results
    raw_results: list[tuple[np.ndarray, np.ndarray, float, str, int, int, int]] = []

    for (ct, cb), group_prompts in crop_groups.items():
        if tile_size is not None:
            tiles = split_tiles_2d(image, tile_size, tile_overlap, ct, cb)
        else:
            tile_w = w // n_tiles
            overlap_px = int(tile_w * tile_overlap) if n_tiles > 1 else 0
            tiles = split_tiles(image, n_tiles, overlap_px, ct, cb)

        for tile_img, tile_x_origin, tile_y_origin, tile_olap in tiles:
            detector.set_image(tile_img)
            x_remap = tile_x_origin - tile_olap

            for p in group_prompts:
                try:
                    p_min = p.get("min_score", min_score)
                    masks, boxes, scores = detector.detect_prompt(p["prompt"], p_min)
                except Exception:
                    continue
                for i in range(len(scores)):
                    raw_results.append((
                        masks[i], boxes[i], float(scores[i]),
                        p["class"], x_remap, tile_y_origin, tile_olap,
                    ))

    # Phase B: CPU post-processing in batch (after GPU is done)
    all_features = []
    det_counter = 0
    lon, lat = loc["lon"], loc["lat"]
    heading = loc["heading"]
    stem = img_path.stem
    img_name = img_path.name

    for mask, box, score, cls, x_remap, y_off, _olap in raw_results:
        # Use SAM3 boxes directly (x1, y1, x2, y2) — skip np.where
        bx1, by1, bx2, by2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        bbox = [
            (bx1 + x_remap) % w,
            by1 + y_off,
            (bx2 + x_remap) % w,
            by2 + y_off,
        ]
        if bbox[0] > bbox[2]:
            continue

        det_counter += 1
        polygon_local = mask_to_polygon(mask)

        polygon = None
        if polygon_local:
            polygon = [
                [int((pt[0] + x_remap) % w), pt[1] + y_off]
                for pt in polygon_local
            ]

        poly_norm = None
        if polygon:
            poly_norm = [
                [round(pt[0] / w, 7), round(pt[1] / h, 7)]
                for pt in polygon
            ]

        det_id = f"sam3_{cls}_{stem}_{det_counter:04d}"

        # Use mask median X for azimuth — much more precise than bbox center
        # for narrow vertical objects (poles, signs)
        mask_cx = None
        mask_xs = np.where(mask)[1]
        if len(mask_xs) > 0:
            mask_cx = float(np.median((mask_xs.astype(np.float64) + x_remap) % w))
        azimuth = compute_azimuth(bbox, w, heading, mask_cx=mask_cx)

        all_features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [lon, lat],
            },
            "properties": {
                "id": det_id,
                "class": cls + "_raw",
                "layer": "detections",
                "source": "sam3",
                "confidence": round(score, 4),
                "source_image": img_name,
                "bbox": [round(b, 2) for b in bbox],
                "polygon": polygon,
                "polygon_normalized": poly_norm,
                "azimuth": azimuth,
                "mask_cx": round(mask_cx, 2) if mask_cx is not None else None,
            },
        })

    image.close()

    # NMS dedup across tiles, then split by class with per-class IoU
    result: dict[str, list[dict]] = {}
    for cls in classes:
        iou_thr = CLASS_CONFIG[cls]["iou_dedup"]
        cls_feats = [f for f in all_features if f["properties"]["class"] == cls + "_raw"]
        cls_feats = nms_dedup(cls_feats, iou_thr)
        if cls_feats:
            result[cls] = cls_feats
    return result

def _spatial_dedup(features: list[dict], radius: float) -> list[dict]:
    """Greedy spatial deduplication: keep best confidence, merge nearby."""
    if len(features) < 2:
        return features
    features = sorted(features, key=lambda f: -f["properties"].get("n_views", 0))
    keep = []
    for feat in features:
        ux = feat["properties"]["utm_x"]
        uy = feat["properties"]["utm_y"]
        dup = False
        for kept in keep:
            kx = kept["properties"]["utm_x"]
            ky = kept["properties"]["utm_y"]
            if math.hypot(ux - kx, uy - ky) < radius:
                dup = True
                # Merge detection_ids into keeper
                for d in feat["properties"].get("detection_ids", []):
                    if d not in kept["properties"]["detection_ids"]:
                        kept["properties"]["detection_ids"].append(d)
                kept["properties"]["n_views"] = max(
                    kept["properties"]["n_views"],
                    feat["properties"]["n_views"],
                )
                break
        if not dup:
            keep.append(feat)
    return keep


# ═══════════════════════════════════════════════════════════════════════════
# Classification (from gClassify.py)
# ═══════════════════════════════════════════════════════════════════════════

def _base_class(cls: str) -> str:
    """Strip _raw/_raw_lidar/_lidar suffixes to get base class for SUBCLASS_CONFIG lookup."""
    for suffix in ("_raw_lidar", "_raw", "_lidar"):
        if cls.endswith(suffix):
            return cls.removesuffix(suffix)
    return cls

# ---------------------------------------------------------------------------
# Image cropping
# ---------------------------------------------------------------------------

def crop_from_image(
    image: Image.Image,
    bbox: list[float],
    padding: float = 0.15,
    max_size: int = 512,
    jpeg_quality: int = 85,
) -> Image.Image:
    """Crop bbox with padding from a panoramic PIL Image, return as PIL Image."""
    w, h = image.size
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    pad_x, pad_y = bw * padding, bh * padding

    cx1 = max(0, int(x1 - pad_x))
    cy1 = max(0, int(y1 - pad_y))
    cx2 = min(w, int(x2 + pad_x))
    cy2 = min(h, int(y2 + pad_y))

    crop = image.crop((cx1, cy1, cx2, cy2))
    cw, ch = crop.size
    if cw > max_size or ch > max_size:
        scale = max_size / max(cw, ch)
        crop = crop.resize((int(cw * scale), int(ch * scale)), Image.LANCZOS)
    return crop

# ---------------------------------------------------------------------------
# Batch image loading (group by source_image, load once each)
# ---------------------------------------------------------------------------

def load_all_crops(
    features: list[dict],
    images_dir: Path,
    padding: float,
    max_crop_size: int,
) -> list[Image.Image | None]:
    """Load crops for all features, grouping by source_image for efficiency."""
    # Group feature indices by source image
    by_image: dict[str, list[int]] = defaultdict(list)
    for i, feat in enumerate(features):
        src = feat["properties"].get("source_image")
        if src:
            by_image[src].append(i)

    crops: list[Image.Image | None] = [None] * len(features)

    def _load_and_crop(image_name: str, indices: list[int]) -> list[tuple[int, Image.Image | None]]:
        img_path = images_dir / image_name
        if not img_path.exists():
            log.warning("Image not found: %s", img_path)
            return [(idx, None) for idx in indices]
        img = Image.open(img_path)
        img.load()
        results = []
        for idx in indices:
            bbox = features[idx]["properties"].get("bbox")
            if bbox is None:
                results.append((idx, None))
                continue
            try:
                c = crop_from_image(img, bbox, padding=padding, max_size=max_crop_size)
                results.append((idx, c))
            except Exception as e:
                log.warning("Crop failed for %s idx %d: %s", image_name, idx, e)
                results.append((idx, None))
        img.close()
        return results

    unique_images = list(by_image.keys())
    log.info("Loading crops from %d unique images for %d features ...", len(unique_images), len(features))

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            pool.submit(_load_and_crop, img_name, idxs): img_name
            for img_name, idxs in by_image.items()
        }
        for future in futures:
            for idx, crop_img in future.result():
                crops[idx] = crop_img

    n_ok = sum(1 for c in crops if c is not None)
    log.info("Loaded %d/%d crops successfully", n_ok, len(features))
    return crops

# ---------------------------------------------------------------------------
# Mosaic building
# ---------------------------------------------------------------------------

def _load_font(size: int = 16) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Try to load DejaVuSans-Bold, fall back to default."""
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()

def build_mosaic(
    crop_images: list[Image.Image | None],
    global_offset: int,
) -> Image.Image:
    """
    Compose up to MOSAIC_COLS×MOSAIC_ROWS crops into a numbered mosaic grid.
    Returns a single PIL Image.
    """
    tile_w = MOSAIC_TILE_SIZE
    tile_h = MOSAIC_TILE_SIZE + MOSAIC_LABEL_H
    mosaic_w = MOSAIC_COLS * tile_w
    mosaic_h = MOSAIC_ROWS * tile_h
    mosaic = Image.new("RGB", (mosaic_w, mosaic_h), (40, 40, 40))
    draw = ImageDraw.Draw(mosaic)
    font = _load_font(16)

    for slot, crop_img in enumerate(crop_images):
        col = slot % MOSAIC_COLS
        row = slot // MOSAIC_COLS
        x0 = col * tile_w
        y0 = row * tile_h

        # Draw label bar
        label = f"#{global_offset + slot:03d}"
        draw.rectangle([x0, y0, x0 + tile_w - 1, y0 + MOSAIC_LABEL_H - 1], fill=(20, 20, 20))
        draw.text((x0 + 4, y0 + 3), label, fill=(255, 255, 0), font=font)

        # Paste crop (resized to tile size)
        if crop_img is not None:
            resized = crop_img.resize((tile_w, tile_w), Image.LANCZOS)
            mosaic.paste(resized, (x0, y0 + MOSAIC_LABEL_H))
        else:
            # Grey placeholder with "N/A"
            draw.rectangle(
                [x0, y0 + MOSAIC_LABEL_H, x0 + tile_w - 1, y0 + tile_h - 1],
                fill=(80, 80, 80),
            )
            draw.text((x0 + tile_w // 2 - 15, y0 + tile_h // 2), "N/A", fill=(160, 160, 160), font=font)

    return mosaic

def mosaic_to_base64(mosaic: Image.Image, jpeg_quality: int = 85) -> str:
    """Encode mosaic as base64 JPEG."""
    buf = io.BytesIO()
    mosaic.save(buf, format="JPEG", quality=jpeg_quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

# ---------------------------------------------------------------------------
# Gemini response parsing
# ---------------------------------------------------------------------------

def _parse_response(text: str) -> list[dict]:
    """Extract JSON array from Gemini response text (strip markdown fences)."""
    text = text.strip()
    # Strip markdown code fences
    if "```" in text:
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()

    # Try direct parse as array
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            return [obj]
    except (json.JSONDecodeError, ValueError):
        pass

    # Try to find JSON array in text
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if m:
        try:
            arr = json.loads(m.group())
            if isinstance(arr, list):
                return arr
        except (json.JSONDecodeError, ValueError):
            pass

    # Try to find individual JSON objects
    results = []
    for m in re.finditer(r"\{[^}]+\}", text):
        try:
            results.append(json.loads(m.group()))
        except (json.JSONDecodeError, ValueError):
            continue
    if results:
        return results

    log.warning("Could not parse response: %s", text[:200])
    return []

# ---------------------------------------------------------------------------
# API: classify a single mosaic
# ---------------------------------------------------------------------------

def _build_mosaic_prompt(class_name: str, ids: list[str]) -> str:
    """Build the classification prompt for a mosaic grid."""
    config = SUBCLASS_CONFIG[_base_class(class_name)]
    subclass_list = ", ".join(config["subclasses"] + ["false_positive"])
    ids_str = ", ".join(ids)

    extra = ""
    if class_name == "road_sign":
        extra = (
            '\nFor each crop also determine "sign_type" (short snake_case, e.g. speed_limit, '
            'no_entry, stop, direction_sign, no_parking, pedestrian_crossing, keep_right, unknown, pole_only).\n'
            'If speed_limit, include "speed_value" (integer km/h).\n'
        )

    prompt = (
        f"Classify each numbered {class_name.replace('_', ' ')} crop in this grid.\n"
        f"For each ID, determine the subclass from: {subclass_list}\n"
        f"If NOT a real {class_name.replace('_', ' ')}, set subclass to \"false_positive\".\n"
        f"{config['prompt']}\n"
        f"{extra}"
        f"IDs: {ids_str}\n\n"
        f"Respond ONLY with a JSON array:\n"
        f'[{{"id": "#000", "subclass": "...", "confidence": 0.0-1.0, "description": "brief description"}}]\n'
    )
    return prompt

async def classify_mosaic(
    client: httpx.AsyncClient,
    mosaic_b64: str,
    prompt_text: str,
    api_url: str,
    api_model: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    max_retries: int,
    semaphore: asyncio.Semaphore,
    mosaic_id: str,
) -> list[dict]:
    """Send one mosaic to Gemini, return parsed classification array."""
    payload = {
        "model": api_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{mosaic_b64}"},
                    },
                ],
            },
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    for attempt in range(max_retries):
        async with semaphore:
            try:
                resp = await client.post(
                    api_url, json=payload, headers=headers, timeout=timeout,
                )
                if resp.status_code == 429:
                    wait = min(2 ** attempt * 2, 30)
                    log.warning("[%s] Rate limited, wait %ds", mosaic_id, wait)
                    await asyncio.sleep(wait)
                    continue
                if resp.status_code != 200:
                    log.warning("[%s] HTTP %d: %s", mosaic_id, resp.status_code, resp.text[:200])
                    if attempt < max_retries - 1:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    return []

                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                return _parse_response(content)

            except (httpx.TimeoutException, httpx.ConnectError) as e:
                log.warning("[%s] Network error (attempt %d): %s", mosaic_id, attempt + 1, e)
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                return []

    return []


# ═══════════════════════════════════════════════════════════════════════════
# Tracking (from gTrack2.py)
# ═══════════════════════════════════════════════════════════════════════════

def _build_match_prompt(cls: str, n_candidates: int, classify: bool = False) -> str:
    """Build match prompt, optionally appending subclass classification request."""
    prompt = MATCH_PROMPT.replace("{n}", str(n_candidates))
    if not classify or cls not in SUBCLASS_CONFIG:
        return prompt

    config = SUBCLASS_CONFIG[cls]
    subclass_list = ", ".join(config["subclasses"] + ["false_positive"])

    # Build extra fields for JSON response
    extra_fields = config.get("extra_fields", [])
    extra_json = ""
    extra_instructions = ""
    if cls == "road_sign":
        extra_json = ', "sign_type": "speed_limit", "speed_value": 30'
        extra_instructions = (
            '\nAlso determine "sign_type" using a specific snake_case label:\n'
            '  speed_limit, no_parking, no_entry, no_stopping, one_way, keep_right, keep_left,\n'
            '  mandatory_direction, stop, yield, pedestrian_crossing, parking, ztl,\n'
            '  direction_sign, street_name, highway_info, dead_end, unknown, pole_only\n'
            'If speed_limit, also include "speed_value" (integer km/h).\n'
            'If the sign face is not visible (back of sign), use sign_type="unknown".\n'
        )

    # Replace the JSON instruction to include subclass field
    old_json = '{"match": "#1" or "#2" or ... or "new", "confidence": 0.0-1.0, "reason": "brief"}'
    new_json = '{"match": "#1" or "new", "confidence": 0.0-1.0, "subclass": "<type>"' + extra_json + ', "reason": "brief"}'
    prompt = prompt.replace(old_json, new_json)

    # Insert classification instruction before the "Respond ONLY" line
    classify_block = (
        f"\nAlso classify the object in #0.\n"
        f"Subclass options for {cls}: {subclass_list}\n"
        f"{extra_instructions}"
    )
    prompt = prompt.replace("\nRespond ONLY", classify_block + "\nRespond ONLY")
    return prompt


# ═══════════════════════════════════════════════════════════════════════════════
# Azimuth with full pose correction (heading + pitch + roll)
# ═══════════════════════════════════════════════════════════════════════════════

def _corrected_azimuth(
    cx: float, cy: float,
    img_w: int, img_h: int,
    heading: float, pitch: float, roll: float,
) -> float:
    """Azimuth from equirectangular pixel corrected for pitch and roll.

    Converts pixel (cx, cy) to a 3D ray in body frame, applies roll then
    pitch rotation to get the world-frame ray, projects to horizontal
    plane, and adds heading.

    Conventions (matching Beexact IMU):
      - heading:  degrees CW from north
      - pitch:    degrees, positive = nose up
      - roll:     degrees, positive = right side down
      - Panorama: standard equirectangular (center = forward)
    """
    # Pixel → spherical in body frame
    # Standard equirectangular: cx=0 → behind-left, cx=W/2 → forward, cx=W → behind-right
    theta = (cx / img_w * 2.0 * math.pi) - math.pi   # horizontal angle, 0 at center
    phi = (0.5 - cy / img_h) * math.pi              # elevation

    # Direction vector in body-local ENU (East, North, Up)
    e = math.cos(phi) * math.sin(theta)
    n = math.cos(phi) * math.cos(theta)
    u = math.sin(phi)

    # Roll: rotation around N (forward) axis
    # Positive roll = right side down → E rotates toward -U
    r = math.radians(roll)
    cr, sr = math.cos(r), math.sin(r)
    e1 = cr * e + sr * u
    n1 = n
    u1 = -sr * e + cr * u

    # Pitch: rotation around E (right) axis
    # Positive pitch = nose up → N rotates toward U
    p = math.radians(pitch)
    cp, sp = math.cos(p), math.sin(p)
    e2 = e1
    n2 = cp * n1 - sp * u1
    u2 = sp * n1 + cp * u1

    # Horizontal bearing in body frame, then add heading
    az = math.degrees(math.atan2(e2, n2)) + heading
    return round(az % 360.0, 1)


def _observation_corrected_azimuth(
    feat: dict, loc: dict, img_w: int, img_h: int,
    use_bottom: bool = False,
) -> float:
    """Compute pitch/roll-corrected azimuth for a detection feature.

    Uses mask_cx directly from gDetect properties when available (no
    round-trip through azimuth→pixel→azimuth). Falls back to recovering
    pixel X from stored azimuth for legacy gDetect output without mask_cx.

    If use_bottom=True, uses the bottom of the bbox (y2) instead of center
    for the vertical component — better for tall objects like trees where
    the base (trunk) is the true ground position.
    """
    props = feat["properties"]
    heading = loc["heading"]
    pitch = loc.get("pitch", 0.0)
    roll = loc.get("roll", 0.0)

    # Improvement A: use mask_cx directly when available
    mask_cx = props.get("mask_cx")
    if mask_cx is not None:
        cx = mask_cx
    else:
        # Fallback: recover mask_cx from gDetect's azimuth formula
        stored_az = props["azimuth"]
        cx = img_w * (1.0 - ((stored_az - heading) % 360.0) / 360.0)

    # Vertical position: bottom of bbox (trunk) or center
    bbox = props["bbox"]
    cy = bbox[3] if use_bottom else (bbox[1] + bbox[3]) / 2.0

    return _corrected_azimuth(cx, cy, img_w, img_h, heading, pitch, roll)


# ═══════════════════════════════════════════════════════════════════════════════
# Triangulation with outlier rejection
# ═══════════════════════════════════════════════════════════════════════════════

def _solve_bearings(positions, bearings):
    """Least-squares bearing intersection. Returns (px, py, errors) or None."""
    n = len(positions)
    if n < 2:
        return None

    A = np.zeros((n, 2))
    b = np.zeros(n)
    for i in range(n):
        cx, cy = positions[i]
        sa = math.sin(bearings[i])
        ca = math.cos(bearings[i])
        A[i, 0] = ca
        A[i, 1] = -sa
        b[i] = cx * ca - cy * sa

    try:
        result, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None

    px, py = float(result[0]), float(result[1])

    errors = []
    for i in range(n):
        cx, cy = positions[i]
        sa = math.sin(bearings[i])
        ca = math.cos(bearings[i])
        errors.append(abs((px - cx) * ca - (py - cy) * sa))

    return px, py, errors


def triangulate_observations(
    observations: list[dict],
    locations: dict,
    wgs_to_utm,
) -> dict | None:
    """Least-squares bearing triangulation with leave-one-out outlier rejection.

    Improvement B: after initial solve, if n >= 3 and worst error > 2x median,
    tries removing the worst outlier. Accepts removal only if mean error
    improves by > 30%. Max 1 removal (conservative).
    """
    positions = []
    bearings = []
    for obs in observations:
        loc = locations.get(obs["source_image"])
        if loc is None:
            continue
        cam_x, cam_y = wgs_to_utm.transform(loc["lon"], loc["lat"])
        az_rad = math.radians(obs["azimuth"])
        positions.append((cam_x, cam_y))
        bearings.append(az_rad)

    n = len(positions)
    if n < 2:
        return None

    result = _solve_bearings(positions, bearings)
    if result is None:
        return None

    px, py, errors = result
    n_outliers_removed = 0

    # Leave-one-out outlier rejection (max 1 removal)
    if n >= 3:
        median_err = float(np.median(errors))
        worst_idx = int(np.argmax(errors))
        worst_err = errors[worst_idx]

        if median_err > 0 and worst_err > 2.0 * median_err:
            # Try solving without the worst observation
            pos_reduced = [p for i, p in enumerate(positions) if i != worst_idx]
            bear_reduced = [b for i, b in enumerate(bearings) if i != worst_idx]

            result2 = _solve_bearings(pos_reduced, bear_reduced)
            if result2 is not None:
                px2, py2, errors2 = result2
                mean_orig = float(np.mean(errors))
                mean_reduced = float(np.mean(errors2))

                if mean_orig > 0 and (mean_orig - mean_reduced) / mean_orig > 0.30:
                    # Accept the removal
                    px, py, errors = px2, py2, errors2
                    n = len(errors)
                    n_outliers_removed = 1

    return {
        "utm_x": px,
        "utm_y": py,
        "error_m": round(float(np.mean(errors)), 2),
        "n_views": n,
        "n_outliers_removed": n_outliers_removed,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Track data structure
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Track:
    track_id: str                           # "trk_lamp_post_0001"
    obj_class: str                          # "lamp_post"
    observations: list[dict] = field(default_factory=list)
    last_crop_b64: str | None = None        # JPEG b64 of most recent crop
    last_image_index: int = 0               # for active-window filtering
    last_azimuth: float = 0.0               # degrees, for azimuth prediction
    est_utm_x: float | None = None          # updated after 2+ obs
    est_utm_y: float | None = None


# ═══════════════════════════════════════════════════════════════════════════════
# Crop / strip helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _crop_detection(img: Image.Image, bbox: list[float],
                    border_color: str = "lime") -> Image.Image | None:
    """Crop a detection bbox from a panoramic image with padded border."""
    w_img, h_img = img.size
    b = bbox
    x1 = max(0, int(b[0]) - CROP_PAD)
    y1 = max(0, int(b[1]) - CROP_PAD)
    x2 = min(w_img, int(b[2]) + CROP_PAD)
    y2 = min(h_img, int(b[3]) + CROP_PAD)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = img.crop((x1, y1, x2, y2))
    draw = ImageDraw.Draw(crop)
    bx1, by1 = int(b[0]) - x1, int(b[1]) - y1
    bx2, by2 = int(b[2]) - x1, int(b[3]) - y1
    draw.rectangle([bx1, by1, bx2, by2], outline=border_color, width=3)
    return crop


def make_match_strip(new_crop: Image.Image,
                     candidate_crops: list[Image.Image]) -> Image.Image:
    """Build a horizontal strip: #0 (yellow) = new, #1+ (green) = candidates."""
    margin = 6
    all_crops = [new_crop] + candidate_crops

    # Normalize to same height
    resized = []
    for crop in all_crops:
        cw, ch = crop.size
        scale = TARGET_H / ch
        new_w = max(1, int(cw * scale))
        resized.append(crop.resize((new_w, TARGET_H), Image.LANCZOS))

    total_w = sum(c.width for c in resized) + margin * (len(resized) + 1)
    strip = Image.new("RGB", (total_w, TARGET_H + 30), (30, 30, 30))
    draw = ImageDraw.Draw(strip)

    x = margin
    for i, crop in enumerate(resized):
        strip.paste(crop, (x, 0))
        label = f"#0 NEW" if i == 0 else f"#{i}"
        color = (255, 255, 0) if i == 0 else (200, 200, 200)
        draw.text((x + 2, TARGET_H + 4), label, fill=color)
        x += crop.width + margin

    # Scale down if too wide
    if strip.width > MAX_STRIP_W:
        scale = MAX_STRIP_W / strip.width
        strip = strip.resize(
            (MAX_STRIP_W, max(1, int(strip.height * scale))), Image.LANCZOS
        )
    return strip


def _strip_to_b64(strip: Image.Image, quality: int = 80) -> str:
    buf = io.BytesIO()
    strip.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _crop_to_b64(crop: Image.Image, quality: int = 80) -> str:
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ═══════════════════════════════════════════════════════════════════════════════
# Azimuth prediction
# ═══════════════════════════════════════════════════════════════════════════════

def _circular_diff_deg(a: float, b: float) -> float:
    """Absolute angular difference in degrees, handles wraparound."""
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def _predict_azimuth_from_track(
    track: Track,
    cam_x: float, cam_y: float,
    cam_lon: float, cam_lat: float,
    cam_heading: float,
    img_w: int, img_h: int,
    wgs_to_utm,
    locations: dict,
) -> float | None:
    """Predict what azimuth a track's object would have from a new camera.

    Returns predicted azimuth in degrees, or None if cannot predict.
    """
    # Case 1: track has UTM estimate (2+ observations triangulated)
    if track.est_utm_x is not None and track.est_utm_y is not None:
        dx = track.est_utm_x - cam_x
        dy = track.est_utm_y - cam_y
        bearing_rad = math.atan2(dx, dy)  # atan2(east, north) → bearing
        return math.degrees(bearing_rad) % 360.0

    # Case 2: single observation — project along last azimuth from last camera
    if track.observations:
        last_obs = track.observations[-1]
        last_loc = locations.get(last_obs["source_image"])
        if last_loc is None:
            return None

        last_cam_x, last_cam_y = wgs_to_utm.transform(
            last_loc["lon"], last_loc["lat"]
        )
        last_az_rad = math.radians(track.last_azimuth)

        # Estimate distance from bbox base (ground-hint)
        # Correct elevation for camera pitch
        bbox = last_obs["bbox"]
        v_base = bbox[3]
        last_pitch = last_loc.get("pitch", 0.0)
        d_est = 15.0  # default fallback
        if v_base > img_h * 0.5:
            el = (v_base / img_h - 0.5) * math.pi + math.radians(last_pitch)
            if el > 0.05:
                d_est = CAM_H / math.tan(el)
                d_est = max(3.0, min(d_est, 50.0))

        # Project object position
        obj_x = last_cam_x + d_est * math.sin(last_az_rad)
        obj_y = last_cam_y + d_est * math.cos(last_az_rad)

        # Bearing from new camera to projected position
        dx = obj_x - cam_x
        dy = obj_y - cam_y
        bearing_rad = math.atan2(dx, dy)
        return math.degrees(bearing_rad) % 360.0

    return None


def find_candidate_tracks(
    tracks: list[Track],
    det_azimuth: float,
    det_class: str,
    image_index: int,
    cam_x: float, cam_y: float,
    cam_lon: float, cam_lat: float,
    cam_heading: float,
    img_w: int, img_h: int,
    wgs_to_utm,
    locations: dict,
    az_tol: float,
    window: int,
) -> list[tuple[Track, float]]:
    """Find tracks that could match a new detection. Returns (track, pred_az).

    Used by VLM mode for pre-filtering before building match strips.
    """
    candidates = []
    for trk in tracks:
        # Class filter
        if trk.obj_class != det_class:
            continue
        # Same-image filter — can't triangulate from same camera position
        if trk.last_image_index == image_index:
            continue
        # Active window filter
        if image_index - trk.last_image_index > window:
            continue
        # Must have a cached crop
        if trk.last_crop_b64 is None:
            continue

        pred_az = _predict_azimuth_from_track(
            trk, cam_x, cam_y, cam_lon, cam_lat, cam_heading,
            img_w, img_h, wgs_to_utm, locations,
        )
        if pred_az is None:
            continue

        diff = _circular_diff_deg(pred_az, det_azimuth)
        if diff <= az_tol:
            candidates.append((trk, pred_az))

    return candidates


# ═══════════════════════════════════════════════════════════════════════════════
# Improvement C: Hungarian assignment for no-VLM mode
# ═══════════════════════════════════════════════════════════════════════════════

def _find_eligible_tracks(
    tracks: list[Track],
    cls: str,
    image_index: int,
    window: int,
) -> list[Track]:
    """Filter tracks eligible for matching: same class, within window, has crop."""
    eligible = []
    for trk in tracks:
        if trk.obj_class != cls:
            continue
        if trk.last_image_index == image_index:
            continue
        if image_index - trk.last_image_index > window:
            continue
        if trk.last_crop_b64 is None:
            continue
        eligible.append(trk)
    return eligible


def _assign_detections_to_tracks(
    det_infos: list[dict],
    tracks: list[Track],
    image_index: int,
    cam_x: float, cam_y: float,
    cam_lon: float, cam_lat: float,
    cam_heading: float,
    img_w: int, img_h: int,
    wgs_to_utm,
    locations: dict,
    az_tol: float,
    window: int,
) -> list[tuple[dict, Track | None]]:
    """Assign detections to tracks using Hungarian algorithm, per class.

    Returns list of (det_info, matched_track_or_None).
    """
    results = []

    # Group detections by class
    dets_by_class: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for i, di in enumerate(det_infos):
        dets_by_class[di["cls"]].append((i, di))

    # Track which result index maps to which detection
    result_map: dict[int, Track | None] = {}

    for cls, class_dets in dets_by_class.items():
        eligible = _find_eligible_tracks(tracks, cls, image_index, window)

        if not eligible:
            # All detections in this class become new tracks
            for orig_idx, di in class_dets:
                result_map[orig_idx] = None
            continue

        # Compute predicted azimuths for eligible tracks
        track_pred_az: list[tuple[Track, float]] = []
        for trk in eligible:
            pred_az = _predict_azimuth_from_track(
                trk, cam_x, cam_y, cam_lon, cam_lat, cam_heading,
                img_w, img_h, wgs_to_utm, locations,
            )
            if pred_az is not None:
                track_pred_az.append((trk, pred_az))

        if not track_pred_az:
            for orig_idx, di in class_dets:
                result_map[orig_idx] = None
            continue

        n_dets = len(class_dets)
        n_trks = len(track_pred_az)

        # Build cost matrix: rows=detections, cols=tracks
        # Cost = circular azimuth difference; 999.0 if > az_tol
        cost = np.full((n_dets, n_trks), 999.0)
        for di_idx, (orig_idx, di) in enumerate(class_dets):
            det_az = di["det_az"]
            for tj_idx, (trk, pred_az) in enumerate(track_pred_az):
                diff = _circular_diff_deg(pred_az, det_az)
                if diff <= az_tol:
                    cost[di_idx, tj_idx] = diff

        # Solve with Hungarian algorithm
        row_ind, col_ind = linear_sum_assignment(cost)

        assigned_dets = set()
        for r, c in zip(row_ind, col_ind):
            orig_idx = class_dets[r][0]
            if cost[r, c] < 999.0:
                # Valid assignment
                result_map[orig_idx] = track_pred_az[c][0]
                assigned_dets.add(r)
            else:
                # Cost too high — new track
                result_map[orig_idx] = None

        # Unassigned detections → new tracks
        for di_idx, (orig_idx, di) in enumerate(class_dets):
            if di_idx not in assigned_dets and orig_idx not in result_map:
                result_map[orig_idx] = None

    # Build ordered result list
    for i, di in enumerate(det_infos):
        results.append((di, result_map.get(i)))

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# VLM matching (async Gemini API)
# ═══════════════════════════════════════════════════════════════════════════════

async def vlm_match(
    client: httpx.AsyncClient,
    strip_b64: str,
    det_id: str,
    n_candidates: int,
    api_url: str,
    api_model: str,
    api_key: str,
    semaphore: asyncio.Semaphore,
    prompt: str | None = None,
) -> dict:
    """Ask Gemini which candidate track (if any) matches the new detection."""
    if prompt is None:
        prompt = MATCH_PROMPT.replace("{n}", str(n_candidates))
    payload = {
        "model": api_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{strip_b64}"},
                    },
                ],
            },
        ],
        "max_tokens": 300,
        "temperature": 0.1,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    for attempt in range(3):
        async with semaphore:
            try:
                resp = await client.post(
                    api_url, json=payload, headers=headers, timeout=60,
                )
                if resp.status_code == 429:
                    wait = min(2 ** attempt * 2, 15)
                    print(f"    [{det_id}] Rate limited, wait {wait}s")
                    await asyncio.sleep(wait)
                    continue
                if resp.status_code != 200:
                    print(f"    [{det_id}] HTTP {resp.status_code}: {resp.text[:120]}")
                    if attempt < 2:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    return {"match": "new", "confidence": 0, "reason": "API error"}

                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                text = content.strip()
                if "```" in text:
                    lines = text.split("\n")
                    lines = [l for l in lines if not l.strip().startswith("```")]
                    text = "\n".join(lines)
                return json.loads(text)

            except (httpx.TimeoutException, httpx.ConnectError) as e:
                print(f"    [{det_id}] Network error (attempt {attempt + 1}): {e}")
                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)
                    continue
                return {"match": "new", "confidence": 0, "reason": "timeout"}
            except (json.JSONDecodeError, KeyError) as e:
                print(f"    [{det_id}] Parse error: {e}")
                return {"match": "new", "confidence": 0, "reason": "parse error"}

    return {"match": "new", "confidence": 0, "reason": "max retries"}


# ═══════════════════════════════════════════════════════════════════════════════
# Progress display
# ═══════════════════════════════════════════════════════════════════════════════

def _fmt_time(seconds: float) -> str:
    s = int(seconds)
    if s >= 3600:
        return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"
    return f"{s // 60}:{s % 60:02d}"


def _progress_bar(current: int, total: int, t_start: float,
                  n_tracks: int, n_api: int, width: int = 30) -> str:
    frac = current / total if total else 0
    filled = int(width * frac)
    bar = "█" * filled + "░" * (width - filled)
    elapsed = time.time() - t_start
    if current > 0:
        eta = elapsed / current * (total - current)
        eta_str = _fmt_time(eta)
    else:
        eta_str = "—"
    return (f"\r  [{bar}] {current}/{total} "
            f"({frac*100:4.1f}%)  {n_tracks} tracks  {n_api} API  "
            f"elapsed {_fmt_time(elapsed)}  ETA {eta_str}  ")


# ═══════════════════════════════════════════════════════════════════════════════
# Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

async def run_pipeline(args):
    global _gLidarMaster
    t_total = time.time()

    classes = [c.strip() for c in args.classes.split(",")]
    for c in classes:
        if c not in ALL_CLASSES:
            print(f"ERROR: unknown class '{c}' (available: {', '.join(ALL_CLASSES)})")
            sys.exit(1)

    # Split building class (special pipeline, no detection)
    has_building = "building" in classes
    detect_classes = [c for c in classes if c != "building"]

    run_dir = find_run_dir(args.run)
    run_name = run_dir.name
    images_dir = run_dir / _Panoramic.subfolder_images

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build prompts (only for detection classes — building has no prompts)
    prompts = []
    for cls in detect_classes:
        ms = CLASS_CONFIG[cls].get("min_score", 0.08)
        if args.prompt and len(detect_classes) == 1:
            # CLI override: one or more prompts for a single class
            for pt in args.prompt:
                prompts.append({"class": cls, "prompt": pt, "min_score": ms})
        else:
            for pt in CLASS_CONFIG[cls]["prompts"]:
                prompts.append({"class": cls, "prompt": pt, "min_score": ms})
    crop_top = args.crop_top      # None = per-class from CLASS_CONFIG
    crop_bottom = args.crop_bottom

    img_w = _Panoramic.image_width
    img_h = _Panoramic.image_height

    # UTM transformers
    import pyproj
    wgs_to_utm = pyproj.Transformer.from_crs(
        "EPSG:4326", f"EPSG:{_Lidar.crs_epsg}", always_xy=True,
    )
    utm_to_wgs = pyproj.Transformer.from_crs(
        f"EPSG:{_Lidar.crs_epsg}", "EPSG:4326", always_xy=True,
    )

    # API setup
    api_url = _Api.url
    api_model = args.model or _Api.model
    api_key = _load_api_key("openrouter_api_key")

    az_tol = args.az_tol
    window = args.window
    min_views = args.min_views
    max_obs = args.max_obs
    use_vlm = args.vlm

    mode = "VLM" if use_vlm else "Hungarian (no-VLM)"
    print(f"\n{'='*60}")
    print(f"  gRun — {args.run}")
    print(f"  Classes: {', '.join(classes)} ({len(prompts)} prompts)")
    if detect_classes:
        if crop_top is not None or crop_bottom is not None:
            print(f"  Tiles: {args.tiles}  Crop: top={crop_top} bottom={crop_bottom} (CLI override)")
        else:
            regions = {(CLASS_CONFIG[c]["crop_top"], CLASS_CONFIG[c]["crop_bottom"]) for c in detect_classes}
            if len(regions) == 1:
                ct, cb = next(iter(regions))
                print(f"  Tiles: {args.tiles}  Crop: top={ct:.2f} bottom={cb:.2f}")
            else:
                print(f"  Tiles: {args.tiles}  Crop: per-class ({len(regions)} regions)")
        pos_methods = {CLASS_CONFIG[c]["positioning"] for c in detect_classes}
        if len(pos_methods) == 1:
            print(f"  Positioning: {next(iter(pos_methods))}")
        else:
            pos_counts = {m: sum(1 for c in detect_classes if CLASS_CONFIG[c]["positioning"] == m) for m in sorted(pos_methods)}
            pos_summary = ", ".join(f"{m}:{n}" for m, n in pos_counts.items())
            print(f"  Positioning: mixed ({pos_summary})")
        print(f"  Mode: {mode}" + (f"  model={api_model}  concurrent={args.concurrent}" if use_vlm else ""))
        print(f"  Window: {window}  AZ tol: {az_tol}°  Min views: {min_views}  Max obs: {max_obs}")
        classify_mode = "off"
        if args.classify:
            classify_mode = "inline (VLM match+classify)" if use_vlm else "mosaic (Stage 1.5)"
        print(f"  Classify: {classify_mode}")
    if has_building:
        print(f"  Building pipeline: enabled (OSM + LiDAR + geocoding)")
    print(f"  Output: {output_path}")
    print(f"{'='*60}\n")

    # === Detection Pipeline (Stage 0-2) — skipped if building-only ===
    if detect_classes:
        # Load locations
        locations = load_locations(run_dir)
        print(f"  {len(locations)} camera locations")

        # Discover images (sorted by numeric index)
        all_images = sorted(
            images_dir.glob(_Panoramic.image_pattern),
            key=lambda p: _numeric_key(p.name),
        )
        if args.count > 0:
            image_files = all_images[args.start: args.start + args.count]
        else:
            image_files = all_images[args.start:]

        # Filter to images with valid locations
        valid_images = [(p, locations[p.name]) for p in image_files if p.name in locations]
        n_total = len(valid_images)
        if not valid_images:
            print(f"ERROR: no valid images in {images_dir}")
            sys.exit(1)
        print(f"  {n_total} images to process\n")

        # ── Stage 1: SAM3 Detection + Sequential Tracking ────────────────────
        print("[Stage 1] SAM3 Detection + Tracking")
        detector = SAM3Detector(checkpoint=args.checkpoint, use_bf16=not args.no_bf16)

        # Prefetch images in background thread
        prefetch_buf: deque[tuple[Path, Image.Image]] = deque()
        prefetch_lock = threading.Lock()

        def _prefetch_worker(paths: list[Path]):
            for p in paths:
                img = _prefetch_image(p)
                with prefetch_lock:
                    prefetch_buf.append((p, img))

        prefetch_thread = threading.Thread(
            target=_prefetch_worker,
            args=([p for p, _ in valid_images],),
            daemon=True,
        )
        prefetch_thread.start()

        # Track state
        tracks: list[Track] = []
        track_counter: dict[str, int] = {}   # per-class counter
        total_api_calls = 0
        t0 = time.time()

        # Async HTTP client for VLM calls
        semaphore = asyncio.Semaphore(args.concurrent)
        client = httpx.AsyncClient()

        try:
            for idx, (img_path, loc) in enumerate(valid_images):
                # Wait for prefetched image
                preloaded = None
                while preloaded is None:
                    with prefetch_lock:
                        if prefetch_buf and prefetch_buf[0][0] == img_path:
                            _, preloaded = prefetch_buf.popleft()
                    if preloaded is None:
                        await asyncio.sleep(0.005)

                # SAM3 detection (closes preloaded image internally)
                per_class = detect_image(
                    detector, img_path, loc, classes, prompts,
                    crop_top, crop_bottom, n_tiles=args.tiles,
                    preloaded_image=preloaded, tile_size=args.tile_size,
                )
                del preloaded

                # Camera UTM position
                cam_x, cam_y = wgs_to_utm.transform(loc["lon"], loc["lat"])

                # Collect all detections from this image with pre-computed azimuths
                det_infos = []
                for cls in detect_classes:
                    for feat in per_class.get(cls, []):
                        use_bottom = CLASS_CONFIG.get(cls, {}).get("az_bottom", False)
                        det_az = _observation_corrected_azimuth(feat, loc, img_w, img_h, use_bottom=use_bottom)
                        det_infos.append({
                            "cls": cls,
                            "feat": feat,
                            "det_az": det_az,
                            "det_id": feat["properties"]["id"],
                            "det_bbox": feat["properties"]["bbox"],
                            "use_bottom": use_bottom,
                            "crop_b64": None,  # filled below if needed
                        })

                if not det_infos:
                    print(_progress_bar(idx + 1, n_total, t0, len(tracks), total_api_calls),
                          end="", flush=True)
                    continue

                # Reload image for cropping (detect_image closes it)
                crop_img = Image.open(img_path).convert("RGB")

                # Pre-compute crops for all detections
                for di in det_infos:
                    new_crop = _crop_detection(crop_img, di["det_bbox"], border_color="yellow")
                    if new_crop is not None:
                        di["crop_b64"] = _crop_to_b64(new_crop)

                if not use_vlm:
                    # ── Hungarian assignment ──────────────────────────────
                    assignments = _assign_detections_to_tracks(
                        det_infos, tracks, idx,
                        cam_x, cam_y, loc["lon"], loc["lat"], loc["heading"],
                        img_w, img_h, wgs_to_utm, locations,
                        az_tol, window,
                    )

                    for di, matched_trk in assignments:
                        if matched_trk is not None:
                            # Extend existing track
                            obs = _make_observation(di["feat"], loc, img_w, img_h,
                                                    use_bottom=di["use_bottom"])
                            matched_trk.observations.append(obs)
                            matched_trk.last_crop_b64 = di["crop_b64"]
                            matched_trk.last_image_index = idx
                            matched_trk.last_azimuth = di["det_az"]

                            # Re-triangulate using best N observations (by confidence)
                            tri_obs = sorted(matched_trk.observations,
                                             key=lambda o: o.get("confidence", 0),
                                             reverse=True)[:max_obs]
                            if len(tri_obs) >= 2:
                                tri = triangulate_observations(
                                    tri_obs, locations, wgs_to_utm,
                                )
                                if tri is not None:
                                    matched_trk.est_utm_x = tri["utm_x"]
                                    matched_trk.est_utm_y = tri["utm_y"]
                        else:
                            # New track
                            _create_track(
                                tracks, track_counter, di["cls"], di["feat"],
                                loc, img_w, img_h, idx, di["det_az"],
                                di["crop_b64"], use_bottom=di["use_bottom"],
                            )

                else:
                    # ── VLM mode with conflict resolution ─────────────────
                    match_tasks = []

                    for di in det_infos:
                        if di["crop_b64"] is None:
                            # Can't crop → new track directly
                            _create_track(
                                tracks, track_counter, di["cls"], di["feat"],
                                loc, img_w, img_h, idx, di["det_az"], None,
                                use_bottom=di["use_bottom"],
                            )
                            continue

                        # Find candidate tracks (azimuth pre-filter for VLM strip)
                        candidates = find_candidate_tracks(
                            tracks, di["det_az"], di["cls"], idx,
                            cam_x, cam_y, loc["lon"], loc["lat"], loc["heading"],
                            img_w, img_h, wgs_to_utm, locations,
                            az_tol, window,
                        )

                        if not candidates:
                            _create_track(
                                tracks, track_counter, di["cls"], di["feat"],
                                loc, img_w, img_h, idx, di["det_az"],
                                di["crop_b64"], use_bottom=di["use_bottom"],
                            )
                            continue

                        # Build match strip
                        new_crop = _crop_detection(crop_img, di["det_bbox"], border_color="yellow")
                        candidate_crops = []
                        candidate_tracks = []
                        for trk, _pred_az in candidates:
                            crop_bytes = base64.b64decode(trk.last_crop_b64)
                            c_img = Image.open(io.BytesIO(crop_bytes))
                            candidate_crops.append(c_img)
                            candidate_tracks.append(trk)

                        strip = make_match_strip(new_crop, candidate_crops)
                        strip_b64 = _strip_to_b64(strip)

                        match_prompt = _build_match_prompt(
                            di["cls"], len(candidate_tracks),
                            classify=args.classify,
                        )
                        match_tasks.append({
                            "di": di,
                            "strip_b64": strip_b64,
                            "candidate_tracks": candidate_tracks,
                            "n_candidates": len(candidate_tracks),
                            "prompt": match_prompt,
                        })

                    # Run all VLM calls for this image in parallel
                    if match_tasks:
                        api_coros = []
                        for task in match_tasks:
                            api_coros.append(
                                vlm_match(
                                    client, task["strip_b64"], task["di"]["det_id"],
                                    task["n_candidates"],
                                    api_url, api_model, api_key, semaphore,
                                    prompt=task["prompt"],
                                )
                            )

                        results = await asyncio.gather(*api_coros)
                        total_api_calls += len(results)

                        # Conflict resolution: if 2 detections claim the same track,
                        # the higher VLM confidence wins; loser becomes new track
                        track_claims: dict[str, list[tuple[int, float]]] = defaultdict(list)

                        parsed = []
                        for task_idx, (task, result) in enumerate(zip(match_tasks, results)):
                            match_str = result.get("match", "new")
                            confidence = result.get("confidence", 0)

                            matched_track = None
                            if match_str != "new":
                                try:
                                    match_idx = int(match_str.replace("#", "")) - 1
                                    if 0 <= match_idx < len(task["candidate_tracks"]):
                                        matched_track = task["candidate_tracks"][match_idx]
                                except (ValueError, IndexError):
                                    pass

                            vlm_classify = {
                                k: v for k, v in result.items()
                                if k in ("subclass", "sign_type", "speed_value")
                            } if result.get("subclass") else None
                            parsed.append((task, matched_track, confidence, vlm_classify))

                            if matched_track is not None:
                                track_claims[matched_track.track_id].append(
                                    (task_idx, confidence)
                                )

                        # Resolve conflicts: per claimed track, highest confidence wins
                        winner_set: set[int] = set()  # task indices that win their claim
                        for trk_id, claims in track_claims.items():
                            if len(claims) == 1:
                                winner_set.add(claims[0][0])
                            else:
                                # Multiple detections claim same track — highest confidence wins
                                best = max(claims, key=lambda c: c[1])
                                winner_set.add(best[0])

                        for task_idx, (task, matched_track, confidence, vlm_cls) in enumerate(parsed):
                            di = task["di"]
                            if matched_track is not None and task_idx in winner_set:
                                # Winner: extend existing track
                                matched_track.last_crop_b64 = di["crop_b64"]
                                matched_track.last_image_index = idx
                                matched_track.last_azimuth = di["det_az"]

                                obs = _make_observation(di["feat"], loc, img_w, img_h,
                                                        use_bottom=di["use_bottom"])
                                matched_track.observations.append(obs)

                                # Store inline VLM classification (latest crop = best view)
                                if vlm_cls is not None:
                                    matched_track._subclass = vlm_cls.get("subclass")
                                    matched_track._vlm_extra = vlm_cls

                                tri_obs = sorted(matched_track.observations,
                                                 key=lambda o: o.get("confidence", 0),
                                                 reverse=True)[:max_obs]
                                if len(tri_obs) >= 2:
                                    tri = triangulate_observations(
                                        tri_obs, locations, wgs_to_utm,
                                    )
                                    if tri is not None:
                                        matched_track.est_utm_x = tri["utm_x"]
                                        matched_track.est_utm_y = tri["utm_y"]
                            else:
                                # Loser or no match → new track
                                new_trk = _create_track(
                                    tracks, track_counter, di["cls"], di["feat"],
                                    loc, img_w, img_h, idx, di["det_az"],
                                    di["crop_b64"], use_bottom=di["use_bottom"],
                                )
                                if vlm_cls is not None:
                                    new_trk._subclass = vlm_cls.get("subclass")
                                    new_trk._vlm_extra = vlm_cls

                # Release crop image memory
                crop_img.close()

                # Free crop b64 on tracks outside the active window (saves RAM)
                # Keep one crop for tracks with 2+ views (needed for Stage 1.5 classify)
                for trk in tracks:
                    if trk.last_crop_b64 is not None and idx - trk.last_image_index > window:
                        if len(trk.observations) < min_views:
                            trk.last_crop_b64 = None

                print(_progress_bar(idx + 1, n_total, t0, len(tracks), total_api_calls),
                      end="", flush=True)

        finally:
            pass  # client closed after Stage 1.5

        print()  # newline after progress bar

        # Free SAM3 GPU memory
        del detector
        torch.cuda.empty_cache()

        det_time = time.time() - t0
        print(f"\n  Stage 1 done: {len(tracks)} tracks, {total_api_calls} API calls in {det_time:.1f}s")

        # Per-class track stats
        for cls in detect_classes:
            cls_tracks = [t for t in tracks if t.obj_class == cls]
            n_multi = sum(1 for t in cls_tracks if len(t.observations) >= 2)
            print(f"    {cls:20s}  {len(cls_tracks):4d} tracks  ({n_multi} with 2+ views)")

        # ── Stage 1.5: VLM Classification (optional, skip when VLM inline) ──
        classify_removed = 0
        if args.classify and not use_vlm:
            print(f"\n[Stage 1.5] VLM Classification")
            tiles_per_mosaic = 20  # 5×4 grid

            try:
                for cls in detect_classes:
                    base_cls = cls
                    if base_cls not in SUBCLASS_CONFIG:
                        print(f"    {cls}: no SUBCLASS_CONFIG, skipping")
                        continue

                    # Select candidate tracks: right class, enough views, has crop
                    candidates = [
                        trk for trk in tracks
                        if trk.obj_class == cls
                        and len(trk.observations) >= min_views
                        and trk.last_crop_b64 is not None
                    ]
                    if not candidates:
                        print(f"    {cls}: 0 candidates, skipping")
                        continue

                    print(f"    {cls}: {len(candidates)} tracks to classify")

                    # Decode crops from b64 → PIL
                    crop_images: list[Image.Image | None] = []
                    for trk in candidates:
                        try:
                            crop_bytes = base64.b64decode(trk.last_crop_b64)
                            crop_images.append(Image.open(io.BytesIO(crop_bytes)).convert("RGB"))
                        except Exception:
                            crop_images.append(None)

                    # Batch into mosaics of 20
                    mosaic_coros = []
                    mosaic_track_maps: list[list[tuple[int, str]]] = []

                    for batch_start in range(0, len(candidates), tiles_per_mosaic):
                        batch_end = min(batch_start + tiles_per_mosaic, len(candidates))
                        batch_crops = crop_images[batch_start:batch_end]

                        ids = [f"#{batch_start + j:03d}" for j in range(len(batch_crops))]
                        track_map = [(batch_start + j, ids[j]) for j in range(len(batch_crops))]
                        mosaic_track_maps.append(track_map)

                        mosaic_img = build_mosaic(batch_crops, global_offset=batch_start)
                        mosaic_b64 = mosaic_to_base64(mosaic_img)

                        prompt = _build_mosaic_prompt(cls, ids)
                        mosaic_id = f"classify_{cls}_m{batch_start // tiles_per_mosaic:03d}"

                        mosaic_coros.append(classify_mosaic(
                            client, mosaic_b64, prompt,
                            api_url, api_model, api_key,
                            temperature=0.1,
                            max_tokens=2000,
                            timeout=60.0,
                            max_retries=3,
                            semaphore=semaphore,
                            mosaic_id=mosaic_id,
                        ))

                    total_api_calls += len(mosaic_coros)
                    all_responses = await asyncio.gather(*mosaic_coros)

                    # Parse and filter
                    keep_set = CLASSIFY_KEEP.get(cls)
                    cls_removed = 0

                    for response_items, track_map in zip(all_responses, mosaic_track_maps):
                        response_by_id: dict[str, dict] = {}
                        for item in response_items:
                            response_by_id[item.get("id", "")] = item

                        for trk_idx, id_label in track_map:
                            trk = candidates[trk_idx]
                            result = response_by_id.get(id_label, {})
                            subclass = result.get("subclass", "unknown")

                            # Decide keep/remove
                            remove = False
                            if keep_set is not None:
                                # Strict mode: only keep listed subclasses
                                if subclass not in keep_set:
                                    remove = True
                            else:
                                # Default mode: remove only false_positive
                                if subclass == "false_positive":
                                    remove = True

                            if remove:
                                tracks.remove(trk)
                                cls_removed += 1
                                print(f"        ✗ {trk.track_id}: {subclass} ({result.get('description', '')[:60]})")
                            else:
                                # Save VLM metadata on track for Stage 2
                                trk._subclass = subclass
                                trk._visual_conf = float(result.get("confidence", 0))
                                trk._description = result.get("description", "")
                                print(f"        ✓ {trk.track_id}: {subclass} conf={trk._visual_conf:.2f}")

                    classify_removed += cls_removed
                    print(f"      → {cls}: {len(candidates) - cls_removed} kept, {cls_removed} removed")

            finally:
                await client.aclose()
        else:
            await client.aclose()

        # ── Stage 2: Positioning ────────────────────────────────────────────
        # Split tracks by positioning method
        tri_classes = [c for c in detect_classes if CLASS_CONFIG[c]["positioning"] == "triangulation"]
        lidar_classes = [c for c in detect_classes if CLASS_CONFIG[c]["positioning"] == "lidar"]
        ray_lidar_classes = [c for c in detect_classes if CLASS_CONFIG[c]["positioning"] == "ray-lidar"]
        need_lidar = bool(lidar_classes or ray_lidar_classes)

        print(f"\n[Stage 2] Positioning + Dedup (min_views={min_views})")

        # Apply CLASSIFY_KEEP filter (works for both VLM-inline and mosaic-classified)
        if args.classify:
            before_classify = len([t for t in tracks if len(t.observations) >= min_views])
            classify_stage2_removed = 0
            filtered_tracks = []
            for trk in tracks:
                subclass = getattr(trk, "_subclass", None)
                if subclass is not None:
                    keep_set = CLASSIFY_KEEP.get(trk.obj_class)
                    remove = False
                    if keep_set is not None:
                        if subclass not in keep_set:
                            remove = True
                    else:
                        if subclass == "false_positive":
                            remove = True
                    if remove and len(trk.observations) >= min_views:
                        classify_stage2_removed += 1
                        print(f"    ✗ {trk.track_id}: {subclass} (removed by classify filter)")
                        continue
                filtered_tracks.append(trk)
            tracks = filtered_tracks
            classify_removed += classify_stage2_removed
            if classify_stage2_removed > 0:
                print(f"  Classify filter: {before_classify} → {before_classify - classify_stage2_removed} eligible tracks")

        features = []
        n_triangulated = 0
        n_lidar_positioned = 0
        total_outliers = 0

        # ── Stage 2a: Triangulation (triangulation classes) ──────────────
        if tri_classes:
            print(f"\n  [Stage 2a] Triangulation ({', '.join(tri_classes)})")

            for trk in tracks:
                if trk.obj_class not in tri_classes:
                    continue
                if len(trk.observations) < min_views:
                    continue

                # Triangulate using best N observations (by confidence) for position
                tri_obs = sorted(trk.observations, key=lambda o: o.get("confidence", 0), reverse=True)[:max_obs]
                tri = triangulate_observations(
                    tri_obs, locations, wgs_to_utm,
                )
                if tri is None:
                    continue

                utm_x, utm_y = tri["utm_x"], tri["utm_y"]
                lon, lat = utm_to_wgs.transform(utm_x, utm_y)
                total_outliers += tri.get("n_outliers_removed", 0)

                # Build output feature — all observations for viewer, best N for triangulation
                best_obs = max(trk.observations, key=lambda o: o.get("confidence", 0))

                # Strip polygon from observations beyond max_obs to save space
                all_obs = []
                tri_obs_set = set(id(o) for o in tri_obs)
                for o in trk.observations:
                    if id(o) in tri_obs_set:
                        all_obs.append(o)
                    else:
                        light = {k: v for k, v in o.items() if k != "polygon"}
                        all_obs.append(light)

                feat = {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
                    "properties": {
                        "id": trk.track_id,
                        "class": trk.obj_class,
                        "layer": "triangulated",
                        "source": "gRun",
                        "n_views": tri["n_views"],
                        "n_observations": len(trk.observations),
                        "n_outliers_removed": tri.get("n_outliers_removed", 0),
                        "triangulation_error_m": tri["error_m"],
                        "utm_x": round(utm_x, 2),
                        "utm_y": round(utm_y, 2),
                        "confidence": best_obs.get("confidence", 0),
                        "source_image": best_obs["source_image"],
                        "bbox": best_obs["bbox"],
                        "detection_ids": [o.get("det_id", o.get("id", "")) for o in trk.observations],
                        "observations": all_obs,
                    },
                }

                # Add VLM classification metadata if available
                if hasattr(trk, "_subclass"):
                    feat["properties"]["subclass"] = trk._subclass
                    if hasattr(trk, "_visual_conf"):
                        feat["properties"]["visual_confidence"] = trk._visual_conf
                    if hasattr(trk, "_description"):
                        feat["properties"]["visual_description"] = trk._description
                    if hasattr(trk, "_vlm_extra"):
                        for ek, ev in trk._vlm_extra.items():
                            if ek != "subclass" and ev is not None:
                                feat["properties"][ek] = ev

                features.append(feat)
                n_triangulated += 1

            print(f"    {n_triangulated} features triangulated")
            if total_outliers > 0:
                print(f"    {total_outliers} outlier observations removed")

            # Filter by triangulation error (only triangulated features)
            tri_feats = [f for f in features if f["properties"]["layer"] == "triangulated"]
            other_feats = [f for f in features if f["properties"]["layer"] != "triangulated"]
            if tri_feats:
                before = len(tri_feats)
                tri_feats = [f for f in tri_feats if f["properties"]["triangulation_error_m"] <= MAX_TRI_ERROR]
                if len(tri_feats) < before:
                    print(f"    Tri error filter (>{MAX_TRI_ERROR}m): {before} → {len(tri_feats)}")

            # Filter degenerate triangulations: discard features too far from their cameras
            if tri_feats:
                before = len(tri_feats)
                sane = []
                for f in tri_feats:
                    obs = f["properties"].get("observations", [])
                    cam_xs = [o["camera_lon"] for o in obs if "camera_lon" in o]
                    cam_ys = [o["camera_lat"] for o in obs if "camera_lat" in o]
                    if cam_xs and cam_ys:
                        mean_lon = sum(cam_xs) / len(cam_xs)
                        mean_lat = sum(cam_ys) / len(cam_ys)
                        feat_lon, feat_lat = f["geometry"]["coordinates"]
                        dlat = abs(feat_lat - mean_lat) * 111000
                        dlon = abs(feat_lon - mean_lon) * 111000 * math.cos(math.radians(mean_lat))
                        if dlat > 200 or dlon > 200:
                            continue
                    sane.append(f)
                tri_feats = sane
                if len(tri_feats) < before:
                    print(f"    Camera distance filter: {before} → {len(tri_feats)}")

            features = tri_feats + other_feats

        # ── Stage 2b: LiDAR Positioning (lidar + ray-lidar classes) ──────
        if need_lidar:
            all_lidar_classes = lidar_classes + ray_lidar_classes
            print(f"\n  [Stage 2b] LiDAR Positioning ({', '.join(all_lidar_classes)})")

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            gg_override = getattr(args, "gg", None)
            lidar_ctx = _load_lidar_context(cfg, run_dir, run_name, device)
            if gg_override:
                # Reload gg from CLI override
                from pyproj import Transformer
                wgs_to_utm_p = Transformer.from_crs(
                    _gLidarMaster.CRS_WGS84, _gLidarMaster.CRS_UTM32N, always_xy=True,
                )
                gg_data = _gLidarMaster.load_gg_geojson(Path(gg_override))
                road_feats = [f for f in gg_data["features"]
                              if f["properties"].get("class") == "osm_road"]
                building_feats = [f for f in gg_data["features"]
                                  if f["properties"].get("class")
                                  in ("osm_building", "osm_3d")]
                lidar_ctx["road_lines_utm"] = _gLidarMaster._convert_roads_to_utm(road_feats, wgs_to_utm_p)
                lidar_ctx["building_polys_utm"] = _gLidarMaster._convert_buildings_to_utm(
                    building_feats, wgs_to_utm_p,
                )
                if lidar_ctx["building_polys_utm"]:
                    lidar_ctx["building_mask"] = _gLidarMaster.compute_building_mask(
                        lidar_ctx["grid"], lidar_ctx["building_polys_utm"],
                    )

            refine_fn = lidar_ctx["refine_raw_features_gpu"]
            quality_filter_fn = lidar_ctx["quality_filter"]
            deduplicate_fn = lidar_ctx["deduplicate"]
            lidar_utm_to_wgs = lidar_ctx["utm_to_wgs"]

            for cls in all_lidar_classes:
                is_multi = (CLASS_CONFIG[cls]["positioning"] == "ray-lidar")
                # For single-ray lidar, min_views=1 is sufficient (one ray is enough)
                cls_min_views = 1 if not is_multi else min_views
                cls_tracks = [t for t in tracks if t.obj_class == cls
                              and len(t.observations) >= cls_min_views]

                if not cls_tracks:
                    print(f"    {cls}: 0 eligible tracks, skipping")
                    continue

                # LiDAR config from gRun.classes.json
                lidar_ccfg = CLASS_CONFIG[cls].get("lidar")
                if lidar_ccfg is None:
                    print(f"    WARNING: {cls} has no 'lidar' config in gRun.classes.json, skipping")
                    continue

                # Build observation-features for ray-casting
                obs_features = []
                for ti, trk in enumerate(cls_tracks):
                    if is_multi:
                        best_obs = sorted(trk.observations,
                            key=lambda o: o.get("confidence", 0), reverse=True)[:max_obs]
                    else:
                        best_obs = [max(trk.observations, key=lambda o: o.get("confidence", 0))]

                    for obs in best_obs:
                        obs_features.append({
                            "type": "Feature",
                            "geometry": {"type": "Point",
                                         "coordinates": [obs["camera_lon"], obs["camera_lat"]]},
                            "properties": {
                                "source_image": obs["source_image"],
                                "azimuth": obs["azimuth"],
                                "bbox": obs["bbox"],
                                "_track_idx": ti,
                            },
                        })

                print(f"    {cls}: {len(obs_features)} rays from {len(cls_tracks)} tracks"
                      f" ({'multi-ray' if is_multi else 'single-ray'})")

                # Ray-cast via gLidarMaster
                t_ray = time.time()
                refined = refine_fn(
                    obs_features, cls, lidar_ccfg, lidar_ctx["grid"],
                    lidar_ctx["camera_poses"], device,
                    building_mask=lidar_ctx["building_mask"],
                )
                print(f"      → {len(refined)} hits in {time.time() - t_ray:.1f}s")

                # Group by track
                track_hits = defaultdict(list)
                for rf in refined:
                    track_hits[rf["properties"]["_track_idx"]].append(rf)

                cls_features = []
                n_multi_hit = 0
                n_single_hit = 0
                n_no_hit = 0

                for ti, trk in enumerate(cls_tracks):
                    hits = track_hits.get(ti, [])
                    if not hits:
                        n_no_hit += 1
                        continue

                    if is_multi and len(hits) > 1:
                        best = _multi_ray_consensus(hits, lidar_ccfg, lidar_utm_to_wgs)
                        if best["properties"].get("n_rays_consensus", 0) >= 2:
                            n_multi_hit += 1
                        else:
                            n_single_hit += 1
                    else:
                        best = hits[0]
                        n_single_hit += 1

                    _enrich_lidar_feature(best, trk, cls, max_obs)
                    cls_features.append(best)

                print(f"      Positioned: {len(cls_features)}"
                      f" ({n_multi_hit} multi-ray, {n_single_hit} single-ray,"
                      f" {n_no_hit} no-hit)")

                # Quality filter + dedup per class (using gLidarMaster functions)
                if cls_features and not getattr(args, "no_filter", False):
                    before_qf = len(cls_features)
                    cls_features = quality_filter_fn(
                        cls_features, lidar_ccfg,
                        lidar_ctx["road_lines_utm"],
                        lidar_ctx["building_polys_utm"],
                    )
                    if len(cls_features) < before_qf:
                        print(f"      Quality filter: {before_qf} → {len(cls_features)}")

                if cls_features and not args.no_dedup:
                    before_dd = len(cls_features)
                    cls_features = deduplicate_fn(cls_features, lidar_ccfg["dedup_radius"])
                    if len(cls_features) < before_dd:
                        print(f"      LiDAR dedup: {before_dd} → {len(cls_features)}")

                features.extend(cls_features)
                n_lidar_positioned += len(cls_features)

            # Free LiDAR GPU memory
            del lidar_ctx["grid"]
            torch.cuda.empty_cache()
            print(f"    Total LiDAR-positioned: {n_lidar_positioned}")

        # Spatial dedup per class (triangulated classes only — LiDAR already deduped above)
        cross_dedup_removed = 0
        if not args.no_dedup and features:
            tri_feats = [f for f in features if f["properties"]["layer"] == "triangulated"]
            lidar_feats = [f for f in features if f["properties"]["layer"] != "triangulated"]

            if tri_feats:
                before = len(tri_feats)
                deduped = []
                for cls in tri_classes:
                    cls_feats = [f for f in tri_feats if f["properties"]["class"] == cls]
                    radius = DEDUP_RADIUS_OVERRIDE.get(cls, CLASS_CONFIG[cls].get("dedup_radius", 4.0))
                    deduped.extend(_spatial_dedup(cls_feats, radius))
                tri_feats = deduped
                if len(tri_feats) < before:
                    print(f"  Spatial dedup (tri): {before} → {len(tri_feats)}")

            # Cross-direction dedup (triangulated classes only)
            if tri_feats:
                before = len(tri_feats)
                cross_deduped = []
                for cls in tri_classes:
                    cls_feats = [f for f in tri_feats if f["properties"]["class"] == cls]
                    cross_r = CROSS_DEDUP_RADIUS.get(cls)
                    if cross_r and len(cls_feats) > 1:
                        cross_deduped.extend(_cross_dedup(cls_feats, cross_r))
                    else:
                        cross_deduped.extend(cls_feats)
                tri_feats = cross_deduped
                cross_dedup_removed = before - len(tri_feats)
                if cross_dedup_removed > 0:
                    print(f"  Cross-direction dedup (tri): {before} → {len(tri_feats)}")

            features = tri_feats + lidar_feats

    else:
        # Building-only mode: no detection stages
        tracks, features = [], []
        n_total = total_api_calls = total_outliers = 0
        classify_removed = cross_dedup_removed = 0

    # ── Stage 3: Building Pipeline ──────────────────────────────────────
    n_buildings = 0
    if has_building:
        print(f"\n[Stage 3] Building Pipeline (OSM + LiDAR + geocoding)")
        bld_cfg = CLASS_CONFIG["building"]["building"]

        # 3a: Load LiDAR
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        laz_dir = _Lidar.laz_dir

        if _gLidarMaster is None:
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "gLidarMaster", _SCRIPT_DIR / "gLidarMaster.py",
            )
            _gLidarMaster = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(_gLidarMaster)

        laz_path = _gLidarMaster.find_laz_file(laz_dir, run_name)
        print(f"  Loading LiDAR: {laz_path.name}")
        x_t, y_t, z_t, i_t = _gLidarMaster.load_laz_to_gpu(laz_path, device)

        # UTM extent -> WGS84 bbox for Overpass
        laz_extent = (float(x_t.min()), float(x_t.max()),
                      float(y_t.min()), float(y_t.max()))
        utm_to_wgs_bld = pyproj.Transformer.from_crs(
            f"EPSG:{_Lidar.crs_epsg}", "EPSG:4326", always_xy=True)
        wgs_to_utm_bld = pyproj.Transformer.from_crs(
            "EPSG:4326", f"EPSG:{_Lidar.crs_epsg}", always_xy=True)

        lon_min, lat_min = utm_to_wgs_bld.transform(laz_extent[0], laz_extent[2])
        lon_max, lat_max = utm_to_wgs_bld.transform(laz_extent[1], laz_extent[3])
        bbox = (lat_min, lon_min, lat_max, lon_max)

        # 3b: Download OSM buildings
        print(f"  Downloading OSM buildings...")
        osm_data = _query_overpass_buildings(bbox,
            timeout=bld_cfg.get("overpass_timeout", 30),
            retries=bld_cfg.get("overpass_retries", 3))
        elements = osm_data.get("elements", [])
        nodes = _build_node_index(elements)
        raw_buildings = _extract_buildings(elements, nodes)
        addr_nodes = _extract_address_nodes(elements)
        print(f"  {len(raw_buildings)} buildings, {len(addr_nodes)} address nodes")

        building_features = _build_building_features(raw_buildings, wgs_to_utm_bld)

        # 3c: Geocode addresses (Google first, then OSM for gaps)
        if not args.no_google:
            try:
                google_key = _load_api_key("google_maps_api_key")
                _google_geocode_addresses(building_features, google_key,
                    batch_delay=bld_cfg.get("geocode_batch_delay", 0.2))
            except (FileNotFoundError, KeyError) as e:
                print(f"  Google Maps geocoding disabled ({e})")
        # OSM fallback fills gaps (skips buildings already geocoded by Google)
        _assign_addresses_osm(building_features, addr_nodes, wgs_to_utm_bld)

        # Filter buildings outside LAZ coverage
        in_coverage = []
        for feat in building_features:
            ux, uy = feat["properties"]["utm_x"], feat["properties"]["utm_y"]
            if (laz_extent[0] <= ux <= laz_extent[1] and
                    laz_extent[2] <= uy <= laz_extent[3]):
                in_coverage.append(feat)
        print(f"  In coverage: {len(in_coverage)}/{len(building_features)} buildings")
        building_features = in_coverage

        # 3d: LiDAR building heights (GPU)
        print(f"  Computing building heights (GPU)...")
        grid_bld = _gLidarMaster.GPUSpatialGrid(x_t, y_t, z_t, i_t,
            bld_cfg.get("grid_cell_size", 3.0))
        del x_t, y_t, z_t, i_t
        torch.cuda.empty_cache()

        osm_3d_features = _lidar_building_heights_gpu(
            building_features, grid_bld, wgs_to_utm_bld, bld_cfg)

        del grid_bld
        torch.cuda.empty_cache()

        # 3e: Build final building features (ALL buildings, with/without 3D)
        osm_3d_by_pos = {}
        for f3 in osm_3d_features:
            osm_3d_by_pos[(f3["properties"]["utm_x"],
                            f3["properties"]["utm_y"])] = f3

        n_bld = 0
        n_with_3d = 0
        n_with_addr = 0
        for feat in building_features:
            sp = feat["properties"]
            bx, by = sp["utm_x"], sp["utm_y"]

            # Match to 3D by centroid
            best_3d, best_dist = None, 999.0
            for (x3, y3), f3 in osm_3d_by_pos.items():
                d = math.hypot(bx - x3, by - y3)
                if d < best_dist:
                    best_dist = d
                    best_3d = f3

            n_bld += 1
            props = {
                "id": f"building_{n_bld:04d}",
                "class": "building",
                "layer": "building",
                "source": "gRun",
                "osm_id": sp.get("osm_id"),
                "building_type": sp.get("building_type", "yes"),
                "name": sp.get("name"),
                "housenumber": sp.get("housenumber"),
                "street": sp.get("street"),
                "address": sp.get("address"),
                "area_m2": sp.get("area_m2"),
                "address_source": sp.get("address_source", "osm"),
                "utm_x": bx, "utm_y": by,
                "has_3d": False,
            }

            if best_3d and best_dist < 1.0:
                p3 = best_3d["properties"]
                props["height_m"] = p3.get("height_m")
                props["ground_z"] = p3.get("ground_z")
                props["roof_z"] = p3.get("roof_z")
                props["n_lidar_points"] = p3.get("n_lidar_points")
                props["has_3d"] = True
                n_with_3d += 1

            addr = props.get("address")
            props["subclass"] = addr if addr else "no_number"
            if addr:
                n_with_addr += 1

            features.append({
                "type": "Feature",
                "geometry": feat["geometry"],
                "properties": props,
            })

        n_buildings = n_bld
        print(f"  -> {n_bld} buildings ({n_with_addr} with address, {n_with_3d} with 3D)")

    # Recount after all filters/dedup
    n_triangulated = sum(1 for f in features if f["properties"].get("layer") == "triangulated")
    n_lidar_positioned = sum(1 for f in features if f["properties"].get("layer") == "lidar")
    n_buildings = sum(1 for f in features if f["properties"].get("layer") == "building")

    # Build layers list for metadata
    layers = []
    if n_triangulated > 0:
        layers.append("triangulated")
    if n_lidar_positioned > 0:
        layers.append("lidar")
    if n_buildings > 0:
        layers.append("building")

    # Save output
    metadata = {
        "run": run_name,
        "source": "gRun",
        "pipeline": f"sam3 + {'vlm' if use_vlm else 'hungarian'}_tracking + positioning",
        "n_images": n_total,
        "classes": classes,
        "layers": layers,
        "n_triangulated": n_triangulated,
        "n_lidar_positioned": n_lidar_positioned,
        "n_buildings": n_buildings,
        "total_features": len(features),
        "total_tracks": len(tracks),
        "total_api_calls": total_api_calls,
        "total_outliers_removed": total_outliers,
        "classified": args.classify,
        "classify_removed": classify_removed,
        "cross_dedup_removed": cross_dedup_removed,
        "created": datetime.now(timezone.utc).isoformat(),
    }
    if detect_classes:
        metadata.update({
            "az_tol": az_tol,
            "window": window,
            "min_views": min_views,
            "max_obs": max_obs,
            "model": api_model,
        })
    _save_geojson(output_path, features, metadata)

    elapsed = time.time() - t_total
    print(f"\n  Output: {output_path}")
    parts = []
    if n_triangulated > 0:
        parts.append(f"{n_triangulated} tri")
    if n_lidar_positioned > 0:
        parts.append(f"{n_lidar_positioned} lidar")
    if n_buildings > 0:
        parts.append(f"{n_buildings} buildings")
    print(f"  {len(features)} features ({' + '.join(parts) if parts else '0'})")
    if detect_classes:
        print(f"  {len(tracks)} total tracks")
    print(f"  Total time: {_fmt_time(elapsed)}")

    # Print triangulation error stats
    tri_feats_out = [f for f in features if f["properties"].get("layer") == "triangulated"]
    if tri_feats_out:
        errs = [f["properties"]["triangulation_error_m"] for f in tri_feats_out]
        views = [f["properties"]["n_views"] for f in tri_feats_out]
        outliers = [f["properties"]["n_outliers_removed"] for f in tri_feats_out]
        print(f"  Tri error: mean={np.mean(errs):.2f}m, median={np.median(errs):.2f}m")
        print(f"  Views: mean={np.mean(views):.1f}, max={max(views)}")
        if sum(outliers) > 0:
            print(f"  Outliers removed: {sum(outliers)} across {sum(1 for o in outliers if o > 0)} features")

    # Print LiDAR stats
    lidar_feats_out = [f for f in features if f["properties"].get("layer") == "lidar"]
    if lidar_feats_out:
        views = [f["properties"]["n_views"] for f in lidar_feats_out]
        heights = [f["properties"]["height_m"] for f in lidar_feats_out if "height_m" in f["properties"]]
        print(f"  LiDAR: {len(lidar_feats_out)} features, views mean={np.mean(views):.1f}")
        if heights:
            print(f"  Heights: mean={np.mean(heights):.1f}m, range=[{np.min(heights):.1f}, {np.max(heights):.1f}]m")

    # Print building stats
    if n_buildings > 0:
        bld_feats = [f for f in features if f["properties"].get("layer") == "building"]
        n_3d = sum(1 for f in bld_feats if f["properties"].get("has_3d"))
        n_addr = sum(1 for f in bld_feats if f["properties"].get("subclass") != "no_number")
        print(f"  Buildings: {n_buildings} ({n_addr} with address, {n_3d} with 3D)")


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════


# ── Building pipeline helpers (ported from gBuild.py) ───────────────────────

_OVERPASS_URL = "https://overpass-api.de/api/interpreter"


def _query_overpass_buildings(bbox, timeout=30, retries=3):
    """Download OSM buildings + address nodes via Overpass API."""
    south, west, north, east = bbox
    query = f"""
[out:json][timeout:{timeout}];
(
  way["building"]({south},{west},{north},{east});
  relation["building"]({south},{west},{north},{east});
  node["addr:housenumber"]({south},{west},{north},{east});
);
out body;
>;
out skel qt;
"""
    for attempt in range(1, retries + 1):
        print(f"    Overpass attempt {attempt}/{retries}...")
        try:
            resp = requests.post(
                _OVERPASS_URL, data={"data": query}, timeout=timeout + 10)
            resp.raise_for_status()
            data = resp.json()
            print(f"    Received {len(data.get('elements', []))} elements")
            return data
        except Exception as e:
            print(f"    Attempt {attempt} failed: {e}")
            if attempt < retries:
                time.sleep(2 * attempt)
            else:
                raise RuntimeError(f"Overpass failed after {retries} attempts: {e}")


def _build_node_index(elements):
    """Build {node_id: (lon, lat)} lookup from Overpass elements."""
    nodes = {}
    for el in elements:
        if el["type"] == "node":
            nodes[el["id"]] = (el["lon"], el["lat"])
    return nodes


def _extract_buildings(elements, nodes):
    """Extract building polygons from Overpass elements."""
    buildings = []
    for el in elements:
        if el["type"] == "way" and "building" in el.get("tags", {}):
            coords = [list(nodes[nid]) for nid in el.get("nodes", []) if nid in nodes]
            if len(coords) < 4:
                continue
            if coords[0] != coords[-1]:
                coords.append(coords[0])
            buildings.append({"osm_id": el["id"], "tags": el.get("tags", {}), "coords": coords})
        elif el["type"] == "relation" and "building" in el.get("tags", {}):
            way_index = {e["id"]: e for e in elements if e["type"] == "way"}
            members = el.get("members", [])
            outer_ways = [m for m in members if m.get("role") == "outer" and m["type"] == "way"]
            if not outer_ways:
                outer_ways = [m for m in members if m["type"] == "way"]
            for ow in outer_ways:
                way_el = way_index.get(ow["ref"])
                if not way_el:
                    continue
                coords = [list(nodes[nid]) for nid in way_el.get("nodes", []) if nid in nodes]
                if len(coords) < 4:
                    continue
                if coords[0] != coords[-1]:
                    coords.append(coords[0])
                buildings.append({"osm_id": el["id"], "tags": el.get("tags", {}), "coords": coords})
    return buildings


def _extract_address_nodes(elements):
    """Extract addr:* nodes for spatial join to buildings."""
    addr_nodes = []
    for el in elements:
        if el["type"] == "node" and "tags" in el:
            tags = el.get("tags", {})
            if "addr:housenumber" in tags:
                addr_nodes.append({
                    "lon": el["lon"], "lat": el["lat"],
                    "housenumber": tags.get("addr:housenumber"),
                    "street": tags.get("addr:street"),
                })
    return addr_nodes


def _shoelace_area_np(utm_pts):
    """Vectorized shoelace formula for polygon area."""
    pts = np.array(utm_pts)
    x, y = pts[:, 0], pts[:, 1]
    return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0


def _build_building_features(buildings, wgs_to_utm):
    """Convert raw OSM buildings to GeoJSON features with UTM centroids."""
    features = []
    for idx, bld in enumerate(buildings, 1):
        coords = bld["coords"]
        tags = bld["tags"]
        rounded = [[round(c[0], 6), round(c[1], 6)] for c in coords]
        utm_pts = [wgs_to_utm.transform(c[0], c[1]) for c in coords]
        area = _shoelace_area_np(utm_pts)
        cx = sum(p[0] for p in utm_pts) / len(utm_pts)
        cy = sum(p[1] for p in utm_pts) / len(utm_pts)
        housenumber = tags.get("addr:housenumber")
        street = tags.get("addr:street")
        address = f"{street} {housenumber}" if street and housenumber else street or None

        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [rounded]},
            "properties": {
                "id": f"osm_building_{idx:04d}",
                "class": "osm_building",
                "osm_id": bld["osm_id"],
                "building_type": tags.get("building", "yes"),
                "name": tags.get("name"),
                "housenumber": housenumber,
                "street": street,
                "address": address,
                "area_m2": round(area, 1),
                "source": "gRun",
                "utm_x": round(cx, 2), "utm_y": round(cy, 2),
            },
        })
    return features


def _assign_addresses_osm(building_features, addr_nodes, wgs_to_utm, max_dist=15.0):
    """Assign address nodes to buildings (OSM fallback).

    Strategy:
    1. Point-in-polygon: addr node falls inside building footprint (WGS84)
    2. Fallback: nearest building centroid within max_dist (UTM)
    """
    if not addr_nodes or not building_features:
        return

    bld_paths = []
    for feat in building_features:
        ring = feat["geometry"]["coordinates"][0]
        bld_paths.append(MplPath(ring))

    bld_addrs = {i: [] for i in range(len(building_features))}
    unmatched = []

    for ai, an in enumerate(addr_nodes):
        pt = (an["lon"], an["lat"])
        matched = False
        for bi, path in enumerate(bld_paths):
            if path.contains_point(pt):
                bld_addrs[bi].append(an)
                matched = True
                break
        if not matched:
            unmatched.append(ai)

    pip_matched = sum(1 for v in bld_addrs.values() if v)

    if unmatched:
        bld_centroids = np.array([
            [f["properties"]["utm_x"], f["properties"]["utm_y"]]
            for f in building_features
        ])
        bld_tree = cKDTree(bld_centroids)

        unmatched_utm = np.array([
            wgs_to_utm.transform(addr_nodes[ai]["lon"], addr_nodes[ai]["lat"])
            for ai in unmatched
        ])
        dists, indices = bld_tree.query(unmatched_utm)

        for j, ai in enumerate(unmatched):
            if dists[j] <= max_dist:
                bld_addrs[indices[j]].append(addr_nodes[ai])

    assigned = 0
    multi = 0
    enriched_google = 0
    for bi, addrs in bld_addrs.items():
        if not addrs:
            continue
        props = building_features[bi]["properties"]
        # Collect OSM addr labels
        seen = set()
        unique = []
        for a in addrs:
            street = a.get("street", "")
            num = a["housenumber"]
            label = f"{street} {num}".strip() if street else num
            if label not in seen:
                seen.add(label)
                unique.append({"street": street, "housenumber": num, "label": label})

        # Merge with existing Google address if present
        if props.get("address_source") == "google_maps" and props.get("address"):
            google_label = props["address"]
            if google_label not in seen:
                seen.add(google_label)
                unique.insert(0, {
                    "street": props.get("street", ""),
                    "housenumber": props.get("housenumber", ""),
                    "label": google_label,
                })
            enriched_google += 1

        if not unique:
            continue

        def _civic_sort_key(a):
            s = a["housenumber"]
            # Extract leading digits for natural sort: "5/A" → (5,"A"), "10" → (10,"")
            i = 0
            while i < len(s) and s[i].isdigit():
                i += 1
            num = int(s[:i]) if i > 0 else float('inf')
            return (a["street"], num, s[i:])
        unique.sort(key=_civic_sort_key)

        props["housenumber"] = ", ".join(a["housenumber"] for a in unique if a["housenumber"])
        streets = list(dict.fromkeys(a["street"] for a in unique if a["street"]))
        props["street"] = ", ".join(streets) if streets else props.get("street")
        props["address"] = ", ".join(a["label"] for a in unique)
        if props.get("address_source") != "google_maps":
            props["address_source"] = "osm"
        elif len(unique) > 1:
            props["address_source"] = "google_maps+osm"
        assigned += 1
        if len(unique) > 1:
            multi += 1

    total = len(building_features)
    msg = (f"    OSM addresses: {assigned}/{total} buildings "
           f"({pip_matched} pip, {assigned - pip_matched} proximity, "
           f"{multi} multi)")
    if enriched_google:
        msg += f", {enriched_google} enriched (Google+OSM)"
    print(msg)


def _google_geocode_addresses(building_features, api_key, batch_delay=0.2):
    """Assign addresses to buildings via Google Maps reverse geocoding."""
    if not building_features or not api_key:
        return

    print(f"    Google Maps geocoding {len(building_features)} buildings...")
    found = 0
    not_found = 0

    for i, feat in enumerate(building_features):
        props = feat["properties"]
        coords = feat["geometry"]["coordinates"][0]
        lon = sum(c[0] for c in coords) / len(coords)
        lat = sum(c[1] for c in coords) / len(coords)

        try:
            url = (
                f"https://maps.googleapis.com/maps/api/geocode/json"
                f"?latlng={lat},{lon}&key={api_key}"
                f"&language=it"
            )
            resp = requests.get(url, timeout=10)
            data = resp.json()

            if data.get("status") == "OK" and data.get("results"):
                result = data["results"][0]
                components = result.get("address_components", [])
                street_num = next(
                    (c["long_name"] for c in components
                     if "street_number" in c["types"]), None)
                subpremise = next(
                    (c["long_name"] for c in components
                     if "subpremise" in c["types"]), None)
                route = next(
                    (c["long_name"] for c in components
                     if "route" in c["types"]), None)

                if street_num:
                    civico = f"{street_num}/{subpremise}" if subpremise else street_num
                    props["housenumber"] = civico
                    props["street"] = route
                    props["address"] = f"{route} {civico}" if route else civico
                    props["address_source"] = "google_maps"
                    found += 1
                elif route:
                    props["street"] = route
                    props["address"] = route
                    props["address_source"] = "google_maps"
                    found += 1
                else:
                    formatted = result.get("formatted_address", "")
                    if formatted:
                        props["address"] = formatted.split(",")[0].strip()
                        props["address_source"] = "google_maps"
                        found += 1
                    else:
                        not_found += 1
            else:
                not_found += 1
        except Exception as e:
            print(f"      ! {props.get('id', '?')}: {e}")
            not_found += 1

        if (i + 1) % 10 == 0:
            time.sleep(batch_delay)

    print(f"    Google geocoding: {found}/{len(building_features)} found, "
          f"{not_found} not found")


def _bld_gpu_pip_filter(grid, idx_gpu, utm_polygon, min_pts, pip_radius=0.0):
    """GPU radius indices -> CPU point-in-polygon -> filtered GPU indices."""
    pts_xy = torch.stack([grid.x[idx_gpu], grid.y[idx_gpu]], dim=1).cpu().numpy()
    path = MplPath(utm_polygon)
    mask_np = path.contains_points(pts_xy, radius=pip_radius)
    if mask_np.sum() < min_pts:
        return None, None
    mask_t = torch.from_numpy(mask_np).to(grid.device)
    inside_idx = idx_gpu[mask_t]
    return inside_idx, grid.z[inside_idx]


def _lidar_building_heights_gpu(features, grid, wgs_to_utm, cfg_building):
    """GPU-accelerated building height extraction.

    Uses GPUSpatialGrid.query_radius() + torch.sort for Z percentiles.
    Point-in-polygon remains on CPU (matplotlib Path, C-optimized).
    Parameters from cfg_building dict.
    """
    min_height = cfg_building.get("min_height_m", 2.0)
    min_points = cfg_building.get("min_lidar_pts", 10)
    buffer_m = cfg_building.get("buffer_m", 5.0)
    pip_radius = cfg_building.get("pip_radius", 0.0)

    buildings = [f for f in features if f["properties"].get("class") == "osm_building"]
    print(f"    Processing {len(buildings)} buildings (GPU)...")

    if not buildings:
        return []

    osm_3d = []
    skipped_few = 0
    skipped_low = 0

    for i, feat in enumerate(buildings):
        coords = feat["geometry"]["coordinates"][0]
        utm_coords = np.array([wgs_to_utm.transform(lon, lat) for lon, lat in coords])

        cx, cy = utm_coords[:, 0].mean(), utm_coords[:, 1].mean()
        x_min, y_min = utm_coords.min(axis=0)
        x_max, y_max = utm_coords.max(axis=0)
        diag = math.sqrt((x_max - x_min)**2 + (y_max - y_min)**2)

        idx_gpu = grid.query_radius(cx, cy, diag / 2 + buffer_m)
        if len(idx_gpu) < min_points:
            skipped_few += 1
            continue

        inside_idx, zz = _bld_gpu_pip_filter(grid, idx_gpu, utm_coords, min_points,
                                              pip_radius=pip_radius)
        if inside_idx is None:
            skipped_few += 1
            continue

        zz_sorted = torch.sort(zz).values
        n = len(zz_sorted)
        ground_z = float(zz_sorted[max(0, int(n * 0.05))])
        roof_z = float(zz_sorted[min(n - 1, int(n * 0.95))])
        height_m = roof_z - ground_z
        if height_m < min_height:
            skipped_low += 1
            continue

        area_m2 = _shoelace_area_np(utm_coords)
        seq = len(osm_3d) + 1
        src_props = feat["properties"]
        osm_3d.append({
            "type": "Feature",
            "geometry": feat["geometry"],
            "properties": {
                "id": f"osm_3d_{seq:04d}",
                "class": "building",
                "height_m": round(height_m, 1),
                "ground_z": round(ground_z, 1),
                "roof_z": round(roof_z, 1),
                "area_m2": round(area_m2, 1),
                "n_lidar_points": int(n),
                "confidence": round(min(n / 500, 1.0), 2),
                "source": "gRun",
                "housenumber": src_props.get("housenumber"),
                "street": src_props.get("street"),
                "address": src_props.get("address"),
                "name": src_props.get("name"),
                "utm_x": round(float(cx), 2),
                "utm_y": round(float(cy), 2),
            },
        })

        if (i + 1) % 50 == 0:
            print(f"      {i+1}/{len(buildings)}, {len(osm_3d)} valid")

    print(f"    -> {len(osm_3d)} osm_3d (skip: {skipped_few} few pts, {skipped_low} low height)")
    return osm_3d


# ── LiDAR positioning helpers ────────────────────────────────────────────────

# Lazy-loaded module reference (set by _load_lidar_context on first call)
_gLidarMaster = None

CONSENSUS_RADIUS_DEFAULT = 3.0  # metres — multi-ray consensus grouping (fallback)


def _load_lidar_context(cfg, run_dir: Path, run_name: str, device: torch.device) -> dict:
    """Lazy-load gLidarMaster and build LiDAR context (grid, camera poses, building mask).

    Returns dict with keys: grid, camera_poses, building_mask, CLASS_CONFIG,
    refine_raw_features_gpu, quality_filter, deduplicate, utm_to_wgs.
    """
    global _gLidarMaster
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "gLidarMaster", _SCRIPT_DIR / "gLidarMaster.py",
    )
    _gLidarMaster = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_gLidarMaster)

    from pyproj import Transformer
    wgs_to_utm_p = Transformer.from_crs(
        _gLidarMaster.CRS_WGS84, _gLidarMaster.CRS_UTM32N, always_xy=True,
    )
    utm_to_wgs_p = Transformer.from_crs(
        _gLidarMaster.CRS_UTM32N, _gLidarMaster.CRS_WGS84, always_xy=True,
    )

    # Load LAZ → GPU
    laz_dir = _Lidar.laz_dir
    laz_path = _gLidarMaster.find_laz_file(laz_dir, run_name)
    print(f"    Loading LiDAR: {laz_path.name}")
    x_t, y_t, z_t, i_t = _gLidarMaster.load_laz_to_gpu(laz_path, device)

    print(f"    Building GPU spatial grid (cell=3.0m)...")
    t0 = time.time()
    grid = _gLidarMaster.GPUSpatialGrid(x_t, y_t, z_t, i_t, 3.0)
    del x_t, y_t, z_t, i_t
    torch.cuda.empty_cache()
    print(f"    Grid: {grid.nx}×{grid.ny} cells in {time.time() - t0:.2f}s")

    # Camera poses
    print("    Loading camera poses...")
    camera_poses = _gLidarMaster.load_camera_poses(run_dir)

    # Building/road context from gg.geojson
    gg_path = _Paths.output_geojson_dir / "gg.geojson"
    building_mask = None
    road_lines_utm = []
    building_polys_utm = []

    if gg_path.exists():
        print(f"    Loading {gg_path.name} for spatial context...")
        gg_data = _gLidarMaster.load_gg_geojson(gg_path)
        road_feats = [f for f in gg_data["features"]
                      if f["properties"].get("class") == "osm_road"]
        building_feats = [f for f in gg_data["features"]
                          if f["properties"].get("class")
                          in ("osm_building", "osm_3d")]
        road_lines_utm = _gLidarMaster._convert_roads_to_utm(road_feats, wgs_to_utm_p)
        building_polys_utm = _gLidarMaster._convert_buildings_to_utm(
            building_feats, wgs_to_utm_p,
        )
        print(f"    Roads: {len(road_lines_utm)}, Buildings: {len(building_polys_utm)}")

        if building_polys_utm:
            print("    Computing building mask...")
            building_mask = _gLidarMaster.compute_building_mask(grid, building_polys_utm)
    else:
        print(f"    WARNING: {gg_path} not found — no road/building context")

    return {
        "grid": grid,
        "camera_poses": camera_poses,
        "building_mask": building_mask,
        "road_lines_utm": road_lines_utm,
        "building_polys_utm": building_polys_utm,
        "refine_raw_features_gpu": _gLidarMaster.refine_raw_features_gpu,
        "quality_filter": _gLidarMaster.quality_filter,
        "deduplicate": _gLidarMaster.deduplicate,
        "utm_to_wgs": utm_to_wgs_p,
    }


def _multi_ray_consensus(
    hits: list[dict], lidar_ccfg: dict, utm_to_wgs,
) -> dict:
    """Multi-ray consensus: score by LiDAR evidence, average nearby positions.

    Ported from gTree.py multi-ray consensus logic.
    """
    consensus_radius = lidar_ccfg.get("cluster_radius", CONSENSUS_RADIUS_DEFAULT)

    # Score each hit by LiDAR evidence (points × height)
    scored = []
    for h in hits:
        p = h["properties"]
        score = p.get("lidar_n_points", 0) * max(p.get("height_m", 0), 0.1)
        scored.append((score, h))
    scored.sort(key=lambda x: x[0], reverse=True)

    best_score, best_hit = scored[0]
    bx = best_hit["properties"]["utm_x"]
    by = best_hit["properties"]["utm_y"]

    # Find hits within consensus radius of the best hit
    nearby = [best_hit]
    for _score, h in scored[1:]:
        hx = h["properties"]["utm_x"]
        hy = h["properties"]["utm_y"]
        if math.hypot(hx - bx, hy - by) <= consensus_radius:
            nearby.append(h)

    if len(nearby) >= 2:
        # Average UTM positions for multi-ray consensus
        avg_x = float(np.mean([h["properties"]["utm_x"] for h in nearby]))
        avg_y = float(np.mean([h["properties"]["utm_y"] for h in nearby]))
        best_hit["properties"]["utm_x"] = round(avg_x, 2)
        best_hit["properties"]["utm_y"] = round(avg_y, 2)
        lon, lat = utm_to_wgs.transform(avg_x, avg_y)
        best_hit["geometry"]["coordinates"] = [round(lon, 6), round(lat, 6)]
        best_hit["properties"]["n_rays_consensus"] = len(nearby)

    return best_hit


def _enrich_lidar_feature(
    feat: dict, trk, cls: str, max_obs: int,
) -> None:
    """Enrich a LiDAR-positioned feature with track metadata.

    Adds id, class, source, observations, and VLM classification if available.
    Ported from gTree.py enrichment logic.
    """
    p = feat["properties"]
    p["id"] = trk.track_id
    p["class"] = f"{cls}_lidar"
    p["layer"] = "lidar"
    p["source"] = "gRun"
    p["n_views"] = len(trk.observations)
    p["n_observations"] = len(trk.observations)
    p.pop("_track_idx", None)

    # Best observation for representative metadata
    best_obs = max(trk.observations, key=lambda o: o.get("confidence", 0))
    p["confidence"] = best_obs.get("confidence", 0)
    p["source_image"] = best_obs["source_image"]
    if "bbox" not in p:
        p["bbox"] = best_obs["bbox"]
    p["detection_ids"] = [o.get("det_id", o.get("id", "")) for o in trk.observations]

    # All observations for viewer (lightweight for non-top-N)
    all_obs = []
    top_obs = sorted(
        trk.observations,
        key=lambda o: o.get("confidence", 0),
        reverse=True,
    )
    top_set = set(id(o) for o in top_obs[:max_obs])
    for o in trk.observations:
        if id(o) in top_set:
            all_obs.append(o)
        else:
            light = {k: v for k, v in o.items() if k != "polygon"}
            all_obs.append(light)
    p["observations"] = all_obs

    # Add VLM classification metadata if available
    if hasattr(trk, "_subclass"):
        p["subclass"] = trk._subclass
        if hasattr(trk, "_visual_conf"):
            p["visual_confidence"] = trk._visual_conf
        if hasattr(trk, "_description"):
            p["visual_description"] = trk._description
        if hasattr(trk, "_vlm_extra"):
            for ek, ev in trk._vlm_extra.items():
                if ek != "subclass" and ev is not None:
                    p[ek] = ev


def _cross_dedup(features: list[dict], radius: float) -> list[dict]:
    """Merge nearby features from different passes (cross-direction dedup).

    Unlike _spatial_dedup, this:
      - Uses a larger radius (typically 6-8 m vs 4 m)
      - Sorts by n_observations (rewards tracks with more history)
      - Merges observations from the discarded feature into the keeper
    """
    if not features:
        return features

    # Sort: most observations first, then lowest tri error as tiebreak
    ranked = sorted(
        features,
        key=lambda f: (
            -f["properties"]["n_observations"],
            f["properties"].get("triangulation_error_m", 999),
        ),
    )

    kept: list[dict] = []
    kept_coords: list[tuple[float, float]] = []

    for feat in ranked:
        fx = feat["properties"]["utm_x"]
        fy = feat["properties"]["utm_y"]

        # Check if any kept feature is within radius
        merged = False
        for ki, (kx, ky) in enumerate(kept_coords):
            dist = math.sqrt((fx - kx) ** 2 + (fy - ky) ** 2)
            if dist <= radius:
                # Merge observations into keeper
                keeper = kept[ki]
                kp = keeper["properties"]
                fp = feat["properties"]

                existing_det_ids = set(kp.get("detection_ids", []))
                for obs in fp.get("observations", []):
                    det_id = obs.get("det_id", obs.get("id", ""))
                    if det_id not in existing_det_ids:
                        kp["observations"].append(obs)
                        kp["detection_ids"].append(det_id)
                        existing_det_ids.add(det_id)

                kp["n_observations"] = len(kp["observations"])
                kp["n_views"] = max(kp["n_views"], fp["n_views"])
                merged = True
                break

        if not merged:
            kept.append(feat)
            kept_coords.append((fx, fy))

    return kept


def _make_observation(feat: dict, loc: dict,
                      img_w: int, img_h: int,
                      use_bottom: bool = False) -> dict:
    """Extract observation dict from a detection feature.

    Computes corrected azimuth using full camera pose (heading + pitch + roll).
    If use_bottom=True, azimuth targets the bottom of the bbox (for trees).
    """
    props = feat["properties"]
    corrected_az = _observation_corrected_azimuth(feat, loc, img_w, img_h, use_bottom=use_bottom)
    return {
        "source_image": props["source_image"],
        "det_id": props["id"],
        "bbox": props["bbox"],
        "polygon": props.get("polygon"),
        "azimuth": corrected_az,
        "azimuth_uncorrected": props["azimuth"],
        "confidence": props.get("confidence", 0),
        "camera_lon": loc["lon"],
        "camera_lat": loc["lat"],
        "camera_heading": loc["heading"],
        "camera_pitch": loc.get("pitch", 0.0),
        "camera_roll": loc.get("roll", 0.0),
    }


def _create_track(
    tracks: list[Track],
    counter: dict[str, int],
    cls: str,
    feat: dict,
    loc: dict,
    img_w: int,
    img_h: int,
    image_index: int,
    azimuth: float,
    crop_b64: str | None,
    use_bottom: bool = False,
) -> Track:
    """Create a new track and append to tracks list."""
    counter[cls] = counter.get(cls, 0) + 1
    track_id = f"trk_{cls}_{counter[cls]:04d}"

    obs = _make_observation(feat, loc, img_w, img_h, use_bottom=use_bottom)

    trk = Track(
        track_id=track_id,
        obj_class=cls,
        observations=[obs],
        last_crop_b64=crop_b64,
        last_image_index=image_index,
        last_azimuth=azimuth,
    )
    tracks.append(trk)
    return trk


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="gRun — Standalone detect + track + classify pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Available classes: {', '.join(ALL_CLASSES)}",
    )
    parser.add_argument("--test", action="store_true",
                        help="Test mode: Run08, start=53, count=10, output=/workspace/geojson/test.geojson")
    parser.add_argument("--run", default=None, help="Run name (e.g. Run08)")
    parser.add_argument("--classes", default="lamp_post",
                        help="Comma-separated classes (default: lamp_post)")
    parser.add_argument("--start", type=int, default=0, help="Start image index")
    parser.add_argument("--count", type=int, default=0, help="Number of images (0=all)")
    parser.add_argument("--output", default=None, help="Output geojson path")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to SAM3 checkpoint")
    parser.add_argument("--tiles", type=int, default=_CFG["detection"]["tiles"],
                        help=f"Number of vertical tiles per image (default: {_CFG['detection']['tiles']})")
    parser.add_argument("--tile-size", type=int, default=None,
                        help="2D tile size in pixels (overrides --tiles)")
    parser.add_argument("--crop-top", type=float, default=None)
    parser.add_argument("--crop-bottom", type=float, default=None)
    parser.add_argument("--no-bf16", action="store_true",
                        help="Disable BF16 (use FP32)")
    # Tracking parameters
    parser.add_argument("--window", type=int, default=_CFG["tracking"]["active_window"],
                        help=f"Active track window in images (default: {ACTIVE_WINDOW})")
    parser.add_argument("--az-tol", type=float, default=_CFG["tracking"]["az_predict_tol_deg"],
                        help=f"Azimuth prediction tolerance in degrees (default: {AZ_PREDICT_TOL})")
    parser.add_argument("--concurrent", type=int, default=_CFG["vlm"]["concurrent"],
                        help=f"Max concurrent API calls (default: {_CFG['vlm']['concurrent']})")
    parser.add_argument("--min-views", type=int, default=_CFG["tracking"]["min_views"],
                        help=f"Min views for triangulation (default: {_CFG['tracking']['min_views']})")
    parser.add_argument("--max-obs", type=int, default=_CFG["tracking"]["max_obs"],
                        help=f"Max observations per track (default: {_CFG['tracking']['max_obs']})")
    parser.add_argument("--model", default=None,
                        help="Override API model")
    parser.add_argument("--prompt", default=None, nargs="+",
                        help="Override prompt(s) for the class (single class only)")
    parser.add_argument("--vlm", action="store_true",
                        help="Enable VLM matching (default: off, Hungarian assignment)")
    parser.add_argument("--no-vlm", action="store_true",
                        help="(deprecated, now the default) Hungarian assignment")
    parser.add_argument("--no-dedup", action="store_true",
                        help="Skip spatial dedup")
    parser.add_argument("--no-filter", action="store_true",
                        help="Skip LiDAR quality filter")
    parser.add_argument("--classify", action="store_true",
                        help="Enable VLM classification post-tracking (filter false positives)")
    parser.add_argument("--gg", default=None,
                        help="Path to gg.geojson for road/building context (LiDAR positioning)")
    parser.add_argument("--no-google", action="store_true",
                        help="Skip Google Maps geocoding for buildings (use OSM addr nodes)")
    args = parser.parse_args()

    # --test mode defaults
    if args.test:
        if args.run is None:
            args.run = "Run08"
        if args.start == 0:
            args.start = 53
        if args.count == 0:
            args.count = 10
        if args.output is None:
            args.output = "/workspace/geojson/test.geojson"

    if not args.run:
        parser.error("--run is required (or use --test)")
    if not args.output:
        parser.error("--output is required (or use --test)")

    asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    main()
