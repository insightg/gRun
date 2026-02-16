#!/usr/bin/env python3
"""gDetect.py — SAM3 detection pipeline.

Self-contained pipeline, zero external API calls.

Stage 1 — SAM3 Detection (GPU):
  Single-pass multi-prompt detection per panoramic image.
  Tiled processing (6 vertical strips) with IoU NMS dedup.

Stage 2 — Geometric Triangulation (optional, --tri):
  Ray-ray intersection matching across consecutive images.
  Least-squares bearing triangulation for multi-view clusters.
  No LiDAR, no VLM — purely geometric.

Output: geojson/{run}_det.geojson  (or {run}_tri.geojson with --tri)

Usage:
    cd /workspace/new_world
    python scripts/build/gDetect.py --run Run08
    python scripts/build/gDetect.py --run Run08 --classes lamp_post,road_sign
    python scripts/build/gDetect.py --run Run08 --tri --min-views 2
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

sys.path.insert(0, str(Path(__file__).resolve().parent / "dep"))
from nw_config import load_config


# ═══════════════════════════════════════════════════════════════════════════════
# Per-class configuration
# ═══════════════════════════════════════════════════════════════════════════════

CLASS_CONFIG = {
    "lamp_post": {
        "prompts": [
            "A street lamp on a pole.",
            "A street light pole from its base on the ground to the lamp on top.",
            "A lamp head on a curved arm attached to a pole.",
        ],
        "min_score": 0.50,
        "iou_dedup": 0.4,
        "crop_top": 0.10, "crop_bottom": 0.75,
        "dedup_radius": 4.0,
        "max_ray_dist": 50.0,
    },
    "road_sign": {
        "prompts": ["A road sign.", "A traffic sign.", "A street sign on a pole."],
        "iou_dedup": 0.4,
        "crop_top": 0.10, "crop_bottom": 0.65,
        "dedup_radius": 3.0,
        "max_ray_dist": 50.0,
    },
    "traffic_light": {
        "prompts": ["A traffic light.", "A traffic signal on a pole."],
        "iou_dedup": 0.4,
        "crop_top": 0.10, "crop_bottom": 0.60,
        "dedup_radius": 3.0,
        "max_ray_dist": 50.0,
    },
    "tree": {
        "prompts": [
            "A tree.", "A large tree with leafy canopy.",
            "A row of trees along the road.",
        ],
        "iou_dedup": 0.3,
        "crop_top": 0.08, "crop_bottom": 0.65,
        "dedup_radius": 4.0,
        "max_ray_dist": 60.0,
        "az_bottom": True,  # use bottom of bbox for azimuth (trunk position)
    },
    "trash_bin": {
        "prompts": ["A trash bin.", "A waste container on the sidewalk."],
        "iou_dedup": 0.4,
        "crop_top": 0.15, "crop_bottom": 0.75,
        "dedup_radius": 2.5,
        "max_ray_dist": 40.0,
    },
    "dehors": {
        "prompts": ["Outdoor seating area.", "Tables and chairs on the sidewalk."],
        "iou_dedup": 0.3,
        "crop_top": 0.15, "crop_bottom": 0.75,
        "dedup_radius": 5.0,
        "max_ray_dist": 40.0,
    },
    "manhole": {
        # crop_top>=0.40: ground-level objects — exclude zenith where Ladybug
        # camera rig appears as "round metal cover" false positive
        "prompts": [
            "A manhole cover on the road surface.",
            "A drainage grate or utility cover embedded in the road.",
            "A metal or concrete access cover flush with the road surface.",
        ],
        "iou_dedup": 0.4,
        "crop_top": 0.40, "crop_bottom": 0.82,
        "dedup_radius": 3.0,
        "max_ray_dist": 30.0,
    },
    "road_crack": {
        # crop_top>=0.40: ground-level objects — same zenith exclusion
        "prompts": [
            "A crack or fissure in the asphalt road surface.",
            "A pothole with broken asphalt edges.",
            "Damaged deteriorated asphalt with visible cracks.",
        ],
        "iou_dedup": 0.3,
        "crop_top": 0.40, "crop_bottom": 0.82,
        "dedup_radius": 5.0,
        "max_ray_dist": 30.0,
    },
    "driveway": {
        "prompts": ["A driveway entrance.", "A vehicle gate or entrance."],
        "iou_dedup": 0.3,
        "crop_top": 0.15, "crop_bottom": 0.75,
        "dedup_radius": 3.0,
        "max_ray_dist": 40.0,
    },
    "house_door": {
        "prompts": [
            "A house entrance door.", "A building front door.",
            "A door on a building facade.",
        ],
        "iou_dedup": 0.4,
        "crop_top": 0.15, "crop_bottom": 0.75,
        "dedup_radius": 4.0,
        "max_ray_dist": 40.0,
    },
    "number_plate": {
        "prompts": [
            "A house number plate on a wall.", "A civic number on a building.",
            "A street number sign on a facade.",
        ],
        "iou_dedup": 0.4,
        "crop_top": 0.10, "crop_bottom": 0.70,
        "dedup_radius": 4.0,
        "max_ray_dist": 30.0,
    },
    "bench": {
        "prompts": [
            "A bench on the sidewalk.",
            "A public seating bench along the street.",
            "A park bench or street bench.",
        ],
        "min_score": 0.08,
        "iou_dedup": 0.4,
        "crop_top": 0.20, "crop_bottom": 0.80,
        "dedup_radius": 3.0,
        "max_ray_dist": 40.0,
    },
    "road_marking": {
        "prompts": [
            "A pedestrian crossing with white stripes painted on the road.",
            "Road markings painted on the asphalt surface.",
            "A stop line or crosswalk marking on the road.",
            "White or yellow lane markings, arrows, or symbols painted on the road.",
        ],
        "min_score": 0.08,
        "iou_dedup": 0.3,
        "crop_top": 0.40, "crop_bottom": 0.82,
        "dedup_radius": 5.0,
        "max_ray_dist": 30.0,
    },
    "fire_hydrant": {
        "prompts": [
            "A fire hydrant on the sidewalk.",
            "A red or yellow fire hydrant near the road.",
            "A street fire hydrant or standpipe.",
        ],
        "min_score": 0.08,
        "iou_dedup": 0.4,
        "crop_top": 0.25, "crop_bottom": 0.80,
        "dedup_radius": 3.0,
        "max_ray_dist": 30.0,
    },
    "road_barrier": {
        "prompts": [
            "A bollard or post blocking vehicle access.",
            "A metal road barrier or guardrail.",
            "A concrete or metal barrier on the road or sidewalk.",
            "A row of bollards along the sidewalk edge.",
        ],
        "min_score": 0.08,
        "iou_dedup": 0.3,
        "crop_top": 0.20, "crop_bottom": 0.80,
        "dedup_radius": 3.0,
        "max_ray_dist": 40.0,
    },
    "passo_carrabile": {
        "prompts": [
            "A white rectangular sign with text PASSO CARRABILE and a no-parking or no-stopping symbol.",
            "An Italian private driveway sign with PASSO CARRABILE written on it.",
            "A wall-mounted sign showing a no-parking symbol with PASSO CARRABILE text below.",
        ],
        "min_score": 0.08,
        "iou_dedup": 0.4,
        "crop_top": 0.10, "crop_bottom": 0.70,
        "dedup_radius": 4.0,
        "max_ray_dist": 30.0,
    },
    "bus_shelter": {
        "prompts": [
            "A bus stop shelter or canopy on the sidewalk.",
            "A glass or metal bus stop waiting area.",
            "A covered bus stop with a bench or sign.",
        ],
        "min_score": 0.08,
        "iou_dedup": 0.3,
        "crop_top": 0.10, "crop_bottom": 0.75,
        "dedup_radius": 8.0,
        "max_ray_dist": 40.0,
    },
    "public_clock": {
        "prompts": [
            "A public clock on a pole or mounted on a building.",
            "A street clock or tower clock visible from the road.",
            "A clock face on a building facade or lamp post.",
        ],
        "min_score": 0.08,
        "iou_dedup": 0.4,
        "crop_top": 0.05, "crop_bottom": 0.60,
        "dedup_radius": 5.0,
        "max_ray_dist": 40.0,
    },
    "fountain": {
        "prompts": [
            "A public drinking fountain or water fountain on the sidewalk.",
            "A decorative stone or metal fountain in a square or park.",
            "A small drinking water tap or nasone-style fountain on the street.",
        ],
        "min_score": 0.08,
        "iou_dedup": 0.4,
        "crop_top": 0.15, "crop_bottom": 0.80,
        "dedup_radius": 5.0,
        "max_ray_dist": 40.0,
    },
    "wheelchair_ramp": {
        "prompts": [
            "A wheelchair ramp or accessibility ramp at a building entrance.",
            "A sloped concrete ramp for disabled access on the sidewalk.",
            "A curb ramp or curb cut with tactile paving for wheelchair access.",
        ],
        "min_score": 0.08,
        "iou_dedup": 0.3,
        "crop_top": 0.30, "crop_bottom": 0.90,
        "dedup_radius": 3.0,
        "max_ray_dist": 30.0,
    },
}

ALL_CLASSES = tuple(CLASS_CONFIG.keys())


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
            device = load_config().sam3.device
        print(f"Loading SAM3 model...")
        # Resolve BPE path explicitly (pkg_resources fails with editable installs)
        _bpe_candidates = [
            Path(_sam3_pkg.__path__[0]) / "assets" / "bpe_simple_vocab_16e6.txt.gz",
            Path(load_config().paths.sam3_repo) / "assets" / "bpe_simple_vocab_16e6.txt.gz",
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

def load_locations(run_dir: Path, cfg) -> dict:
    """Load camera locations from import_locations.csv."""
    csv_path = run_dir / cfg.panoramic.subfolder_import / "import_locations.csv"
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


def find_run_dir(run_query: str, cfg) -> Path:
    """Find run directory matching query."""
    runs_dir = cfg.paths.runs_dir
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


def _unique_path(path: Path) -> Path:
    """If path exists, append _1, _2, ... until a free name is found."""
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    i = 1
    while True:
        candidate = parent / f"{stem}_{i}{suffix}"
        if not candidate.exists():
            return candidate
        i += 1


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
    crop_top: float,
    crop_bottom: float,
    n_tiles: int = 6,
    tile_overlap: float = 0.05,
    min_score: float = 0.08,
    preloaded_image: Image.Image | None = None,
    tile_size: int | None = None,
) -> dict[str, list[dict]]:
    """Detect all classes in a single panoramic image.

    Single SAM3 pass: encode each tile once, run all prompts on it.
    Returns {class_name: [features]}.
    """
    image = preloaded_image if preloaded_image is not None else _prefetch_image(img_path)
    w, h = image.size

    if tile_size is not None:
        tiles = split_tiles_2d(image, tile_size, tile_overlap, crop_top, crop_bottom)
    else:
        tile_w = w // n_tiles
        overlap_px = int(tile_w * tile_overlap) if n_tiles > 1 else 0
        tiles = split_tiles(image, n_tiles, overlap_px, crop_top, crop_bottom)

    # Phase A: run all GPU inference, collect raw results
    raw_results: list[tuple[np.ndarray, np.ndarray, float, str, int, int, int]] = []
    tile_tw = w // n_tiles

    for tile_img, tile_x_origin, tile_y_origin, tile_olap in tiles:
        detector.set_image(tile_img)
        x_remap = tile_x_origin - tile_olap

        for p in prompts:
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


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 2: Geometric Matching + Triangulation
# ═══════════════════════════════════════════════════════════════════════════════

class UnionFind:
    def __init__(self):
        self._parent: dict[str, str] = {}
        self._rank: dict[str, int] = {}

    def find(self, x: str) -> str:
        if x not in self._parent:
            self._parent[x] = x
            self._rank[x] = 0
        while self._parent[x] != x:
            self._parent[x] = self._parent[self._parent[x]]
            x = self._parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1

    def clusters(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = {}
        for x in self._parent:
            root = self.find(x)
            groups.setdefault(root, []).append(x)
        return groups


def _ray_intersect(
    ax: float, ay: float, az_a: float,
    bx: float, by: float, az_b: float,
) -> tuple[float, float, float, float] | None:
    """Intersect two 2D bearing rays.

    Bearings are azimuth in radians (clockwise from north / +Y).
    Direction: dx = sin(az), dy = cos(az).

    Returns (ix, iy, t1, t2) or None if parallel / behind cameras.
    """
    sa, ca = math.sin(az_a), math.cos(az_a)
    sb, cb = math.sin(az_b), math.cos(az_b)

    det = sa * (-cb) - (-sb) * ca
    if abs(det) < 1e-9:
        return None  # parallel rays

    dx = bx - ax
    dy = by - ay
    t1 = (-cb * dx + sb * dy) / det
    t2 = (ca * dx - sa * dy) / det

    if t1 <= 0 or t2 <= 0:
        return None  # intersection behind one camera

    ix = ax + t1 * sa
    iy = ay + t1 * ca
    return ix, iy, t1, t2


def _circular_diff(a: float, b: float) -> float:
    """Absolute angular difference in radians, handles wraparound."""
    d = abs(a - b) % (2 * math.pi)
    return min(d, 2 * math.pi - d)


def geometric_match(
    det_a: list[dict], loc_a: dict,
    det_b: list[dict], loc_b: dict,
    cls: str, img_w: int, img_h: int,
    wgs_to_utm,
) -> list[tuple[str, str, float, float]]:
    """Match same-class detections between two images via azimuth prediction.

    For each detection in image A, estimate object distance from the bbox base
    pixel (ground-hint), predict its azimuth as seen from camera B, and accept
    only pairs where predicted and actual azimuths agree within AZ_TOL.

    Requires a valid ray intersection for objects without a ground-hint.
    Objects with a ground-hint (bbox base below horizon) use d_est placement
    as fallback when rays are near-parallel.  Objects near the horizon
    (no ground-hint) must pass the ray intersection filter — this prevents
    distant objects from forming mega-cluster chains.

    Returns list of (det_id_a, det_id_b, intersect_x, intersect_y).
    """
    AZ_TOL = math.radians(8.0)   # 8° matching tolerance
    CAM_H = 3.0                   # approx camera height above ground (m)
    D_EST_MAX = 30.0              # max ground-hint distance for fallback
    max_dist = CLASS_CONFIG[cls]["max_ray_dist"]

    # Camera UTM positions
    cam_ax, cam_ay = wgs_to_utm.transform(loc_a["lon"], loc_a["lat"])
    cam_bx, cam_by = wgs_to_utm.transform(loc_b["lon"], loc_b["lat"])

    # Camera baseline
    baseline = math.hypot(cam_bx - cam_ax, cam_by - cam_ay)
    if baseline < 0.5:
        return []  # cameras too close

    candidates = []

    for fa in det_a:
        pa = fa["properties"]
        az_a = math.radians(pa["azimuth"])

        # Ground-hint distance from bbox base pixel
        d_est = None
        bbox = pa["bbox"]
        v_base = bbox[3]  # bottom of bbox (y2) in panorama pixels
        if v_base > img_h * 0.5:  # below horizon → can estimate distance
            el = (v_base / img_h - 0.5) * math.pi
            if el > 0.05:  # at least ~3° below horizon
                d_est = CAM_H / math.tan(el)

        # Distance samples: wide ±50% around hint, dense fallback otherwise
        if d_est is not None and 3 < d_est < 40:
            d_samples = [d_est * 0.5, d_est * 0.75, d_est, d_est * 1.3, d_est * 1.8]
        else:
            d_samples = [3, 5, 8, 12, 18, 25, 35, 50]

        has_ground_hint = d_est is not None and 3 < d_est < D_EST_MAX

        for fb in det_b:
            pb = fb["properties"]
            az_b = math.radians(pb["azimuth"])

            # Find distance sample that minimizes azimuth prediction error
            best_residual = float("inf")
            best_d = d_samples[0]
            for d in d_samples:
                obj_x = cam_ax + d * math.sin(az_a)
                obj_y = cam_ay + d * math.cos(az_a)
                pred_az = math.atan2(obj_x - cam_bx, obj_y - cam_by)
                residual = _circular_diff(pred_az, az_b)
                if residual < best_residual:
                    best_residual = residual
                    best_d = d

            if best_residual >= AZ_TOL:
                continue  # azimuth prediction mismatch

            # Try ray intersection for precise position
            result = _ray_intersect(cam_ax, cam_ay, az_a, cam_bx, cam_by, az_b)
            if result is not None:
                ix, iy, t1, t2 = result
                if t1 <= max_dist and t2 <= max_dist:
                    candidates.append((pa["id"], pb["id"], ix, iy, best_residual))
                    continue

            # Fallback: ground-hinted objects only (prevents mega-chains
            # from distant objects with barely-shifting azimuths)
            if has_ground_hint:
                ix = cam_ax + best_d * math.sin(az_a)
                iy = cam_ay + best_d * math.cos(az_a)
                candidates.append((pa["id"], pb["id"], ix, iy, best_residual))

    if not candidates:
        return []

    # Greedy matching: lowest azimuth residual first, each detection used once
    candidates.sort(key=lambda c: c[4])
    used_a = set()
    used_b = set()
    matches = []
    for id_a, id_b, ix, iy, _res in candidates:
        if id_a in used_a or id_b in used_b:
            continue
        used_a.add(id_a)
        used_b.add(id_b)
        matches.append((id_a, id_b, ix, iy))

    return matches


def triangulate_bearings(
    observations: list[dict],
    locations: dict,
    img_w: int,
    wgs_to_utm,
) -> dict | None:
    """Least-squares bearing triangulation from multiple observations."""
    positions = []
    bearings = []
    for obs in observations:
        loc = locations.get(obs["source_image"])
        if loc is None:
            continue
        cam_x, cam_y = wgs_to_utm.transform(loc["lon"], loc["lat"])
        az_deg = compute_azimuth(obs["bbox"], img_w, loc["heading"])
        az_rad = math.radians(az_deg)
        positions.append((cam_x, cam_y))
        bearings.append(az_rad)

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

    return {
        "utm_x": px,
        "utm_y": py,
        "error_m": round(float(np.mean(errors)), 2),
        "n_views": n,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def run_pipeline(args):
    cfg = load_config(args.config)
    t_total = time.time()

    classes = [c.strip() for c in args.classes.split(",")]
    for c in classes:
        if c not in ALL_CLASSES:
            print(f"ERROR: unknown class '{c}' (available: {', '.join(ALL_CLASSES)})")
            sys.exit(1)

    run_dir = find_run_dir(args.run, cfg)
    run_name = run_dir.name
    images_dir = run_dir / cfg.panoramic.subfolder_images
    geojson_dir = Path(cfg.paths.output_geojson_dir)

    suffix = "_tri" if args.tri else "_det"
    output_path = Path(args.output) if args.output else geojson_dir / f"{args.run.lower()}{suffix}.geojson"
    if not output_path.is_absolute():
        output_path = geojson_dir / output_path
    output_path = _unique_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build combined prompts + crop bounds
    prompts = []
    for cls in classes:
        ms = CLASS_CONFIG[cls].get("min_score", 0.08)
        for text in CLASS_CONFIG[cls]["prompts"]:
            prompts.append({"class": cls, "prompt": text, "min_score": ms})
    crop_top = args.crop_top if args.crop_top is not None else min(CLASS_CONFIG[c]["crop_top"] for c in classes)
    crop_bottom = args.crop_bottom if args.crop_bottom is not None else max(CLASS_CONFIG[c]["crop_bottom"] for c in classes)

    img_w = cfg.panoramic.image_width
    img_h = cfg.panoramic.image_height

    # UTM transformer
    import pyproj
    wgs_to_utm = pyproj.Transformer.from_crs("EPSG:4326", f"EPSG:{cfg.lidar.crs_epsg}", always_xy=True)
    utm_to_wgs = pyproj.Transformer.from_crs(f"EPSG:{cfg.lidar.crs_epsg}", "EPSG:4326", always_xy=True)

    print(f"\n{'='*60}")
    print(f"  gDetect — {args.run}")
    print(f"  Classes: {', '.join(classes)} ({len(prompts)} prompts)")
    if args.tile_size:
        crop_h = int(img_h * crop_bottom) - int(img_h * crop_top)
        nc = max(1, round(img_w / args.tile_size))
        nr = max(1, round(crop_h / args.tile_size))
        print(f"  Tile-size: {args.tile_size}px → {nc}×{nr} = {nc*nr} tiles/image  Crop: top={crop_top:.2f} bottom={crop_bottom:.2f}")
    else:
        print(f"  Tiles: {args.tiles}  Crop: top={crop_top:.2f} bottom={crop_bottom:.2f}")
    print(f"  Output: {output_path}")
    print(f"{'='*60}\n")

    # Load locations
    locations = load_locations(run_dir, cfg)
    print(f"  {len(locations)} camera locations")

    # Discover images
    all_images = sorted(
        images_dir.glob(cfg.panoramic.image_pattern),
        key=lambda p: _numeric_key(p.name),
    )
    if args.count > 0:
        image_files = all_images[args.start: args.start + args.count]
    else:
        image_files = all_images[args.start:]
    if not image_files:
        print(f"ERROR: no images in {images_dir}")
        sys.exit(1)
    print(f"  {len(image_files)} images to process\n")

    # ── Stage 1: SAM3 Detection ──────────────────────────────────────────
    print("[Stage 1] SAM3 Detection")
    detector = SAM3Detector(checkpoint=args.checkpoint, use_bf16=not args.no_bf16)

    # Process images with I/O prefetch: load next image on CPU thread
    # while GPU processes the current one.
    all_dets: dict[str, dict[str, list[dict]]] = {}
    total_det_count = 0
    t0 = time.time()

    # Filter to images with valid locations
    valid_images = [(p, locations[p.name]) for p in image_files if p.name in locations]
    n_total = len(valid_images)

    # Prefetch buffer: load next image in background thread
    prefetch_buf: deque[tuple[Path, Image.Image]] = deque()
    prefetch_lock = threading.Lock()

    def _prefetch_worker(paths: list[Path]):
        for p in paths:
            img = _prefetch_image(p)
            with prefetch_lock:
                prefetch_buf.append((p, img))

    # Start prefetching first image immediately
    if valid_images:
        prefetch_thread = threading.Thread(
            target=_prefetch_worker,
            args=([p for p, _ in valid_images],),
            daemon=True,
        )
        prefetch_thread.start()

    for idx, (img_path, loc) in enumerate(valid_images):
        # Wait for prefetched image
        preloaded = None
        while preloaded is None:
            with prefetch_lock:
                if prefetch_buf and prefetch_buf[0][0] == img_path:
                    _, preloaded = prefetch_buf.popleft()
            if preloaded is None:
                time.sleep(0.005)

        per_class = detect_image(
            detector, img_path, loc, classes, prompts,
            crop_top, crop_bottom, n_tiles=args.tiles,
            preloaded_image=preloaded, tile_size=args.tile_size,
        )

        n_img = sum(len(v) for v in per_class.values())
        total_det_count += n_img

        if per_class:
            all_dets[img_path.name] = per_class

        print(_progress_bar(idx + 1, n_total, t0, total_det_count), end="", flush=True)

        # Incremental save every 50 images
        save_every = args.save_every
        if save_every > 0 and (idx + 1) % save_every == 0:
            partial_feats = []
            for _img, cd in all_dets.items():
                for _cls, fl in cd.items():
                    partial_feats.extend(fl)
            _save_geojson(output_path, partial_feats, {
                "run": run_name, "source": "gDetect", "status": "partial",
                "pipeline": "sam3 (detection only — triangulation pending)",
                "n_images_processed": idx + 1, "n_images_total": n_total,
                "classes": classes, "n_detections": len(partial_feats),
                "created": datetime.now(timezone.utc).isoformat(),
            })
            print(f"\n  ** Partial save: {len(partial_feats)} det → {output_path.name}")

    print()  # newline after progress bar
    det_time = time.time() - t0

    # Free SAM3 GPU memory
    del detector
    torch.cuda.empty_cache()

    print(f"\n  Stage 1 done: {total_det_count} detections from {len(all_dets)} images in {det_time:.1f}s")

    # Per-class stats
    for cls in classes:
        n = sum(len(d.get(cls, [])) for d in all_dets.values())
        if n:
            print(f"    {cls:20s} {n:5d}")

    # ── Stage 2: Geometric Matching + Triangulation ──────────────────────
    cumulative_features: list[dict] = []
    tri_time = 0.0

    if not args.tri:
        print(f"\n[Stage 2] Triangulation skipped (use --tri to enable)")
    else:
        print(f"\n[Stage 2] Geometric Triangulation")
        t0 = time.time()

        # Build detection lookup: det_id → (feature, image_name)
        det_lookup: dict[str, tuple[dict, str]] = {}
        for img_name, cls_dets in all_dets.items():
            for cls, feats in cls_dets.items():
                for feat in feats:
                    det_lookup[feat["properties"]["id"]] = (feat, img_name)

        # Image sequence (sorted)
        image_sequence = sorted(all_dets.keys(), key=_numeric_key)

        # Geometric matching: consecutive + skip-1 image pairs
        n_seq = len(image_sequence)
        uf_per_class: dict[str, UnionFind] = {cls: UnionFind() for cls in classes}
        total_matches = 0
        t_match = time.time()

        for i in range(n_seq):
            img_a = image_sequence[i]
            loc_a = locations.get(img_a)
            if loc_a is None:
                continue

            for offset in [1, 2]:
                j = i + offset
                if j >= n_seq:
                    continue
                img_b = image_sequence[j]
                loc_b = locations.get(img_b)
                if loc_b is None:
                    continue

                for cls in classes:
                    dets_a = all_dets[img_a].get(cls, [])
                    dets_b = all_dets[img_b].get(cls, [])
                    if not dets_a or not dets_b:
                        continue

                    matches = geometric_match(
                        dets_a, loc_a, dets_b, loc_b,
                        cls, img_w, img_h, wgs_to_utm,
                    )
                    for id_a, id_b, _ix, _iy in matches:
                        uf_per_class[cls].union(id_a, id_b)
                        total_matches += 1

            # Progress bar for matching
            elapsed_m = time.time() - t_match
            frac = (i + 1) / n_seq if n_seq else 0
            eta_m = elapsed_m / (i + 1) * (n_seq - i - 1) if i > 0 else 0
            filled = int(30 * frac)
            bar = "█" * filled + "░" * (30 - filled)
            print(f"\r  [{bar}] {i+1}/{n_seq} pairs  "
                  f"{total_matches} matches  "
                  f"elapsed {_fmt_time(elapsed_m)}  ETA {_fmt_time(eta_m)}  ",
                  end="", flush=True)

        print(f"\n  {total_matches} geometric matches")

        # Triangulate each cluster
        print(f"  Triangulating clusters (min_views={args.min_views})...")

        for cls in classes:
            clusters = uf_per_class[cls].clusters()
            if not clusters:
                continue

            cls_features = []
            skipped_small = 0
            skipped_fail = 0

            # Build sequence index for sorting observations in pose order
            seq_order = {name: i for i, name in enumerate(image_sequence)}

            for cluster_root, det_ids in clusters.items():
                # Collect observations with full per-detection history
                observations = []
                obs_records = []
                seen_images = set()
                best_conf = 0.0
                best_feat = None

                for det_id in det_ids:
                    if det_id not in det_lookup:
                        continue
                    feat, img_name = det_lookup[det_id]
                    props = feat["properties"]
                    observations.append({
                        "source_image": img_name,
                        "bbox": props["bbox"],
                        "det_id": det_id,
                    })
                    # Full observation record
                    loc = locations.get(img_name) or {}
                    obs_records.append({
                        "source_image": img_name,
                        "det_id": det_id,
                        "bbox": props["bbox"],
                        "polygon": props.get("polygon"),
                        "polygon_normalized": props.get("polygon_normalized"),
                        "azimuth": props.get("azimuth"),
                        "confidence": props.get("confidence"),
                        "camera_lon": loc.get("lon"),
                        "camera_lat": loc.get("lat"),
                        "camera_heading": loc.get("heading"),
                    })
                    seen_images.add(img_name)
                    conf = props.get("confidence", 0)
                    if conf > best_conf:
                        best_conf = conf
                        best_feat = feat

                if len(seen_images) < args.min_views:
                    skipped_small += 1
                    continue

                tri = triangulate_bearings(observations, locations, img_w, wgs_to_utm)
                if tri is None:
                    skipped_fail += 1
                    continue

                lon, lat = utm_to_wgs.transform(tri["utm_x"], tri["utm_y"])

                # Sort observations in image sequence order (pose file order)
                obs_records.sort(key=lambda o: seq_order.get(o["source_image"], 999999))

                bp = best_feat["properties"] if best_feat else {}
                cls_features.append({
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [round(lon, 7), round(lat, 7)],
                    },
                    "properties": {
                        "id": f"tri_{cls}_{len(cls_features):04d}",
                        "class": cls,
                        "layer": "triangulated",
                        "source": "triangulation",
                        "n_views": tri["n_views"],
                        "triangulation_error_m": tri["error_m"],
                        "observations": obs_records,
                        "confidence": round(best_conf, 4),
                        "source_image": bp.get("source_image", ""),
                        "bbox": bp.get("bbox", []),
                        "polygon": bp.get("polygon"),
                        "polygon_normalized": bp.get("polygon_normalized"),
                        "utm_x": round(tri["utm_x"], 2),
                        "utm_y": round(tri["utm_y"], 2),
                        "created": datetime.now(timezone.utc).isoformat(),
                    },
                })

            # Spatial dedup within class
            dedup_r = CLASS_CONFIG[cls]["dedup_radius"]
            before = len(cls_features)
            if len(cls_features) > 1 and not args.no_dedup:
                cls_features = _spatial_dedup(cls_features, dedup_r)

            cumulative_features.extend(cls_features)
            print(f"    {cls:20s} {len(cls_features):4d} triangulated "
                  f"(skip: {skipped_small} few views, {skipped_fail} failed"
                  f"{f', dedup {before}→{len(cls_features)}' if len(cls_features) < before else ''})")

        tri_time = time.time() - t0
        print(f"\n  Stage 2 done: {len(cumulative_features)} features in {tri_time:.1f}s")

    # ── Collect raw detections layer ─────────────────────────────────────
    raw_features: list[dict] = []
    for img_name, cls_dets in all_dets.items():
        for cls, feats in cls_dets.items():
            raw_features.extend(feats)

    # Without triangulation, drop _raw suffix (all features are detections)
    if not args.tri:
        for feat in raw_features:
            feat["properties"]["class"] = feat["properties"]["class"].removesuffix("_raw")

    # ── Save ─────────────────────────────────────────────────────────────
    all_features = raw_features + cumulative_features
    layers = ["detections"] + (["triangulated"] if cumulative_features else [])
    _save_geojson(output_path, all_features, {
        "run": run_name,
        "source": "gDetect",
        "status": "complete",
        "pipeline": "sam3" + (" + geometric_triangulation" if args.tri else ""),
        "n_images": len(all_dets),
        "classes": classes,
        "layers": layers,
        "n_detections": len(raw_features),
        "n_triangulated": len(cumulative_features),
        "total_features": len(all_features),
        "created": datetime.now(timezone.utc).isoformat(),
    })

    elapsed = time.time() - t_total
    print(f"\n{'='*60}")
    if args.tri:
        print(f"  gDetect complete in {elapsed:.1f}s (SAM3 {det_time:.1f}s + tri {tri_time:.1f}s)")
    else:
        print(f"  gDetect complete in {elapsed:.1f}s")
    print(f"  Output: {output_path}")
    print(f"  {len(raw_features):4d} raw SAM3 detections")
    if cumulative_features:
        print(f"  {len(cumulative_features):4d} triangulated features")
    for cls in classes:
        raw_cls = cls + "_raw" if args.tri else cls
        n_raw = sum(1 for f in raw_features if f["properties"]["class"] == raw_cls)
        n_tri = sum(1 for f in cumulative_features if f["properties"]["class"] == cls)
        if n_tri:
            errs = [f["properties"]["triangulation_error_m"]
                    for f in cumulative_features if f["properties"]["class"] == cls]
            print(f"    {cls:20s} {n_raw:4d} det → {n_tri:4d} tri  "
                  f"(err: mean={np.mean(errs):.2f}m, med={np.median(errs):.2f}m)")
        else:
            print(f"    {cls:20s} {n_raw:4d} det")
    print(f"{'='*60}\n")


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


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="gDetect — SAM3 detection + geometric triangulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Available classes: {', '.join(ALL_CLASSES)}",
    )
    parser.add_argument("--run", required=True, help="Run name (e.g. Run08)")
    parser.add_argument("--classes", default=",".join(ALL_CLASSES),
                        help="Comma-separated classes (default: all)")
    parser.add_argument("--batch", type=int, default=25,
                        help="Images per batch for progress reporting (default: 25)")
    parser.add_argument("--start", type=int, default=0, help="Start image index")
    parser.add_argument("--count", type=int, default=0, help="Number of images (0=all)")
    parser.add_argument("--tri", action="store_true",
                        help="Enable geometric triangulation (default: off)")
    parser.add_argument("--min-views", type=int, default=2,
                        help="Min views for triangulation (default: 2)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path (default: geojson/{run}_det.geojson)")
    parser.add_argument("--crop-top", type=float, default=None)
    parser.add_argument("--crop-bottom", type=float, default=None)
    parser.add_argument("--checkpoint", default=None,
                        help="Path to SAM3 checkpoint (skip HF download)")
    parser.add_argument("--tiles", type=int, default=6,
                        help="Number of vertical tiles per image (default: 6)")
    parser.add_argument("--tile-size", type=int, default=None,
                        help="2D tile size in pixels (e.g. 1000). Overrides --tiles.")
    parser.add_argument("--save-every", type=int, default=50,
                        help="Save partial results every N images (0=off, default: 50)")
    parser.add_argument("--no-dedup", action="store_true",
                        help="Skip spatial dedup in triangulation")
    parser.add_argument("--no-bf16", action="store_true",
                        help="Disable BF16 (use FP32)")
    parser.add_argument("--config", default=None, help="Path to nw_config.ini")
    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
