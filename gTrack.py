#!/usr/bin/env python3
"""gTrack.py — Sequential VLM-based object tracking.

Process panoramic images one by one in sequence. For each image:
  1. SAM3 detect_image() → list of detections
  2. For each detection, azimuth pre-filter → candidate tracks
  3. If candidates exist → build VLM match strip → ask Gemini
  4. Based on Gemini response → append to track or create new

After all images, triangulate tracks with ≥2 observations.

Usage:
    python scripts/build/gTrack.py \
        --run Run08 --classes lamp_post --start 53 --count 61 --tiles 6 \
        --checkpoint /workspace/yoyo_sam/hf_cache/.../sam3.pt \
        --output /tmp/via_cdp_vlm_track.geojson
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import math
import sys
import time
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import torch
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None

sys.path.insert(0, str(Path(__file__).resolve().parent / "dep"))
from nw_config import load_config

from gDetect import (
    SAM3Detector,
    detect_image,
    CLASS_CONFIG,
    ALL_CLASSES,
    compute_azimuth,
    load_locations,
    find_run_dir,
    _numeric_key,
    _save_geojson,
    _prefetch_image,
    _spatial_dedup,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

AZ_PREDICT_TOL = 15.0   # degrees — wider than geometric_match (8°); VLM decides
ACTIVE_WINDOW = 8        # only match tracks seen in last N images
CAM_H = 2.5              # intrinsic camera height above road surface (m)
CROP_PAD = 30            # pixels padding around bbox
TARGET_H = 512           # normalize crop height
MAX_STRIP_W = 2048       # max strip width for API

MATCH_PROMPT = """\
You are matching objects across consecutive street-view panoramic images.

Crop #0 (yellow border): NEW detection from the current image.
Crops #1..#{n} (green border): existing tracked objects from recent images.

Which existing crop (if any) shows the SAME physical object as #0?

Rules:
- Same object from different angles/scales is expected — that's a match.
- MATCH = same physical structure (same pole, same sign).
- If no track matches, respond "new".

Respond ONLY with JSON (no markdown):
{{"match": "#1" or "#2" or ... or "new", "confidence": 0.0-1.0, "reason": "brief"}}
"""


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

    Recovers the mask-based pixel X from the stored (uncorrected) azimuth,
    uses bbox center for pixel Y, then applies the full pose correction.

    If use_bottom=True, uses the bottom of the bbox (y2) instead of center
    for the vertical component — better for tall objects like trees where
    the base (trunk) is the true ground position.
    """
    stored_az = feat["properties"]["azimuth"]
    heading = loc["heading"]
    pitch = loc.get("pitch", 0.0)
    roll = loc.get("roll", 0.0)

    # Recover mask_cx from gDetect's azimuth formula (still uses mirrored convention):
    #   stored_az = ((img_w - cx) / img_w * 360 + heading) % 360
    #   → cx = img_w * (1 - ((stored_az - heading) % 360) / 360)
    cx = img_w * (1.0 - ((stored_az - heading) % 360.0) / 360.0)

    # Vertical position: bottom of bbox (trunk) or center
    bbox = feat["properties"]["bbox"]
    cy = bbox[3] if use_bottom else (bbox[1] + bbox[3]) / 2.0

    return _corrected_azimuth(cx, cy, img_w, img_h, heading, pitch, roll)


# ═══════════════════════════════════════════════════════════════════════════════
# Triangulation (uses corrected azimuth from mask + pitch/roll)
# ═══════════════════════════════════════════════════════════════════════════════

def triangulate_observations(
    observations: list[dict],
    locations: dict,
    wgs_to_utm,
) -> dict | None:
    """Least-squares bearing triangulation using pre-computed azimuths.

    Unlike gDetect.triangulate_bearings() which recomputes azimuth from bbox,
    this uses obs["azimuth"] directly — computed from the segmentation mask
    median X, which is much more precise for narrow vertical objects.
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
# Azimuth prediction pre-filter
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
    """Find tracks that could match a new detection. Returns (track, pred_az)."""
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
) -> dict:
    """Ask Gemini which candidate track (if any) matches the new detection."""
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

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build prompts
    prompts = []
    for cls in classes:
        ms = CLASS_CONFIG[cls].get("min_score", 0.08)
        if args.prompt and len(classes) == 1:
            # CLI override: one or more prompts for a single class
            for pt in args.prompt:
                prompts.append({"class": cls, "prompt": pt, "min_score": ms})
        else:
            prompts.append({"class": cls, "prompt": CLASS_CONFIG[cls]["prompts"][0], "min_score": ms})
    crop_top = args.crop_top if args.crop_top is not None else min(
        CLASS_CONFIG[c]["crop_top"] for c in classes
    )
    crop_bottom = args.crop_bottom if args.crop_bottom is not None else max(
        CLASS_CONFIG[c]["crop_bottom"] for c in classes
    )

    img_w = cfg.panoramic.image_width
    img_h = cfg.panoramic.image_height

    # UTM transformers
    import pyproj
    wgs_to_utm = pyproj.Transformer.from_crs(
        "EPSG:4326", f"EPSG:{cfg.lidar.crs_epsg}", always_xy=True,
    )
    utm_to_wgs = pyproj.Transformer.from_crs(
        f"EPSG:{cfg.lidar.crs_epsg}", "EPSG:4326", always_xy=True,
    )

    # API setup
    api_url = cfg.api.url
    api_model = args.model or cfg.api.model
    api_key = cfg.api_key("openrouter_api_key")

    az_tol = args.az_tol
    window = args.window
    min_views = args.min_views
    max_obs = args.max_obs
    use_vlm = not args.no_vlm

    print(f"\n{'='*60}")
    print(f"  gTrack — {args.run}")
    print(f"  Classes: {', '.join(classes)} ({len(prompts)} prompts)")
    print(f"  Tiles: {args.tiles}  Crop: top={crop_top:.2f} bottom={crop_bottom:.2f}")
    print(f"  VLM: {api_model}  concurrent={args.concurrent}")
    print(f"  Window: {window}  AZ tol: {az_tol}°  Min views: {min_views}  Max obs: {max_obs}")
    print(f"  Output: {output_path}")
    print(f"{'='*60}\n")

    # Load locations
    locations = load_locations(run_dir, cfg)
    print(f"  {len(locations)} camera locations")

    # Discover images (sorted by numeric index)
    all_images = sorted(
        images_dir.glob(cfg.panoramic.image_pattern),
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
    print("[Stage 1] SAM3 Detection + VLM Tracking")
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

            # Collect all detections from this image
            img_dets = []
            for cls in classes:
                for feat in per_class.get(cls, []):
                    img_dets.append((cls, feat))

            if not img_dets:
                print(_progress_bar(idx + 1, n_total, t0, len(tracks), total_api_calls),
                      end="", flush=True)
                continue

            # Reload image for cropping (detect_image closes it)
            crop_img = Image.open(img_path).convert("RGB")

            # Build VLM match tasks for this image
            match_tasks = []

            for cls, feat in img_dets:
                props = feat["properties"]
                # Recompute azimuth with corrected (non-mirrored) formula
                # gDetect stores mirrored azimuth; we need the true bearing
                use_bottom = CLASS_CONFIG.get(cls, {}).get("az_bottom", False)
                det_az = _observation_corrected_azimuth(feat, loc, img_w, img_h, use_bottom=use_bottom)
                det_id = props["id"]
                det_bbox = props["bbox"]

                # Crop the new detection (yellow border)
                new_crop = _crop_detection(crop_img, det_bbox, border_color="yellow")
                if new_crop is None:
                    # Can't crop → create new track directly
                    _create_track(
                        tracks, track_counter, cls, feat, loc,
                        img_w, img_h, idx, det_az, None,
                        use_bottom=use_bottom,
                    )
                    continue

                new_crop_b64 = _crop_to_b64(new_crop)

                # Find candidate tracks
                candidates = find_candidate_tracks(
                    tracks, det_az, cls, idx,
                    cam_x, cam_y, loc["lon"], loc["lat"], loc["heading"],
                    img_w, img_h, wgs_to_utm, locations,
                    az_tol, window,
                )

                if not candidates:
                    # No candidates → new track
                    _create_track(
                        tracks, track_counter, cls, feat, loc,
                        img_w, img_h, idx, det_az, new_crop_b64,
                        use_bottom=use_bottom,
                    )
                    continue

                if not use_vlm:
                    # No-VLM mode: pick closest candidate by azimuth
                    best_trk, best_pred = min(
                        candidates,
                        key=lambda c: _circular_diff_deg(c[1], det_az),
                    )
                    obs = _make_observation(feat, loc, img_w, img_h, use_bottom=use_bottom)
                    best_trk.observations.append(obs)
                    best_trk.last_crop_b64 = new_crop_b64
                    best_trk.last_image_index = idx
                    best_trk.last_azimuth = det_az
                    # Re-triangulate using best N observations (by confidence)
                    tri_obs = sorted(best_trk.observations, key=lambda o: o.get("confidence", 0), reverse=True)[:max_obs]
                    if len(tri_obs) >= 2:
                        tri = triangulate_observations(
                            tri_obs, locations, wgs_to_utm,
                        )
                        if tri is not None:
                            best_trk.est_utm_x = tri["utm_x"]
                            best_trk.est_utm_y = tri["utm_y"]
                    continue

                # Build match strip: #0 = new (yellow), #1..#N = candidates (green)
                candidate_crops = []
                candidate_tracks = []
                for trk, _pred_az in candidates:
                    # Decode cached crop from b64
                    crop_bytes = base64.b64decode(trk.last_crop_b64)
                    crop_img = Image.open(io.BytesIO(crop_bytes))
                    candidate_crops.append(crop_img)
                    candidate_tracks.append(trk)

                strip = make_match_strip(new_crop, candidate_crops)
                strip_b64 = _strip_to_b64(strip)

                match_tasks.append({
                    "cls": cls,
                    "feat": feat,
                    "det_id": det_id,
                    "det_az": det_az,
                    "new_crop_b64": new_crop_b64,
                    "strip_b64": strip_b64,
                    "candidate_tracks": candidate_tracks,
                    "n_candidates": len(candidate_tracks),
                    "use_bottom": use_bottom,
                })

            # Run all VLM calls for this image in parallel
            if match_tasks:
                api_coros = []
                for task in match_tasks:
                    api_coros.append(
                        vlm_match(
                            client, task["strip_b64"], task["det_id"],
                            task["n_candidates"],
                            api_url, api_model, api_key, semaphore,
                        )
                    )

                results = await asyncio.gather(*api_coros)
                total_api_calls += len(results)

                for task, result in zip(match_tasks, results):
                    match_str = result.get("match", "new")
                    confidence = result.get("confidence", 0)
                    reason = result.get("reason", "")

                    matched_track = None
                    if match_str != "new":
                        # Parse "#1", "#2", etc.
                        try:
                            match_idx = int(match_str.replace("#", "")) - 1
                            if 0 <= match_idx < len(task["candidate_tracks"]):
                                matched_track = task["candidate_tracks"][match_idx]
                        except (ValueError, IndexError):
                            pass

                    if matched_track is not None:
                        # Keep track alive (crop + window) for future matching
                        matched_track.last_crop_b64 = task["new_crop_b64"]
                        matched_track.last_image_index = idx
                        matched_track.last_azimuth = task["det_az"]

                        obs = _make_observation(task["feat"], loc, img_w, img_h, use_bottom=task.get("use_bottom", False))
                        matched_track.observations.append(obs)

                        # Re-triangulate using best N observations (by confidence)
                        tri_obs = sorted(matched_track.observations, key=lambda o: o.get("confidence", 0), reverse=True)[:max_obs]
                        if len(tri_obs) >= 2:
                            tri = triangulate_observations(
                                tri_obs,
                                locations, wgs_to_utm,
                            )
                            if tri is not None:
                                matched_track.est_utm_x = tri["utm_x"]
                                matched_track.est_utm_y = tri["utm_y"]
                    else:
                        # Create new track
                        _create_track(
                            tracks, track_counter, task["cls"], task["feat"],
                            loc, img_w, img_h, idx, task["det_az"],
                            task["new_crop_b64"],
                            use_bottom=task.get("use_bottom", False),
                        )

            # Release crop image memory
            crop_img.close()

            print(_progress_bar(idx + 1, n_total, t0, len(tracks), total_api_calls),
                  end="", flush=True)

    finally:
        await client.aclose()

    print()  # newline after progress bar

    # Free SAM3 GPU memory
    del detector
    torch.cuda.empty_cache()

    det_time = time.time() - t0
    print(f"\n  Stage 1 done: {len(tracks)} tracks, {total_api_calls} API calls in {det_time:.1f}s")

    # Per-class track stats
    for cls in classes:
        cls_tracks = [t for t in tracks if t.obj_class == cls]
        n_multi = sum(1 for t in cls_tracks if len(t.observations) >= 2)
        print(f"    {cls:20s}  {len(cls_tracks):4d} tracks  ({n_multi} with 2+ views)")

    # ── Stage 2: Final Triangulation + Output ────────────────────────────
    print(f"\n[Stage 2] Triangulation + Dedup (min_views={min_views})")

    features = []
    n_triangulated = 0

    for trk in tracks:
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

        # Build output feature — all observations for viewer, best N for triangulation
        best_obs = max(trk.observations, key=lambda o: o.get("confidence", 0))

        # Strip polygon from observations beyond max_obs to save space
        all_obs = []
        tri_obs_set = set(id(o) for o in tri_obs)
        for o in trk.observations:
            if id(o) in tri_obs_set:
                all_obs.append(o)
            else:
                # Lightweight observation for viewer (no polygon)
                light = {k: v for k, v in o.items() if k != "polygon"}
                all_obs.append(light)

        feat = {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(lon, 7), round(lat, 7)]},
            "properties": {
                "id": trk.track_id,
                "class": trk.obj_class,
                "layer": "triangulated",
                "source": "gTrack",
                "n_views": tri["n_views"],
                "n_observations": len(trk.observations),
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
        features.append(feat)
        n_triangulated += 1

    print(f"  {n_triangulated} features triangulated")

    # Spatial dedup per class
    if not args.no_dedup and features:
        before = len(features)
        deduped = []
        for cls in classes:
            cls_feats = [f for f in features if f["properties"]["class"] == cls]
            radius = CLASS_CONFIG[cls].get("dedup_radius", 4.0)
            deduped.extend(_spatial_dedup(cls_feats, radius))
        features = deduped
        print(f"  Spatial dedup: {before} → {len(features)}")

    # Save output
    metadata = {
        "run": run_name,
        "source": "gTrack",
        "pipeline": "sam3 + vlm_tracking + triangulation",
        "n_images": n_total,
        "classes": classes,
        "layers": ["triangulated"],
        "n_triangulated": len(features),
        "total_features": len(features),
        "total_tracks": len(tracks),
        "total_api_calls": total_api_calls,
        "az_tol": az_tol,
        "window": window,
        "min_views": min_views,
        "max_obs": max_obs,
        "model": api_model,
        "created": datetime.now(timezone.utc).isoformat(),
    }
    _save_geojson(output_path, features, metadata)

    elapsed = time.time() - t_total
    print(f"\n  Output: {output_path}")
    print(f"  {len(features)} features, {len(tracks)} total tracks")
    print(f"  Total time: {_fmt_time(elapsed)}")

    # Print triangulation error stats
    if features:
        errs = [f["properties"]["triangulation_error_m"] for f in features]
        views = [f["properties"]["n_views"] for f in features]
        print(f"  Tri error: mean={np.mean(errs):.2f}m, median={np.median(errs):.2f}m")
        print(f"  Views: mean={np.mean(views):.1f}, max={max(views)}")


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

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
        description="gTrack — Sequential VLM-based object tracking",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Available classes: {', '.join(ALL_CLASSES)}",
    )
    parser.add_argument("--run", required=True, help="Run name (e.g. Run08)")
    parser.add_argument("--classes", default="lamp_post",
                        help="Comma-separated classes (default: lamp_post)")
    parser.add_argument("--start", type=int, default=0, help="Start image index")
    parser.add_argument("--count", type=int, default=0, help="Number of images (0=all)")
    parser.add_argument("--output", required=True, help="Output geojson path")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to SAM3 checkpoint")
    parser.add_argument("--tiles", type=int, default=6,
                        help="Number of vertical tiles per image (default: 6)")
    parser.add_argument("--tile-size", type=int, default=None,
                        help="2D tile size in pixels (overrides --tiles)")
    parser.add_argument("--crop-top", type=float, default=None)
    parser.add_argument("--crop-bottom", type=float, default=None)
    parser.add_argument("--no-bf16", action="store_true",
                        help="Disable BF16 (use FP32)")
    # Tracking parameters
    parser.add_argument("--window", type=int, default=ACTIVE_WINDOW,
                        help=f"Active track window in images (default: {ACTIVE_WINDOW})")
    parser.add_argument("--az-tol", type=float, default=AZ_PREDICT_TOL,
                        help=f"Azimuth prediction tolerance in degrees (default: {AZ_PREDICT_TOL})")
    parser.add_argument("--concurrent", type=int, default=5,
                        help="Max concurrent API calls (default: 5)")
    parser.add_argument("--min-views", type=int, default=2,
                        help="Min views for triangulation (default: 2)")
    parser.add_argument("--max-obs", type=int, default=4,
                        help="Max observations per track (default: 4)")
    parser.add_argument("--model", default=None,
                        help="Override API model")
    parser.add_argument("--prompt", default=None, nargs="+",
                        help="Override prompt(s) for the class (single class only)")
    parser.add_argument("--no-vlm", action="store_true",
                        help="Skip VLM matching, use closest azimuth candidate")
    parser.add_argument("--no-dedup", action="store_true",
                        help="Skip spatial dedup")
    parser.add_argument("--config", default=None, help="Path to nw_config.ini")
    args = parser.parse_args()

    asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    main()
