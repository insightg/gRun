#!/usr/bin/env python3
"""gTrack2.py — Hungarian assignment + outlier rejection.

Improvements over gTrack.py:
  1. Uses mask_cx directly from gDetect output (no round-trip azimuth→pixel→azimuth)
  2. Leave-one-out outlier rejection in triangulation
  3. Hungarian (optimal) assignment instead of greedy matching
  4. All CLASS_CONFIG prompts used per class (more recall → better tracks)
  5. No-VLM (Hungarian) is the default; --vlm to opt in to Gemini matching

Usage:
    python scripts/build/gTrack2.py \
        --run Run08 --classes lamp_post --start 53 --count 61 --tiles 6 \
        --checkpoint /workspace/yoyo_sam/hf_cache/.../sam3.pt \
        --output /tmp/via_cdp_track2.geojson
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
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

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

from gClassify import (
    SUBCLASS_CONFIG,
    _build_mosaic_prompt,
    _parse_response,
    build_mosaic,
    mosaic_to_base64,
    classify_mosaic,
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
MAX_TRI_ERROR = 1.0      # metres — discard features with triangulation error above this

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

# Override dedup radius for classes where CLASS_CONFIG default is too large
DEDUP_RADIUS_OVERRIDE: dict[str, float] = {
    "manhole": 0.4,
}

# Cross-direction dedup: larger radius to merge tracks from different passes
CROSS_DEDUP_RADIUS: dict[str, float] = {
    "lamp_post": 12.0,
    "road_sign": 6.0,
    "tree": 8.0,
    "trash_bin": 5.0,
    "traffic_light": 6.0,
    "manhole": 0.8,
    "dehors": 8.0,
}

# Which subclasses to keep per class when --classify is active.
# Classes not in this dict: keep everything except "false_positive".
CLASSIFY_KEEP: dict[str, set[str]] = {
    "number_plate": {"civic"},  # only civic numbers
    "road_crack": {"linear", "branched", "pothole", "alligator", "patch"},  # reject misclassified manholes etc.
}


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
            for pt in CLASS_CONFIG[cls]["prompts"]:
                prompts.append({"class": cls, "prompt": pt, "min_score": ms})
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
    use_vlm = args.vlm

    mode = "VLM" if use_vlm else "Hungarian (no-VLM)"
    print(f"\n{'='*60}")
    print(f"  gTrack2 — {args.run}")
    print(f"  Classes: {', '.join(classes)} ({len(prompts)} prompts)")
    print(f"  Tiles: {args.tiles}  Crop: top={crop_top:.2f} bottom={crop_bottom:.2f}")
    print(f"  Mode: {mode}" + (f"  model={api_model}  concurrent={args.concurrent}" if use_vlm else ""))
    print(f"  Window: {window}  AZ tol: {az_tol}°  Min views: {min_views}  Max obs: {max_obs}")
    classify_mode = "off"
    if args.classify:
        classify_mode = "inline (VLM match+classify)" if use_vlm else "mosaic (Stage 1.5)"
    print(f"  Classify: {classify_mode}")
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
            for cls in classes:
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
    for cls in classes:
        cls_tracks = [t for t in tracks if t.obj_class == cls]
        n_multi = sum(1 for t in cls_tracks if len(t.observations) >= 2)
        print(f"    {cls:20s}  {len(cls_tracks):4d} tracks  ({n_multi} with 2+ views)")

    # ── Stage 1.5: VLM Classification (optional, skip when VLM inline) ──
    classify_removed = 0
    if args.classify and not use_vlm:
        print(f"\n[Stage 1.5] VLM Classification")
        tiles_per_mosaic = 20  # 5×4 grid

        try:
            for cls in classes:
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

    # ── Stage 2: Final Triangulation + Output ────────────────────────────
    print(f"\n[Stage 2] Triangulation + Dedup (min_views={min_views})")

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
    total_outliers = 0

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
                "source": "gTrack2",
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
            # Extra fields (sign_type, speed_value, etc.)
            if hasattr(trk, "_vlm_extra"):
                for ek, ev in trk._vlm_extra.items():
                    if ek != "subclass" and ev is not None:
                        feat["properties"][ek] = ev

        features.append(feat)
        n_triangulated += 1

    print(f"  {n_triangulated} features triangulated")
    if total_outliers > 0:
        print(f"  {total_outliers} outlier observations removed")

    # Filter by triangulation error
    if features:
        before = len(features)
        features = [f for f in features if f["properties"]["triangulation_error_m"] <= MAX_TRI_ERROR]
        if len(features) < before:
            print(f"  Tri error filter (>{MAX_TRI_ERROR}m): {before} → {len(features)}")

    # Filter degenerate triangulations: discard features too far from their cameras
    if features:
        before = len(features)
        sane = []
        for f in features:
            obs = f["properties"].get("observations", [])
            cam_xs = [o["camera_lon"] for o in obs if "camera_lon" in o]
            cam_ys = [o["camera_lat"] for o in obs if "camera_lat" in o]
            if cam_xs and cam_ys:
                mean_lon = sum(cam_xs) / len(cam_xs)
                mean_lat = sum(cam_ys) / len(cam_ys)
                feat_lon, feat_lat = f["geometry"]["coordinates"]
                # Rough distance check: 1° lat ≈ 111km, reject if > 200m from cameras
                dlat = abs(feat_lat - mean_lat) * 111000
                dlon = abs(feat_lon - mean_lon) * 111000 * math.cos(math.radians(mean_lat))
                if dlat > 200 or dlon > 200:
                    continue
            sane.append(f)
        features = sane
        if len(features) < before:
            print(f"  Camera distance filter: {before} → {len(features)}")

    # Spatial dedup per class
    cross_dedup_removed = 0
    if not args.no_dedup and features:
        before = len(features)
        deduped = []
        for cls in classes:
            cls_feats = [f for f in features if f["properties"]["class"] == cls]
            radius = DEDUP_RADIUS_OVERRIDE.get(cls, CLASS_CONFIG[cls].get("dedup_radius", 4.0))
            deduped.extend(_spatial_dedup(cls_feats, radius))
        features = deduped
        print(f"  Spatial dedup: {before} → {len(features)}")

    # Cross-direction dedup (larger radius, merges observations)
    if not args.no_dedup and features:
        before = len(features)
        cross_deduped = []
        for cls in classes:
            cls_feats = [f for f in features if f["properties"]["class"] == cls]
            cross_r = CROSS_DEDUP_RADIUS.get(cls)
            if cross_r and len(cls_feats) > 1:
                cross_deduped.extend(_cross_dedup(cls_feats, cross_r))
            else:
                cross_deduped.extend(cls_feats)
        features = cross_deduped
        cross_dedup_removed = before - len(features)
        if cross_dedup_removed > 0:
            print(f"  Cross-direction dedup: {before} → {len(features)}")

    # Save output
    metadata = {
        "run": run_name,
        "source": "gTrack2",
        "pipeline": f"sam3 + {'vlm' if use_vlm else 'hungarian'}_tracking + outlier_rejection + triangulation",
        "n_images": n_total,
        "classes": classes,
        "layers": ["triangulated"],
        "n_triangulated": len(features),
        "total_features": len(features),
        "total_tracks": len(tracks),
        "total_api_calls": total_api_calls,
        "total_outliers_removed": total_outliers,
        "classified": args.classify,
        "classify_removed": classify_removed,
        "cross_dedup_removed": cross_dedup_removed,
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
        outliers = [f["properties"]["n_outliers_removed"] for f in features]
        print(f"  Tri error: mean={np.mean(errs):.2f}m, median={np.median(errs):.2f}m")
        print(f"  Views: mean={np.mean(views):.1f}, max={max(views)}")
        if sum(outliers) > 0:
            print(f"  Outliers removed: {sum(outliers)} across {sum(1 for o in outliers if o > 0)} features")


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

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
        description="gTrack2 — Hungarian assignment + outlier rejection",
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
    parser.add_argument("--vlm", action="store_true",
                        help="Enable VLM matching (default: off, Hungarian assignment)")
    parser.add_argument("--no-vlm", action="store_true",
                        help="(deprecated, now the default) Hungarian assignment")
    parser.add_argument("--no-dedup", action="store_true",
                        help="Skip spatial dedup")
    parser.add_argument("--classify", action="store_true",
                        help="Enable VLM classification post-tracking (filter false positives)")
    parser.add_argument("--config", default=None, help="Path to nw_config.ini")
    args = parser.parse_args()

    asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    main()
