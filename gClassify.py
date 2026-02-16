"""
gClassify.py — Mosaic-based visual classification + false-positive filter.

Reads gg.geojson (or custom input), classifies *_lidar features via Gemini
using efficient 5×4 mosaic grids (20 crops per API call), removes false
positives, and writes {stem}_out.geojson with clean class names.

Usage:
    python scripts/build/gClassify.py --run Run08
    python scripts/build/gClassify.py --run Run08 --input custom.geojson
    python scripts/build/gClassify.py --run Run08 --concurrent 10
    python scripts/build/gClassify.py --run Run08 --model google/gemini-2.5-flash-preview
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import logging
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import httpx
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent / "dep"))
from nw_config import load_config

Image.MAX_IMAGE_PIXELS = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-12s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("gClassify")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MOSAIC_COLS, MOSAIC_ROWS = 5, 4   # 20 crops per grid
MOSAIC_TILE_SIZE = 220             # px per tile
MOSAIC_LABEL_H = 24               # px for numbered label bar

CLASS_MAP = {
    # LiDAR-refined
    "road_sign_lidar": "road_sign",
    "lamp_post_lidar": "lamp_post",
    "tree_lidar": "tree",
    "manhole_lidar": "manhole",
    "road_crack_lidar": "road_crack",
    "trash_bin_lidar": "trash_bin",
    "driveway_lidar": "driveway",
    "traffic_light_lidar": "traffic_light",
    "dehors_lidar": "dehors",
    "house_door_lidar": "house_door",
    "number_plate_lidar": "number_plate",
    # Raw SAM3 detections (same output class names)
    "road_sign": "road_sign",
    "lamp_post": "lamp_post",
    "tree": "tree",
    "manhole": "manhole",
    "road_crack": "road_crack",
    "trash_bin": "trash_bin",
    "driveway": "driveway",
    "traffic_light": "traffic_light",
    "dehors": "dehors",
    "house_door": "house_door",
    "number_plate": "number_plate",
    # Bench
    "bench_lidar": "bench",
    "bench": "bench",
    # Road marking
    "road_marking_lidar": "road_marking",
    "road_marking": "road_marking",
    # Fire hydrant
    "fire_hydrant_lidar": "fire_hydrant",
    "fire_hydrant": "fire_hydrant",
    # Road barrier
    "road_barrier_lidar": "road_barrier",
    "road_barrier": "road_barrier",
    # Passo carrabile
    "passo_carrabile_lidar": "passo_carrabile",
    "passo_carrabile": "passo_carrabile",
    # Bus shelter
    "bus_shelter_lidar": "bus_shelter",
    "bus_shelter": "bus_shelter",
    # Public clock
    "public_clock_lidar": "public_clock",
    "public_clock": "public_clock",
    # Fountain
    "fountain_lidar": "fountain",
    "fountain": "fountain",
    # Wheelchair ramp
    "wheelchair_ramp_lidar": "wheelchair_ramp",
    "wheelchair_ramp": "wheelchair_ramp",
    # Other
    "road_lidar": "road",
    "osm_3d": "build",
}

# Auto-add variants: _raw, _raw_lidar (gDetect/gLidarMaster outputs)
_BASE_CLASSES = [c for c in set(CLASS_MAP.values()) if c not in ("road", "build")]
for _cls in _BASE_CLASSES:
    for _suffix in ("_raw", "_raw_lidar"):
        _key = _cls + _suffix
        if _key not in CLASS_MAP:
            CLASS_MAP[_key] = _key

CLASSIFY_CLASSES = set(CLASS_MAP.values()) - {"road", "build"}


def _base_class(cls: str) -> str:
    """Strip _raw/_raw_lidar/_lidar suffixes to get base class for SUBCLASS_CONFIG lookup."""
    for suffix in ("_raw_lidar", "_raw", "_lidar"):
        if cls.endswith(suffix):
            return cls.removesuffix(suffix)
    return cls

# ---------------------------------------------------------------------------
# Per-class prompt config
# ---------------------------------------------------------------------------

SUBCLASS_CONFIG: dict[str, dict] = {
    "road_sign": {
        "subclasses": ["prohibition", "warning", "obligation", "information", "priority"],
        "prompt": (
            "Analyze this cropped panoramic image showing a road sign on an Italian road.\n"
            "Classify the broad category AND the specific sign type.\n\n"
            "Categories: prohibition, warning, obligation, information, priority\n"
            "  - 'prohibition': round sign with red border (speed limit, no entry, etc.)\n"
            "  - 'warning': triangular sign with red border (curves, crossings, etc.)\n"
            "  - 'obligation': round blue sign (mandatory direction, etc.)\n"
            "  - 'information': rectangular blue/green/white sign (street name, direction, etc.)\n"
            "  - 'priority': priority/yield/stop sign\n\n"
            "For sign_type use a short snake_case label (e.g. no_entry, speed_limit, "
            "pedestrian_crossing, stop, direction_sign, no_parking, keep_right, etc.).\n"
            "If this is a speed_limit sign, also include \"speed_value\" (integer km/h).\n"
            "If the sign face is not visible (back of sign), use sign_type=\"unknown\".\n"
            "Use 'pole_only' if just a pole without visible sign face.\n"
            "Use 'false_positive' if not a road sign.\n"
        ),
        "extra_fields": ["sign_type", "speed_value"],
    },
    "lamp_post": {
        "subclasses": ["modern", "classic", "arm", "double", "bollard"],
        "prompt": (
            "Analyze this cropped panoramic image showing a street light / lamp post "
            "on an Italian road.\n"
            "Classify the type:\n"
            "- 'modern': modern LED or contemporary design lamp post\n"
            "- 'classic': traditional/ornamental street lamp (cast iron, decorative)\n"
            "- 'arm': wall-mounted arm lamp (attached to building or pole)\n"
            "- 'double': lamp post with two or more light heads\n"
            "- 'bollard': short bollard-style ground light\n"
            "- 'false_positive': not a lamp post / street light\n"
        ),
    },
    "tree": {
        "subclasses": ["deciduous", "conifer", "palm", "hedge", "shrub"],
        "prompt": (
            "Analyze this cropped panoramic image showing a tree or vegetation "
            "on an Italian road.\n"
            "Classify the type:\n"
            "- 'deciduous': broadleaf deciduous tree (plane, oak, linden, etc.)\n"
            "- 'conifer': coniferous/evergreen tree (pine, cypress, cedar)\n"
            "- 'palm': palm tree\n"
            "- 'hedge': trimmed hedge or bush row\n"
            "- 'shrub': small ornamental shrub or bush\n"
            "- 'false_positive': not a tree or vegetation\n"
        ),
    },
    "manhole": {
        "subclasses": ["circular", "rectangular", "grate", "utility"],
        "prompt": (
            "Analyze this cropped panoramic image showing a suspected manhole or utility cover on an Italian road.\n"
            "Classify the type:\n"
            "- 'circular': round metal manhole cover flush with road\n"
            "- 'rectangular': rectangular metal cover or plate flush with road\n"
            "- 'grate': drainage grate with parallel bars or slots\n"
            "- 'utility': small utility access cover (telecom, electric, gas, water)\n"
            "- 'false_positive': NOT a manhole/cover — includes: road crack, pothole, asphalt patch, "
            "road marking, shadow, painted line, crosswalk, road sign, any object not embedded in the road surface\n"
            "IMPORTANT: only classify as manhole if you see a distinct metal/concrete cover or grate flush with the road.\n"
        ),
    },
    "road_crack": {
        "subclasses": ["linear", "branched", "pothole", "alligator", "patch"],
        "prompt": (
            "Analyze this cropped panoramic image showing a suspected road surface defect.\n"
            "Classify the type:\n"
            "- 'linear': single crack line on asphalt\n"
            "- 'branched': branching/forking cracks\n"
            "- 'pothole': hole with broken asphalt edges\n"
            "- 'alligator': interconnected web/spider pattern (alligator cracking)\n"
            "- 'patch': asphalt repair patch (darker rectangle on road, NOT a metal cover)\n"
            "- 'false_positive': NOT a road defect — includes: manhole cover (round/square metal or concrete lid), "
            "drain grate, utility cover, road marking, painted line, shadow, reflection, crosswalk, any metal plate on road\n"
            "IMPORTANT: circular or rectangular metal/concrete covers on the road are ALWAYS false_positive, never patch.\n"
        ),
    },
    "trash_bin": {
        "subclasses": ["wheelie", "public", "recycling", "dumpster", "basket"],
        "prompt": (
            "Analyze this cropped panoramic image showing a waste container "
            "on an Italian road.\n"
            "Classify the type:\n"
            "- 'wheelie': standard wheelie bin (household rolling bin)\n"
            "- 'public': public street litter bin (small, mounted or standing)\n"
            "- 'recycling': colour-coded recycling bin (glass, paper, plastic)\n"
            "- 'dumpster': large commercial dumpster or skip\n"
            "- 'basket': small wire or mesh waste basket\n"
            "- 'false_positive': not a trash bin / waste container\n"
        ),
    },
    "driveway": {
        "subclasses": ["paved", "gravel", "gate", "ramp", "curb_cut"],
        "prompt": (
            "Analyze this cropped panoramic image showing a driveway or vehicle "
            "entrance on an Italian road.\n"
            "Classify the type:\n"
            "- 'paved': paved driveway entrance (asphalt or concrete)\n"
            "- 'gravel': unpaved / gravel driveway\n"
            "- 'gate': gated entrance (with visible gate or barrier)\n"
            "- 'ramp': vehicle ramp or sloped access\n"
            "- 'curb_cut': lowered curb / dropped kerb for vehicle access\n"
            "- 'false_positive': not a driveway or vehicle entrance\n"
        ),
    },
    "traffic_light": {
        "subclasses": ["vehicle", "pedestrian", "arrow", "flashing", "mounted"],
        "prompt": (
            "Analyze this cropped panoramic image showing a traffic signal "
            "on an Italian road.\n"
            "Classify the type:\n"
            "- 'vehicle': standard vehicle traffic light (red/yellow/green)\n"
            "- 'pedestrian': pedestrian crossing signal\n"
            "- 'arrow': directional arrow traffic light\n"
            "- 'flashing': flashing yellow/red warning signal\n"
            "- 'mounted': overhead or gantry-mounted signal\n"
            "- 'false_positive': not a traffic light\n"
        ),
    },
    "dehors": {
        "subclasses": ["tables", "chairs", "umbrella", "enclosed", "canopy", "awning", "planter"],
        "prompt": (
            "Analyze this cropped panoramic image showing an outdoor structure "
            "on an Italian street (dehors, canopy, or awning).\n"
            "Classify the type:\n"
            "- 'tables': outdoor dining tables with chairs on the sidewalk\n"
            "- 'chairs': chairs or benches only (no tables)\n"
            "- 'umbrella': parasol / umbrella setup\n"
            "- 'enclosed': semi-enclosed terrace (with partitions or screens)\n"
            "- 'canopy': permanent canopy, pergola, or covered structure over the sidewalk\n"
            "- 'awning': retractable awning or fabric shade extending from a building facade\n"
            "- 'planter': planter boxes or flower barriers defining outdoor area\n"
            "- 'false_positive': NOT a dehors, canopy, or awning — includes: building walls, "
            "windows, doors, road signs, vehicles, or unrelated objects\n"
        ),
    },
    "house_door": {
        "subclasses": ["residential", "commercial", "garage", "gate", "service"],
        "prompt": (
            "Analyze this cropped panoramic image showing a door or entrance "
            "on an Italian building.\n"
            "Classify the type:\n"
            "- 'residential': residential house/apartment entrance door\n"
            "- 'commercial': shop/office/commercial entrance door\n"
            "- 'garage': garage door or roller shutter\n"
            "- 'gate': pedestrian gate or courtyard entrance\n"
            "- 'service': service/utility door (small, usually metal)\n"
            "- 'false_positive': not a door or entrance\n"
        ),
    },
    "number_plate": {
        "subclasses": ["civic", "street_name", "building_name", "directional", "info"],
        "prompt": (
            "Analyze this cropped panoramic image showing a plate or sign "
            "on an Italian building wall.\n"
            "Classify the type:\n"
            "- 'civic': civic/house number plate (number on wall)\n"
            "- 'street_name': street name plate (via, piazza, corso, etc.)\n"
            "- 'building_name': building name or institution sign\n"
            "- 'directional': directional sign mounted on wall\n"
            "- 'info': informational plaque or notice board\n"
            "- 'false_positive': not a number plate or building sign\n"
        ),
    },
    "bench": {
        "subclasses": ["public", "private", "stone", "wooden", "metal"],
        "prompt": (
            "Analyze this cropped panoramic image showing a suspected bench "
            "on an Italian street or sidewalk.\n"
            "Classify the type:\n"
            "- 'public': public street bench (municipal, usually metal or wood with metal frame)\n"
            "- 'private': private bench outside a shop, bar, or residence\n"
            "- 'stone': stone or concrete bench (often built into walls or planters)\n"
            "- 'wooden': fully wooden bench (park-style)\n"
            "- 'metal': fully metal bench (modern design)\n"
            "- 'false_positive': NOT a bench — includes: chairs, tables, barriers, "
            "bollards, planters, ledges, or any object that is not a seating bench\n"
        ),
    },
    "road_marking": {
        "subclasses": ["crosswalk", "stop_line", "arrow", "lane_line", "symbol", "text"],
        "prompt": (
            "Analyze this cropped panoramic image showing a suspected road marking "
            "painted on an Italian road surface.\n"
            "Classify the type:\n"
            "- 'crosswalk': pedestrian crossing (white stripes across the road)\n"
            "- 'stop_line': stop line or give-way line at an intersection\n"
            "- 'arrow': directional arrow painted on the road (straight, left, right, etc.)\n"
            "- 'lane_line': lane divider or road edge line (white or yellow)\n"
            "- 'symbol': painted symbol on road (speed limit number, bike symbol, bus lane, etc.)\n"
            "- 'text': painted text on road (STOP, BUS, ZTL, etc.)\n"
            "- 'false_positive': NOT a road marking — includes: shadow, crack, manhole cover, "
            "road patch, oil stain, drainage grate, or any non-painted feature\n"
        ),
    },
    "fire_hydrant": {
        "subclasses": ["above_ground", "flush", "wall_mounted", "pillar"],
        "prompt": (
            "Analyze this cropped panoramic image showing a suspected fire hydrant "
            "on an Italian street or sidewalk.\n"
            "Classify the type:\n"
            "- 'above_ground': standard above-ground fire hydrant (red, yellow, or painted metal post)\n"
            "- 'flush': flush/underground hydrant with surface plate or cover\n"
            "- 'wall_mounted': wall-mounted hydrant connection or standpipe on a building\n"
            "- 'pillar': tall pillar-style hydrant or water column\n"
            "- 'false_positive': NOT a fire hydrant — includes: bollards, posts, meters, "
            "valve covers, or any non-hydrant object\n"
        ),
    },
    "road_barrier": {
        "subclasses": ["bollard", "guardrail", "jersey_barrier", "chain", "flexible_post"],
        "prompt": (
            "Analyze this cropped panoramic image showing a suspected road barrier "
            "or bollard on an Italian street.\n"
            "Classify the type:\n"
            "- 'bollard': fixed metal or stone bollard/post blocking vehicle access\n"
            "- 'guardrail': metal guardrail or safety barrier along roadside\n"
            "- 'jersey_barrier': concrete jersey barrier or new jersey wall\n"
            "- 'chain': chain or rope barrier between posts\n"
            "- 'flexible_post': flexible delineator post or plastic bollard\n"
            "- 'false_positive': NOT a road barrier — includes: lamp posts, sign poles, "
            "fences, walls, utility poles, or any non-barrier object\n"
        ),
    },
    "passo_carrabile": {
        "subclasses": ["standard", "custom", "old_style"],
        "prompt": (
            "Analyze this cropped panoramic image showing a suspected PASSO CARRABILE sign "
            "on an Italian building or wall.\n"
            "This is a specific Italian sign: white rectangular background with a no-parking "
            "or no-stopping symbol and the text 'PASSO CARRABILE'.\n"
            "Classify the type:\n"
            "- 'standard': standard municipal PASSO CARRABILE sign (white, with official no-parking symbol and text)\n"
            "- 'custom': custom or non-standard passo carrabile sign (different design or format)\n"
            "- 'old_style': old/faded/vintage passo carrabile sign\n"
            "- 'false_positive': NOT a passo carrabile sign — includes: other road signs, "
            "house number plates, generic no-parking signs without PASSO CARRABILE text, "
            "or any sign without the specific PASSO CARRABILE wording\n"
        ),
    },
    "bus_shelter": {
        "subclasses": ["glass", "metal", "open", "modern", "historic"],
        "prompt": (
            "Analyze this cropped panoramic image showing a suspected bus stop shelter "
            "on an Italian street.\n"
            "Classify the type:\n"
            "- 'glass': glass-panelled bus shelter (transparent walls)\n"
            "- 'metal': metal/steel bus shelter with solid panels\n"
            "- 'open': open bus stop with roof/canopy but no side panels\n"
            "- 'modern': modern design bus shelter (LED displays, advertising panels)\n"
            "- 'historic': historic or ornamental bus shelter/kiosk\n"
            "- 'false_positive': NOT a bus shelter — includes: shop awnings, building canopies, "
            "phone booths, kiosks not at bus stops, or any non-bus-stop structure\n"
        ),
    },
    "public_clock": {
        "subclasses": ["pole_mounted", "building_mounted", "tower", "freestanding"],
        "prompt": (
            "Analyze this cropped panoramic image showing a suspected public clock "
            "on an Italian street.\n"
            "Classify the type:\n"
            "- 'pole_mounted': clock mounted on a pole or lamp post\n"
            "- 'building_mounted': clock on a building facade or wall\n"
            "- 'tower': clock tower or bell tower clock\n"
            "- 'freestanding': freestanding clock column or pillar clock\n"
            "- 'false_positive': NOT a public clock — includes: shop signs, meters, "
            "thermometers, advertising displays, or any object without a visible clock face\n"
        ),
    },
    "fountain": {
        "subclasses": ["drinking", "decorative", "nasone", "wall_mounted"],
        "prompt": (
            "Analyze this cropped panoramic image showing a suspected fountain "
            "on an Italian street or square.\n"
            "Classify the type:\n"
            "- 'drinking': small public drinking fountain (metal or stone, usually with a tap)\n"
            "- 'decorative': decorative or monumental fountain (with basin, sculptures, water jets)\n"
            "- 'nasone': nasone-style cast iron drinking fountain (tall cylindrical column with curved spout)\n"
            "- 'wall_mounted': wall-mounted fountain or water spout on a building\n"
            "- 'false_positive': NOT a fountain — includes: fire hydrants, bollards, "
            "utility boxes, planters, or any object without visible water tap or basin\n"
        ),
    },
    "wheelchair_ramp": {
        "subclasses": ["building_entrance", "curb_ramp", "portable", "integrated"],
        "prompt": (
            "Analyze this cropped panoramic image showing a suspected wheelchair ramp "
            "or accessibility ramp on an Italian street.\n"
            "Classify the type:\n"
            "- 'building_entrance': permanent ramp at a building entrance or doorway\n"
            "- 'curb_ramp': curb ramp or curb cut at sidewalk edge (lowered curb with tactile paving)\n"
            "- 'portable': portable or removable metal/aluminium ramp\n"
            "- 'integrated': ramp integrated into stairs or steps (combined stair+ramp)\n"
            "- 'false_positive': NOT a wheelchair ramp — includes: driveways, sloped sidewalks, "
            "stairs without ramp, normal curb cuts for vehicles, or any non-accessibility feature\n"
        ),
    },
}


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


# ---------------------------------------------------------------------------
# Main classification pipeline
# ---------------------------------------------------------------------------

async def classify_all(
    features_by_class: dict[str, list[dict]],
    crops_by_class: dict[str, list[Image.Image | None]],
    cfg,
    concurrent: int | None = None,
    model_override: str | None = None,
) -> dict[str, list[dict]]:
    """
    Classify all features using mosaic batches.
    Returns dict of class_name → list of classified features (FPs removed).
    """
    api_url = cfg.api.url
    api_model = model_override or cfg.api.model
    api_key = cfg.api_key("openrouter_api_key")
    temperature = cfg.classification.temperature
    max_tokens = cfg.classification.max_tokens
    timeout = cfg.api.timeout
    max_retries = cfg.api.max_retries
    concurrent_n = concurrent or cfg.api.concurrent_requests
    jpeg_quality = cfg.image_processing.jpeg_quality

    # Increase max_tokens for mosaic (20 items per response)
    mosaic_max_tokens = max(max_tokens * 4, 2000)

    semaphore = asyncio.Semaphore(concurrent_n)
    tiles_per_mosaic = MOSAIC_COLS * MOSAIC_ROWS

    results: dict[str, list[dict]] = {}
    total_api_calls = 0
    total_fp = 0

    async with httpx.AsyncClient() as client:
        for class_name in sorted(features_by_class.keys()):
            feats = features_by_class[class_name]
            crops = crops_by_class[class_name]
            if not feats:
                results[class_name] = []
                continue

            log.info("Classifying %d %s features ...", len(feats), class_name)

            # Build mosaics in batches
            coros = []
            mosaic_feature_maps: list[list[tuple[int, str]]] = []  # per mosaic: [(feat_idx, id_label)]

            for batch_start in range(0, len(feats), tiles_per_mosaic):
                batch_end = min(batch_start + tiles_per_mosaic, len(feats))
                batch_crops = crops[batch_start:batch_end]

                # Build IDs and mosaic
                ids = [f"#{batch_start + j:03d}" for j in range(len(batch_crops))]
                feat_map = [(batch_start + j, ids[j]) for j in range(len(batch_crops))]
                mosaic_feature_maps.append(feat_map)

                mosaic_img = build_mosaic(batch_crops, global_offset=batch_start)
                mosaic_b64 = mosaic_to_base64(mosaic_img, jpeg_quality)

                prompt = _build_mosaic_prompt(class_name, ids)
                mosaic_id = f"{class_name}_m{batch_start // tiles_per_mosaic:03d}"

                coros.append(classify_mosaic(
                    client, mosaic_b64, prompt, api_url, api_model, api_key,
                    temperature, mosaic_max_tokens, timeout, max_retries,
                    semaphore, mosaic_id,
                ))

            total_api_calls += len(coros)
            log.info("  → %d mosaic API calls for %s", len(coros), class_name)

            # Dispatch all mosaics concurrently
            all_responses = await asyncio.gather(*coros)

            # Map results back to features
            extra_fields = SUBCLASS_CONFIG[_base_class(class_name)].get("extra_fields", [])
            classified = []
            n_fp = 0

            for mosaic_idx, (response_items, feat_map) in enumerate(
                zip(all_responses, mosaic_feature_maps)
            ):
                # Index response by ID
                response_by_id: dict[str, dict] = {}
                for item in response_items:
                    item_id = item.get("id", "")
                    response_by_id[item_id] = item

                for feat_idx, id_label in feat_map:
                    feat = feats[feat_idx]
                    result = response_by_id.get(id_label, {})
                    subclass = result.get("subclass", "unknown")

                    if subclass == "false_positive":
                        n_fp += 1
                        continue

                    feat["properties"]["subclass"] = subclass
                    feat["properties"]["visual_confidence"] = float(result.get("confidence", 0))
                    feat["properties"]["visual_description"] = result.get("description", "")

                    for ef in extra_fields:
                        if ef in result and result[ef] is not None:
                            val = result[ef]
                            if ef == "speed_value":
                                try:
                                    val = int(val)
                                except (ValueError, TypeError):
                                    val = None
                            if val is not None:
                                feat["properties"][ef] = val

                    classified.append(feat)

            total_fp += n_fp
            results[class_name] = classified
            log.info("  → %s: %d kept, %d false positives removed", class_name, len(classified), n_fp)

    log.info("Total: %d API calls, %d false positives removed", total_api_calls, total_fp)
    return results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_run_dir(run_query: str, cfg) -> Path:
    """Find the run directory matching a query like 'Run08'."""
    runs_dir = cfg.paths.runs_dir
    exact = runs_dir / run_query
    if exact.is_dir():
        return exact
    for d in sorted(runs_dir.iterdir()):
        if d.is_dir() and run_query.lower() in d.name.lower():
            return d
    raise FileNotFoundError(f"No run directory matching '{run_query}' in {runs_dir}")


def print_summary(
    classified: dict[str, list[dict]],
    passthrough: list[dict],
    total_input: int,
    total_excluded: int,
) -> None:
    """Print per-class summary."""
    print("\n" + "=" * 60)
    print("CLASSIFICATION SUMMARY")
    print("=" * 60)
    print(f"{'Class':<20} {'Count':>6}  Subclass distribution")
    print("-" * 60)

    total_out = 0
    for cls in sorted(classified.keys()):
        feats = classified[cls]
        total_out += len(feats)
        sub_counts = Counter(f["properties"].get("subclass", "?") for f in feats)
        sub_str = ", ".join(f"{k}={v}" for k, v in sorted(sub_counts.items()))
        print(f"  {cls:<18} {len(feats):>6}  {sub_str}")

    # Passthrough
    pt_counts = Counter(f["properties"].get("class", "?") for f in passthrough)
    for cls, cnt in sorted(pt_counts.items()):
        total_out += cnt
        print(f"  {cls:<18} {cnt:>6}  (pass-through)")

    print("-" * 60)
    print(f"  {'TOTAL OUTPUT':<18} {total_out:>6}")
    print(f"  {'Input features':<18} {total_input:>6}")
    print(f"  {'Excluded (osm)':<18} {total_excluded:>6}")
    print(f"  {'FP removed':<18} {total_input - total_excluded - total_out:>6}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Mosaic-based visual classification for gg.geojson")
    parser.add_argument("--run", required=True, help="Run identifier (e.g. Run08)")
    parser.add_argument("--input", default=None, help="Input GeoJSON path (default: geojson/gg.geojson)")
    parser.add_argument("--classes", default=None,
                        help="Comma-separated input class names to classify (e.g. manhole,manhole_lidar)")
    parser.add_argument("--concurrent", type=int, default=None, help="Max concurrent API requests")
    parser.add_argument("--model", default=None, help="Override API model name")
    args = parser.parse_args()

    cfg = load_config()

    # Resolve input path
    if args.input:
        input_path = Path(args.input)
    else:
        input_path = cfg.paths.output_geojson_dir / "gg.geojson"

    if not input_path.exists():
        log.error("Input file not found: %s", input_path)
        sys.exit(1)

    output_path = input_path.with_name(f"{input_path.stem}_out.geojson")

    log.info("Input:  %s", input_path)
    log.info("Output: %s", output_path)

    # Load GeoJSON
    with open(input_path) as f:
        gj = json.load(f)

    all_features = gj["features"]
    log.info("Loaded %d features", len(all_features))

    # Find run directory → images dir
    run_dir = find_run_dir(args.run, cfg)
    images_dir = run_dir / cfg.panoramic.subfolder_images
    log.info("Run dir:    %s", run_dir.name)
    log.info("Images dir: %s", images_dir)

    if not images_dir.exists():
        log.error("Images directory not found: %s", images_dir)
        sys.exit(1)

    # Separate features
    class_filter = set(args.classes.split(",")) if args.classes else None
    classify_features: dict[str, list[dict]] = defaultdict(list)
    passthrough_features: list[dict] = []
    excluded_count = 0

    for feat in all_features:
        cls = feat["properties"].get("class", "")
        if cls in CLASS_MAP and (class_filter is None or cls in class_filter):
            out_cls = CLASS_MAP[cls]
            if out_cls in CLASSIFY_CLASSES:
                classify_features[out_cls].append(feat)
            else:
                # Pass-through (road, build)
                feat["properties"]["class"] = out_cls
                feat["properties"]["id"] = feat["properties"]["id"]  # keep as-is for now
                passthrough_features.append(feat)
        else:
            # Excluded (osm_building, osm_road, etc.)
            excluded_count += 1

    log.info("Features to classify: %d across %d classes",
             sum(len(v) for v in classify_features.values()), len(classify_features))
    log.info("Pass-through: %d (road, build)", len(passthrough_features))
    log.info("Excluded: %d (osm_building, osm_road, etc.)", excluded_count)

    # Load crops for all classifiable features
    padding = cfg.image_processing.crop_padding
    max_crop_size = cfg.image_processing.max_crop_size

    crops_by_class: dict[str, list[Image.Image | None]] = {}
    for cls in sorted(classify_features.keys()):
        feats = classify_features[cls]
        crops_by_class[cls] = load_all_crops(feats, images_dir, padding, max_crop_size)

    # Run classification
    t0 = time.time()
    classified = asyncio.run(classify_all(
        classify_features, crops_by_class, cfg,
        concurrent=args.concurrent,
        model_override=args.model,
    ))
    elapsed = time.time() - t0
    log.info("Classification completed in %.1fs", elapsed)

    # Rename classes and renumber IDs
    output_features: list[dict] = []

    for cls in sorted(classified.keys()):
        feats = classified[cls]
        for i, feat in enumerate(feats):
            feat["properties"]["class"] = cls
            feat["properties"]["id"] = f"{cls}_{i:04d}"
        output_features.extend(feats)

    # Renumber pass-through features
    pt_by_class: dict[str, list[dict]] = defaultdict(list)
    for feat in passthrough_features:
        pt_by_class[feat["properties"]["class"]].append(feat)

    for cls in sorted(pt_by_class.keys()):
        feats = pt_by_class[cls]
        for i, feat in enumerate(feats):
            feat["properties"]["id"] = f"{cls}_{i:04d}"
        output_features.extend(feats)

    # Build output GeoJSON
    out_gj = {
        "type": "FeatureCollection",
        "properties": {
            **gj.get("properties", {}),
            "classified": datetime.now(timezone.utc).isoformat(),
            "classifier": "gClassify.py",
            "model": args.model or cfg.api.model,
        },
        "features": output_features,
    }

    with open(output_path, "w") as f:
        json.dump(out_gj, f)

    log.info("Saved %d features to %s", len(output_features), output_path)

    # Summary
    total_input = len(all_features)
    print_summary(classified, passthrough_features, total_input, excluded_count)


if __name__ == "__main__":
    main()
