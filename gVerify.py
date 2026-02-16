"""
gVerify.py — Visual duplicate detection via Gemini comparison mosaics.

After gLidarMaster spatial dedup and gClassify, duplicates can survive:
  - Features just outside dedup radius
  - Same object with slightly different LiDAR positions
  - Genuine nearby distinct objects that need visual confirmation

Groups spatially close features, builds comparison mosaics, and asks Gemini
to judge same vs different.

Pipeline position:  gDetect → gLidarMaster → gClassify → gVerify

Usage:
    python scripts/build/gVerify.py --run Run08 --input Piacenza_run08.geojson --classes lamp_post_raw_lidar
    python scripts/build/gVerify.py --run Run08 --input geojson/out.geojson --classes lamp_post_raw_lidar,tree_raw_lidar
    python scripts/build/gVerify.py --run Run08 --input out.geojson --classes lamp_post_raw_lidar --radius-mult 2.0 --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import io
import json
import logging
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent / "dep"))
from nw_config import load_config

from gClassify import (
    crop_from_image,
    load_all_crops,
    mosaic_to_base64,
    _parse_response,
    classify_mosaic,
    _load_font,
    find_run_dir,
)

Image.MAX_IMAGE_PIXELS = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-12s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("gVerify")

# ---------------------------------------------------------------------------
# Dedup radii (mirrors gLidarMaster CLASS_CONFIG)
# ---------------------------------------------------------------------------

CLASS_DEDUP_RADIUS: dict[str, float] = {
    "road_sign": 4.0,
    "lamp_post": 4.0,
    "tree": 4.0,
    "manhole": 5.0,
    "road_crack": 2.0,
    "trash_bin": 4.0,
    "driveway": 4.0,
    "traffic_light": 3.0,
    "dehors": 3.0,
    "house_door": 4.0,
    "number_plate": 4.0,
}

# Skip area/polygon classes — only point features are relevant
SKIP_CLASSES = {"road", "build", "building", "osm_3d"}

# Mosaic layout for comparison
VERIFY_COLS, VERIFY_ROWS = 3, 2   # 3×2 grid = up to 6 tiles
VERIFY_TILE_SIZE = 280             # px per tile (larger than gClassify for detail)
VERIFY_LABEL_H = 32               # px for label bar


def _base_class(cls: str) -> str:
    """Strip _raw/_raw_lidar/_lidar/_out suffixes to get base class."""
    for suffix in ("_raw_lidar", "_raw", "_lidar", "_out"):
        if cls.endswith(suffix):
            return cls.removesuffix(suffix)
    return cls


def _get_search_radius(cls: str, radius_mult: float) -> float:
    """Compute verification search radius for a class."""
    base = _base_class(cls)
    dedup_r = CLASS_DEDUP_RADIUS.get(base, 4.0)
    return dedup_r * radius_mult


# ---------------------------------------------------------------------------
# Union-Find
# ---------------------------------------------------------------------------

class UnionFind:
    """Disjoint set with path compression and union by rank."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1

    def components(self) -> dict[int, list[int]]:
        groups: dict[int, list[int]] = defaultdict(list)
        for i in range(len(self.parent)):
            groups[self.find(i)].append(i)
        return groups


# ---------------------------------------------------------------------------
# Spatial grouping
# ---------------------------------------------------------------------------

def find_candidate_groups(
    features: list[dict],
    search_radius: float,
) -> list[list[int]]:
    """
    Find groups of spatially close features using cKDTree + union-find.
    Returns list of groups (each group = list of feature indices), excluding singletons.
    """
    if len(features) < 2:
        return []

    coords = np.array([
        [f["properties"]["utm_x"], f["properties"]["utm_y"]]
        for f in features
    ])
    tree = cKDTree(coords)
    pairs = tree.query_pairs(search_radius)

    if not pairs:
        return []

    uf = UnionFind(len(features))
    for i, j in pairs:
        uf.union(i, j)

    groups = []
    for members in uf.components().values():
        if len(members) >= 2:
            groups.append(sorted(members))

    return groups


def split_large_groups(groups: list[list[int]], max_size: int = 6) -> list[list[int]]:
    """Split groups larger than max_size into sub-groups of ≤max_size."""
    result = []
    for group in groups:
        if len(group) <= max_size:
            result.append(group)
        else:
            for i in range(0, len(group), max_size):
                sub = group[i:i + max_size]
                if len(sub) >= 2:
                    result.append(sub)
    return result


# ---------------------------------------------------------------------------
# Comparison mosaic building
# ---------------------------------------------------------------------------

def build_comparison_mosaic(
    crops: list[Image.Image | None],
    labels: list[str],
    distance_info: str | None = None,
) -> Image.Image:
    """
    Build a 3×2 comparison mosaic with labelled tiles and optional distance info.
    """
    tile_w = VERIFY_TILE_SIZE
    tile_h = VERIFY_TILE_SIZE + VERIFY_LABEL_H
    mosaic_w = VERIFY_COLS * tile_w
    # Extra row for distance matrix text if provided
    info_h = 40 if distance_info else 0
    mosaic_h = VERIFY_ROWS * tile_h + info_h
    mosaic = Image.new("RGB", (mosaic_w, mosaic_h), (40, 40, 40))
    draw = ImageDraw.Draw(mosaic)
    font = _load_font(14)
    font_small = _load_font(11)

    for slot in range(min(len(crops), VERIFY_COLS * VERIFY_ROWS)):
        col = slot % VERIFY_COLS
        row = slot // VERIFY_COLS
        x0 = col * tile_w
        y0 = row * tile_h

        # Label bar
        label = labels[slot] if slot < len(labels) else ""
        draw.rectangle([x0, y0, x0 + tile_w - 1, y0 + VERIFY_LABEL_H - 1], fill=(20, 20, 20))
        draw.text((x0 + 4, y0 + 4), label, fill=(255, 255, 0), font=font_small)

        # Paste crop
        crop_img = crops[slot] if slot < len(crops) else None
        if crop_img is not None:
            resized = crop_img.resize((tile_w, tile_w), Image.LANCZOS)
            mosaic.paste(resized, (x0, y0 + VERIFY_LABEL_H))
        else:
            draw.rectangle(
                [x0, y0 + VERIFY_LABEL_H, x0 + tile_w - 1, y0 + tile_h - 1],
                fill=(80, 80, 80),
            )
            draw.text(
                (x0 + tile_w // 2 - 15, y0 + tile_h // 2),
                "N/A", fill=(160, 160, 160), font=font,
            )

    # Distance info row at bottom
    if distance_info and info_h > 0:
        y_info = VERIFY_ROWS * tile_h + 4
        draw.text((8, y_info), distance_info, fill=(200, 200, 200), font=font_small)

    return mosaic


# ---------------------------------------------------------------------------
# Gemini prompt for verification
# ---------------------------------------------------------------------------

def _build_verify_prompt(
    class_name: str,
    labels: list[str],
    distances: list[tuple[str, str, float]],
) -> str:
    """Build the Gemini prompt for duplicate verification."""
    n = len(labels)
    dist_lines = "\n".join(
        f"  {a} ↔ {b}: {d:.1f}m" for a, b, d in distances
    )

    prompt = (
        f"This mosaic shows {n} detected {class_name.replace('_', ' ')} features "
        f"that are spatially close to each other.\n"
        f"Each tile is labelled with its ID and distance to the group centroid.\n\n"
        f"Pairwise distances:\n{dist_lines}\n\n"
        f"For EACH pair of tiles, determine whether they show the SAME physical object "
        f"(detected from different viewpoints or with slightly different positions) "
        f"or DIFFERENT distinct objects.\n\n"
        f"Consider:\n"
        f"- Same object: very similar appearance, nearby location, different camera angle\n"
        f"- Different objects: distinct appearance, clearly separate physical objects\n"
        f"- When uncertain, default to \"different\" (keep both)\n\n"
        f"Respond ONLY with a JSON array of pairwise verdicts:\n"
        f"[{{\"id_a\": \"#A\", \"id_b\": \"#B\", \"verdict\": \"same\"|\"different\", "
        f"\"confidence\": 0.0-1.0, \"reason\": \"brief explanation\"}}]\n"
    )
    return prompt


# ---------------------------------------------------------------------------
# Process a single group
# ---------------------------------------------------------------------------

async def verify_group(
    client,
    group_features: list[dict],
    group_crops: list[Image.Image | None],
    class_name: str,
    group_id: str,
    api_url: str,
    api_model: str,
    api_key: str,
    timeout: float,
    max_retries: int,
    semaphore: asyncio.Semaphore,
    min_confidence: float,
) -> list[tuple[int, int]]:
    """
    Send one comparison mosaic to Gemini, return list of (i, j) pairs judged "same".
    Indices are local to the group (0..n-1).
    """
    n = len(group_features)

    # Compute pairwise distances
    coords = np.array([
        [f["properties"]["utm_x"], f["properties"]["utm_y"]]
        for f in group_features
    ])
    centroid = coords.mean(axis=0)

    # Labels: #ID  d=Xm  (source_image)
    labels = []
    for i, feat in enumerate(group_features):
        props = feat["properties"]
        fid = props.get("id", f"?{i}")
        d_centroid = np.linalg.norm(coords[i] - centroid)
        src_img = Path(props.get("source_image", "?")).stem
        # Truncate source image name if too long
        if len(src_img) > 12:
            src_img = src_img[:12]
        labels.append(f"#{i}  d={d_centroid:.1f}m  ({src_img})")

    # Pairwise distances for prompt
    distances = []
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(coords[i] - coords[j])
            distances.append((f"#{i}", f"#{j}", d))

    # Distance summary for mosaic footer
    dist_summary = "  ".join(f"{a}↔{b}:{d:.1f}m" for a, b, d in distances[:6])

    # Build mosaic
    mosaic = build_comparison_mosaic(group_crops, labels, dist_summary)
    mosaic_b64 = mosaic_to_base64(mosaic, jpeg_quality=90)

    # Build prompt
    prompt = _build_verify_prompt(class_name, labels, distances)

    # Call Gemini via classify_mosaic (reuse the API call machinery)
    results = await classify_mosaic(
        client, mosaic_b64, prompt, api_url, api_model, api_key,
        temperature=0.1, max_tokens=1500, timeout=timeout,
        max_retries=max_retries, semaphore=semaphore, mosaic_id=group_id,
    )

    if not results:
        log.warning("[%s] No response, defaulting to all different", group_id)
        return []

    # Parse pairwise verdicts
    same_pairs: list[tuple[int, int]] = []
    for item in results:
        verdict = item.get("verdict", "different").lower()
        confidence = float(item.get("confidence", 0))

        if verdict != "same" or confidence < min_confidence:
            continue

        # Parse IDs — expect "#0", "#1", etc.
        id_a = item.get("id_a", "")
        id_b = item.get("id_b", "")
        try:
            idx_a = int(id_a.replace("#", ""))
            idx_b = int(id_b.replace("#", ""))
        except (ValueError, AttributeError):
            continue

        if 0 <= idx_a < n and 0 <= idx_b < n and idx_a != idx_b:
            same_pairs.append((idx_a, idx_b))

    return same_pairs


# ---------------------------------------------------------------------------
# Merge logic
# ---------------------------------------------------------------------------

def _feature_quality(feat: dict) -> tuple:
    """Sort key: prefer more views, lower error."""
    props = feat["properties"]
    return (-props.get("n_views", 1), props.get("triangulation_error_m", 99))


def merge_group(
    group_features: list[dict],
    same_pairs: list[tuple[int, int]],
) -> list[dict]:
    """
    Given a group and pairwise "same" verdicts, merge connected components.
    Returns the surviving features (best per component).
    """
    n = len(group_features)
    if not same_pairs:
        return list(group_features)

    uf = UnionFind(n)
    for i, j in same_pairs:
        uf.union(i, j)

    result = []
    for members in uf.components().values():
        # Sort by quality — best first
        members_sorted = sorted(members, key=lambda i: _feature_quality(group_features[i]))
        best_idx = members_sorted[0]
        best = group_features[best_idx]

        if len(members_sorted) > 1:
            # Merge info from others into best
            merged_ids = list(best["properties"].get("detection_ids", []))
            merged_count = 1
            for other_idx in members_sorted[1:]:
                other = group_features[other_idx]
                other_props = other["properties"]
                for d in other_props.get("detection_ids", []):
                    if d not in merged_ids:
                        merged_ids.append(d)
                merged_count += 1
            best["properties"]["verify_merged_count"] = merged_count
            best["properties"]["verify_merged_ids"] = [
                group_features[i]["properties"].get("id", "?") for i in members_sorted[1:]
            ]
            if merged_ids:
                best["properties"]["detection_ids"] = merged_ids

        result.append(best)

    return result


# ---------------------------------------------------------------------------
# Main verification pipeline
# ---------------------------------------------------------------------------

async def verify_all(
    features_by_class: dict[str, list[dict]],
    crops_by_class: dict[str, dict[int, Image.Image | None]],
    radius_mult: float,
    min_confidence: float,
    cfg,
    concurrent: int | None = None,
    model_override: str | None = None,
    dry_run: bool = False,
    max_groups: int | None = None,
) -> dict[str, list[dict]]:
    """
    Run visual verification for all classes.
    Returns dict of class_name → list of surviving features.
    """
    api_url = cfg.api.url
    api_model = model_override or cfg.api.model
    api_key = cfg.api_key("openrouter_api_key")
    timeout = cfg.api.timeout
    max_retries = cfg.api.max_retries
    concurrent_n = concurrent or cfg.api.concurrent_requests

    semaphore = asyncio.Semaphore(concurrent_n)
    results: dict[str, list[dict]] = {}
    total_groups = 0
    total_merges = 0

    import httpx  # noqa: delayed import matches gClassify pattern
    async with httpx.AsyncClient() as client:
        for class_name in sorted(features_by_class.keys()):
            feats = features_by_class[class_name]
            if len(feats) < 2:
                results[class_name] = list(feats)
                continue

            search_r = _get_search_radius(class_name, radius_mult)
            log.info("Verifying %d %s features (search_radius=%.1fm) ...",
                     len(feats), class_name, search_r)

            groups = find_candidate_groups(feats, search_r)
            groups = split_large_groups(groups, max_size=6)

            if max_groups is not None:
                groups = groups[:max_groups]

            # Indices of features that are in groups
            in_group = set()
            for g in groups:
                in_group.update(g)

            # Singletons pass through unchanged
            singletons = [feats[i] for i in range(len(feats)) if i not in in_group]

            log.info("  → %d candidate groups (%d features), %d singletons",
                     len(groups), len(in_group), len(singletons))
            total_groups += len(groups)

            if dry_run:
                # In dry-run mode, just report groups without API calls
                results[class_name] = list(feats)
                for gi, group in enumerate(groups[:10]):
                    ids = [feats[idx]["properties"].get("id", "?") for idx in group]
                    log.info("    Group %d: %s", gi, ids)
                if len(groups) > 10:
                    log.info("    ... and %d more groups", len(groups) - 10)
                continue

            # Get crops for features in groups
            class_crops = crops_by_class.get(class_name, {})

            # Process groups concurrently
            coros = []
            group_indices: list[list[int]] = []
            for gi, group in enumerate(groups):
                group_feats = [feats[idx] for idx in group]
                group_crop_list = [class_crops.get(idx) for idx in group]
                group_id = f"{class_name}_g{gi:03d}"

                coros.append(verify_group(
                    client, group_feats, group_crop_list, class_name, group_id,
                    api_url, api_model, api_key, timeout, max_retries,
                    semaphore, min_confidence,
                ))
                group_indices.append(group)

            log.info("  → %d API calls for %s", len(coros), class_name)
            all_verdicts = await asyncio.gather(*coros)

            # Merge within each group
            merged_features = list(singletons)
            class_merges = 0
            for group, same_pairs in zip(group_indices, all_verdicts):
                group_feats = [feats[idx] for idx in group]
                surviving = merge_group(group_feats, same_pairs)
                class_merges += len(group_feats) - len(surviving)
                merged_features.extend(surviving)

            total_merges += class_merges
            results[class_name] = merged_features
            log.info("  → %s: %d → %d (%d merged)",
                     class_name, len(feats), len(merged_features), class_merges)

    log.info("Total: %d groups checked, %d features merged", total_groups, total_merges)
    return results


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------

def load_group_crops(
    features: list[dict],
    groups: list[list[int]],
    images_dir: Path,
    padding: float,
    max_crop_size: int,
) -> dict[int, Image.Image | None]:
    """Load crops only for features that appear in candidate groups."""
    in_group = set()
    for g in groups:
        in_group.update(g)

    if not in_group:
        return {}

    # Build a list of only the features we need
    needed_indices = sorted(in_group)
    needed_features = [features[i] for i in needed_indices]

    crops_list = load_all_crops(needed_features, images_dir, padding, max_crop_size)

    # Map back to original indices
    result: dict[int, Image.Image | None] = {}
    for local_i, orig_i in enumerate(needed_indices):
        result[orig_i] = crops_list[local_i]

    return result


def print_verify_summary(
    all_scenario_results: dict[str, dict[str, list[dict]]],
    input_counts: dict[str, int],
    scenario_labels: list[str],
) -> None:
    """Print verification summary across all scenarios."""
    all_classes = sorted(set().union(*(r.keys() for r in all_scenario_results.values())))

    # Header
    print("\n" + "=" * 80)
    print("VERIFICATION SUMMARY")
    print("=" * 80)
    hdr = f"{'Class':<25} {'Input':>6}"
    for label in scenario_labels:
        hdr += f"  {label:>10}"
    print(hdr)
    print("-" * 80)

    total_input = 0
    totals_per_scenario = {label: 0 for label in scenario_labels}
    for cls in all_classes:
        before = input_counts.get(cls, 0)
        total_input += before
        row = f"  {cls:<23} {before:>6}"
        for label in scenario_labels:
            after = len(all_scenario_results[label].get(cls, []))
            totals_per_scenario[label] += after
            merged = before - after
            row += f"  {after:>5}({merged:>+4})" if merged else f"  {after:>5}     "
        print(row)

    print("-" * 80)
    row = f"  {'TOTAL':<23} {total_input:>6}"
    for label in scenario_labels:
        after = totals_per_scenario[label]
        merged = total_input - after
        row += f"  {after:>5}({merged:>+4})" if merged else f"  {after:>5}     "
    print(row)
    print("=" * 80)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _scenario_label(radius_mult: float) -> str:
    """Compute a human-readable label for a scenario (e.g. '0m', '8m', '12m')."""
    # Use 4.0m as representative dedup_radius (most common across classes)
    representative_r = 4.0 * radius_mult
    return f"{int(representative_r)}m"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visual duplicate detection via Gemini comparison mosaics",
    )
    parser.add_argument("--run", required=True, help="Run identifier (e.g. Run08)")
    parser.add_argument("--input", required=True, help="Input GeoJSON path")
    parser.add_argument(
        "--classes", default=None,
        help="Comma-separated class names to verify (default: all point classes)",
    )
    parser.add_argument("--radius-mult", type=float, nargs="+", default=[0.0, 2.0, 3.0],
                        help="Radius multipliers — one output per value (default: 0 2.0 3.0)")
    parser.add_argument("--min-confidence", type=float, default=0.6,
                        help="Min confidence for 'same' verdict (default: 0.6)")
    parser.add_argument("--concurrent", type=int, default=None,
                        help="Max concurrent API requests")
    parser.add_argument("--model", default=None, help="Override API model name")
    parser.add_argument("--dry-run", action="store_true",
                        help="Find groups but skip API calls")
    parser.add_argument("--max-groups", type=int, default=None,
                        help="Limit number of groups to verify (for testing)")
    args = parser.parse_args()

    cfg = load_config()

    # Resolve input
    input_path = Path(args.input)
    if not input_path.exists():
        log.error("Input file not found: %s", input_path)
        sys.exit(1)

    # Load GeoJSON
    with open(input_path) as f:
        gj = json.load(f)

    all_features = gj["features"]
    log.info("Loaded %d features from %s", len(all_features), input_path)

    # Auto-detect target classes if not specified
    if args.classes:
        target_classes = set(c.strip() for c in args.classes.split(","))
    else:
        target_classes = set(
            f["properties"].get("class", "")
            for f in all_features
        ) - SKIP_CLASSES - {""}
        # Only keep classes that have utm coords (point features)
        target_classes = {
            cls for cls in target_classes
            if any(
                f["properties"].get("class") == cls and "utm_x" in f["properties"]
                for f in all_features
            )
        }

    # Separate features
    verify_features: dict[str, list[dict]] = defaultdict(list)
    passthrough_features: list[dict] = []

    for feat in all_features:
        cls = feat["properties"].get("class", "")
        if cls in target_classes and cls not in SKIP_CLASSES:
            props = feat["properties"]
            if "utm_x" in props and "utm_y" in props:
                verify_features[cls].append(feat)
            else:
                log.warning("Feature %s missing UTM coords, passing through",
                            props.get("id", "?"))
                passthrough_features.append(feat)
        else:
            passthrough_features.append(feat)

    input_counts = {cls: len(feats) for cls, feats in verify_features.items()}

    # Sort scenarios
    radius_mults = sorted(args.radius_mult)

    log.info("Classes: %s", ", ".join(sorted(target_classes)))
    log.info("Scenarios: %s",
             ", ".join(f"{rm}x ({_scenario_label(rm)})" for rm in radius_mults))
    log.info("Features to verify: %d across %d classes",
             sum(input_counts.values()), len(verify_features))
    log.info("Pass-through: %d", len(passthrough_features))

    # Find run directory → images dir
    run_dir = find_run_dir(args.run, cfg)
    images_dir = run_dir / cfg.panoramic.subfolder_images
    log.info("Run dir:    %s", run_dir.name)
    log.info("Images dir: %s", images_dir)

    if not images_dir.exists():
        log.error("Images directory not found: %s", images_dir)
        sys.exit(1)

    padding = cfg.image_processing.crop_padding
    max_crop_size = cfg.image_processing.max_crop_size

    # Load crops once using the largest radius (superset of all scenarios)
    max_rm = max(rm for rm in radius_mults if rm > 0) if any(rm > 0 for rm in radius_mults) else 0
    crops_by_class: dict[str, dict[int, Image.Image | None]] = {}

    if max_rm > 0 and not args.dry_run:
        for cls in sorted(verify_features.keys()):
            feats = verify_features[cls]
            search_r = _get_search_radius(cls, max_rm)
            groups = find_candidate_groups(feats, search_r)
            groups = split_large_groups(groups, max_size=6)
            if args.max_groups is not None:
                groups = groups[:args.max_groups]
            crops_by_class[cls] = load_group_crops(
                feats, groups, images_dir, padding, max_crop_size,
            )

    # Run each scenario
    all_scenario_results: dict[str, dict[str, list[dict]]] = {}
    scenario_labels: list[str] = []
    t0 = time.time()

    for rm in radius_mults:
        label = _scenario_label(rm)
        scenario_labels.append(label)
        log.info("")
        log.info("━" * 60)
        log.info("SCENARIO %s  (radius_mult=%.1f)", label, rm)
        log.info("━" * 60)

        if rm == 0:
            # Baseline: no merging — copy features as-is
            verified = {cls: list(feats) for cls, feats in verify_features.items()}
            log.info("Baseline scenario — no verification, all features pass through")
        else:
            # Deep-copy features so merges in one scenario don't affect another
            features_copy = {
                cls: copy.deepcopy(feats) for cls, feats in verify_features.items()
            }
            verified = asyncio.run(verify_all(
                features_copy, crops_by_class, rm, args.min_confidence,
                cfg, concurrent=args.concurrent, model_override=args.model,
                dry_run=args.dry_run, max_groups=args.max_groups,
            ))

        all_scenario_results[label] = verified

        # Save output file for this scenario
        output_path = input_path.with_name(f"{input_path.stem}_verified_{label}.geojson")
        output_features = list(passthrough_features)
        for cls in sorted(verified.keys()):
            output_features.extend(verified[cls])

        out_gj = {
            "type": "FeatureCollection",
            "properties": {
                **gj.get("properties", {}),
                "verified": datetime.now(timezone.utc).isoformat(),
                "verifier": "gVerify.py",
                "verify_scenario": label,
                "verify_radius_mult": rm,
                "verify_min_confidence": args.min_confidence,
                "verify_model": args.model or cfg.api.model,
            },
            "features": output_features,
        }

        with open(output_path, "w") as f:
            json.dump(out_gj, f)

        log.info("Saved %d features → %s", len(output_features), output_path.name)

    elapsed = time.time() - t0
    log.info("\nAll scenarios completed in %.1fs", elapsed)

    # Combined summary
    print_verify_summary(all_scenario_results, input_counts, scenario_labels)


if __name__ == "__main__":
    main()
