#!/usr/bin/env python3
"""gTri.py — Standalone geometric triangulation.

Reads raw detection GeoJSON (output of gDetect → gClassify → gVerify)
and performs ray-ray matching + least-squares triangulation.

Two modes:
  Classic:  produce triangulated features (new positions from ray-ray).
  --enrich: annotate raw detections with cluster quality metrics
            (n_views, triangulation_error_m) without changing positions.
            For use with gLidarMaster --raw which handles positioning.

Pipeline position:
    Classic:  gDetect → gClassify → **gTri** → gLidarMaster
    Enrich:   gDetect → gClassify → **gTri --enrich** → gLidarMaster --raw

Usage:
    python scripts/build/gTri.py \
        --run Run08 \
        --input geojson/verified.geojson \
        --classes lamp_post \
        --min-views 2 \
        --output geojson/triangulated.geojson

    python scripts/build/gTri.py \
        --run Run08 \
        --input geojson/classified.geojson \
        --classes lamp_post \
        --enrich \
        --output geojson/enriched.geojson
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "dep"))
from nw_config import load_config

from gDetect import (
    CLASS_CONFIG,
    UnionFind,
    compute_azimuth,
    geometric_match,
    triangulate_bearings,
    _spatial_dedup,
    _numeric_key,
    _fmt_time,
    _save_geojson,
    load_locations,
    find_run_dir,
)


def _load_input(path: Path) -> tuple[list[dict], dict]:
    """Load input GeoJSON and return (features, metadata)."""
    with open(path) as f:
        data = json.load(f)
    features = data.get("features", [])
    metadata = data.get("properties", {})
    return features, metadata


def run_triangulation(args):
    cfg = load_config(args.config)
    t_total = time.time()

    # ── Resolve run + locations ───────────────────────────────────────
    run_dir = find_run_dir(args.run, cfg)
    run_name = run_dir.name
    locations = load_locations(run_dir, cfg)
    img_w = cfg.panoramic.image_width

    # UTM transformer
    import pyproj
    wgs_to_utm = pyproj.Transformer.from_crs(
        "EPSG:4326", f"EPSG:{cfg.lidar.crs_epsg}", always_xy=True,
    )
    utm_to_wgs = pyproj.Transformer.from_crs(
        f"EPSG:{cfg.lidar.crs_epsg}", "EPSG:4326", always_xy=True,
    )

    # ── Load input ────────────────────────────────────────────────────
    input_path = Path(args.input)
    raw_features, input_meta = _load_input(input_path)
    enrich = getattr(args, "enrich", False)
    mode_label = "ENRICH (quality annotation)" if enrich else "TRIANGULATE"

    print(f"\n{'='*60}")
    print(f"  gTri — Geometric Triangulation  [{mode_label}]")
    print(f"  Run: {args.run}")
    print(f"  Input: {input_path} ({len(raw_features)} features)")
    print(f"  {len(locations)} camera locations")

    # ── Determine classes ─────────────────────────────────────────────
    # Raw features may have class "lamp_post_raw" or "lamp_post" — normalize
    all_raw_classes = set()
    for feat in raw_features:
        cls = feat["properties"].get("class", "")
        base = cls.removesuffix("_raw")
        all_raw_classes.add(base)

    if args.classes:
        classes = [c.strip() for c in args.classes.split(",")]
    else:
        classes = sorted(all_raw_classes)

    print(f"  Classes: {', '.join(classes)}")
    if not enrich:
        print(f"  Min views: {args.min_views}")

    # ── Filter to raw detection features only ─────────────────────────
    # Accept features whose class is "{cls}" or "{cls}_raw" for requested classes
    accepted = set()
    for cls in classes:
        accepted.add(cls)
        accepted.add(cls + "_raw")

    det_features = [
        f for f in raw_features
        if f["properties"].get("class", "") in accepted
        and f["properties"].get("layer", "") == "detections"
    ]

    # If no "layer" field, accept all features matching the class
    if not det_features:
        det_features = [
            f for f in raw_features
            if f["properties"].get("class", "") in accepted
        ]

    print(f"  {len(det_features)} detection features for triangulation")

    # Validate required fields
    required = {"id", "class", "source_image", "bbox"}
    for feat in det_features:
        missing = required - set(feat["properties"].keys())
        if missing:
            print(f"  WARNING: feature {feat['properties'].get('id', '?')} "
                  f"missing fields: {missing}")

    # ── Build data structures ─────────────────────────────────────────
    # Group: image_name → class → [features]
    img_cls_dets: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    det_lookup: dict[str, tuple[dict, str]] = {}

    for feat in det_features:
        props = feat["properties"]
        img_name = props["source_image"]
        cls = props["class"].removesuffix("_raw")
        img_cls_dets[img_name][cls].append(feat)
        det_lookup[props["id"]] = (feat, img_name)

    image_sequence = sorted(img_cls_dets.keys(), key=_numeric_key)
    n_seq = len(image_sequence)
    print(f"  {n_seq} images in sequence")
    print(f"{'='*60}\n")

    # ── Geometric matching: consecutive + skip-1 pairs ────────────────
    print(f"[Stage 1] Geometric Matching")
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
                dets_a = img_cls_dets[img_a].get(cls, [])
                dets_b = img_cls_dets[img_b].get(cls, [])
                if not dets_a or not dets_b:
                    continue

                matches = geometric_match(
                    dets_a, loc_a, dets_b, loc_b,
                    cls, img_w, wgs_to_utm,
                )
                for id_a, id_b, _ix, _iy in matches:
                    uf_per_class[cls].union(id_a, id_b)
                    total_matches += 1

        # Progress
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

    # ── Triangulate each cluster ──────────────────────────────────────

    if enrich:
        # ── ENRICH MODE ──────────────────────────────────────────────
        # Annotate every raw detection with cluster quality metrics.
        # All features pass through (no min_views filter, no dedup).
        print(f"\n[Stage 2] Enrichment (annotating raw features)")

        # Build det_id → enrichment info
        det_enrichment: dict[str, dict] = {}
        cluster_counter = 0

        for cls in classes:
            clusters = uf_per_class[cls].clusters()
            if not clusters:
                continue

            for cluster_root, det_ids in clusters.items():
                observations = []
                seen_images = set()

                for det_id in det_ids:
                    if det_id not in det_lookup:
                        continue
                    feat, img_name = det_lookup[det_id]
                    observations.append({
                        "source_image": img_name,
                        "bbox": feat["properties"]["bbox"],
                        "det_id": det_id,
                    })
                    seen_images.add(img_name)

                n_views = len(seen_images)
                cluster_id = f"c_{cls}_{cluster_counter:04d}"
                cluster_counter += 1

                # Attempt triangulation if 2+ views
                tri_error = None
                tri_x = None
                tri_y = None
                if n_views >= 2:
                    tri = triangulate_bearings(observations, locations, img_w, wgs_to_utm)
                    if tri is not None:
                        tri_error = tri["error_m"]
                        tri_x = round(tri["utm_x"], 2)
                        tri_y = round(tri["utm_y"], 2)

                for det_id in det_ids:
                    det_enrichment[det_id] = {
                        "cluster_id": cluster_id,
                        "n_views": n_views,
                        "triangulation_error_m": tri_error,
                        "tri_utm_x": tri_x,
                        "tri_utm_y": tri_y,
                    }

        # Stamp enrichment onto every detection feature
        for feat in det_features:
            det_id = feat["properties"]["id"]
            info = det_enrichment.get(det_id)
            if info is None:
                # Single-view detection, never matched
                feat["properties"]["cluster_id"] = None
                feat["properties"]["n_views"] = 1
                feat["properties"]["triangulation_error_m"] = None
                feat["properties"]["tri_utm_x"] = None
                feat["properties"]["tri_utm_y"] = None
            else:
                feat["properties"].update(info)

        # Per-class summary during stage 2
        for cls in classes:
            cls_feats = [f for f in det_features
                         if f["properties"]["class"].removesuffix("_raw") == cls]
            multi = sum(1 for f in cls_feats if f["properties"].get("n_views", 1) > 1)
            print(f"    {cls:20s} {len(cls_feats):4d} det, {multi:4d} multi-view")

        tri_time = time.time() - t_total

        # ── Ensure raw features have _raw suffix ──────────────────────
        for feat in det_features:
            cls = feat["properties"]["class"]
            if not cls.endswith("_raw"):
                feat["properties"]["class"] = cls + "_raw"

        # ── Output (enrich) ───────────────────────────────────────────
        output_path = Path(args.output) if args.output else Path(f"enrich_{input_path.stem}.geojson")
        if not output_path.is_absolute():
            geojson_dir = Path(cfg.paths.output_geojson_dir)
            output_path = geojson_dir / output_path

        n_multi = sum(1 for f in det_features if f["properties"].get("n_views", 1) > 1)
        _save_geojson(output_path, det_features, {
            "run": run_name,
            "source": "gTri",
            "status": "complete",
            "mode": "enrich",
            "pipeline": "quality_enrichment",
            "input": str(input_path),
            "classes": classes,
            "layers": ["detections"],
            "n_detections": len(det_features),
            "n_multi_view": n_multi,
            "total_features": len(det_features),
            "created": datetime.now(timezone.utc).isoformat(),
        })

        # ── Summary (enrich) ─────────────────────────────────────────
        print(f"\n{'='*60}")
        print(f"  gTri [ENRICH] complete in {tri_time:.1f}s")
        print(f"  Output: {output_path}")
        print(f"  {len(det_features):4d} enriched detections ({n_multi} multi-view)")
        for cls in classes:
            cls_feats = [f for f in det_features
                         if f["properties"]["class"].removesuffix("_raw") == cls]
            multi = sum(1 for f in cls_feats if f["properties"].get("n_views", 1) > 1)
            errs = [f["properties"]["triangulation_error_m"]
                    for f in cls_feats
                    if f["properties"].get("triangulation_error_m") is not None]
            if errs:
                print(f"    {cls:20s} {len(cls_feats):4d} det, {multi:4d} multi-view  "
                      f"(err: mean={np.mean(errs):.2f}m, med={np.median(errs):.2f}m)")
            else:
                print(f"    {cls:20s} {len(cls_feats):4d} det, {multi:4d} multi-view")
        print(f"{'='*60}\n")

    else:
        # ── CLASSIC TRIANGULATION MODE ───────────────────────────────
        print(f"\n[Stage 2] Triangulation (min_views={args.min_views})")
        cumulative_features: list[dict] = []

        for cls in classes:
            clusters = uf_per_class[cls].clusters()
            if not clusters:
                continue

            cls_features = []
            skipped_small = 0
            skipped_fail = 0

            for cluster_root, det_ids in clusters.items():
                observations = []
                seen_images = set()
                best_conf = 0.0
                best_feat = None

                for det_id in det_ids:
                    if det_id not in det_lookup:
                        continue
                    feat, img_name = det_lookup[det_id]
                    observations.append({
                        "source_image": img_name,
                        "bbox": feat["properties"]["bbox"],
                        "det_id": det_id,
                    })
                    seen_images.add(img_name)
                    conf = feat["properties"].get("confidence", 0)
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
                        "view_images": sorted(seen_images, key=_numeric_key),
                        "detection_ids": det_ids,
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
            dedup_r = CLASS_CONFIG.get(cls, {}).get("dedup_radius", 4.0)
            before = len(cls_features)
            if len(cls_features) > 1:
                cls_features = _spatial_dedup(cls_features, dedup_r)

            cumulative_features.extend(cls_features)
            print(f"    {cls:20s} {len(cls_features):4d} triangulated "
                  f"(skip: {skipped_small} few views, {skipped_fail} failed"
                  f"{f', dedup {before}→{len(cls_features)}' if len(cls_features) < before else ''})")

        tri_time = time.time() - t_total

        # ── Ensure raw features have _raw suffix ──────────────────────
        for feat in det_features:
            cls = feat["properties"]["class"]
            if not cls.endswith("_raw"):
                feat["properties"]["class"] = cls + "_raw"

        # ── Output (classic) ──────────────────────────────────────────
        output_path = Path(args.output) if args.output else Path(f"tri_{input_path.stem}.geojson")
        if not output_path.is_absolute():
            geojson_dir = Path(cfg.paths.output_geojson_dir)
            output_path = geojson_dir / output_path

        all_features = det_features + cumulative_features
        layers = ["detections"] + (["triangulated"] if cumulative_features else [])

        _save_geojson(output_path, all_features, {
            "run": run_name,
            "source": "gTri",
            "status": "complete",
            "pipeline": "geometric_triangulation",
            "input": str(input_path),
            "classes": classes,
            "layers": layers,
            "n_detections": len(det_features),
            "n_triangulated": len(cumulative_features),
            "total_features": len(all_features),
            "min_views": args.min_views,
            "created": datetime.now(timezone.utc).isoformat(),
        })

        # ── Summary (classic) ────────────────────────────────────────
        print(f"\n{'='*60}")
        print(f"  gTri complete in {tri_time:.1f}s")
        print(f"  Output: {output_path}")
        print(f"  {len(det_features):4d} raw detections")
        print(f"  {len(cumulative_features):4d} triangulated features")
        for cls in classes:
            n_raw = sum(1 for f in det_features
                        if f["properties"]["class"].removesuffix("_raw") == cls)
            n_tri = sum(1 for f in cumulative_features
                        if f["properties"]["class"] == cls)
            if n_tri:
                errs = [f["properties"]["triangulation_error_m"]
                        for f in cumulative_features if f["properties"]["class"] == cls]
                print(f"    {cls:20s} {n_raw:4d} det → {n_tri:4d} tri  "
                      f"(err: mean={np.mean(errs):.2f}m, med={np.median(errs):.2f}m)")
            else:
                print(f"    {cls:20s} {n_raw:4d} det → 0 tri")
        print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="gTri — Standalone geometric triangulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--run", required=True,
                        help="Run name (for camera locations + config)")
    parser.add_argument("--input", required=True,
                        help="Input GeoJSON with raw detections")
    parser.add_argument("--classes", default=None,
                        help="Comma-separated classes to triangulate (default: all found)")
    parser.add_argument("--min-views", type=int, default=2,
                        help="Min views for triangulation (default: 2)")
    parser.add_argument("--output", default=None,
                        help="Output GeoJSON path")
    parser.add_argument("--enrich", action="store_true",
                        help="Annotate raw features with cluster quality info, skip triangulated output")
    parser.add_argument("--config", default=None,
                        help="Path to nw_config.ini")
    args = parser.parse_args()
    run_triangulation(args)


if __name__ == "__main__":
    main()
