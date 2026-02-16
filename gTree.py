#!/usr/bin/env python3
"""gTree.py — Detection + LiDAR ray-casting positioning.

SAM3 detection + azimuth tracking (like gTrack --no-vlm) replaces
triangulation with LiDAR ray-casting. Each tracked object produces multiple
observations with azimuths from different cameras. Each observation generates
a LiDAR ray. The best ray hit gives the object position.

Supports any class in gDetect CLASS_CONFIG (tree, lamp_post, etc.).

Pipeline:
  Stage 1: SAM3 Detection + Azimuth Tracking (no-VLM)
  Stage 2: Load LiDAR -> GPU
  Stage 3: Ray-LiDAR Positioning (via refine_raw_features_gpu)
  Stage 4: Quality Filter + Dedup + Output

Usage:
    python scripts/build/gTree.py \\
        --run Run08 --start 53 --count 61 --tiles 3 \\
        --classes tree \\
        --checkpoint /workspace/yoyo_sam/hf_cache/.../sam3.pt \\
        --output /tmp/tree_lidar.geojson
"""
from __future__ import annotations

import argparse
import math
import sys
import time
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

sys.path.insert(0, str(Path(__file__).resolve().parent / "dep"))
from nw_config import load_config

from gDetect import (
    SAM3Detector,
    detect_image,
    CLASS_CONFIG as DETECT_CLASS_CONFIG,
    load_locations,
    find_run_dir,
    _numeric_key,
    _save_geojson,
    _prefetch_image,
)

from gLidarMaster import (
    GPUSpatialGrid,
    load_laz_to_gpu,
    find_laz_file,
    load_camera_poses,
    refine_raw_features_gpu,
    quality_filter,
    deduplicate,
    CLASS_CONFIG as LIDAR_CLASS_CONFIG,
    compute_building_mask,
    _convert_roads_to_utm,
    _convert_buildings_to_utm,
    load_gg_geojson,
    CRS_WGS84,
    CRS_UTM32N,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

AZ_PREDICT_TOL = 15.0    # degrees — azimuth matching tolerance
ACTIVE_WINDOW = 8         # only match tracks seen in last N images
CAM_H = 2.5               # intrinsic camera height above road (m)
CONSENSUS_RADIUS_DEFAULT = 3.0  # metres — multi-ray consensus grouping (fallback)


# ═══════════════════════════════════════════════════════════════════════════════
# Azimuth with full pose correction (from gTrack — standalone copy)
# ═══════════════════════════════════════════════════════════════════════════════

def _corrected_azimuth(
    cx: float, cy: float,
    img_w: int, img_h: int,
    heading: float, pitch: float, roll: float,
) -> float:
    """Azimuth from equirectangular pixel corrected for pitch and roll."""
    theta = (cx / img_w * 2.0 * math.pi) - math.pi
    phi = (0.5 - cy / img_h) * math.pi

    e = math.cos(phi) * math.sin(theta)
    n = math.cos(phi) * math.cos(theta)
    u = math.sin(phi)

    r = math.radians(roll)
    cr, sr = math.cos(r), math.sin(r)
    e1 = cr * e + sr * u
    n1 = n
    u1 = -sr * e + cr * u

    p = math.radians(pitch)
    cp, sp = math.cos(p), math.sin(p)
    e2 = e1
    n2 = cp * n1 - sp * u1

    az = math.degrees(math.atan2(e2, n2)) + heading
    return round(az % 360.0, 1)


def _observation_corrected_azimuth(
    feat: dict, loc: dict, img_w: int, img_h: int,
    use_bottom: bool = False,
) -> float:
    """Compute pitch/roll-corrected azimuth for a detection feature.

    When a polygon (segmentation contour) is available and use_bottom=True,
    uses the bottom of the polygon to target the trunk base — both cx and cy
    come from the lowest contour points.  This is more precise than bbox
    because the polygon follows the actual mask shape (trunk vs canopy).

    Fallback: recovers mask-based pixel X from the stored azimuth formula,
    uses bbox bottom for Y.
    """
    heading = loc["heading"]
    pitch = loc.get("pitch", 0.0)
    roll = loc.get("roll", 0.0)

    polygon = feat["properties"].get("polygon")

    if polygon and use_bottom and len(polygon) >= 3:
        # Use the bottom of the segmentation polygon (trunk base).
        # Bottom = highest Y values in image coordinates.
        max_y = max(pt[1] for pt in polygon)
        # Collect points near the bottom (within 2% of image height)
        threshold = max_y - img_h * 0.02
        bottom_pts = [pt for pt in polygon if pt[1] >= threshold]
        cx = float(np.median([pt[0] for pt in bottom_pts]))
        cy = float(max_y)
    else:
        # Fallback: recover cx from stored azimuth, cy from bbox
        stored_az = feat["properties"]["azimuth"]
        cx = img_w * (1.0 - ((stored_az - heading) % 360.0) / 360.0)
        bbox = feat["properties"]["bbox"]
        cy = bbox[3] if use_bottom else (bbox[1] + bbox[3]) / 2.0

    return _corrected_azimuth(cx, cy, img_w, img_h, heading, pitch, roll)


# ═══════════════════════════════════════════════════════════════════════════════
# Tracking helpers (adapted from gTrack for no-VLM tree-only tracking)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Track:
    track_id: str
    obj_class: str
    observations: list[dict] = field(default_factory=list)
    last_image_index: int = 0
    last_azimuth: float = 0.0


def _circular_diff_deg(a: float, b: float) -> float:
    """Absolute angular difference in degrees, handles wraparound."""
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def _predict_azimuth_from_track(
    track: Track,
    cam_x: float, cam_y: float,
    img_h: int,
    wgs_to_utm,
    locations: dict,
) -> float | None:
    """Predict what azimuth a track's object would have from a new camera."""
    if not track.observations:
        return None

    last_obs = track.observations[-1]
    last_loc = locations.get(last_obs["source_image"])
    if last_loc is None:
        return None

    last_cam_x, last_cam_y = wgs_to_utm.transform(
        last_loc["lon"], last_loc["lat"]
    )
    last_az_rad = math.radians(track.last_azimuth)

    bbox = last_obs["bbox"]
    v_base = bbox[3]
    last_pitch = last_loc.get("pitch", 0.0)
    d_est = 15.0
    if v_base > img_h * 0.5:
        el = (v_base / img_h - 0.5) * math.pi + math.radians(last_pitch)
        if el > 0.05:
            d_est = CAM_H / math.tan(el)
            d_est = max(3.0, min(d_est, 50.0))

    obj_x = last_cam_x + d_est * math.sin(last_az_rad)
    obj_y = last_cam_y + d_est * math.cos(last_az_rad)

    dx = obj_x - cam_x
    dy = obj_y - cam_y
    bearing_rad = math.atan2(dx, dy)
    return math.degrees(bearing_rad) % 360.0


def find_candidate_tracks(
    tracks: list[Track],
    det_azimuth: float,
    image_index: int,
    cam_x: float, cam_y: float,
    img_h: int,
    wgs_to_utm,
    locations: dict,
    az_tol: float,
    window: int,
) -> list[tuple[Track, float]]:
    """Find tracks that could match a new detection by azimuth prediction."""
    candidates = []
    for trk in tracks:
        # Same-image filter
        if trk.last_image_index == image_index:
            continue
        # Active window filter
        if image_index - trk.last_image_index > window:
            continue

        pred_az = _predict_azimuth_from_track(
            trk, cam_x, cam_y, img_h, wgs_to_utm, locations,
        )
        if pred_az is None:
            continue

        diff = _circular_diff_deg(pred_az, det_azimuth)
        if diff <= az_tol:
            candidates.append((trk, pred_az))

    return candidates


def _make_observation(feat: dict, loc: dict,
                      img_w: int, img_h: int,
                      use_bottom: bool = True) -> dict:
    """Extract observation dict from a detection feature."""
    props = feat["properties"]
    corrected_az = _observation_corrected_azimuth(
        feat, loc, img_w, img_h, use_bottom=use_bottom,
    )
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
    feat: dict,
    loc: dict,
    img_w: int, img_h: int,
    image_index: int,
    azimuth: float,
    cls: str = "tree",
    use_bottom: bool = True,
) -> Track:
    """Create a new track and append to tracks list."""
    counter[cls] = counter.get(cls, 0) + 1
    track_id = f"{cls}_{counter[cls]:04d}"

    obs = _make_observation(feat, loc, img_w, img_h, use_bottom=use_bottom)

    trk = Track(
        track_id=track_id,
        obj_class=cls,
        observations=[obs],
        last_image_index=image_index,
        last_azimuth=azimuth,
    )
    tracks.append(trk)
    return trk


# ═══════════════════════════════════════════════════════════════════════════════
# Progress display
# ═══════════════════════════════════════════════════════════════════════════════

def _fmt_time(seconds: float) -> str:
    s = int(seconds)
    if s >= 3600:
        return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"
    return f"{s // 60}:{s % 60:02d}"


def _progress_bar(current: int, total: int, t_start: float,
                  n_tracks: int, width: int = 30) -> str:
    frac = current / total if total else 0
    filled = int(width * frac)
    bar = "\u2588" * filled + "\u2591" * (width - filled)
    elapsed = time.time() - t_start
    if current > 0:
        eta = elapsed / current * (total - current)
        eta_str = _fmt_time(eta)
    else:
        eta_str = "\u2014"
    return (f"\r  [{bar}] {current}/{total} "
            f"({frac*100:4.1f}%)  {n_tracks} tracks  "
            f"elapsed {_fmt_time(elapsed)}  ETA {eta_str}  ")


# ═══════════════════════════════════════════════════════════════════════════════
# Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def run_pipeline(args):
    cfg = load_config(args.config)
    t_total = time.time()

    cls = args.classes
    if cls not in DETECT_CLASS_CONFIG:
        print(f"ERROR: {cls} class not found in gDetect CLASS_CONFIG")
        sys.exit(1)
    if cls not in LIDAR_CLASS_CONFIG:
        print(f"ERROR: {cls} class not found in gLidarMaster CLASS_CONFIG")
        sys.exit(1)

    run_dir = find_run_dir(args.run, cfg)
    run_name = run_dir.name
    images_dir = run_dir / cfg.panoramic.subfolder_images

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build prompts
    det_cfg = DETECT_CLASS_CONFIG[cls]
    ms = det_cfg.get("min_score", 0.08)
    if args.prompt:
        prompts = [{"class": cls, "prompt": pt, "min_score": ms}
                   for pt in args.prompt]
    else:
        prompts = [{"class": cls, "prompt": p, "min_score": ms}
                   for p in det_cfg["prompts"]]

    crop_top = (args.crop_top if args.crop_top is not None
                else det_cfg["crop_top"])
    crop_bottom = (args.crop_bottom if args.crop_bottom is not None
                   else det_cfg["crop_bottom"])

    img_w = cfg.panoramic.image_width
    img_h = cfg.panoramic.image_height

    # UTM transformers
    import pyproj
    crs_epsg = cfg.lidar.crs_epsg
    wgs_to_utm = pyproj.Transformer.from_crs(
        "EPSG:4326", f"EPSG:{crs_epsg}", always_xy=True,
    )
    utm_to_wgs = pyproj.Transformer.from_crs(
        f"EPSG:{crs_epsg}", "EPSG:4326", always_xy=True,
    )

    az_tol = args.az_tol
    window = args.window
    min_views = args.min_views
    max_obs = args.max_obs
    use_bottom = det_cfg.get("az_bottom", False)

    print(f"\n{'='*60}")
    print(f"  gTree \u2014 {args.run} \u2014 {cls}")
    print(f"  Prompts: {len(prompts)}")
    print(f"  Tiles: {args.tiles}  Crop: top={crop_top:.2f} bottom={crop_bottom:.2f}")
    print(f"  Window: {window}  AZ tol: {az_tol}\u00b0  Min views: {min_views}  Max obs: {max_obs}")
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

    valid_images = [(p, locations[p.name])
                    for p in image_files if p.name in locations]
    n_total = len(valid_images)
    if not valid_images:
        print(f"ERROR: no valid images in {images_dir}")
        sys.exit(1)
    print(f"  {n_total} images to process\n")

    # ── Stage 1: SAM3 Detection + Azimuth Tracking ────────────────────────
    print(f"[Stage 1] SAM3 Detection + Azimuth Tracking ({cls}, no-VLM)")
    detector = SAM3Detector(checkpoint=args.checkpoint,
                            use_bf16=not args.no_bf16)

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

    tracks: list[Track] = []
    track_counter: dict[str, int] = {}
    t0 = time.time()

    for idx, (img_path, loc) in enumerate(valid_images):
        # Wait for prefetched image
        preloaded = None
        while preloaded is None:
            with prefetch_lock:
                if prefetch_buf and prefetch_buf[0][0] == img_path:
                    _, preloaded = prefetch_buf.popleft()
            if preloaded is None:
                time.sleep(0.005)

        # SAM3 detection
        per_class = detect_image(
            detector, img_path, loc, [cls], prompts,
            crop_top, crop_bottom, n_tiles=args.tiles,
            preloaded_image=preloaded, tile_size=args.tile_size,
        )
        del preloaded

        # Camera UTM position
        cam_x, cam_y = wgs_to_utm.transform(loc["lon"], loc["lat"])

        dets = per_class.get(cls, [])
        if not dets:
            print(_progress_bar(idx + 1, n_total, t0, len(tracks)),
                  end="", flush=True)
            continue

        for feat in dets:
            det_az = _observation_corrected_azimuth(
                feat, loc, img_w, img_h, use_bottom=use_bottom,
            )

            candidates = find_candidate_tracks(
                tracks, det_az, idx,
                cam_x, cam_y, img_h,
                wgs_to_utm, locations, az_tol, window,
            )

            if candidates:
                # No-VLM: pick closest candidate by azimuth
                best_trk, _best_pred = min(
                    candidates,
                    key=lambda c: _circular_diff_deg(c[1], det_az),
                )
                obs = _make_observation(feat, loc, img_w, img_h, use_bottom=use_bottom)
                best_trk.observations.append(obs)
                best_trk.last_image_index = idx
                best_trk.last_azimuth = det_az
            else:
                _create_track(
                    tracks, track_counter, feat, loc,
                    img_w, img_h, idx, det_az,
                    cls=cls, use_bottom=use_bottom,
                )

        print(_progress_bar(idx + 1, n_total, t0, len(tracks)),
              end="", flush=True)

    print()  # newline after progress bar

    # Free SAM3 GPU memory
    del detector
    torch.cuda.empty_cache()

    det_time = time.time() - t0
    n_multi = sum(1 for t in tracks if len(t.observations) >= 2)
    print(f"\n  Stage 1 done: {len(tracks)} tracks "
          f"({n_multi} with 2+ views) in {det_time:.1f}s")

    # Eligible tracks (>= min_views)
    eligible = [t for t in tracks if len(t.observations) >= min_views]
    print(f"  {len(eligible)} tracks with \u2265{min_views} views")

    if not eligible:
        print("  No eligible tracks \u2014 saving empty output")
        _save_geojson(output_path, [], {
            "source": "gTree", "run": run_name, "n_tracks": 0,
            "created": datetime.now(timezone.utc).isoformat(),
        })
        return

    # ── Stage 2: Load LiDAR -> GPU ────────────────────────────────────────
    print(f"\n[Stage 2] Loading LiDAR \u2192 GPU")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda"
             else ""))

    laz_dir = Path(cfg.lidar.laz_dir)
    laz_path = find_laz_file(laz_dir, run_name)
    x_t, y_t, z_t, i_t = load_laz_to_gpu(laz_path, device)

    print(f"  Building GPU spatial grid (cell=3.0m)...")
    t0 = time.time()
    grid = GPUSpatialGrid(x_t, y_t, z_t, i_t, 3.0)
    del x_t, y_t, z_t, i_t
    torch.cuda.empty_cache()
    print(f"  Grid: {grid.nx}x{grid.ny} cells in {time.time() - t0:.2f}s")

    # Camera poses (UTM coords for ray origin)
    print("  Loading camera poses...")
    camera_poses = load_camera_poses(run_dir)

    # Building/road context from gg.geojson
    gg_path = Path(args.gg) if args.gg else (
        Path(cfg.paths.output_geojson_dir) / "gg.geojson"
    )

    building_mask = None
    road_lines_utm = []
    building_polys_utm = []

    from pyproj import Transformer
    wgs_to_utm_p = Transformer.from_crs(CRS_WGS84, CRS_UTM32N, always_xy=True)

    if gg_path.exists():
        print(f"  Loading {gg_path.name} for spatial context...")
        gg_data = load_gg_geojson(gg_path)
        road_feats = [f for f in gg_data["features"]
                      if f["properties"].get("class") == "osm_road"]
        building_feats = [f for f in gg_data["features"]
                          if f["properties"].get("class")
                          in ("osm_building", "osm_3d")]
        road_lines_utm = _convert_roads_to_utm(road_feats, wgs_to_utm_p)
        building_polys_utm = _convert_buildings_to_utm(
            building_feats, wgs_to_utm_p,
        )
        print(f"  Roads: {len(road_lines_utm)}, "
              f"Buildings: {len(building_polys_utm)}")

        if building_polys_utm:
            print("  Computing building mask...")
            building_mask = compute_building_mask(grid, building_polys_utm)
    else:
        print(f"  WARNING: {gg_path} not found \u2014 no road/building context")

    # ── Stage 3: Ray-LiDAR Positioning ───────────────────────────────────
    print(f"\n[Stage 3] Ray-LiDAR Positioning ({len(eligible)} tracks)")

    lidar_ccfg = LIDAR_CLASS_CONFIG[cls]

    # Build observation-features for all eligible tracks.
    # Each observation becomes a fake GeoJSON feature that
    # refine_raw_features_gpu() can process as a ray.
    obs_features = []
    for ti, trk in enumerate(eligible):
        best_obs = sorted(
            trk.observations,
            key=lambda o: o.get("confidence", 0),
            reverse=True,
        )[:max_obs]

        for obs in best_obs:
            feat = {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [obs["camera_lon"], obs["camera_lat"]],
                },
                "properties": {
                    "source_image": obs["source_image"],
                    "azimuth": obs["azimuth"],
                    "bbox": obs["bbox"],
                    "_track_idx": ti,
                },
            }
            obs_features.append(feat)

    print(f"  {len(obs_features)} observation-rays "
          f"from {len(eligible)} tracks")

    # Call refine_raw_features_gpu — reuses the full ray-LiDAR pipeline
    # (ground hints, distance windows, two-pass pole search, building mask,
    # centroid refinement) without duplicating any code.
    t0 = time.time()
    refined_obs = refine_raw_features_gpu(
        obs_features, cls, lidar_ccfg, grid, camera_poses, device,
        building_mask=building_mask,
    )
    print(f"  Ray-LiDAR: {len(obs_features)} rays \u2192 "
          f"{len(refined_obs)} hits in {time.time() - t0:.1f}s")

    # Group refined features by track index
    track_hits: dict[int, list[dict]] = defaultdict(list)
    for rf in refined_obs:
        ti = rf["properties"]["_track_idx"]
        track_hits[ti].append(rf)

    # Multi-ray consensus: for each track, select best position
    consensus_radius = lidar_ccfg.get("cluster_radius", CONSENSUS_RADIUS_DEFAULT)
    features = []
    n_multi_hit = 0
    n_single_hit = 0
    n_no_hit = 0

    for ti, trk in enumerate(eligible):
        hits = track_hits.get(ti, [])
        if not hits:
            n_no_hit += 1
            continue

        if len(hits) == 1:
            best = hits[0]
            n_single_hit += 1
        else:
            # Score each hit by LiDAR evidence (points * height)
            scored = []
            for h in hits:
                p = h["properties"]
                score = p.get("lidar_n_points", 0) * max(
                    p.get("height_m", 0), 0.1,
                )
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
                avg_x = float(np.mean(
                    [h["properties"]["utm_x"] for h in nearby]))
                avg_y = float(np.mean(
                    [h["properties"]["utm_y"] for h in nearby]))
                best = best_hit
                best["properties"]["utm_x"] = round(avg_x, 2)
                best["properties"]["utm_y"] = round(avg_y, 2)
                lon, lat = utm_to_wgs.transform(avg_x, avg_y)
                best["geometry"]["coordinates"] = [
                    round(lon, 6), round(lat, 6),
                ]
                best["properties"]["n_rays_consensus"] = len(nearby)
                n_multi_hit += 1
            else:
                best = best_hit
                n_single_hit += 1

        # Enrich with track metadata
        p = best["properties"]
        p["id"] = trk.track_id
        p["class"] = f"{cls}_lidar"
        p["source"] = "gTree"
        p["n_views"] = len(trk.observations)
        p["n_observations"] = len(trk.observations)
        p.pop("_track_idx", None)

        # Best observation for representative metadata
        best_obs = max(
            trk.observations, key=lambda o: o.get("confidence", 0),
        )
        p["confidence"] = best_obs.get("confidence", 0)
        p["source_image"] = best_obs["source_image"]
        if "bbox" not in p:
            p["bbox"] = best_obs["bbox"]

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

        features.append(best)

    print(f"  Positioned: {len(features)} {cls} "
          f"({n_multi_hit} multi-ray, {n_single_hit} single-ray, "
          f"{n_no_hit} no-hit)")

    # Free GPU
    del grid
    torch.cuda.empty_cache()

    # ── Stage 4: Quality Filter + Dedup + Output ─────────────────────────
    print(f"\n[Stage 4] Quality Filter + Dedup")

    if not args.no_filter:
        features = quality_filter(
            features, lidar_ccfg, road_lines_utm, building_polys_utm,
        )

    if not args.no_dedup:
        features = deduplicate(features, lidar_ccfg["dedup_radius"])

    # Renumber IDs
    cls_lidar = f"{cls}_lidar"
    cls_multi = f"{cls}_multi_ray"
    for i, feat in enumerate(features):
        feat["properties"]["id"] = f"{cls_lidar}_{i:04d}"

    # Build two-class output: {cls}_lidar (all) + {cls}_multi_ray (consensus)
    import copy
    multi_features = []
    for f in features:
        if f["properties"].get("n_rays_consensus", 0) >= 2:
            mf = copy.deepcopy(f)
            mf["properties"]["class"] = cls_multi
            mf["properties"]["id"] = mf["properties"]["id"].replace(
                cls_lidar, cls_multi,
            )
            multi_features.append(mf)

    all_output = features + multi_features

    # Save output
    metadata = {
        "run": run_name,
        "class": cls,
        "source": "gTree",
        "pipeline": "sam3_detection + azimuth_tracking + ray_lidar",
        "n_images": n_total,
        "n_tracks": len(tracks),
        "n_eligible": len(eligible),
        f"n_{cls_lidar}": len(features),
        f"n_{cls_multi}": len(multi_features),
        "total_features": len(all_output),
        "min_views": min_views,
        "max_obs": max_obs,
        "az_tol": az_tol,
        "window": window,
        "created": datetime.now(timezone.utc).isoformat(),
    }
    _save_geojson(output_path, all_output, metadata)

    elapsed = time.time() - t_total
    print(f"\n{'='*60}")
    print(f"  gTree complete in {_fmt_time(elapsed)}")
    print(f"  Output: {output_path}")
    print(f"  {cls_lidar}:     {len(features)} (all)")
    print(f"  {cls_multi}: {len(multi_features)} (multi-ray consensus)")
    if features:
        heights = [f["properties"]["height_m"] for f in features]
        views = [f["properties"]["n_views"] for f in features]
        print(f"  Height: mean={np.mean(heights):.1f}m, "
              f"range=[{np.min(heights):.1f}, {np.max(heights):.1f}]m")
        print(f"  Views: mean={np.mean(views):.1f}, max={max(views)}")
    print(f"{'='*60}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="gTree \u2014 Detection + LiDAR ray-casting positioning",
    )
    parser.add_argument("--run", required=True,
                        help="Run name (e.g. Run08)")
    parser.add_argument("--classes", default="tree",
                        help="Object class (default: tree)")
    parser.add_argument("--start", type=int, default=0,
                        help="Start image index")
    parser.add_argument("--count", type=int, default=0,
                        help="Number of images (0=all)")
    parser.add_argument("--output", required=True,
                        help="Output geojson path")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to SAM3 checkpoint")
    parser.add_argument("--tiles", type=int, default=3,
                        help="Number of vertical tiles (default: 3)")
    parser.add_argument("--tile-size", type=int, default=None,
                        help="2D tile size in pixels (overrides --tiles)")
    parser.add_argument("--crop-top", type=float, default=None)
    parser.add_argument("--crop-bottom", type=float, default=None)
    parser.add_argument("--no-bf16", action="store_true",
                        help="Disable BF16 (use FP32)")
    # Tracking parameters
    parser.add_argument("--window", type=int, default=ACTIVE_WINDOW,
                        help=f"Active track window (default: {ACTIVE_WINDOW})")
    parser.add_argument("--az-tol", type=float, default=AZ_PREDICT_TOL,
                        help=f"Azimuth tolerance degrees (default: {AZ_PREDICT_TOL})")
    parser.add_argument("--min-views", type=int, default=2,
                        help="Min views per track (default: 2)")
    parser.add_argument("--max-obs", type=int, default=4,
                        help="Max observations for ray-LiDAR (default: 4)")
    parser.add_argument("--prompt", default=None, nargs="+",
                        help="Override SAM3 prompts")
    # Filter / dedup
    parser.add_argument("--no-filter", action="store_true",
                        help="Skip quality filter")
    parser.add_argument("--no-dedup", action="store_true",
                        help="Skip spatial dedup")
    parser.add_argument("--gg", default=None,
                        help="Path to gg.geojson for road/building context")
    parser.add_argument("--config", default=None,
                        help="Path to nw_config.ini")
    args = parser.parse_args()

    run_pipeline(args)


if __name__ == "__main__":
    main()
