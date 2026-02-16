#!/usr/bin/env python3
"""gLidarMaster.py — GPU-accelerated LiDAR refinement for urban infrastructure.

Processes all triangulated detections (_tri.geojson) and road geometries (gg.geojson)
through GPU LiDAR refinement. Outputs centimetric-precision layers into gg.geojson.

Supported classes:
  Point objects (from _tri.geojson):
    road_sign, lamp_post, tree, manhole, road_crack, trash_bin,
    driveway, traffic_light, dehors
  Road infrastructure (from gg.geojson osm_road):
    road — 3D profile, elevation, width, slope via cross-section analysis

GPU pipeline:
  1. Load entire LAZ point cloud → GPU tensors
  2. Build GPU spatial hash grid for fast radius queries
  3. Point objects: radius query → ground estimation → pole-zone filter →
     iterative centroid clustering → height computation
  4. Roads: densified centerline sampling → GPU ground Z → cross-section
     width via vectorized binning with z_std edge detection
  5. Quality filters + spatial deduplication (CPU, small arrays)
  6. Merge into gg.geojson

Usage:
    python scripts/build/gLidarMaster.py --run Run08
    python scripts/build/gLidarMaster.py --run Run08 --class road
    python scripts/build/gLidarMaster.py --run Run08 --class lamp_post
    python scripts/build/gLidarMaster.py --run Run08 --class road_sign
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from pyproj import Transformer
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent / "dep"))
from nw_config import load_config

log = logging.getLogger("gLidarMaster")

# ── Constants ────────────────────────────────────────────────────────────────

# Per-class configuration
CLASS_CONFIG = {
    "road_sign": {
        "class_out": "road_sign_lidar",
        "search_radius": 3.0,
        "min_lidar_pts": 5,
        "pole_z_min": 0.5,       # metres above ground — pole starts
        "pole_z_max": 6.0,       # metres above ground — sign top max
        "cluster_radius": 0.5,   # metres — tight XY cluster
        "max_tri_error": 6.0,
        "max_dist_road": 15.0,
        "dedup_radius": 4.0,
        "height_min": 1.0,       # quality filter — min sign height
        "height_max": 7.0,       # quality filter — max sign height
    },
    "lamp_post": {
        "class_out": "lamp_post_lidar",
        "search_radius": 12.0,   # wide — compensate for azimuth/bbox noise (~10° std)
        "min_lidar_pts": 8,      # more points expected (taller pole)
        "pole_z_min": 0.3,       # metres above ground — base of pole
        "pole_z_max": 12.0,      # metres above ground — lamp tops can be 10m+
        "cluster_radius": 0.6,   # slightly wider — thicker poles
        "max_tri_error": 12.0,   # more tolerant for azimuth error
        "max_dist_road": 15.0,
        "dedup_radius": 15.0,    # lamp posts are 25-30m apart
        "height_min": 7.0,       # quality filter — real lamps are 8-12m
        "height_max": 14.0,      # quality filter — max lamp height
    },
    "tree": {
        "class_out": "tree_lidar",
        "search_radius": 6.0,    # wide — canopy spread
        "min_lidar_pts": 15,     # trees produce many returns (leaves/branches)
        "pole_z_min": 1.0,       # metres above ground — trunk starts
        "pole_z_max": 30.0,      # metres — tall trees
        "cluster_radius": 3.0,   # canopy radius — much wider than poles
        "max_tri_error": 15.0,   # trees are large, tolerate more tri error
        "max_dist_road": 30.0,   # trees can be further from road
        "dedup_radius": 4.0,     # min spacing between trees
        "height_min": 2.5,       # quality filter — min tree height
        "height_max": 35.0,      # quality filter — max tree height
    },
    "manhole": {
        "class_out": "manhole_lidar",
        "search_radius": 2.0,    # tight — manholes are small ground objects
        "min_lidar_pts": 10,     # need good ground coverage
        "pole_z_min": -0.3,      # metres — manhole can be slightly below road surface
        "pole_z_max": 0.5,       # metres — ground level, no vertical extent
        "cluster_radius": 0.4,   # tight — manhole diameter ~0.6m
        "max_tri_error": 5.0,    # strict — manholes should triangulate well
        "max_dist_road": 8.0,    # manholes are ON or very near roads
        "dedup_radius": 5.0,     # min spacing (5m — ray-lidar positional spread)
        "height_min": -0.5,      # quality filter — ground level (allow slight dip)
        "height_max": 0.8,       # quality filter — not above ground
    },
    "road_crack": {
        "class_out": "road_crack_lidar",
        "search_radius": 2.0,    # tight — cracks are on road surface
        "min_lidar_pts": 8,      # need ground coverage
        "pole_z_min": -0.3,      # metres — surface level
        "pole_z_max": 0.3,       # metres — no vertical extent
        "cluster_radius": 0.5,   # crack extent
        "max_tri_error": 5.0,
        "max_dist_road": 6.0,    # cracks are ON the road
        "dedup_radius": 2.0,     # 2m — balance dedup vs consecutive cracks
        "height_min": -0.5,      # ground level
        "height_max": 0.6,       # ground level
    },
    "trash_bin": {
        "class_out": "trash_bin_lidar",
        "search_radius": 3.0,    # small vertical object on sidewalk
        "min_lidar_pts": 5,
        "pole_z_min": 0.2,       # metres — above ground
        "pole_z_max": 2.0,       # metres — bins are ~1m tall
        "cluster_radius": 0.5,   # tight — bin diameter ~0.5m
        "max_tri_error": 6.0,
        "max_dist_road": 12.0,   # on sidewalk, near road
        "dedup_radius": 4.0,
        "height_min": 0.3,       # quality filter — min bin height
        "height_max": 2.5,       # quality filter — max bin height
    },
    "driveway": {
        "class_out": "driveway_lidar",
        "search_radius": 3.0,    # driveways are ground-level surface features
        "min_lidar_pts": 10,
        "pole_z_min": -0.3,      # ground level
        "pole_z_max": 0.5,       # slight ramp / threshold
        "cluster_radius": 1.5,   # wider — driveway entrance area
        "max_tri_error": 8.0,
        "max_dist_road": 10.0,   # adjacent to road
        "dedup_radius": 4.0,
        "height_min": -0.5,
        "height_max": 1.0,
    },
    "traffic_light": {
        "class_out": "traffic_light_lidar",
        "search_radius": 4.0,    # tall vertical structure like lamp_post
        "min_lidar_pts": 5,
        "pole_z_min": 0.3,
        "pole_z_max": 8.0,       # traffic lights 3–6m tall
        "cluster_radius": 0.6,
        "max_tri_error": 8.0,
        "max_dist_road": 10.0,
        "dedup_radius": 3.0,
        "height_min": 2.0,
        "height_max": 9.0,
    },
    "dehors": {
        "class_out": "dehors_lidar",
        "search_radius": 4.0,    # outdoor seating area — wider footprint
        "min_lidar_pts": 10,
        "pole_z_min": 0.2,       # tables/chairs above ground
        "pole_z_max": 3.0,       # umbrellas / awnings
        "cluster_radius": 2.0,   # wide — seating area
        "max_tri_error": 10.0,
        "max_dist_road": 15.0,
        "dedup_radius": 3.0,
        "height_min": 0.3,
        "height_max": 4.0,
    },
    "house_door": {
        "class_out": "house_door_lidar",
        "search_radius": 3.0,
        "min_lidar_pts": 5,
        "pole_z_min": 0.0,       # ground level — door base
        "pole_z_max": 3.5,       # door top ~2.5m + some margin
        "cluster_radius": 1.0,
        "max_tri_error": 8.0,
        "max_dist_road": 15.0,
        "dedup_radius": 4.0,
        "height_min": 1.5,       # doors are ~2m tall
        "height_max": 4.0,
    },
    "number_plate": {
        "class_out": "number_plate_lidar",
        "search_radius": 3.0,
        "min_lidar_pts": 3,      # small object, few points
        "pole_z_min": 1.0,       # typically mounted 2-4m high
        "pole_z_max": 5.0,
        "cluster_radius": 0.5,
        "max_tri_error": 6.0,
        "max_dist_road": 15.0,
        "dedup_radius": 4.0,
        "height_min": 1.0,
        "height_max": 6.0,
    },
}

# Auto-generate _raw variants: same LiDAR params, output class = *_raw_lidar
# Raw detections (from gDetect) have camera-position geometry instead of
# triangulated position, so we relax max_tri_error and skip displacement filter.
_RAW_OVERRIDES = {
    "max_tri_error": 999.0,     # raw features have no triangulation error
}
for _cls, _cfg in list(CLASS_CONFIG.items()):
    _raw = dict(_cfg)
    _raw["class_out"] = _cls + "_raw_lidar"
    _raw.update(_RAW_OVERRIDES)
    CLASS_CONFIG[_cls + "_raw"] = _raw
del _cls, _cfg, _raw  # cleanup module namespace

GROUND_PERCENTILE = 5           # percentile for ground level estimation
N_REFINE_ITERS = 3              # centroid refinement iterations

# Road LiDAR refinement
ROAD_SAMPLE_SPACING = 1.0       # metres — densify road vertices every Xm
ROAD_QUERY_RADIUS = 4.0         # metres — LiDAR search radius per Z sampling
ROAD_GROUND_BAND = 0.5          # metres above min z — ground surface band
ROAD_MIN_PTS_PER_SAMPLE = 5     # min LiDAR points per Z sample
ROAD_CLASS_OUT = "road_lidar"

# Road cross-section width measurement (binning with z_std edge detection)
ROAD_CROSS_BIN_SIZE = 0.5       # metres — perpendicular bin width
ROAD_CROSS_MAX_HALF = 15.0      # metres — max half-width to search
ROAD_CROSS_MAX_Z_STD = 0.15     # max z_std for flat road surface bins
ROAD_CROSS_Z_TOL = 0.20         # metres — z tolerance for curb detection (Italian curbs ~12-15cm)
ROAD_CROSS_STRIP = 2.0          # metres — strip half-width along tangent direction
ROAD_CROSS_MIN_PTS = 20         # min total points in cross-section query
ROAD_CROSS_MIN_BIN_PTS = 2      # min points per bin for valid statistics

# Per-highway-type max road width caps (metres) — prevents sidewalks/courtyards inflating width
MAX_WIDTH_BY_HIGHWAY = {
    "motorway": 30.0, "trunk": 25.0, "primary": 16.0, "secondary": 14.0,
    "tertiary": 12.0, "unclassified": 10.0, "residential": 10.0,
    "service": 8.0, "living_street": 8.0, "pedestrian": 8.0,
    "track": 5.0, "path": 3.0, "footway": 3.0, "cycleway": 4.0,
}
DEFAULT_MAX_WIDTH = 12.0

# GPU spatial grid cell size (should be >= SEARCH_RADIUS for single-cell lookup)
GRID_CELL_SIZE = 3.0            # metres

# CRS
CRS_WGS84 = "EPSG:4326"
CRS_UTM32N = "EPSG:32632"


# ═════════════════════════════════════════════════════════════════════════════
# GPU Spatial Hash Grid
# ═════════════════════════════════════════════════════════════════════════════


class GPUSpatialGrid:
    """Hash-grid spatial index on GPU for fast radius queries.

    Divides the XY plane into cells of `cell_size` metres. Points are sorted
    by cell index so that all points in a cell are contiguous in memory.
    Radius queries check the 3x3 (or 5x5 for larger radii) cell neighbourhood.
    """

    def __init__(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor,
                 intensity: torch.Tensor | None, cell_size: float):
        self.device = x.device
        self.cell_size = cell_size
        self.n_pts = len(x)

        # Compute grid bounds
        self.x_min = float(x.min())
        self.y_min = float(y.min())
        self.x_max = float(x.max())
        self.y_max = float(y.max())
        self.nx = int((self.x_max - self.x_min) / cell_size) + 2
        self.ny = int((self.y_max - self.y_min) / cell_size) + 2
        self.n_cells = self.nx * self.ny

        # Assign cell indices
        cx = ((x - self.x_min) / cell_size).long().clamp(0, self.nx - 1)
        cy = ((y - self.y_min) / cell_size).long().clamp(0, self.ny - 1)
        cell_idx = cy * self.nx + cx

        # Sort by cell index
        sort_order = torch.argsort(cell_idx)
        self.x = x[sort_order]
        self.y = y[sort_order]
        self.z = z[sort_order]
        self.intensity = intensity[sort_order] if intensity is not None else None
        sorted_cells = cell_idx[sort_order]

        # Build cell start/end lookup (CSR-style)
        self.cell_start = torch.full((self.n_cells + 1,), self.n_pts,
                                     dtype=torch.long, device=self.device)
        self.cell_end = torch.full((self.n_cells + 1,), self.n_pts,
                                   dtype=torch.long, device=self.device)

        # Find transitions
        changes = torch.where(sorted_cells[1:] != sorted_cells[:-1])[0] + 1
        # Start indices
        starts = torch.cat([torch.tensor([0], device=self.device), changes])
        ends = torch.cat([changes, torch.tensor([self.n_pts], device=self.device)])
        unique_cells = sorted_cells[starts]

        self.cell_start[unique_cells] = starts
        self.cell_end[unique_cells] = ends

    def query_radius(self, qx: float, qy: float, radius: float):
        """Return indices (into sorted arrays) of points within radius of (qx, qy).

        Returns a 1D tensor of indices on GPU.
        """
        # Determine cell range to check
        r_cells = int(radius / self.cell_size) + 1
        cx = int((qx - self.x_min) / self.cell_size)
        cy = int((qy - self.y_min) / self.cell_size)

        # Collect point indices from nearby cells
        all_idx = []
        for dy in range(-r_cells, r_cells + 1):
            for dx in range(-r_cells, r_cells + 1):
                ix = cx + dx
                iy = cy + dy
                if 0 <= ix < self.nx and 0 <= iy < self.ny:
                    cell = iy * self.nx + ix
                    s = int(self.cell_start[cell])
                    e = int(self.cell_end[cell])
                    if s < e:
                        all_idx.append(torch.arange(s, e, device=self.device))

        if not all_idx:
            return torch.tensor([], dtype=torch.long, device=self.device)

        idx = torch.cat(all_idx)

        # Distance filter on GPU
        dx = self.x[idx] - qx
        dy = self.y[idx] - qy
        dist_sq = dx * dx + dy * dy
        mask = dist_sq <= (radius * radius)
        return idx[mask]

    def query_radius_batch(self, qx_arr: torch.Tensor, qy_arr: torch.Tensor,
                           radius: float) -> list[torch.Tensor]:
        """Batch radius queries — returns list of index tensors."""
        results = []
        for i in range(len(qx_arr)):
            results.append(self.query_radius(float(qx_arr[i]), float(qy_arr[i]), radius))
        return results


# ═════════════════════════════════════════════════════════════════════════════
# GPU LiDAR refinement kernel
# ═════════════════════════════════════════════════════════════════════════════


def refine_features_gpu(
    features: list[dict],
    cls: str,
    ccfg: dict,
    grid: GPUSpatialGrid,
    camera_poses: dict,
    device: torch.device,
) -> list[dict]:
    """Refine detections using GPU-accelerated LiDAR pole detection.

    For each feature:
      1. GPU radius query around triangulated position
      2. Ground estimation (low percentile of z — on GPU)
      3. Pole-zone filtering (z above ground)
      4. Iterative centroid refinement (tight XY cluster)
      5. Height/displacement computation
    """
    class_out = ccfg["class_out"]
    search_radius = ccfg["search_radius"]
    min_pts = ccfg["min_lidar_pts"]
    pole_z_min = ccfg["pole_z_min"]
    pole_z_max = ccfg["pole_z_max"]
    cluster_r = ccfg["cluster_radius"]

    utm_to_wgs = Transformer.from_crs(CRS_UTM32N, CRS_WGS84, always_xy=True)
    refined = []
    failed = 0

    # Pre-extract query positions
    query_x = []
    query_y = []
    valid_feats = []
    for feat in features:
        props = feat["properties"]
        tx = props.get("utm_x")
        ty = props.get("utm_y")
        if tx is not None and ty is not None:
            query_x.append(tx)
            query_y.append(ty)
            valid_feats.append(feat)

    n_feats = len(valid_feats)
    print(f"  Processing {n_feats} {cls} with valid coordinates...")

    # Batch radius queries on GPU
    t0 = time.time()
    qx_t = torch.tensor(query_x, dtype=torch.float64, device=device)
    qy_t = torch.tensor(query_y, dtype=torch.float64, device=device)
    idx_batches = grid.query_radius_batch(qx_t, qy_t, search_radius)
    print(f"  GPU radius queries: {time.time() - t0:.2f}s")

    # Process each feature using GPU tensors
    t0 = time.time()
    for i in range(n_feats):
        feat = valid_feats[i]
        props = feat["properties"]
        tri_x = query_x[i]
        tri_y = query_y[i]
        idx = idx_batches[i]

        if len(idx) < min_pts:
            failed += 1
            continue

        # Extract points (already on GPU)
        px = grid.x[idx]
        py = grid.y[idx]
        pz = grid.z[idx]

        # Ground estimation on GPU (percentile via sorting)
        pz_sorted = torch.sort(pz).values
        ground_idx = max(0, int(len(pz_sorted) * GROUND_PERCENTILE / 100))
        ground_z = float(pz_sorted[ground_idx])

        # Pole zone filtering on GPU
        z_above = pz - ground_z
        pole_mask = (z_above >= pole_z_min) & (z_above <= pole_z_max)

        if pole_mask.sum() < min_pts:
            pole_mask = z_above >= pole_z_min
            if pole_mask.sum() < min_pts:
                failed += 1
                continue

        pole_x = px[pole_mask]
        pole_y = py[pole_mask]
        pole_z = pz[pole_mask]

        # Iterative centroid refinement on GPU
        cx = torch.median(pole_x)
        cy = torch.median(pole_y)
        for _ in range(N_REFINE_ITERS):
            dxy = torch.sqrt((pole_x - cx) ** 2 + (pole_y - cy) ** 2)
            tight = dxy < cluster_r
            if tight.sum() >= min_pts:
                cx = pole_x[tight].mean()
                cy = pole_y[tight].mean()
                pole_x = pole_x[tight]
                pole_y = pole_y[tight]
                pole_z = pole_z[tight]
            else:
                break

        # Results — transfer minimal scalars from GPU
        refined_x = float(pole_x.mean())
        refined_y = float(pole_y.mean())
        pz_pole_sorted = torch.sort(pole_z).values
        top_z = float(pz_pole_sorted[max(0, int(len(pz_pole_sorted) * 0.95))])
        obj_height = top_z - ground_z
        z_std = float(pole_z.std())
        n_pole_pts = int(len(pole_x))
        n_total_pts = int(len(idx))

        # Displacement
        displacement = float(np.sqrt((refined_x - tri_x) ** 2 + (refined_y - tri_y) ** 2))

        # WGS84 coordinates
        lon, lat = utm_to_wgs.transform(refined_x, refined_y)

        # Camera distance
        camera_dist = None
        src_img = props.get("source_image", "")
        if src_img and src_img in camera_poses:
            cam = camera_poses[src_img]
            camera_dist = round(float(np.sqrt(
                (refined_x - cam["utm_x"]) ** 2 + (refined_y - cam["utm_y"]) ** 2
            )), 2)

        # Intensity stats (on GPU)
        intensity_stats = {}
        if grid.intensity is not None:
            pole_int = grid.intensity[idx[pole_mask[:len(idx)]]] if pole_mask.sum() > 0 else None
            if pole_int is not None and len(pole_int) > 0:
                intensity_stats = {
                    "lidar_intensity_mean": round(float(pole_int.mean()), 1),
                    "lidar_intensity_std": round(float(pole_int.std()), 1),
                }

        # Preserve all original properties, then overlay LiDAR results
        out_props = dict(props)
        out_props.update({
            "id": props.get("id", "").replace(f"tri_{cls}", class_out),
            "class": class_out,
            "source": "lidar_refined",
            "tri_utm_x": round(tri_x, 2),
            "tri_utm_y": round(tri_y, 2),
            "utm_x": round(refined_x, 2),
            "utm_y": round(refined_y, 2),
            "lidar_z_ground": round(ground_z, 2),
            "lidar_z_top": round(top_z, 2),
            "height_m": round(obj_height, 2),
            "lidar_z_std": round(z_std, 3),
            "lidar_n_points": n_pole_pts,
            "lidar_n_points_total": n_total_pts,
            "displacement_m": round(displacement, 3),
        })
        if camera_dist is not None:
            out_props["camera_distance_m"] = camera_dist
        out_props.update(intensity_stats)

        refined.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
            "properties": out_props,
        })

        if (i + 1) % 50 == 0:
            print(f"    Processed {i + 1}/{n_feats}...")

    print(f"  GPU refinement: {time.time() - t0:.2f}s — {n_feats}→{len(refined)} (failed: {failed})")
    return refined


# ═════════════════════════════════════════════════════════════════════════════
# Ray-LiDAR refinement (bypasses triangulation)
# ═════════════════════════════════════════════════════════════════════════════

RAY_STEP = 1.0          # metres — sample interval along ray
RAY_MIN_DIST = 3.0      # metres — skip near-camera zone

# Distance hints from image geometry
IMG_H = 8000            # equirectangular panorama height (px)
GROUND_HINT_MIN_EL = 0.05  # radians (~2.9°) — minimum elevation angle
GROUND_HINT_MAX_EST = 40.0  # max trusted ground estimate (metres)
# Window margins: search [d_est - margin_before, d_est + margin_after]
WINDOW_MARGIN_BEFORE = 3.0  # metres before ground estimate
WINDOW_MARGIN_AFTER = 8.0   # metres after ground estimate
# Tri hint
TRI_HINT_MARGIN = 8.0   # metres extra beyond triangulated distance
TRI_HINT_MAX_ERR = 5.0  # ignore triangulation with error > this

# Max ray distances per class (from gDetect CLASS_CONFIG)
RAY_MAX_DIST = {
    "road_sign": 50.0, "lamp_post": 50.0, "tree": 60.0,
    "manhole": 30.0, "road_crack": 30.0, "trash_bin": 40.0,
    "driveway": 40.0, "traffic_light": 50.0, "dehors": 40.0,
    "house_door": 40.0, "number_plate": 30.0,
}


def refine_raw_features_gpu(
    features: list[dict],
    cls: str,
    ccfg: dict,
    grid: GPUSpatialGrid,
    camera_poses: dict,
    device: torch.device,
    building_mask: torch.Tensor | None = None,
) -> list[dict]:
    """Refine raw SAM3 detections using ray-LiDAR intersection.

    No triangulation needed — casts a ray from camera along the azimuth
    and finds where it hits class-appropriate LiDAR structure.
    """
    import math

    class_out = ccfg["class_out"]
    search_r = ccfg["search_radius"]
    min_pts = ccfg["min_lidar_pts"]
    pole_z_min = ccfg["pole_z_min"]
    pole_z_max = ccfg["pole_z_max"]
    cluster_r = ccfg["cluster_radius"]
    max_dist = RAY_MAX_DIST.get(cls, 30.0)
    is_ground = pole_z_max <= 1.0

    utm_to_wgs = Transformer.from_crs(CRS_UTM32N, CRS_WGS84, always_xy=True)
    refined = []
    no_pose = 0
    no_hit = 0
    n_ground_hint = 0
    n_tri_hint = 0

    # Cache camera height above ground (from LiDAR) per camera image
    cam_height_cache: dict[str, float] = {}

    n_feats = len(features)
    print(f"  Ray-LiDAR: {n_feats} raw {cls} detections (max_dist={max_dist}m)...")
    t0 = time.time()

    for i, feat in enumerate(features):
        props = feat["properties"]
        src_img = props.get("source_image", "")
        azimuth_deg = props.get("azimuth")

        if not src_img or src_img not in camera_poses or azimuth_deg is None:
            no_pose += 1
            continue

        cam = camera_poses[src_img]
        cam_x, cam_y = cam["utm_x"], cam["utm_y"]
        az_rad = math.radians(azimuth_deg)
        ray_dx = math.sin(az_rad)
        ray_dy = math.cos(az_rad)

        # Sample along ray, find best hit
        best_score = -1
        best_result = None

        # For non-ground classes: use narrow search radius (azimuth is
        # accurate to <1°, so at 50m the ray is <0.9m from target).
        # Narrow cylinder keeps centroid close to ray line.
        ray_search_r = 2.0 if not is_ground else search_r
        ray_min_pts = 3 if not is_ground else min_pts

        # ── Distance window from image geometry ──────────────────────
        # The bbox bottom pixel encodes the object's ground distance.
        # Use it as a WINDOW center (not just a cap) for ray search.
        ray_min = RAY_MIN_DIST
        ray_max = max_dist
        d_est = None

        # 1) Ground estimate from bbox base pixel
        bbox = props.get("bbox", [])
        if len(bbox) >= 4:
            v_base = bbox[3]
            if v_base > IMG_H * 0.5:  # below horizon
                el_rad = abs((0.5 - v_base / IMG_H) * math.pi)
                if el_rad > GROUND_HINT_MIN_EL:
                    if src_img not in cam_height_cache:
                        near_idx = grid.query_radius(cam_x, cam_y, 5.0)
                        if len(near_idx) > 20:
                            near_z = torch.sort(grid.z[near_idx]).values
                            gnd = float(near_z[max(0, int(len(near_z) * 0.05))])
                            cam_height_cache[src_img] = cam["alt"] - gnd
                        else:
                            cam_height_cache[src_img] = 3.0
                    cam_h = cam_height_cache[src_img]
                    d_est = cam_h / math.tan(el_rad)

        # 2) Tri hint: project triangulated position onto ray
        if not is_ground:
            tri_x = props.get("tri_utm_x")
            tri_y = props.get("tri_utm_y")
            tri_err = props.get("triangulation_error_m") or 999
            if tri_x is not None and tri_y is not None and tri_err < TRI_HINT_MAX_ERR:
                tri_dx = tri_x - cam_x
                tri_dy = tri_y - cam_y
                d_along = tri_dx * ray_dx + tri_dy * ray_dy
                d_perp = abs(tri_dx * ray_dy - tri_dy * ray_dx)
                if d_along > RAY_MIN_DIST and d_perp < 10.0:
                    # Use tri as d_est if we don't have a ground estimate,
                    # or if it's more conservative (farther)
                    if d_est is None or d_along > d_est:
                        d_est = d_along
                    n_tri_hint += 1

        # 3) Apply distance hint
        if d_est is not None and RAY_MIN_DIST < d_est < GROUND_HINT_MAX_EST:
            if is_ground:
                # Ground objects: window centered on d_est (manhole IS at d_est)
                ray_min = max(RAY_MIN_DIST, d_est - WINDOW_MARGIN_BEFORE)
                ray_max = d_est + WINDOW_MARGIN_AFTER
            else:
                # Non-ground: cap only (pole might be closer than d_est)
                ray_max = d_est + WINDOW_MARGIN_AFTER
            n_ground_hint += 1

        # -- Two-pass search for non-ground: tight pole search, then wide fallback --
        POLE_RADIUS = 0.5       # tight cylinder for pole detection
        POLE_MIN_Z_RANGE = 5.0  # min height to count as pole-like
        POLE_MAX_PTS = 200      # max pts at r=0.5m — building walls have 1000+
        best_pole = None        # separate best for tight pole search
        best_pole_score = -1.0

        n_samples = int((ray_max - ray_min) / RAY_STEP) + 1
        for si in range(n_samples):
            d = ray_min + si * RAY_STEP
            sx = cam_x + d * ray_dx
            sy = cam_y + d * ray_dy

            # Pass 1: tight pole search with lateral sweep (non-ground only)
            if not is_ground:
                # Perpendicular direction to ray
                perp_dx, perp_dy = -ray_dy, ray_dx
                for lat_off in (0.0, -1.0, 1.0):
                    qx = sx + lat_off * perp_dx
                    qy = sy + lat_off * perp_dy
                    pidx = grid.query_radius(qx, qy, POLE_RADIUS)
                    if building_mask is not None:
                        pidx = pidx[~building_mask[pidx]]
                    if len(pidx) < ray_min_pts or len(pidx) > POLE_MAX_PTS:
                        continue
                    ppz = grid.z[pidx]
                    ppz_s = torch.sort(ppz).values
                    pgi = max(0, int(len(ppz_s) * GROUND_PERCENTILE / 100))
                    pgnd = float(ppz_s[pgi])
                    pza = ppz - pgnd
                    pmask = (pza >= pole_z_min) & (pza <= pole_z_max)
                    pn = int(pmask.sum())
                    if pn >= ray_min_pts:
                        pzr = float(ppz[pmask].max() - ppz[pmask].min())
                        if pzr >= POLE_MIN_Z_RANGE:
                            # XY concentration: real poles are thin structures
                            ppx = grid.x[pidx][pmask]
                            ppy = grid.y[pidx][pmask]
                            xy_std = max(float(ppx.std()), float(ppy.std()))
                            if xy_std > 0.35:
                                continue  # scattered noise, not a thin pole
                            pscore = pzr * pn
                            if pscore > best_pole_score:
                                best_pole_score = pscore
                                best_pole = (d, pidx, pgnd, pmask)

            # Pass 2: standard wide search
            idx = grid.query_radius(sx, sy, ray_search_r)
            if not is_ground and building_mask is not None:
                idx = idx[~building_mask[idx]]
            if len(idx) < ray_min_pts:
                continue

            pz = grid.z[idx]
            pz_sorted = torch.sort(pz).values
            gi = max(0, int(len(pz_sorted) * GROUND_PERCENTILE / 100))
            ground_z = float(pz_sorted[gi])
            z_above = pz - ground_z

            mask = (z_above >= pole_z_min) & (z_above <= pole_z_max)
            n_match = int(mask.sum())
            if n_match < ray_min_pts:
                continue

            if is_ground:
                if d_est is not None:
                    score = n_match / (1.0 + abs(d - d_est))
                else:
                    score = float(n_match)
            else:
                z_range = float(pz[mask].max() - pz[mask].min())
                score = n_match * max(z_range, 0.1)

            if score > best_score:
                best_score = score
                best_result = (d, idx, ground_z, mask)

        # Prefer verified thin pole over wide hit when wide looks like a wall.
        wide_backup = None
        used_pole = False
        if best_pole is not None:
            if best_result is None:
                best_result = best_pole
                used_pole = True
            else:
                _, wide_idx, wide_gnd, wide_mask = best_result
                wide_n = int(wide_mask.sum())
                if wide_n > 300:  # dense cluster = likely building wall
                    wide_backup = best_result
                    best_result = best_pole
                    used_pole = True

        if best_result is None:
            no_hit += 1
            continue

        # Refinement loop — retry with wide if pole collapses after refinement
        for _attempt in range(2):
            ray_d, best_idx, ground_z, pole_mask = best_result
            pole_x = grid.x[best_idx][pole_mask]
            pole_y = grid.y[best_idx][pole_mask]
            pole_z = grid.z[best_idx][pole_mask]

            # Centroid refinement
            cx = torch.median(pole_x)
            cy = torch.median(pole_y)
            for _ in range(N_REFINE_ITERS):
                dxy = torch.sqrt((pole_x - cx) ** 2 + (pole_y - cy) ** 2)
                tight = dxy < cluster_r
                if tight.sum() >= ray_min_pts:
                    cx = pole_x[tight].mean()
                    cy = pole_y[tight].mean()
                    pole_x, pole_y, pole_z = pole_x[tight], pole_y[tight], pole_z[tight]
                else:
                    break

            refined_x = float(pole_x.mean())
            refined_y = float(pole_y.mean())
            pz_s = torch.sort(pole_z).values
            top_z = float(pz_s[max(0, int(len(pz_s) * 0.95))])
            obj_height = top_z - ground_z

            # Post-refinement check: if pole collapsed, fall back to wide
            if used_pole and obj_height < POLE_MIN_Z_RANGE and wide_backup is not None:
                best_result = wide_backup
                wide_backup = None
                used_pole = False
                continue
            break

        lon, lat = utm_to_wgs.transform(refined_x, refined_y)
        camera_dist = round(float(math.hypot(refined_x - cam_x, refined_y - cam_y)), 2)

        # Preserve all original properties, then overlay LiDAR results
        out_props = dict(props)
        out_props.update({
            "id": f"{class_out}_{len(refined):04d}",
            "class": class_out,
            "source": "ray_lidar",
            "utm_x": round(refined_x, 2),
            "utm_y": round(refined_y, 2),
            "lidar_z_ground": round(ground_z, 2),
            "lidar_z_top": round(top_z, 2),
            "height_m": round(obj_height, 2),
            "ray_distance_m": round(ray_d, 1),
            "lidar_n_points": int(len(pole_x)),
            "camera_distance_m": camera_dist,
            "ray_max_m": round(ray_max, 1),
        })
        refined.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
            "properties": out_props,
        })

        if (i + 1) % 200 == 0:
            print(f"    {i + 1}/{n_feats}...")

    print(f"  Ray-LiDAR: {n_feats}→{len(refined)} "
          f"(no_pose={no_pose}, no_hit={no_hit}, "
          f"tri_hint={n_tri_hint}, ground_hint={n_ground_hint}) "
          f"in {time.time() - t0:.2f}s")
    return refined


# ═════════════════════════════════════════════════════════════════════════════
# Data loading
# ═════════════════════════════════════════════════════════════════════════════


def load_laz_to_gpu(laz_path: Path, device: torch.device):
    """Load LAZ → GPU tensors (x, y, z, intensity)."""
    import laspy
    print(f"  Loading {laz_path.name} ({laz_path.stat().st_size / 1e6:.0f} MB)...")
    t0 = time.time()
    las = laspy.read(str(laz_path))
    x_np = np.array(las.x, dtype=np.float64)
    y_np = np.array(las.y, dtype=np.float64)
    z_np = np.array(las.z, dtype=np.float64)
    has_intensity = hasattr(las, 'intensity')
    i_np = np.array(las.intensity, dtype=np.float32) if has_intensity else None
    n_pts = len(x_np)
    print(f"  {n_pts:,} points loaded in {time.time() - t0:.1f}s")

    # Transfer to GPU
    t0 = time.time()
    x_t = torch.tensor(x_np, dtype=torch.float64, device=device)
    y_t = torch.tensor(y_np, dtype=torch.float64, device=device)
    z_t = torch.tensor(z_np, dtype=torch.float64, device=device)
    i_t = torch.tensor(i_np, dtype=torch.float32, device=device) if i_np is not None else None
    del x_np, y_np, z_np, i_np, las
    print(f"  GPU transfer: {time.time() - t0:.1f}s")

    return x_t, y_t, z_t, i_t


def find_laz_file(laz_dir: Path, run_name: str) -> Path:
    """Find LAZ file matching run name."""
    import glob as globmod
    pattern = str(laz_dir / f"*{run_name}*.laz")
    matches = globmod.glob(pattern)
    if not matches:
        all_laz = globmod.glob(str(laz_dir / "*.laz"))
        matches = [f for f in all_laz if run_name.lower() in Path(f).name.lower()]
    if not matches:
        print(f"  ERROR: No LAZ file found for '{run_name}' in {laz_dir}")
        sys.exit(1)
    matches.sort(key=lambda f: len(Path(f).name))
    return Path(matches[0])


def load_tri_features(tri_path: Path, cls: str) -> list[dict]:
    """Load features of a given class from _tri.geojson."""
    with open(tri_path) as f:
        data = json.load(f)
    feats = [feat for feat in data["features"]
             if feat["properties"].get("class") == cls]
    print(f"  Loaded {len(feats)} {cls} features from {tri_path.name}")
    return feats


def load_camera_poses(run_dir: Path) -> dict[str, dict]:
    """Load camera poses from import_locations.csv."""
    csv_path = run_dir / "panorama1" / "import" / "import_locations.csv"
    if not csv_path.exists():
        print(f"  WARNING: {csv_path} not found — camera poses unavailable")
        return {}

    wgs_to_utm = Transformer.from_crs(CRS_WGS84, CRS_UTM32N, always_xy=True)
    poses = {}
    with open(csv_path) as f:
        f.readline()  # skip header
        for line in f:
            parts = line.strip().split(";")
            if len(parts) < 8:
                continue
            name = parts[0].strip()
            lat = float(parts[2])
            lon = float(parts[3])
            alt = float(parts[4])
            heading = float(parts[5])
            pitch = float(parts[6])
            roll = float(parts[7])
            ux, uy = wgs_to_utm.transform(lon, lat)
            poses[name + ".jpg"] = {
                "lat": lat, "lon": lon, "alt": alt,
                "heading": heading, "pitch": pitch, "roll": roll,
                "utm_x": ux, "utm_y": uy,
            }
    print(f"  Loaded {len(poses)} camera poses")
    return poses


def load_gg_geojson(gg_path: Path) -> dict:
    """Load gg.geojson."""
    with open(gg_path) as f:
        data = json.load(f)
    classes = {}
    for feat in data["features"]:
        c = feat["properties"].get("class", "?")
        classes[c] = classes.get(c, 0) + 1
    print(f"  Loaded {gg_path.name}: {', '.join(f'{k}={v}' for k, v in sorted(classes.items()))}")
    return data


# ═════════════════════════════════════════════════════════════════════════════
# Road / Building helpers (CPU — small data)
# ═════════════════════════════════════════════════════════════════════════════


def _convert_roads_to_utm(road_features: list[dict], wgs_to_utm: Transformer) -> list[np.ndarray]:
    lines = []
    for feat in road_features:
        geom = feat["geometry"]
        if geom["type"] != "LineString":
            continue
        coords = np.array(geom["coordinates"])
        xs, ys = wgs_to_utm.transform(coords[:, 0], coords[:, 1])
        lines.append(np.column_stack([xs, ys]))
    return lines


def _point_to_linestring_dist(pt: np.ndarray, line: np.ndarray) -> float:
    if len(line) < 2:
        return np.linalg.norm(pt - line[0]) if len(line) == 1 else float("inf")
    a = line[:-1]
    b = line[1:]
    ab = b - a
    ap = pt - a
    t = np.sum(ap * ab, axis=1) / (np.sum(ab * ab, axis=1) + 1e-12)
    t = np.clip(t, 0, 1)
    proj = a + t[:, None] * ab
    dists = np.linalg.norm(pt - proj, axis=1)
    return float(dists.min())


def min_dist_to_roads(utm_x: float, utm_y: float, road_lines_utm: list[np.ndarray]) -> float:
    pt = np.array([utm_x, utm_y])
    return min(
        (_point_to_linestring_dist(pt, line) for line in road_lines_utm),
        default=float("inf"),
    )


def _convert_buildings_to_utm(building_features: list[dict], wgs_to_utm: Transformer) -> list[np.ndarray]:
    polys = []
    for feat in building_features:
        geom = feat["geometry"]
        if geom["type"] != "Polygon":
            continue
        ring = np.array(geom["coordinates"][0])
        xs, ys = wgs_to_utm.transform(ring[:, 0], ring[:, 1])
        polys.append(np.column_stack([xs, ys]))
    return polys


def _point_in_any_polygon(pt: np.ndarray, polygons: list[np.ndarray]) -> bool:
    from matplotlib.path import Path as MplPath
    for poly in polygons:
        path = MplPath(poly)
        if path.contains_point(pt):
            return True
    return False


def compute_building_mask(
    grid: GPUSpatialGrid,
    building_polys_utm: list[np.ndarray],
) -> torch.Tensor:
    """Pre-compute boolean mask: True if LiDAR point is inside any building footprint.

    Uses GPU bbox pre-filter + CPU matplotlib PIP per building polygon.
    """
    from matplotlib.path import Path as MplPath

    mask = torch.zeros(grid.n_pts, dtype=torch.bool, device=grid.device)
    if not building_polys_utm:
        return mask

    t0 = time.time()
    for poly in building_polys_utm:
        xmin, xmax = float(poly[:, 0].min()), float(poly[:, 0].max())
        ymin, ymax = float(poly[:, 1].min()), float(poly[:, 1].max())

        # GPU bbox pre-filter (fast)
        in_bbox = (
            (grid.x >= xmin) & (grid.x <= xmax) &
            (grid.y >= ymin) & (grid.y <= ymax)
        )
        bbox_idx = torch.where(in_bbox)[0]
        if len(bbox_idx) == 0:
            continue

        # PIP on CPU for candidates only
        px = grid.x[bbox_idx].cpu().numpy()
        py = grid.y[bbox_idx].cpu().numpy()
        pts = np.column_stack([px, py])
        path = MplPath(poly)
        inside = path.contains_points(pts)
        if inside.any():
            mask[bbox_idx[torch.from_numpy(inside).to(grid.device)]] = True

    n_masked = int(mask.sum())
    print(f"  Building mask: {n_masked:,} / {grid.n_pts:,} points inside "
          f"{len(building_polys_utm)} buildings ({n_masked/grid.n_pts*100:.1f}%) "
          f"in {time.time()-t0:.1f}s")
    return mask


# ═════════════════════════════════════════════════════════════════════════════
# Quality filter + Dedup (CPU — small data)
# ═════════════════════════════════════════════════════════════════════════════


def quality_filter(
    features: list[dict],
    ccfg: dict,
    road_lines_utm: list[np.ndarray],
    building_polys_utm: list[np.ndarray],
) -> list[dict]:
    max_tri = ccfg["max_tri_error"]
    max_road = ccfg["max_dist_road"]
    min_pts = ccfg["min_lidar_pts"]
    h_min = ccfg["height_min"]
    h_max = ccfg["height_max"]

    kept = []
    stats = {"tri_error": 0, "far_road": 0, "on_building": 0, "bad_height": 0, "low_pts": 0}

    for feat in features:
        props = feat["properties"]

        tri_err = props.get("triangulation_error_m") or 0
        if tri_err > max_tri:
            stats["tri_error"] += 1
            continue

        if road_lines_utm:
            d = min_dist_to_roads(props["utm_x"], props["utm_y"], road_lines_utm)
            if d > max_road:
                stats["far_road"] += 1
                continue

        if building_polys_utm:
            pt = np.array([props["utm_x"], props["utm_y"]])
            if _point_in_any_polygon(pt, building_polys_utm):
                stats["on_building"] += 1
                continue

        h = props.get("height_m", 0)
        if h < h_min or h > h_max:
            stats["bad_height"] += 1
            continue

        if props.get("lidar_n_points", 0) < min_pts:
            stats["low_pts"] += 1
            continue

        kept.append(feat)

    removed = sum(stats.values())
    print(f"  Quality filter: {len(features)}→{len(kept)} (removed {removed}: {stats})")
    return kept


def deduplicate(features: list[dict], radius: float) -> list[dict]:
    if len(features) < 2:
        return features

    coords = np.array([[f["properties"]["utm_x"], f["properties"]["utm_y"]] for f in features])
    tree = cKDTree(coords)

    order = sorted(
        range(len(features)),
        key=lambda i: (-features[i]["properties"].get("n_views", 1),
                       features[i]["properties"].get("triangulation_error_m", 99)),
    )

    used = set()
    result = []
    for idx in order:
        if idx in used:
            continue
        neighbours = tree.query_ball_point(coords[idx], radius)
        for n in neighbours:
            used.add(n)

        best = features[idx]
        merged_n_views = best["properties"].get("n_views", 1)
        merged_dets = list(best["properties"].get("detection_ids", []))
        for n in neighbours:
            if n == idx:
                continue
            other = features[n]["properties"]
            for d in other.get("detection_ids", []):
                if d not in merged_dets:
                    merged_dets.append(d)
            merged_n_views = max(merged_n_views, other.get("n_views", 1))

        best["properties"]["n_views"] = merged_n_views
        best["properties"]["detection_ids"] = merged_dets
        result.append(best)

    print(f"  Dedup {radius}m: {len(features)}→{len(result)}")
    return result




# ═════════════════════════════════════════════════════════════════════════════
# GPU Road LiDAR Refinement
# ═════════════════════════════════════════════════════════════════════════════


def _densify_linestring(coords_utm: np.ndarray, spacing: float) -> np.ndarray:
    """Densify a LineString by inserting points every `spacing` metres."""
    if len(coords_utm) < 2:
        return coords_utm
    dense = [coords_utm[0]]
    for i in range(len(coords_utm) - 1):
        a = coords_utm[i]
        b = coords_utm[i + 1]
        seg_len = np.linalg.norm(b - a)
        if seg_len < 1e-6:
            continue
        direction = (b - a) / seg_len
        n_inserts = int(seg_len / spacing)
        for j in range(1, n_inserts + 1):
            dense.append(a + direction * j * spacing)
        dense.append(b)
    return np.array(dense)


def _measure_cross_section_gpu(
    cx: float, cy: float,
    dx_dir: float, dy_dir: float,
    grid: 'GPUSpatialGrid',
    ground_z_hint: float,
) -> tuple[float | None, float | None]:
    """GPU-accelerated cross-section width measurement using vectorized binning.

    Ported from osm_lidar_pipeline.measure_cross_section_vec — uses binning
    with z_std-based flat surface detection and curb-aware edge finding.

    Returns (width_m, ground_z) or (None, None) if measurement fails.
    """
    dev = grid.x.device

    # Normal (perpendicular) direction
    nx, ny = -dy_dir, dx_dir

    # Query points in cross-section radius
    query_r = ROAD_CROSS_MAX_HALF + ROAD_CROSS_STRIP
    idx = grid.query_radius(cx, cy, query_r)
    if len(idx) < ROAD_CROSS_MIN_PTS:
        return None, None

    px = grid.x[idx] - cx
    py = grid.y[idx] - cy
    pz = grid.z[idx]

    # Pre-filter to ground band (local ground estimate ±1m)
    ground_mask = (pz >= ground_z_hint - 0.5) & (pz <= ground_z_hint + 1.0)
    if ground_mask.sum() < ROAD_CROSS_MIN_PTS:
        return None, None

    px = px[ground_mask]
    py = py[ground_mask]
    pz = pz[ground_mask]

    # Project onto tangent and perpendicular axes
    tang = px * dx_dir + py * dy_dir
    perp = px * nx + py * ny

    # Strip filter: only points within ROAD_CROSS_STRIP of cross-section line
    strip_mask = torch.abs(tang) < ROAD_CROSS_STRIP
    if strip_mask.sum() < ROAD_CROSS_MIN_PTS // 2:
        return None, None

    perp = perp[strip_mask]
    pz = pz[strip_mask]

    # Bin perpendicular projections
    n_bins = int(2 * ROAD_CROSS_MAX_HALF / ROAD_CROSS_BIN_SIZE)
    bin_idx = ((perp + ROAD_CROSS_MAX_HALF) / ROAD_CROSS_BIN_SIZE).long()
    valid = (bin_idx >= 0) & (bin_idx < n_bins)
    bin_idx = bin_idx[valid]
    pz = pz[valid]

    if len(bin_idx) == 0:
        return None, None

    # Compute per-bin statistics on GPU via scatter_add
    ones = torch.ones(len(bin_idx), dtype=torch.float64, device=dev)
    bin_counts = torch.zeros(n_bins, dtype=torch.float64, device=dev)
    bin_z_sum = torch.zeros(n_bins, dtype=torch.float64, device=dev)
    bin_z_sq = torch.zeros(n_bins, dtype=torch.float64, device=dev)

    bin_counts.scatter_add_(0, bin_idx, ones)
    bin_z_sum.scatter_add_(0, bin_idx, pz)
    bin_z_sq.scatter_add_(0, bin_idx, pz * pz)

    has_data = bin_counts >= ROAD_CROSS_MIN_BIN_PTS

    # Mean and std per bin
    bin_z_mean = torch.full((n_bins,), float('nan'), dtype=torch.float64, device=dev)
    bin_z_std = torch.full((n_bins,), 999.0, dtype=torch.float64, device=dev)

    data_idx = has_data.nonzero(as_tuple=True)[0]
    if len(data_idx) == 0:
        return None, None

    counts_d = bin_counts[data_idx]
    mean_d = bin_z_sum[data_idx] / counts_d
    var_d = bin_z_sq[data_idx] / counts_d - mean_d ** 2
    std_d = torch.sqrt(torch.clamp(var_d, min=0))

    bin_z_mean[data_idx] = mean_d
    bin_z_std[data_idx] = std_d

    # Find ground level from centre bins (±3 bins around center)
    center = n_bins // 2
    lo = max(0, center - 3)
    hi = min(n_bins, center + 4)

    center_flat = has_data[lo:hi] & (bin_z_std[lo:hi] <= ROAD_CROSS_MAX_Z_STD)
    if not center_flat.any():
        return None, None

    center_means = bin_z_mean[lo:hi][center_flat]
    ground = float(torch.median(center_means))

    # Find road edges — flat bins expanding outward from center
    # A bin is "flat road" if: has data, low z_std, and z_mean within curb tolerance of ground
    flat = has_data & (bin_z_std <= ROAD_CROSS_MAX_Z_STD) & (torch.abs(bin_z_mean - ground) <= ROAD_CROSS_Z_TOL)
    flat_cpu = flat.cpu().numpy()

    left = center
    for b in range(center - 1, -1, -1):
        if not flat_cpu[b]:
            break
        left = b

    right = center
    for b in range(center + 1, n_bins):
        if not flat_cpu[b]:
            break
        right = b

    width = (right - left + 1) * ROAD_CROSS_BIN_SIZE
    if width < 2.0:
        return None, None

    return width, ground


def refine_roads_gpu(
    road_features: list[dict],
    grid: 'GPUSpatialGrid',
    wgs_to_utm: Transformer,
    utm_to_wgs: Transformer,
    device: torch.device,
) -> list[dict]:
    """Refine road features using GPU LiDAR: add 3D profile, elevation, width, slope.

    For each road:
      1. Convert to UTM and densify vertices every ROAD_SAMPLE_SPACING metres
      2. For each sample point: GPU radius query → ground Z estimation
      3. Estimate road width from cross-section profile
      4. Build 3D LineString (lon, lat, z)
      5. Compute slope, elevation stats, width stats
    """
    refined = []
    t0 = time.time()

    for ri, feat in enumerate(road_features):
        geom = feat["geometry"]
        props = dict(feat["properties"])

        if geom["type"] != "LineString":
            continue

        coords_wgs = np.array(geom["coordinates"])
        xs_utm, ys_utm = wgs_to_utm.transform(coords_wgs[:, 0], coords_wgs[:, 1])
        coords_utm = np.column_stack([xs_utm, ys_utm])

        # Densify
        dense_utm = _densify_linestring(coords_utm, ROAD_SAMPLE_SPACING)
        n_samples = len(dense_utm)

        # Sample LiDAR at each vertex
        elevations = []
        widths = []
        ground_zs_cs = []   # ground Z from cross-section binning
        valid_coords_3d = []
        highway_type = props.get("highway", "")

        for si in range(n_samples):
            sx, sy = float(dense_utm[si, 0]), float(dense_utm[si, 1])

            idx = grid.query_radius(sx, sy, ROAD_QUERY_RADIUS)
            if len(idx) < ROAD_MIN_PTS_PER_SAMPLE:
                continue

            pz = grid.z[idx]

            # Ground level: low percentile (road surface)
            pz_sorted = torch.sort(pz).values
            ground_idx_lo = max(0, int(len(pz_sorted) * 0.05))
            ground_idx_hi = max(0, int(len(pz_sorted) * 0.25))
            ground_z = float(pz_sorted[ground_idx_lo:ground_idx_hi + 1].mean())

            # Ground points for Z precision
            ground_mask = (pz >= ground_z - 0.2) & (pz <= ground_z + ROAD_GROUND_BAND)
            if ground_mask.sum() >= 3:
                z_road = float(pz[ground_mask].mean())
            else:
                z_road = ground_z

            elevations.append(z_road)

            # WGS84 + Z
            lon, lat = utm_to_wgs.transform(sx, sy)
            valid_coords_3d.append([round(lon, 7), round(lat, 7), round(z_road, 2)])

            # Cross-section width measurement (every 5m to save time)
            if si % 5 == 0 and n_samples > 1:
                # Segment tangent direction
                if si < n_samples - 1:
                    seg_dir = dense_utm[si + 1] - dense_utm[si]
                else:
                    seg_dir = dense_utm[si] - dense_utm[si - 1]
                seg_len = np.linalg.norm(seg_dir)
                if seg_len > 1e-6:
                    seg_dir = seg_dir / seg_len
                    w, gz_cs = _measure_cross_section_gpu(
                        sx, sy, float(seg_dir[0]), float(seg_dir[1]),
                        grid, ground_z)
                    if w is not None:
                        widths.append(w)
                        if gz_cs is not None:
                            ground_zs_cs.append(gz_cs)

        if len(valid_coords_3d) < 2:
            continue

        # Elevation stats
        elev_arr = np.array(elevations)
        z_min = float(elev_arr.min())
        z_max = float(elev_arr.max())
        z_mean = float(elev_arr.mean())
        z_std = float(elev_arr.std())

        # Slope: total elevation change / horizontal length
        total_horiz = 0.0
        for si in range(1, len(dense_utm)):
            total_horiz += np.linalg.norm(dense_utm[si] - dense_utm[si - 1])
        elevation_change = abs(float(elev_arr[-1] - elev_arr[0])) if len(elev_arr) > 1 else 0.0
        slope_pct = (elevation_change / total_horiz * 100) if total_horiz > 0 else 0.0

        # Width stats with per-highway-type cap
        width_raw = float(np.median(widths)) if widths else None
        width_std = float(np.std(widths)) if len(widths) > 1 else None
        max_w = MAX_WIDTH_BY_HIGHWAY.get(highway_type, DEFAULT_MAX_WIDTH)
        was_capped = False
        if width_raw is not None and width_raw > max_w:
            width_m = max_w
            was_capped = True
        else:
            width_m = width_raw

        # Cross-section ground Z (more precise than elevation sampling)
        ground_z_cs = float(np.median(ground_zs_cs)) if ground_zs_cs else None

        # Build output
        out_props = {
            "id": props.get("id", f"road_lidar_{ri:04d}").replace("osm_road", ROAD_CLASS_OUT),
            "class": ROAD_CLASS_OUT,
            "source": "lidar_refined",
            "osm_id": props.get("osm_id"),
            "highway": highway_type,
            "name": props.get("name"),
            "oneway": props.get("oneway"),
            "surface": props.get("surface"),
            "lanes": props.get("lanes"),
            "maxspeed": props.get("maxspeed"),
            "length_m": round(total_horiz, 1),
            "n_lidar_samples": len(valid_coords_3d),
            "z_min": round(z_min, 2),
            "z_max": round(z_max, 2),
            "z_mean": round(z_mean, 2),
            "z_std": round(z_std, 3),
            "slope_pct": round(slope_pct, 2),
            "elevation_change_m": round(elevation_change, 2),
        }
        if width_m is not None:
            out_props["width_m"] = round(width_m, 2)
            out_props["width_raw_m"] = round(width_raw, 2)
            out_props["width_std"] = round(width_std, 2) if width_std is not None else None
            out_props["n_cross_sections"] = len(widths)
            out_props["width_capped"] = was_capped
        if ground_z_cs is not None:
            out_props["ground_z"] = round(ground_z_cs, 2)

        # Centroid UTM
        cx_utm = float(np.mean([c[0] for c in valid_coords_3d]))
        cy_utm = float(np.mean([c[1] for c in valid_coords_3d]))
        out_props["utm_x"] = round(float(np.mean(dense_utm[:, 0])), 2)
        out_props["utm_y"] = round(float(np.mean(dense_utm[:, 1])), 2)

        refined.append({
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": valid_coords_3d,
            },
            "properties": out_props,
        })

    print(f"  Road refinement: {len(road_features)}→{len(refined)} in {time.time() - t0:.2f}s")

    # Stats
    if refined:
        slopes = [f["properties"]["slope_pct"] for f in refined]
        n_verts = [len(f["geometry"]["coordinates"]) for f in refined]
        widths_all = [f["properties"]["width_m"] for f in refined if f["properties"].get("width_m")]
        n_capped = sum(1 for f in refined if f["properties"].get("width_capped"))
        print(f"  Vertices: total={sum(n_verts)} (mean={np.mean(n_verts):.0f}/road)")
        print(f"  Slope: mean={np.mean(slopes):.2f}%, max={np.max(slopes):.2f}%")
        if widths_all:
            print(f"  Width: median={np.median(widths_all):.2f}m, range=[{np.min(widths_all):.1f}, {np.max(widths_all):.1f}]m"
                  f" ({n_capped} capped by highway type)")

    return refined


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="GPU-accelerated LiDAR refinement for road signs and lamp posts"
    )
    parser.add_argument("--run", default="Run08", help="Run name (default: Run08)")
    all_classes = list(CLASS_CONFIG.keys()) + ["road"]
    parser.add_argument("--class", dest="cls", default=None,
                        choices=all_classes,
                        help="Process only this class (default: all point classes)")
    parser.add_argument("--input", default=None,
                        help="Input tri geojson (default: geojson/{run}_tri.geojson)")
    parser.add_argument("--output", default=None,
                        help="Output geojson — merges lidar layers into this file (default: geojson/gg.geojson)")
    parser.add_argument("--raw", action="store_true",
                        help="Ray-LiDAR mode: refine raw SAM3 detections without triangulation")
    parser.add_argument("--no-filter", action="store_true",
                        help="Skip quality filter and dedup (output all LiDAR hits)")
    parser.add_argument("--grid-cell", type=float, default=GRID_CELL_SIZE,
                        help=f"GPU grid cell size in metres (default: {GRID_CELL_SIZE})")
    parser.add_argument("--config", default=None, help="Path to nw_config.ini")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    cfg = load_config(args.config)
    run_name = args.run
    geojson_dir = cfg.paths.output_geojson_dir
    laz_dir = Path(cfg.lidar.laz_dir)

    # Which classes to process
    do_road = args.cls == "road" or args.cls is None
    point_classes = [args.cls] if args.cls and args.cls != "road" else (
        list(CLASS_CONFIG.keys()) if args.cls is None else []
    )
    all_labels = point_classes + (["road"] if do_road else [])

    print(f"\n=== gLidarMaster.py — {run_name} — {', '.join(all_labels)} ===")
    t_start = time.time()

    # ── Step 1: Load _tri.geojson (for point classes) ────────────────────
    tri_data = {}
    if point_classes:
        print("\n[1] Loading triangulated features...")
        tri_path = Path(args.input) if args.input else geojson_dir / f"{run_name.lower()}_tri.geojson"
        if not tri_path.is_absolute():
            tri_path = geojson_dir / tri_path
        if not tri_path.exists():
            print(f"  ERROR: {tri_path} not found")
            sys.exit(1)
        for cls in point_classes:
            tri_data[cls] = load_tri_features(tri_path, cls)
    else:
        print("\n[1] No point classes — skipping _tri load")

    # ── Step 2: Load output geojson (gg.geojson or --output) ─────────────
    out_path = Path(args.output) if args.output else geojson_dir / "gg.geojson"
    if not out_path.is_absolute():
        out_path = geojson_dir / out_path
    gg_path = geojson_dir / "gg.geojson"  # always needed for road/building context

    if out_path.exists():
        print(f"\n[2] Loading output file {out_path.name}...")
        gg_out_data = load_gg_geojson(out_path)
    else:
        print(f"\n[2] Output file {out_path.name} does not exist — will create")
        gg_out_data = {"type": "FeatureCollection", "features": [], "properties": {}}

    # Load gg.geojson for road/building spatial context (if different from output)
    if gg_path.exists() and gg_path.resolve() != out_path.resolve():
        print(f"  Loading {gg_path.name} for spatial context...")
        gg_data = load_gg_geojson(gg_path)
    else:
        gg_data = gg_out_data

    wgs_to_utm = Transformer.from_crs(CRS_WGS84, CRS_UTM32N, always_xy=True)
    road_features = [f for f in gg_data["features"] if f["properties"].get("class") == "osm_road"]
    building_features = [f for f in gg_data["features"]
                         if f["properties"].get("class") in ("osm_building", "osm_3d")]
    road_lines_utm = _convert_roads_to_utm(road_features, wgs_to_utm)
    building_polys_utm = _convert_buildings_to_utm(building_features, wgs_to_utm)
    print(f"  Roads: {len(road_lines_utm)} LineStrings, Buildings: {len(building_polys_utm)} Polygons")

    # ── Step 3: Load LAZ → GPU ───────────────────────────────────────────
    print("\n[3] Loading LiDAR point cloud → GPU...")
    laz_path = find_laz_file(laz_dir, run_name)
    x_t, y_t, z_t, i_t = load_laz_to_gpu(laz_path, device)

    # ── Step 4: Build GPU spatial grid ───────────────────────────────────
    print(f"\n[4] Building GPU spatial hash grid (cell={args.grid_cell}m)...")
    t0 = time.time()
    grid = GPUSpatialGrid(x_t, y_t, z_t, i_t, args.grid_cell)
    del x_t, y_t, z_t, i_t
    torch.cuda.empty_cache()
    print(f"  Grid: {grid.nx}x{grid.ny} cells, built in {time.time() - t0:.2f}s")
    gpu_mem = torch.cuda.memory_allocated() / 1e9
    print(f"  GPU memory used: {gpu_mem:.2f} GB")

    # ── Step 4b: Building mask for ray-LiDAR ──────────────────────────
    building_mask = None
    if building_polys_utm:
        print(f"\n[4b] Computing building mask for LiDAR points...")
        building_mask = compute_building_mask(grid, building_polys_utm)

    # ── Step 5: Load camera poses ────────────────────────────────────────
    print("\n[5] Loading camera poses...")
    runs_dir = Path(cfg.paths.runs_dir)
    run_dir = None
    for d in sorted(runs_dir.iterdir()):
        if d.is_dir() and run_name.lower() in d.name.lower():
            run_dir = d
            break
    camera_poses = load_camera_poses(run_dir) if run_dir else {}

    # ── Step 6–8: Process each class ─────────────────────────────────────
    all_new_features = []
    out_classes = set()

    for cls in point_classes:
        ccfg = CLASS_CONFIG[cls]
        class_out = ccfg["class_out"]
        out_classes.add(class_out)
        feats = tri_data[cls]
        if not feats:
            print(f"\n  No {cls} features — skipping")
            continue

        # GPU refinement — _raw classes use ray-LiDAR, others use triangulated position
        is_raw = cls.endswith("_raw") or args.raw
        if is_raw:
            # Strip _raw suffix to get base class name for RAY_MAX_DIST lookup
            base_cls = cls.removesuffix("_raw") if cls.endswith("_raw") else cls
            print(f"\n[6] Ray-LiDAR refinement — {cls} (no triangulation)...")
            refined = refine_raw_features_gpu(feats, base_cls, ccfg, grid, camera_poses, device,
                                                building_mask=building_mask)
        else:
            print(f"\n[6] GPU LiDAR refinement — {cls} (radius={ccfg['search_radius']}m)...")
            refined = refine_features_gpu(feats, cls, ccfg, grid, camera_poses, device)

        if refined:
            if not is_raw:
                displacements = [f["properties"]["displacement_m"] for f in refined]
                print(f"  Displacement: mean={np.mean(displacements):.3f}m, "
                      f"median={np.median(displacements):.3f}m, max={np.max(displacements):.3f}m")
            heights = [f["properties"]["height_m"] for f in refined]
            print(f"  Height: mean={np.mean(heights):.2f}m, "
                  f"range=[{np.min(heights):.2f}, {np.max(heights):.2f}]m")

        # Quality filter
        if not getattr(args, "no_filter", False):
            print(f"\n[7] Quality filtering — {cls}...")
            refined = quality_filter(refined, ccfg, road_lines_utm, building_polys_utm)
        else:
            print(f"\n[7] Quality filtering — SKIPPED (--no-filter)")

        # Deduplication
        if not getattr(args, "no_filter", False):
            print(f"\n[8] Deduplication — {cls}...")
            refined = deduplicate(refined, ccfg["dedup_radius"])
        else:
            print(f"\n[8] Deduplication — SKIPPED (--no-filter)")

        # Renumber
        for i, feat in enumerate(refined):
            feat["properties"]["id"] = f"{class_out}_{i:04d}"

        all_new_features.extend(refined)

    # ── Road refinement ────────────────────────────────────────────────
    road_refined = []
    if do_road:
        print(f"\n[R] GPU Road LiDAR refinement...")
        utm_to_wgs = Transformer.from_crs(CRS_UTM32N, CRS_WGS84, always_xy=True)
        road_refined = refine_roads_gpu(road_features, grid, wgs_to_utm, utm_to_wgs, device)
        out_classes.add(ROAD_CLASS_OUT)
        all_new_features.extend(road_refined)

    # Free GPU
    del grid
    torch.cuda.empty_cache()

    # ── Step 9: Merge into output geojson ─────────────────────────────────
    print(f"\n[9] Merging {len(all_new_features)} features into {out_path.name}...")
    existing = [f for f in gg_out_data["features"]
                if f["properties"].get("class") not in out_classes]
    merged = existing + all_new_features

    layer_counts = {}
    for f in merged:
        c = f["properties"].get("class", "?")
        layer_counts[c] = layer_counts.get(c, 0) + 1

    gg_out_data["features"] = merged
    gg_out_data.setdefault("properties", {})
    gg_out_data["properties"]["run"] = run_dir.name if run_dir else run_name
    now_iso = datetime.now(timezone.utc).isoformat()
    for cls in point_classes:
        co = CLASS_CONFIG[cls]["class_out"]
        gg_out_data["properties"][f"{co}_updated"] = now_iso
        gg_out_data["properties"][f"{co}_count"] = layer_counts.get(co, 0)
    if do_road:
        gg_out_data["properties"][f"{ROAD_CLASS_OUT}_updated"] = now_iso
        gg_out_data["properties"][f"{ROAD_CLASS_OUT}_count"] = layer_counts.get(ROAD_CLASS_OUT, 0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(gg_out_data, f)

    elapsed = time.time() - t_start
    print(f"\n=== Done in {elapsed:.1f}s ===")
    print(f"  Output: {out_path}")
    print(f"  Layers: {', '.join(f'{k}={v}' for k, v in sorted(layer_counts.items()))}")
    print(f"  Total features: {len(merged)}")


if __name__ == "__main__":
    main()
