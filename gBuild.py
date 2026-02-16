#!/usr/bin/env python3
"""
Unified OSM + LiDAR pipeline.

1. Load LAZ → determine coverage bbox
2. Download OSM buildings + roads via Overpass (bbox from LAZ)
3. LiDAR post-processing:
   - osm_building → osm_3d (height via Z percentiles)
   - osm_road → width_m (perpendicular cross-sections)
4. Save to geojson/{run}.geojson

Optimized: cKDTree, Path.contains_points, vectorized binning, multiprocessing.
GPU acceleration via GPUSpatialGrid (torch/CUDA) with automatic CPU fallback.

Usage:
    cd /workspace/new_world
    python scripts/build/gBuild.py --run Run08
    python scripts/build/gBuild.py --run Run08 --no-gpu   # force CPU
    # Output: geojson/Run08.geojson
"""

import argparse
import glob
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone

import laspy
import numpy as np
import pyproj
import requests
from matplotlib.path import Path as MplPath
from scipy.spatial import cKDTree

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

if _HAS_TORCH:
    _build_dir = os.path.dirname(os.path.abspath(__file__))
    if _build_dir not in sys.path:
        sys.path.insert(0, _build_dir)
    from gLidarMaster import GPUSpatialGrid, load_laz_to_gpu


# ═══════════════════════════════════════════════════════════════════════════════
# LAZ loading
# ═══════════════════════════════════════════════════════════════════════════════

import re as _re


def extract_run_date(name: str) -> str | None:
    """Extract ddmmyy date prefix from a run/LAZ filename like '..._28102025_Run08'.

    Looks for an 8-digit date pattern (ddmmyyyy) and converts to ddmmyy.
    """
    m = _re.search(r"(\d{2})(\d{2})(\d{4})", name)
    if m:
        dd, mm, yyyy = m.group(1), m.group(2), m.group(3)
        return f"{dd}{mm}{yyyy[2:]}"
    return None


def find_laz_file(laz_dir, run_name):
    pattern = os.path.join(laz_dir, f"*{run_name}*.laz")
    matches = glob.glob(pattern)
    if not matches:
        all_laz = glob.glob(os.path.join(laz_dir, "*.laz"))
        matches = [f for f in all_laz if run_name.lower() in os.path.basename(f).lower()]
    if not matches:
        print(f"  ERROR: No LAZ file found for '{run_name}' in {laz_dir}")
        sys.exit(1)
    matches.sort(key=lambda f: len(os.path.basename(f)))
    return matches[0]


def load_laz(laz_path):
    print(f"  Loading {os.path.basename(laz_path)} ({os.path.getsize(laz_path) / 1e6:.0f} MB)...")
    t0 = time.time()
    las = laspy.read(laz_path)
    x = np.array(las.x, dtype=np.float64)
    y = np.array(las.y, dtype=np.float64)
    z = np.array(las.z, dtype=np.float64)
    print(f"  {len(x):,} points in {time.time() - t0:.1f}s")
    return x, y, z


# ═══════════════════════════════════════════════════════════════════════════════
# Step 1: OSM download via Overpass
# ═══════════════════════════════════════════════════════════════════════════════

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

ROAD_TYPES = {
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "unclassified", "residential", "living_street", "service",
    "motorway_link", "trunk_link", "primary_link", "secondary_link",
    "tertiary_link", "pedestrian",
}


def query_overpass_combined(bbox, timeout=30, retries=3):
    south, west, north, east = bbox
    query = f"""
[out:json][timeout:{timeout}];
(
  way["building"]({south},{west},{north},{east});
  relation["building"]({south},{west},{north},{east});
  way["highway"]({south},{west},{north},{east});
  node["addr:housenumber"]({south},{west},{north},{east});
);
out body;
>;
out skel qt;
"""
    for attempt in range(1, retries + 1):
        print(f"  Overpass attempt {attempt}/{retries}...")
        try:
            resp = requests.post(
                OVERPASS_URL, data={"data": query}, timeout=timeout + 10)
            resp.raise_for_status()
            data = resp.json()
            print(f"  Received {len(data.get('elements', []))} elements")
            return data
        except Exception as e:
            print(f"  Attempt {attempt} failed: {e}")
            if attempt < retries:
                time.sleep(2 * attempt)
            else:
                raise RuntimeError(f"Overpass failed after {retries} attempts: {e}")


def build_node_index(elements):
    nodes = {}
    for el in elements:
        if el["type"] == "node":
            nodes[el["id"]] = (el["lon"], el["lat"])
    return nodes


def extract_buildings(elements, nodes):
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


def extract_roads(elements, nodes):
    roads = []
    for el in elements:
        if el["type"] != "way" or "tags" not in el:
            continue
        highway = el["tags"].get("highway")
        if not highway or highway not in ROAD_TYPES:
            continue
        coords = [list(nodes[nid]) for nid in el.get("nodes", []) if nid in nodes]
        if len(coords) < 2:
            continue
        roads.append({"osm_id": el["id"], "tags": el["tags"], "coords": coords})
    return roads


def extract_address_nodes(elements):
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


def assign_addresses(building_features, addr_nodes, wgs_to_utm, max_dist=15.0):
    """Assign address nodes to buildings (OSM fallback).

    Strategy:
    1. Point-in-polygon: addr node falls inside building footprint (WGS84)
    2. Fallback: nearest building centroid within max_dist (UTM)
    A building can have multiple addresses (corner buildings, etc.)
    """
    if not addr_nodes or not building_features:
        return

    # Build Path objects for each building polygon (WGS84 coords)
    bld_paths = []
    for feat in building_features:
        ring = feat["geometry"]["coordinates"][0]  # [[lon, lat], ...]
        bld_paths.append(MplPath(ring))

    # Collect addresses per building: bld_idx -> list of addr dicts
    bld_addrs = {i: [] for i in range(len(building_features))}
    unmatched = []

    # Pass 1: point-in-polygon (exact containment in WGS84)
    for ai, an in enumerate(addr_nodes):
        pt = (an["lon"], an["lat"])
        matched = False
        for bi, path in enumerate(bld_paths):
            if path.contains_point(pt):
                bld_addrs[bi].append(an)
                matched = True
                break  # one node belongs to one building
        if not matched:
            unmatched.append(ai)

    pip_matched = sum(1 for v in bld_addrs.values() if v)

    # Pass 2: fallback for unmatched nodes → nearest building centroid (UTM)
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

    # Write addresses to building properties
    assigned = 0
    multi = 0
    for bi, addrs in bld_addrs.items():
        if not addrs:
            continue
        props = building_features[bi]["properties"]

        # Deduplicate and sort addresses
        seen = set()
        unique = []
        for a in addrs:
            street = a.get("street", "")
            num = a["housenumber"]
            label = f"{street} {num}".strip() if street else num
            if label not in seen:
                seen.add(label)
                unique.append({"street": street, "housenumber": num, "label": label})

        unique.sort(key=lambda a: (a["street"], a["housenumber"]))

        props["housenumber"] = ", ".join(a["housenumber"] for a in unique)
        streets = list(dict.fromkeys(a["street"] for a in unique if a["street"]))
        props["street"] = ", ".join(streets) if streets else None
        props["address"] = ", ".join(a["label"] for a in unique)
        assigned += 1
        if len(unique) > 1:
            multi += 1

    print(f"  Addresses: {assigned}/{len(building_features)} buildings "
          f"({pip_matched} by polygon, {assigned - pip_matched} by proximity, "
          f"{multi} multi-address)")


def google_geocode_addresses(building_features, api_key, batch_delay=0.2):
    """Assign addresses to buildings via Google Maps reverse geocoding.

    Geocodes the polygon centroid of each building. Overwrites any existing
    address fields with Google's result for consistency.
    """
    if not building_features or not api_key:
        return

    print(f"  Google Maps geocoding {len(building_features)} buildings...")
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
                f"&language=it&result_type=street_address"
            )
            resp = requests.get(url, timeout=10)
            data = resp.json()

            if data.get("status") == "OK" and data.get("results"):
                components = data["results"][0].get("address_components", [])
                street_num = next(
                    (c["long_name"] for c in components
                     if "street_number" in c["types"]), None)
                route = next(
                    (c["long_name"] for c in components
                     if "route" in c["types"]), None)

                if street_num:
                    props["housenumber"] = street_num
                    props["street"] = route
                    props["address"] = f"{route} {street_num}" if route else street_num
                    props["address_source"] = "google_maps"
                    found += 1
                else:
                    not_found += 1
            else:
                not_found += 1
        except Exception as e:
            print(f"    ! {props.get('id', '?')}: {e}")
            not_found += 1

        # Rate limiting
        if (i + 1) % 10 == 0:
            time.sleep(batch_delay)

    print(f"  Google geocoding: {found}/{len(building_features)} found, "
          f"{not_found} not found")


def shoelace_area_np(utm_pts):
    """Vectorized shoelace formula."""
    pts = np.array(utm_pts)
    x, y = pts[:, 0], pts[:, 1]
    return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0


def build_building_features(buildings, wgs_to_utm):
    features = []
    for idx, bld in enumerate(buildings, 1):
        coords = bld["coords"]
        tags = bld["tags"]
        rounded = [[round(c[0], 6), round(c[1], 6)] for c in coords]
        utm_pts = [wgs_to_utm.transform(c[0], c[1]) for c in coords]
        area = shoelace_area_np(utm_pts)
        cx = sum(p[0] for p in utm_pts) / len(utm_pts)
        cy = sum(p[1] for p in utm_pts) / len(utm_pts)
        # Address from addr:* tags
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
                "source": "beexact",
                "utm_x": round(cx, 2), "utm_y": round(cy, 2),
            },
        })
    return features


def line_length_m(coords, wgs_to_utm):
    pts = np.array([wgs_to_utm.transform(c[0], c[1]) for c in coords])
    diffs = np.diff(pts, axis=0)
    return float(np.sqrt((diffs ** 2).sum(axis=1)).sum())


def build_road_features(roads, wgs_to_utm):
    features = []
    for idx, rd in enumerate(roads, 1):
        coords = rd["coords"]
        tags = rd["tags"]
        rounded = [[round(c[0], 6), round(c[1], 6)] for c in coords]
        length = line_length_m(coords, wgs_to_utm)
        utm_pts = np.array([wgs_to_utm.transform(c[0], c[1]) for c in coords])
        cx, cy = utm_pts[:, 0].mean(), utm_pts[:, 1].mean()
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": rounded},
            "properties": {
                "id": f"osm_road_{idx:04d}",
                "class": "road",
                "osm_id": rd["osm_id"],
                "highway": tags.get("highway", ""),
                "name": tags.get("name"),
                "oneway": tags.get("oneway", "no"),
                "surface": tags.get("surface"),
                "lanes": tags.get("lanes"),
                "maxspeed": tags.get("maxspeed"),
                "length_m": round(length, 1),
                "source": "beexact",
                "utm_x": round(float(cx), 2), "utm_y": round(float(cy), 2),
            },
        })
    return features


# ═══════════════════════════════════════════════════════════════════════════════
# Step 2: LiDAR building heights (cKDTree + Path.contains_points)
# ═══════════════════════════════════════════════════════════════════════════════

def lidar_building_heights(features, tree, x, y, z, wgs_to_utm,
                           min_height=2.0, min_points=10, buffer_m=5.0,
                           pip_radius=0.0):
    """Extract heights for osm_building features → osm_3d.

    Uses cKDTree for spatial queries and matplotlib Path for point-in-polygon.
    """
    buildings = [f for f in features if f["properties"].get("class") == "osm_building"]
    print(f"  Processing {len(buildings)} buildings...")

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

        # cKDTree radius query (C-optimized)
        idx = tree.query_ball_point([cx, cy], diag / 2 + buffer_m)
        if len(idx) < min_points:
            skipped_few += 1
            continue
        idx = np.array(idx)

        # Point-in-polygon via matplotlib Path (vectorized C)
        path = MplPath(utm_coords)
        inside_mask = path.contains_points(
            np.column_stack([x[idx], y[idx]]), radius=pip_radius)
        inside = idx[inside_mask]

        if len(inside) < min_points:
            skipped_few += 1
            continue

        zz = z[inside]
        ground_z = float(np.percentile(zz, 5))
        roof_z = float(np.percentile(zz, 95))
        height_m = roof_z - ground_z
        if height_m < min_height:
            skipped_low += 1
            continue

        area_m2 = shoelace_area_np(utm_coords)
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
                "n_lidar_points": int(len(inside)),
                "confidence": round(min(len(inside) / 500, 1.0), 2),
                "source": "beexact",
                "housenumber": src_props.get("housenumber"),
                "street": src_props.get("street"),
                "address": src_props.get("address"),
                "name": src_props.get("name"),
                "utm_x": round(float(cx), 2),
                "utm_y": round(float(cy), 2),
            },
        })

        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{len(buildings)}, {len(osm_3d)} valid")

    print(f"  → {len(osm_3d)} osm_3d (skip: {skipped_few} few pts, {skipped_low} low height)")
    return osm_3d


# ═══════════════════════════════════════════════════════════════════════════════
# Step 3: LiDAR road widths (cKDTree + vectorized binning)
# ═══════════════════════════════════════════════════════════════════════════════

def sample_centerline(utm_coords, spacing=5.0):
    pts = np.array(utm_coords)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.sqrt((diffs ** 2).sum(axis=1))
    total_len = seg_lens.sum()

    if total_len < 1.0:
        return np.empty((0, 4))

    # Cumulative distances
    cum_lens = np.concatenate([[0], np.cumsum(seg_lens)])
    sample_dists = np.arange(spacing / 2, total_len, spacing)

    if len(sample_dists) == 0:
        return np.empty((0, 4))

    # Find which segment each sample falls in
    seg_idx = np.searchsorted(cum_lens[1:], sample_dists, side='right')
    seg_idx = np.clip(seg_idx, 0, len(seg_lens) - 1)

    t = (sample_dists - cum_lens[seg_idx]) / np.maximum(seg_lens[seg_idx], 1e-10)
    t = np.clip(t, 0, 1)

    sx = pts[seg_idx, 0] + t * diffs[seg_idx, 0]
    sy = pts[seg_idx, 1] + t * diffs[seg_idx, 1]
    dx = diffs[seg_idx, 0] / np.maximum(seg_lens[seg_idx], 1e-10)
    dy = diffs[seg_idx, 1] / np.maximum(seg_lens[seg_idx], 1e-10)

    return np.column_stack([sx, sy, dx, dy])


def measure_cross_section_vec(cx, cy, dx, dy, tree, gx, gy, gz,
                              max_half=15.0, bin_size=0.5, max_z_std=0.15):
    """Vectorized cross-section measurement using cKDTree + np.digitize."""
    nx, ny = -dy, dx

    idx = tree.query_ball_point([cx, cy], max_half + 2.0)
    if len(idx) < 20:
        return None, None

    idx = np.array(idx)
    px = gx[idx] - cx
    py = gy[idx] - cy
    perp = px * nx + py * ny
    tang = px * dx + py * dy
    strip = np.abs(tang) < 2.0
    if strip.sum() < 10:
        return None, None

    perp = perp[strip]
    pz = gz[idx[strip]]

    # Vectorized binning with np.digitize
    n_bins = int(2 * max_half / bin_size)
    edges = np.linspace(-max_half, max_half, n_bins + 1)
    bin_idx = np.digitize(perp, edges) - 1  # 0-based bin index
    valid_bin = (bin_idx >= 0) & (bin_idx < n_bins)
    bin_idx = bin_idx[valid_bin]
    pz = pz[valid_bin]

    if len(bin_idx) == 0:
        return None, None

    bin_counts = np.bincount(bin_idx, minlength=n_bins)
    bin_z_sum = np.bincount(bin_idx, weights=pz, minlength=n_bins)
    bin_z_sq = np.bincount(bin_idx, weights=pz * pz, minlength=n_bins)

    has_data = bin_counts >= 2
    bin_z_mean = np.full(n_bins, np.nan)
    bin_z_std = np.full(n_bins, 999.0)
    bin_z_mean[has_data] = bin_z_sum[has_data] / bin_counts[has_data]
    var = bin_z_sq[has_data] / bin_counts[has_data] - bin_z_mean[has_data] ** 2
    bin_z_std[has_data] = np.sqrt(np.maximum(var, 0))

    center = n_bins // 2
    lo, hi = max(0, center - 3), min(n_bins, center + 4)
    center_mask = has_data[lo:hi] & (bin_z_std[lo:hi] <= max_z_std)
    if not center_mask.any():
        return None, None

    ground = float(np.median(bin_z_mean[lo:hi][center_mask]))

    # Find road edges — flat bins expanding from center
    # Use tight z tolerance (0.20m) to stop at curbs/sidewalks (Italian curbs ~12-15cm)
    flat = has_data & (bin_z_std <= max_z_std) & (np.abs(bin_z_mean - ground) <= 0.20)

    left = center
    for b in range(center - 1, -1, -1):
        if not flat[b]:
            break
        left = b

    right = center
    for b in range(center + 1, n_bins):
        if not flat[b]:
            break
        right = b

    width = (right - left + 1) * bin_size
    return (width, ground) if width >= 2.0 else (None, None)


def lidar_road_widths(features, tree_ground, gx, gy, gz, transformer,
                      laz_extent, spacing=5.0):
    """Measure road widths from LiDAR cross-sections (vectorized).

    Applies per-highway-type max width caps to prevent sidewalks/courtyards
    from inflating the measurement.
    """
    # Max plausible road width by OSM highway type (metres)
    MAX_WIDTH_BY_HIGHWAY = {
        "motorway": 30.0,
        "trunk": 25.0,
        "primary": 16.0,
        "secondary": 14.0,
        "tertiary": 12.0,
        "unclassified": 10.0,
        "residential": 10.0,
        "service": 8.0,
        "living_street": 8.0,
        "pedestrian": 8.0,
        "track": 5.0,
        "path": 3.0,
        "footway": 3.0,
        "cycleway": 4.0,
    }
    DEFAULT_MAX_WIDTH = 12.0

    roads = [f for f in features if f["properties"].get("class") == "road"]
    print(f"  Processing {len(roads)} roads...")

    lx_min, lx_max, ly_min, ly_max = laz_extent
    updated = 0
    skipped = 0
    capped = 0

    for feat in roads:
        coords = feat["geometry"]["coordinates"]
        utm_coords = [transformer.transform(lon, lat) for lon, lat in coords]
        utm_arr = np.array(utm_coords)
        cx_mean, cy_mean = utm_arr[:, 0].mean(), utm_arr[:, 1].mean()

        if cx_mean < lx_min or cx_mean > lx_max or cy_mean < ly_min or cy_mean > ly_max:
            skipped += 1
            continue

        samples = sample_centerline(utm_coords, spacing)
        if len(samples) == 0:
            skipped += 1
            continue

        widths, ground_zs = [], []
        for sx, sy, dx, dy in samples:
            w, gz_val = measure_cross_section_vec(
                sx, sy, dx, dy, tree_ground, gx, gy, gz)
            if w is not None:
                widths.append(w)
                ground_zs.append(gz_val)

        if not widths:
            skipped += 1
            continue

        raw_width = float(np.median(widths))
        highway = feat["properties"].get("highway", "")
        max_w = MAX_WIDTH_BY_HIGHWAY.get(highway, DEFAULT_MAX_WIDTH)

        if raw_width > max_w:
            capped += 1
            width_m = max_w
        else:
            width_m = raw_width

        feat["properties"]["width_m"] = round(width_m, 1)
        feat["properties"]["width_raw_m"] = round(raw_width, 1)
        feat["properties"]["width_std"] = round(float(np.std(widths)), 1)
        feat["properties"]["ground_z"] = round(float(np.median(ground_zs)), 1)
        feat["properties"]["n_cross_sections"] = len(widths)
        updated += 1

    print(f"  → {updated} roads with width (skip: {skipped}, capped: {capped})")
    if updated:
        ws = [f["properties"]["width_m"] for f in roads if "width_m" in f["properties"]]
        print(f"  Width range: {min(ws):.1f} - {max(ws):.1f} m, median {np.median(ws):.1f} m")


# ═══════════════════════════════════════════════════════════════════════════════
# GPU-accelerated variants (torch + GPUSpatialGrid)
# ═══════════════════════════════════════════════════════════════════════════════

def _select_device():
    """Return a CUDA device if torch + GPU available, else None."""
    if not _HAS_TORCH:
        return None
    if torch.cuda.is_available():
        return torch.device("cuda")
    return None


def _gpu_pip_filter(grid, idx_gpu, utm_polygon, min_pts, pip_radius=0.0):
    """GPU radius indices → CPU point-in-polygon → filtered GPU indices.

    Args:
        grid: GPUSpatialGrid (sorted x/y arrays)
        idx_gpu: 1-D long tensor of indices into grid's sorted arrays
        utm_polygon: Nx2 numpy array of polygon vertices (UTM)
        min_pts: minimum points required after filtering
        pip_radius: buffer around polygon boundary (metres)

    Returns:
        (inside_idx_gpu, inside_z_gpu) or (None, None) if too few points.
    """
    pts_xy = torch.stack([grid.x[idx_gpu], grid.y[idx_gpu]], dim=1).cpu().numpy()
    path = MplPath(utm_polygon)
    mask_np = path.contains_points(pts_xy, radius=pip_radius)
    if mask_np.sum() < min_pts:
        return None, None
    mask_t = torch.from_numpy(mask_np).to(grid.device)
    inside_idx = idx_gpu[mask_t]
    return inside_idx, grid.z[inside_idx]


def lidar_building_heights_gpu(features, grid, wgs_to_utm,
                                min_height=2.0, min_points=10, buffer_m=5.0,
                                pip_radius=0.0):
    """GPU-accelerated building height extraction.

    Uses GPUSpatialGrid.query_radius() + torch.sort for Z percentiles.
    Point-in-polygon remains on CPU (matplotlib Path, C-optimized).
    """
    buildings = [f for f in features if f["properties"].get("class") == "osm_building"]
    print(f"  Processing {len(buildings)} buildings (GPU)...")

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

        # GPU radius query
        idx_gpu = grid.query_radius(cx, cy, diag / 2 + buffer_m)
        if len(idx_gpu) < min_points:
            skipped_few += 1
            continue

        # Point-in-polygon (CPU) → back to GPU
        inside_idx, zz = _gpu_pip_filter(grid, idx_gpu, utm_coords, min_points,
                                         pip_radius=pip_radius)
        if inside_idx is None:
            skipped_few += 1
            continue

        # Z percentiles via torch.sort
        zz_sorted = torch.sort(zz).values
        n = len(zz_sorted)
        ground_z = float(zz_sorted[max(0, int(n * 0.05))])
        roof_z = float(zz_sorted[min(n - 1, int(n * 0.95))])
        height_m = roof_z - ground_z
        if height_m < min_height:
            skipped_low += 1
            continue

        area_m2 = shoelace_area_np(utm_coords)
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
                "source": "beexact",
                "housenumber": src_props.get("housenumber"),
                "street": src_props.get("street"),
                "address": src_props.get("address"),
                "name": src_props.get("name"),
                "utm_x": round(float(cx), 2),
                "utm_y": round(float(cy), 2),
            },
        })

        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{len(buildings)}, {len(osm_3d)} valid")

    print(f"  → {len(osm_3d)} osm_3d (skip: {skipped_few} few pts, {skipped_low} low height)")
    return osm_3d


def measure_cross_section_gpu(cx, cy, dx, dy, grid,
                               max_half=15.0, bin_size=0.5, max_z_std=0.15):
    """GPU cross-section measurement using GPUSpatialGrid + scatter_add_."""
    dev = grid.device
    nx, ny = -dy, dx

    idx = grid.query_radius(cx, cy, max_half + 2.0)
    if len(idx) < 20:
        return None, None

    px = grid.x[idx] - cx
    py = grid.y[idx] - cy
    perp = px * nx + py * ny
    tang = px * dx + py * dy
    strip = torch.abs(tang) < 2.0
    if strip.sum() < 10:
        return None, None

    perp = perp[strip]
    pz = grid.z[idx[strip]]

    # GPU binning with scatter_add_
    n_bins = int(2 * max_half / bin_size)
    bin_idx = ((perp + max_half) / bin_size).long()
    valid = (bin_idx >= 0) & (bin_idx < n_bins)
    bin_idx = bin_idx[valid]
    pz = pz[valid]

    if len(bin_idx) == 0:
        return None, None

    ones = torch.ones(len(bin_idx), dtype=torch.float64, device=dev)
    bin_counts = torch.zeros(n_bins, dtype=torch.float64, device=dev)
    bin_z_sum = torch.zeros(n_bins, dtype=torch.float64, device=dev)
    bin_z_sq = torch.zeros(n_bins, dtype=torch.float64, device=dev)

    bin_counts.scatter_add_(0, bin_idx, ones)
    bin_z_sum.scatter_add_(0, bin_idx, pz)
    bin_z_sq.scatter_add_(0, bin_idx, pz * pz)

    has_data = bin_counts >= 2

    bin_z_mean = torch.full((n_bins,), float('nan'), dtype=torch.float64, device=dev)
    bin_z_std_t = torch.full((n_bins,), 999.0, dtype=torch.float64, device=dev)

    data_idx = has_data.nonzero(as_tuple=True)[0]
    if len(data_idx) == 0:
        return None, None

    counts_d = bin_counts[data_idx]
    mean_d = bin_z_sum[data_idx] / counts_d
    var_d = bin_z_sq[data_idx] / counts_d - mean_d ** 2
    std_d = torch.sqrt(torch.clamp(var_d, min=0))

    bin_z_mean[data_idx] = mean_d
    bin_z_std_t[data_idx] = std_d

    center = n_bins // 2
    lo, hi = max(0, center - 3), min(n_bins, center + 4)
    center_mask = has_data[lo:hi] & (bin_z_std_t[lo:hi] <= max_z_std)
    if not center_mask.any():
        return None, None

    ground = float(torch.median(bin_z_mean[lo:hi][center_mask]))

    flat = has_data & (bin_z_std_t <= max_z_std) & (torch.abs(bin_z_mean - ground) <= 0.20)

    # Edge detection (CPU scalars — tiny loop)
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

    width = (right - left + 1) * bin_size
    return (width, ground) if width >= 2.0 else (None, None)


def lidar_road_widths_gpu(features, grid_ground, transformer,
                           laz_extent, spacing=5.0):
    """GPU-accelerated road width measurement.

    Uses GPUSpatialGrid for radius queries + scatter_add_ for binning.
    """
    MAX_WIDTH_BY_HIGHWAY = {
        "motorway": 30.0, "trunk": 25.0, "primary": 16.0,
        "secondary": 14.0, "tertiary": 12.0, "unclassified": 10.0,
        "residential": 10.0, "service": 8.0, "living_street": 8.0,
        "pedestrian": 8.0, "track": 5.0, "path": 3.0,
        "footway": 3.0, "cycleway": 4.0,
    }
    DEFAULT_MAX_WIDTH = 12.0

    roads = [f for f in features if f["properties"].get("class") == "road"]
    print(f"  Processing {len(roads)} roads (GPU)...")

    lx_min, lx_max, ly_min, ly_max = laz_extent
    updated = 0
    skipped = 0
    capped = 0

    for feat in roads:
        coords = feat["geometry"]["coordinates"]
        utm_coords = [transformer.transform(lon, lat) for lon, lat in coords]
        utm_arr = np.array(utm_coords)
        cx_mean, cy_mean = utm_arr[:, 0].mean(), utm_arr[:, 1].mean()

        if cx_mean < lx_min or cx_mean > lx_max or cy_mean < ly_min or cy_mean > ly_max:
            skipped += 1
            continue

        samples = sample_centerline(utm_coords, spacing)
        if len(samples) == 0:
            skipped += 1
            continue

        widths, ground_zs = [], []
        for sx, sy, sdx, sdy in samples:
            w, gz_val = measure_cross_section_gpu(
                sx, sy, sdx, sdy, grid_ground)
            if w is not None:
                widths.append(w)
                ground_zs.append(gz_val)

        if not widths:
            skipped += 1
            continue

        raw_width = float(np.median(widths))
        highway = feat["properties"].get("highway", "")
        max_w = MAX_WIDTH_BY_HIGHWAY.get(highway, DEFAULT_MAX_WIDTH)

        if raw_width > max_w:
            capped += 1
            width_m = max_w
        else:
            width_m = raw_width

        feat["properties"]["width_m"] = round(width_m, 1)
        feat["properties"]["width_raw_m"] = round(raw_width, 1)
        feat["properties"]["width_std"] = round(float(np.std(widths)), 1)
        feat["properties"]["ground_z"] = round(float(np.median(ground_zs)), 1)
        feat["properties"]["n_cross_sections"] = len(widths)
        updated += 1

    print(f"  → {updated} roads with width (skip: {skipped}, capped: {capped})")
    if updated:
        ws = [f["properties"]["width_m"] for f in roads if "width_m" in f["properties"]]
        print(f"  Width range: {min(ws):.1f} - {max(ws):.1f} m, median {np.median(ws):.1f} m")


# ═══════════════════════════════════════════════════════════════════════════════
# Main pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def run_pipeline(run_name, laz_dir, geojson_path, min_height=2.0, spacing=5.0,
                 date_prefix=None, use_gpu=True, low_threshold=False,
                 google_api_key=None):
    t_total = time.time()

    # Low-threshold mode: buffered polygon (1.5m) + fewer min points (5)
    # Negative radius expands closed polygons in matplotlib Path
    pip_radius = -1.5 if low_threshold else 0.0
    bld_min_pts = 5 if low_threshold else 10
    if low_threshold:
        print(f"  Low-threshold mode: pip_radius={pip_radius}m, min_points={bld_min_pts}")

    # Resolve GPU availability
    device = _select_device() if use_gpu else None
    use_gpu = device is not None
    print(f"  Mode: {'GPU (' + str(device) + ')' if use_gpu else 'CPU'}")

    # ── Step 1: Load LAZ, get coverage bbox ──
    print(f"\n[1/4] Loading LiDAR ({run_name})...")
    laz_path = find_laz_file(laz_dir, run_name)

    if use_gpu:
        from pathlib import Path as _Path
        x_t, y_t, z_t, _i_t = load_laz_to_gpu(_Path(laz_path), device)
        laz_extent = (float(x_t.min()), float(x_t.max()),
                      float(y_t.min()), float(y_t.max()))
        # Also keep numpy arrays for OSM-related operations
        x, y, z = x_t.cpu().numpy(), y_t.cpu().numpy(), z_t.cpu().numpy()
        del _i_t
    else:
        x, y, z = load_laz(laz_path)
        laz_extent = (float(x.min()), float(x.max()),
                      float(y.min()), float(y.max()))

    print(f"  UTM extent: X [{laz_extent[0]:.0f}, {laz_extent[1]:.0f}] "
          f"Y [{laz_extent[2]:.0f}, {laz_extent[3]:.0f}]")

    # Convert UTM extent to WGS84 for Overpass
    utm_to_wgs = pyproj.Transformer.from_crs("EPSG:32632", "EPSG:4326", always_xy=True)
    wgs_to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32632", always_xy=True)

    lon_min, lat_min = utm_to_wgs.transform(laz_extent[0], laz_extent[2])
    lon_max, lat_max = utm_to_wgs.transform(laz_extent[1], laz_extent[3])
    bbox = (lat_min, lon_min, lat_max, lon_max)
    print(f"  WGS84 bbox: [{lat_min:.4f}, {lon_min:.4f}] → [{lat_max:.4f}, {lon_max:.4f}]")

    # ── Step 2: Download OSM ──
    print(f"\n[2/4] Downloading OSM data...")
    osm_data = query_overpass_combined(bbox)
    elements = osm_data.get("elements", [])
    nodes = build_node_index(elements)
    print(f"  {len(nodes)} nodes")

    raw_buildings = extract_buildings(elements, nodes)
    raw_roads = extract_roads(elements, nodes)
    addr_nodes = extract_address_nodes(elements)
    print(f"  {len(raw_buildings)} buildings, {len(raw_roads)} roads, {len(addr_nodes)} address nodes")

    building_features = build_building_features(raw_buildings, wgs_to_utm)
    road_features = build_road_features(raw_roads, wgs_to_utm)

    # Assign addresses: Google Maps (default) or OSM addr nodes (fallback)
    if google_api_key:
        google_geocode_addresses(building_features, google_api_key)
    else:
        assign_addresses(building_features, addr_nodes, wgs_to_utm)

    # Filter features outside LAZ coverage
    all_features = []
    removed = 0
    for feat in building_features + road_features:
        utm_x = feat["properties"].get("utm_x", 0)
        utm_y = feat["properties"].get("utm_y", 0)
        if (laz_extent[0] <= utm_x <= laz_extent[1] and
                laz_extent[2] <= utm_y <= laz_extent[3]):
            all_features.append(feat)
        else:
            removed += 1

    n_bld = sum(1 for f in all_features if f["properties"]["class"] == "osm_building")
    n_road = sum(1 for f in all_features if f["properties"]["class"] == "road")
    print(f"  In coverage: {n_bld} buildings, {n_road} roads (removed {removed})")

    # ── Step 3: LiDAR building heights ──
    if use_gpu:
        print(f"\n[3/4] LiDAR building heights (GPU)...")
        t0 = time.time()
        grid_all = GPUSpatialGrid(x_t, y_t, z_t, None, 3.0)
        print(f"  GPUSpatialGrid (all points) built in {time.time() - t0:.1f}s")

        osm_3d_features = lidar_building_heights_gpu(
            all_features, grid_all, wgs_to_utm, min_height=min_height,
            min_points=bld_min_pts, pip_radius=pip_radius)
        all_features.extend(osm_3d_features)

        del grid_all
        torch.cuda.empty_cache()
    else:
        print(f"\n[3/4] LiDAR building heights...")
        t0 = time.time()
        tree_all = cKDTree(np.column_stack([x, y]), leafsize=64,
                           compact_nodes=False, balanced_tree=False)
        print(f"  cKDTree (all points) built in {time.time() - t0:.1f}s")

        osm_3d_features = lidar_building_heights(
            all_features, tree_all, x, y, z, wgs_to_utm,
            min_height=min_height, min_points=bld_min_pts,
            pip_radius=pip_radius)
        all_features.extend(osm_3d_features)

    # ── Step 4: LiDAR road widths ──
    if use_gpu:
        print(f"\n[4/4] LiDAR road widths (GPU)...")
        ground_z_global = float(np.percentile(z, 10))
        ground_mask_t = z_t <= (ground_z_global + 1.0)
        gx_t = x_t[ground_mask_t]
        gy_t = y_t[ground_mask_t]
        gz_t = z_t[ground_mask_t]
        print(f"  Ground points: {len(gx_t):,}/{len(x_t):,} "
              f"({100*len(gx_t)/len(x_t):.0f}%)")

        t0 = time.time()
        grid_ground = GPUSpatialGrid(gx_t, gy_t, gz_t, None, 3.0)
        print(f"  GPUSpatialGrid (ground) built in {time.time() - t0:.1f}s")

        lidar_road_widths_gpu(all_features, grid_ground, wgs_to_utm,
                              laz_extent, spacing=spacing)

        del grid_ground, gx_t, gy_t, gz_t, x_t, y_t, z_t
        torch.cuda.empty_cache()
    else:
        print(f"\n[4/4] LiDAR road widths...")
        ground_z_global = np.percentile(z, 10)
        ground_mask = z <= (ground_z_global + 1.0)
        gx, gy, gz = x[ground_mask], y[ground_mask], z[ground_mask]
        print(f"  Ground points: {len(gx):,}/{len(x):,} ({100*len(gx)/len(x):.0f}%)")

        t0 = time.time()
        tree_ground = cKDTree(np.column_stack([gx, gy]), leafsize=64,
                              compact_nodes=False, balanced_tree=False)
        print(f"  cKDTree (ground) built in {time.time() - t0:.1f}s")

        lidar_road_widths(all_features, tree_ground, gx, gy, gz, wgs_to_utm,
                          laz_extent, spacing=spacing)

    # ── Save main geojson ──
    print(f"\nSaving to {geojson_path}...")
    os.makedirs(os.path.dirname(geojson_path), exist_ok=True)

    props = {
            "run": run_name,
            "created": datetime.now(timezone.utc).isoformat(),
            "pipeline": "gBuild",
            "laz_extent_utm": list(laz_extent),
            "bbox_wgs84": [round(lon_min, 6), round(lat_min, 6),
                           round(lon_max, 6), round(lat_max, 6)],
    }
    if date_prefix:
        props["date"] = date_prefix
    output = {
        "type": "FeatureCollection",
        "properties": props,
        "features": [f for f in all_features
                     if f["properties"]["class"] != "osm_building"],
    }

    with open(geojson_path, "w") as f:
        json.dump(output, f)

    # ── Save building.geojson (all buildings with address as subclass) ──
    building_path = os.path.join(os.path.dirname(geojson_path), "building.geojson")
    print(f"Saving to {building_path}...")

    # Index osm_3d by centroid for 3D enrichment
    osm_3d_feats = [f for f in all_features if f["properties"]["class"] in ("osm_3d", "building")]
    osm_3d_by_pos = {}
    for f3 in osm_3d_feats:
        osm_3d_by_pos[(f3["properties"]["utm_x"], f3["properties"]["utm_y"])] = f3

    bld_features = []
    for idx, feat in enumerate(all_features):
        if feat["properties"]["class"] != "osm_building":
            continue
        sp = feat["properties"]
        bx, by = sp["utm_x"], sp["utm_y"]

        # Find matching osm_3d by nearest centroid
        best_3d, best_dist = None, 999.0
        for (x3, y3), f3 in osm_3d_by_pos.items():
            d = math.sqrt((bx - x3)**2 + (by - y3)**2)
            if d < best_dist:
                best_dist = d
                best_3d = f3

        np_ = {
            "id": f"building_{idx + 1:04d}",
            "class": "building",
            "osm_id": sp.get("osm_id"),
            "building_type": sp.get("building_type", "yes"),
            "name": sp.get("name"),
            "housenumber": sp.get("housenumber"),
            "street": sp.get("street"),
            "address": sp.get("address"),
            "area_m2": sp.get("area_m2"),
            "source": "beexact",
            "address_source": sp.get("address_source", "osm"),
            "utm_x": bx, "utm_y": by,
            "has_3d": False,
        }

        # Enrich with 3D data if matched
        if best_3d and best_dist < 1.0:
            p3 = best_3d["properties"]
            np_["height_m"] = p3.get("height_m")
            np_["ground_z"] = p3.get("ground_z")
            np_["roof_z"] = p3.get("roof_z")
            np_["n_lidar_points"] = p3.get("n_lidar_points")
            np_["has_3d"] = True

        # Subclass = "Via Nome N" or "no_number"
        addr = np_.get("address")
        np_["subclass"] = addr if addr else "no_number"

        bld_features.append({
            "type": "Feature",
            "geometry": feat["geometry"],
            "properties": np_,
        })

    bld_features.sort(key=lambda f: (
        f["properties"].get("street") or "",
        f["properties"].get("housenumber") or "",
    ))

    n_with_addr = sum(1 for f in bld_features if f["properties"]["subclass"] != "no_number")
    n_with_3d = sum(1 for f in bld_features if f["properties"]["has_3d"])
    bld_output = {
        "type": "FeatureCollection",
        "properties": {
            "run": run_name,
            "source": "gBuild",
            "created": datetime.now(timezone.utc).isoformat(),
            "total_features": len(bld_features),
            "with_3d": n_with_3d,
            "with_address": n_with_addr,
        },
        "features": bld_features,
    }

    with open(building_path, "w") as f:
        json.dump(bld_output, f)

    print(f"  {len(bld_features)} buildings ({n_with_addr} with address, {n_with_3d} with 3D)")

    # Summary
    counts = Counter(f["properties"]["class"] for f in all_features)
    total_time = time.time() - t_total

    print(f"\n{'='*50}")
    print(f"  Pipeline complete in {total_time:.1f}s")
    print(f"  Output: {geojson_path}")
    for cls, n in sorted(counts.items()):
        print(f"  {cls:20s} {n:4d}")
    print(f"  {'TOTAL':20s} {sum(counts.values()):4d}")
    print(f"{'='*50}\n")


def main():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dep"))
    from nw_config import load_config

    parser = argparse.ArgumentParser(description="Unified OSM + LiDAR pipeline")
    parser.add_argument("--run", default="Run08", help="Run name for LAZ file")
    parser.add_argument("--laz-dir", default="/workspace/runs/LAZ")
    parser.add_argument("--output-dir", default="/workspace/new_world/geojson",
                        help="Output directory (default: geojson/)")
    parser.add_argument("--min-height", type=float, default=2.0)
    parser.add_argument("--spacing", type=float, default=5.0,
                        help="Road cross-section spacing (m)")
    parser.add_argument("--no-gpu", action="store_true",
                        help="Force CPU mode (skip GPU acceleration)")
    parser.add_argument("--low-threshold", action="store_true",
                        help="Relaxed building detection: buffered polygon 1.5m + min 5 pts")
    parser.add_argument("--no-google", action="store_true",
                        help="Skip Google Maps geocoding, use OSM addr nodes only")
    args = parser.parse_args()

    # Load Google Maps API key (default: enabled)
    google_api_key = None
    if not args.no_google:
        try:
            cfg = load_config()
            google_api_key = cfg.api_key("google_maps_api_key")
            print(f"  Google Maps geocoding: enabled")
        except (FileNotFoundError, KeyError) as e:
            print(f"  Google Maps geocoding: disabled ({e})")

    # Extract date from LAZ/run dir name → ddmmyy prefix
    laz_path = find_laz_file(args.laz_dir, args.run)
    date_prefix = extract_run_date(os.path.basename(laz_path))
    if date_prefix:
        geojson_name = f"{date_prefix}_{args.run}.geojson"
        print(f"  Date prefix: {date_prefix} (from {os.path.basename(laz_path)})")
    else:
        geojson_name = f"{args.run}.geojson"
    geojson_path = os.path.join(args.output_dir, geojson_name)

    run_pipeline(
        run_name=args.run,
        laz_dir=args.laz_dir,
        geojson_path=geojson_path,
        min_height=args.min_height,
        spacing=args.spacing,
        date_prefix=date_prefix,
        use_gpu=not args.no_gpu,
        low_threshold=args.low_threshold,
        google_api_key=google_api_key,
    )


if __name__ == "__main__":
    main()
