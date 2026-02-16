#!/usr/bin/env python3
"""gTrackVerify.py — Validate tracked object clusters via VLM.

Reads a triangulated geojson with per-cluster observation arrays,
crops each detection from the panoramic images, sends the crop strip
to Gemini to verify all crops show the same physical object.

Removes clusters (or individual observations) that Gemini flags as
containing different objects.

Usage:
    python scripts/build/gTrackVerify.py \
        --input /tmp/via_cdp_aztrack_tri_2.geojson \
        --run Run08 \
        --output /tmp/via_cdp_aztrack_verified.geojson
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
from pathlib import Path

import httpx
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent / "dep"))
from nw_config import load_config

# ═══════════════════════════════════════════════════════════════════════════════
# Crop helpers
# ═══════════════════════════════════════════════════════════════════════════════

CROP_PAD = 30       # pixels padding around bbox
TARGET_H = 512      # normalize crop height
MAX_STRIP_W = 2048  # max strip width for API


def crop_observation(img_dir: Path, obs: dict, img_cache: dict) -> Image.Image | None:
    """Crop a single observation bbox from the panoramic image."""
    img_name = obs["source_image"]
    if img_name not in img_cache:
        img_path = img_dir / img_name
        if not img_path.exists():
            return None
        img_cache[img_name] = Image.open(img_path)
    img = img_cache[img_name]
    w_img, h_img = img.size

    b = obs["bbox"]
    x1 = max(0, int(b[0]) - CROP_PAD)
    y1 = max(0, int(b[1]) - CROP_PAD)
    x2 = min(w_img, int(b[2]) + CROP_PAD)
    y2 = min(h_img, int(b[3]) + CROP_PAD)

    crop = img.crop((x1, y1, x2, y2))

    # Draw bbox outline
    draw = ImageDraw.Draw(crop)
    bx1, by1 = int(b[0]) - x1, int(b[1]) - y1
    bx2, by2 = int(b[2]) - x1, int(b[3]) - y1
    draw.rectangle([bx1, by1, bx2, by2], outline="lime", width=2)

    return crop


def make_strip(crops: list[Image.Image]) -> Image.Image:
    """Compose crops into a horizontal strip, normalized to same height."""
    margin = 6
    resized = []
    for crop in crops:
        cw, ch = crop.size
        scale = TARGET_H / ch
        new_w = max(1, int(cw * scale))
        resized.append(crop.resize((new_w, TARGET_H), Image.LANCZOS))

    total_w = sum(c.width for c in resized) + margin * (len(resized) + 1)

    # Add numbered labels
    strip = Image.new("RGB", (total_w, TARGET_H + 30), (30, 30, 30))
    draw = ImageDraw.Draw(strip)
    x = margin
    for i, crop in enumerate(resized):
        strip.paste(crop, (x, 0))
        draw.text((x + 2, TARGET_H + 4), f"#{i+1}", fill=(200, 200, 200))
        x += crop.width + margin

    # Scale down if too wide
    if strip.width > MAX_STRIP_W:
        scale = MAX_STRIP_W / strip.width
        strip = strip.resize((MAX_STRIP_W, max(1, int(strip.height * scale))), Image.LANCZOS)

    return strip


def strip_to_b64(strip: Image.Image, quality: int = 80) -> str:
    buf = io.BytesIO()
    strip.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ═══════════════════════════════════════════════════════════════════════════════
# Gemini API
# ═══════════════════════════════════════════════════════════════════════════════

PROMPT = """\
You are verifying object tracking across consecutive street-view panoramic images.

This image shows a horizontal strip of numbered crops (#1, #2, #3, ...) extracted \
from consecutive panoramic images along a road. Each crop is supposed to show the \
SAME physical object (e.g., a lamp post, a sign) as seen from different camera positions.

Your task: determine if ALL crops show the same single physical object, or if some \
crops show a DIFFERENT object.

Rules:
- The same object will look slightly different from each angle — that's expected.
- The object may appear at different scales (closer/farther) — that's normal.
- A DIFFERENT object means a physically separate structure (e.g., a different pole, \
a different sign on a different location).
- If one crop shows a much larger scene with multiple objects, it likely captured \
the wrong object.

Respond with ONLY a JSON object (no markdown fences):
{
  "same_object": true/false,
  "confidence": 0.0-1.0,
  "reason": "brief explanation",
  "outliers": []
}

If same_object is false, list the 1-based crop numbers that don't belong in "outliers", \
e.g. [3, 5]. Keep the majority group and flag the minority as outliers.
"""


async def verify_cluster(
    client: httpx.AsyncClient,
    strip_b64: str,
    cluster_id: str,
    api_url: str,
    api_model: str,
    api_key: str,
    semaphore: asyncio.Semaphore,
) -> dict:
    """Send a crop strip to Gemini and parse the verification result."""
    payload = {
        "model": api_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT},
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
                resp = await client.post(api_url, json=payload, headers=headers, timeout=60)
                if resp.status_code == 429:
                    wait = min(2 ** attempt * 2, 15)
                    print(f"  [{cluster_id}] Rate limited, wait {wait}s")
                    await asyncio.sleep(wait)
                    continue
                if resp.status_code != 200:
                    print(f"  [{cluster_id}] HTTP {resp.status_code}: {resp.text[:120]}")
                    if attempt < 2:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    return {"same_object": True, "confidence": 0, "reason": "API error", "outliers": []}

                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                # Parse JSON from response
                text = content.strip()
                if "```" in text:
                    lines = text.split("\n")
                    lines = [l for l in lines if not l.strip().startswith("```")]
                    text = "\n".join(lines)
                return json.loads(text)

            except (httpx.TimeoutException, httpx.ConnectError) as e:
                print(f"  [{cluster_id}] Network error (attempt {attempt + 1}): {e}")
                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)
                    continue
                return {"same_object": True, "confidence": 0, "reason": "timeout", "outliers": []}
            except (json.JSONDecodeError, KeyError) as e:
                print(f"  [{cluster_id}] Parse error: {e} — raw: {content[:200]}")
                return {"same_object": True, "confidence": 0, "reason": "parse error", "outliers": []}

    return {"same_object": True, "confidence": 0, "reason": "max retries", "outliers": []}


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def find_run_dir(run_query: str, cfg) -> Path:
    runs_dir = cfg.paths.runs_dir
    exact = runs_dir / run_query
    if exact.is_dir():
        return exact
    for d in sorted(runs_dir.iterdir()):
        if d.is_dir() and run_query.lower() in d.name.lower():
            return d
    raise FileNotFoundError(f"No run directory matching '{run_query}' in {runs_dir}")


async def main():
    parser = argparse.ArgumentParser(description="Verify tracked clusters via VLM")
    parser.add_argument("--input", required=True, help="Triangulated geojson with observations")
    parser.add_argument("--run", required=True, help="Run name or query")
    parser.add_argument("--output", required=True, help="Output geojson path")
    parser.add_argument("--config", default=None)
    parser.add_argument("--model", default=None, help="Override API model")
    parser.add_argument("--concurrent", type=int, default=5)
    args = parser.parse_args()

    cfg = load_config()
    run_dir = find_run_dir(args.run, cfg)
    img_dir = run_dir / cfg.panoramic.subfolder_images

    api_url = cfg.api.url
    api_model = args.model or cfg.api.model
    api_key = cfg.api_key("openrouter_api_key")

    # Load input
    with open(args.input) as f:
        data = json.load(f)

    tri_features = [f for f in data["features"] if f["properties"].get("layer") == "triangulated"]
    raw_features = [f for f in data["features"] if f["properties"].get("layer") != "triangulated"]

    print(f"gTrackVerify — {len(tri_features)} clusters to verify")
    print(f"  Model: {api_model}")
    print(f"  Images: {img_dir}")

    # Skip single-observation clusters (nothing to compare)
    to_verify = []
    auto_pass = []
    for feat in tri_features:
        obs = feat["properties"].get("observations", [])
        if len(obs) < 2:
            auto_pass.append(feat)
        else:
            to_verify.append(feat)

    print(f"  {len(to_verify)} clusters to check, {len(auto_pass)} auto-pass (single obs)")

    # Generate crop strips
    img_cache: dict[str, Image.Image] = {}
    strips: list[tuple[dict, str, list[dict]]] = []  # (feat, b64, obs_list)

    for feat in to_verify:
        obs_list = feat["properties"]["observations"]
        crops = []
        for obs in obs_list:
            crop = crop_observation(img_dir, obs, img_cache)
            if crop is not None:
                crops.append(crop)
        if len(crops) < 2:
            auto_pass.append(feat)
            continue
        strip = make_strip(crops)
        b64 = strip_to_b64(strip)
        strips.append((feat, b64, obs_list))

    # Close cached images
    for img in img_cache.values():
        img.close()
    img_cache.clear()

    print(f"  {len(strips)} strips ready\n")

    # Send to Gemini
    semaphore = asyncio.Semaphore(args.concurrent)
    t0 = time.time()

    async with httpx.AsyncClient() as client:
        tasks = []
        for feat, b64, obs_list in strips:
            cid = feat["properties"]["id"]
            tasks.append(verify_cluster(client, b64, cid, api_url, api_model, api_key, semaphore))

        results = await asyncio.gather(*tasks)

    elapsed = time.time() - t0
    print(f"\n  {len(results)} API calls in {elapsed:.1f}s")

    # Process results
    kept = list(auto_pass)
    removed = 0
    pruned = 0

    for (feat, _b64, obs_list), result in zip(strips, results):
        cid = feat["properties"]["id"]
        same = result.get("same_object", True)
        conf = result.get("confidence", 0)
        reason = result.get("reason", "")
        outliers = result.get("outliers", [])
        n_obs = len(obs_list)

        status = "PASS" if same else "FAIL"
        print(f"  {cid:25s}  {n_obs:2d} obs  {status}  conf={conf:.2f}  {reason}")
        if outliers:
            print(f"    outliers: {outliers}")

        if same:
            kept.append(feat)
        elif outliers and len(outliers) < len(obs_list):
            # Remove outlier observations, keep the rest
            outlier_set = set(o - 1 for o in outliers)  # 1-based → 0-based
            clean_obs = [o for i, o in enumerate(obs_list) if i not in outlier_set]
            if len(clean_obs) >= 2:
                feat["properties"]["observations"] = clean_obs
                feat["properties"]["n_views"] = len(clean_obs)
                feat["properties"]["vlm_pruned"] = len(outliers)
                kept.append(feat)
                pruned += len(outliers)
                print(f"    → pruned {len(outliers)} outliers, kept {len(clean_obs)} obs")
            else:
                removed += 1
                print(f"    → removed (too few obs after pruning)")
        else:
            removed += 1

    print(f"\n  Result: {len(kept)} kept, {removed} removed, {pruned} observations pruned")

    # Save output
    out_features = raw_features + kept
    out_data = {
        "type": "FeatureCollection",
        "properties": data.get("properties", {}),
        "features": out_features,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out_data, f)
    print(f"  Output: {out_path} ({len(out_features)} features)")


if __name__ == "__main__":
    asyncio.run(main())
