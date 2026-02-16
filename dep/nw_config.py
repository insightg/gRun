"""
Centralized configuration loader for new_world.

Usage:
    from nw_config import load_config
    cfg = load_config()                       # default nw_config.ini
    cfg = load_config("/path/to/custom.ini")  # custom INI

    # Typed access via frozen dataclasses
    cfg.paths.runs_dir          # Path("/workspace/runs")
    cfg.sam3.min_score          # 0.15
    cfg.panoramic.image_width   # 16000

    # Lazy-loaded API key
    cfg.api_key("openrouter")   # reads from api_keys.json on first call

    # Raw ConfigParser escape hatch
    cfg.raw["classification"]["sample_size"]
"""

from __future__ import annotations

import configparser
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Section dataclasses (frozen for safety)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PathsConfig:
    runs_dir: Path
    project_dir: Path
    output_geojson_dir: Path
    prompt_file: Path
    prompt_file_main: Path
    api_keys_file: Path
    sam3_repo: Path


@dataclass(frozen=True)
class PanoramicConfig:
    image_width: int
    image_height: int
    subfolder_images: str
    subfolder_import: str
    image_pattern: str


@dataclass(frozen=True)
class Sam3Config:
    device: str
    min_score: float
    simplify_eps: float
    min_contour_area: int
    n_tiles: int
    tile_overlap: float
    crop_top: float
    crop_bottom: float


@dataclass(frozen=True)
class ApiConfig:
    url: str
    model: str
    concurrent_requests: int
    timeout: int
    max_retries: int


@dataclass(frozen=True)
class ImageProcessingConfig:
    max_crop_size: int
    jpeg_quality: int
    crop_padding: float


@dataclass(frozen=True)
class GeoJsonConfig:
    coord_precision: int


@dataclass(frozen=True)
class ClassificationConfig:
    sample_size: int
    temperature: float
    max_tokens: int


@dataclass(frozen=True)
class LidarConfig:
    laz_dir: Path
    crs_epsg: int
    max_distance: float
    outlier_sigma: float
    min_points: int


# ---------------------------------------------------------------------------
# Main config container
# ---------------------------------------------------------------------------

class NWConfig:
    """Top-level config object with typed section accessors."""

    def __init__(self, cp: configparser.ConfigParser):
        self._cp = cp
        self._api_keys: dict | None = None

        self.paths = PathsConfig(
            runs_dir=Path(cp.get("paths", "runs_dir")),
            project_dir=Path(cp.get("paths", "project_dir")),
            output_geojson_dir=Path(cp.get("paths", "output_geojson_dir")),
            prompt_file=Path(cp.get("paths", "prompt_file")),
            prompt_file_main=Path(cp.get("paths", "prompt_file_main")),
            api_keys_file=Path(cp.get("paths", "api_keys_file")),
            sam3_repo=Path(cp.get("paths", "sam3_repo")),
        )

        self.panoramic = PanoramicConfig(
            image_width=cp.getint("panoramic", "image_width"),
            image_height=cp.getint("panoramic", "image_height"),
            subfolder_images=cp.get("panoramic", "subfolder_images"),
            subfolder_import=cp.get("panoramic", "subfolder_import"),
            image_pattern=cp.get("panoramic", "image_pattern"),
        )

        self.sam3 = Sam3Config(
            device=cp.get("sam3", "device"),
            min_score=cp.getfloat("sam3", "min_score"),
            simplify_eps=cp.getfloat("sam3", "simplify_eps"),
            min_contour_area=cp.getint("sam3", "min_contour_area"),
            n_tiles=cp.getint("sam3", "n_tiles"),
            tile_overlap=cp.getfloat("sam3", "tile_overlap"),
            crop_top=cp.getfloat("sam3", "crop_top"),
            crop_bottom=cp.getfloat("sam3", "crop_bottom"),
        )

        self.api = ApiConfig(
            url=cp.get("api", "url"),
            model=cp.get("api", "model"),
            concurrent_requests=cp.getint("api", "concurrent_requests"),
            timeout=cp.getint("api", "timeout"),
            max_retries=cp.getint("api", "max_retries"),
        )

        self.image_processing = ImageProcessingConfig(
            max_crop_size=cp.getint("image_processing", "max_crop_size"),
            jpeg_quality=cp.getint("image_processing", "jpeg_quality"),
            crop_padding=cp.getfloat("image_processing", "crop_padding"),
        )

        self.geojson = GeoJsonConfig(
            coord_precision=cp.getint("geojson", "coord_precision"),
        )

        self.classification = ClassificationConfig(
            sample_size=cp.getint("classification", "sample_size"),
            temperature=cp.getfloat("classification", "temperature"),
            max_tokens=cp.getint("classification", "max_tokens"),
        )

        self.lidar = LidarConfig(
            laz_dir=Path(cp.get("lidar", "laz_dir")),
            crs_epsg=cp.getint("lidar", "crs_epsg"),
            max_distance=cp.getfloat("lidar", "max_distance"),
            outlier_sigma=cp.getfloat("lidar", "outlier_sigma"),
            min_points=cp.getint("lidar", "min_points"),
        )

    @property
    def raw(self) -> configparser.ConfigParser:
        """Escape hatch: direct access to the underlying ConfigParser."""
        return self._cp

    def api_key(self, service: str) -> str:
        """Lazy-load an API key from the JSON file specified in [paths].api_keys_file."""
        if self._api_keys is None:
            keys_path = self.paths.api_keys_file
            if not keys_path.exists():
                raise FileNotFoundError(f"API keys file not found: {keys_path}")
            self._api_keys = json.loads(keys_path.read_text())
        key = self._api_keys.get(service)
        if key is None:
            raise KeyError(f"No API key for service '{service}' in {self.paths.api_keys_file}")
        return key


# ---------------------------------------------------------------------------
# Singleton loader
# ---------------------------------------------------------------------------

_DEFAULT_INI = Path(__file__).parent / "nw_config.ini"
_instance: NWConfig | None = None


def load_config(ini_path: str | Path | None = None) -> NWConfig:
    """
    Load and return the NWConfig singleton.

    On first call (or when ini_path differs from the cached one), reads the
    INI file and builds the config.  Subsequent calls return the cached instance.
    Pass a different ini_path to force a reload.
    """
    global _instance

    if ini_path is not None:
        path = Path(ini_path)
    else:
        path = _DEFAULT_INI

    # Return cached if same path
    if _instance is not None and getattr(_instance, "_source_path", None) == path:
        return _instance

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    cp = configparser.ConfigParser()
    cp.read(path)

    _instance = NWConfig(cp)
    _instance._source_path = path  # type: ignore[attr-defined]
    return _instance
