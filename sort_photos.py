#!/usr/bin/env python3
"""Sort photos from multiple folders into YYYY-MM_<event_name> folders.

Uses EXIF timestamps and GPS coordinates to cluster photos into events, then
optionally asks a local Ollama vision model to name each event from a small set
of representative sample photos.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import importlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from PIL import ExifTags, Image

try:
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
    HEIF_SUPPORTED = True
except ImportError:
    HEIF_SUPPORTED = False

_HEIF_INSTALL_ATTEMPTED = False


def ensure_heif_support(
    auto_install: bool = True,
    progress_cb: Callable[[str], None] | None = None,
) -> bool:
    """Ensure pillow-heif is registered, optionally auto-installing via pip once."""
    global HEIF_SUPPORTED, _HEIF_INSTALL_ATTEMPTED

    def _log(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    if HEIF_SUPPORTED:
        return True

    try:
        mod = importlib.import_module("pillow_heif")
        mod.register_heif_opener()
        HEIF_SUPPORTED = True
        return True
    except ImportError:
        pass

    if not auto_install or _HEIF_INSTALL_ATTEMPTED:
        return False

    _HEIF_INSTALL_ATTEMPTED = True
    _log("HEIC/HEIF photos detected; installing pillow-heif automatically...")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "pillow-heif"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        _log(f"Warning: could not run pip to install pillow-heif ({exc}); continuing without HEIF support.")
        return False

    if proc.returncode != 0:
        err_detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        summary = err_detail[-1] if err_detail else f"exit code {proc.returncode}"
        _log(
            f"Warning: automatic pillow-heif install failed ({summary}); "
            "continuing without HEIF support."
        )
        return False

    try:
        importlib.invalidate_caches()
        mod = importlib.import_module("pillow_heif")
        mod.register_heif_opener()
        HEIF_SUPPORTED = True
        _log("Installed pillow-heif successfully.")
        return True
    except ImportError as exc:
        _log(
            f"Warning: pillow-heif installed but could not be imported ({exc}); "
            "continuing without HEIF support."
        )
        return False

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".heic",
    ".heif",
    ".tiff",
    ".tif",
}

DEFAULT_MODEL = "qwen2.5vl:3b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_GAP_HOURS = 12.0
DEFAULT_GAP_KM = 25.0
MAX_MERGE_GAP_DAYS = 7  # small clusters are never merged across a longer gap
DEFAULT_MAX_SAMPLES = 4
MAX_SAMPLE_EDGE = 768
DEFAULT_RETRIES = 3
RETRY_EDGES = (640, 512, 384)  # image size for the 1st, 2nd, 3rd+ retry

RECOMMENDED_MODELS: list[dict[str, str]] = [
    {
        "name": "qwen2.5vl:3b",
        "size": "Small (~3B)",
        "notes": "Default. Strong small vision model with good balance of speed and naming quality.",
    },
    {
        "name": "qwen2.5vl:7b",
        "size": "Medium (~7B)",
        "notes": "Higher scene-recognition accuracy; requires more RAM/VRAM.",
    },
    {
        "name": "llama3.2-vision:11b",
        "size": "Large (~11B)",
        "notes": "Capable general vision model for machines with ample memory.",
    },
    {
        "name": "llava:7b",
        "size": "Medium (~7B)",
        "notes": "Widely available baseline vision model in Ollama.",
    },
    {
        "name": "moondream",
        "size": "Tiny (~1.8B)",
        "notes": "Very fast and lightweight; best for low-RAM or CPU-only setups.",
    },
]

# EXIF tag IDs
TAG_DATETIME = 306
TAG_MAKE = 271
TAG_MODEL = 272
TAG_EXIF_OFFSET = 34665
TAG_GPS_INFO = 34853
TAG_DATETIME_ORIGINAL = 36867
TAG_DATETIME_DIGITIZED = 36868

GPS_TAG_MAP = {tag_id: name for tag_id, name in ExifTags.GPSTAGS.items()}


@dataclass
class PhotoMetadata:
    path: Path
    taken_at: datetime | None = None
    date_source: str = "none"  # exif, exiftool, mtime, none
    latitude: float | None = None
    longitude: float | None = None
    camera_make: str | None = None
    camera_model: str | None = None
    width: int | None = None
    height: int | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "taken_at": self.taken_at.isoformat() if self.taken_at else None,
            "date_source": self.date_source,
            "latitude": round(self.latitude, 6) if self.latitude is not None else None,
            "longitude": round(self.longitude, 6) if self.longitude is not None else None,
            "camera_make": self.camera_make,
            "camera_model": self.camera_model,
            "width": self.width,
            "height": self.height,
        }


@dataclass
class EventCluster:
    cluster_id: int
    photos: list[PhotoMetadata] = field(default_factory=list)
    location_hint: str | None = None
    raw_event_name: str = ""
    folder_name: str = ""

    @property
    def start_time(self) -> datetime | None:
        times = [p.taken_at for p in self.photos if p.taken_at is not None]
        return min(times) if times else None

    @property
    def end_time(self) -> datetime | None:
        times = [p.taken_at for p in self.photos if p.taken_at is not None]
        return max(times) if times else None

    @property
    def centroid(self) -> tuple[float, float] | None:
        coords = [
            (p.latitude, p.longitude)
            for p in self.photos
            if p.latitude is not None and p.longitude is not None
        ]
        if not coords:
            return None
        lat = sum(c[0] for c in coords) / len(coords)
        lon = sum(c[1] for c in coords) / len(coords)
        return (lat, lon)


def scan_photos(input_dirs: list[Path], recursive: bool = True) -> list[Path]:
    """Scan one or more directories for supported image files."""
    seen: set[Path] = set()
    found: list[Path] = []
    for root in input_dirs:
        if not root.exists():
            raise FileNotFoundError(f"Input path does not exist: {root}")
        if root.is_file():
            candidates = [root]
        else:
            iterator = root.rglob("*") if recursive else root.glob("*")
            candidates = [p for p in iterator if p.is_file()]
        for path in sorted(candidates):
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(resolved)
    return found


def _parse_exif_datetime(value: Any) -> datetime | None:
    if not value:
        return None
    text = str(value).strip().rstrip("\x00")
    for fmt in (
        "%Y:%m:%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y:%m:%d %H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S",
    ):
        try:
            dt = datetime.strptime(text, fmt)
            if dt.tzinfo is not None:
                dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
            return dt
        except ValueError:
            continue
    return None


def _rational_to_float(val: Any) -> float:
    if isinstance(val, tuple) and len(val) == 2:
        num, den = val
        return float(num) / float(den) if den else 0.0
    return float(val)


def _dms_to_decimal(dms: Any, ref: str | None) -> float | None:
    try:
        if not dms or len(dms) != 3:
            return None
        degrees = _rational_to_float(dms[0])
        minutes = _rational_to_float(dms[1])
        seconds = _rational_to_float(dms[2])
        decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
        if ref and str(ref).strip().upper() in ("S", "W"):
            decimal = -abs(decimal)
        return decimal
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _extract_with_exiftool(path: Path) -> PhotoMetadata | None:
    """Optional metadata extraction via exiftool if installed."""
    if shutil.which("exiftool") is None:
        return None
    try:
        proc = subprocess.run(
            [
                "exiftool",
                "-j",
                "-n",
                "-DateTimeOriginal",
                "-CreateDate",
                "-ModifyDate",
                "-GPSLatitude",
                "-GPSLongitude",
                "-Make",
                "-Model",
                "-ImageWidth",
                "-ImageHeight",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        records = json.loads(proc.stdout)
        if not records:
            return None
        rec = records[0]
        dt = (
            _parse_exif_datetime(rec.get("DateTimeOriginal"))
            or _parse_exif_datetime(rec.get("CreateDate"))
            or _parse_exif_datetime(rec.get("ModifyDate"))
        )
        lat = rec.get("GPSLatitude")
        lon = rec.get("GPSLongitude")
        return PhotoMetadata(
            path=path,
            taken_at=dt,
            date_source="exiftool" if dt else "none",
            latitude=float(lat) if lat is not None else None,
            longitude=float(lon) if lon is not None else None,
            camera_make=str(rec["Make"]).strip() if rec.get("Make") else None,
            camera_model=str(rec["Model"]).strip() if rec.get("Model") else None,
            width=int(rec["ImageWidth"]) if rec.get("ImageWidth") else None,
            height=int(rec["ImageHeight"]) if rec.get("ImageHeight") else None,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def extract_metadata(
    path: Path,
    fallback_mtime: bool = False,
    use_exiftool: bool = False,
) -> PhotoMetadata:
    """Extract EXIF date, GPS coordinates, camera info, and dimensions."""
    if use_exiftool:
        et_meta = _extract_with_exiftool(path)
        if et_meta is not None:
            if et_meta.taken_at is None and fallback_mtime:
                et_meta.taken_at = datetime.fromtimestamp(path.stat().st_mtime)
                et_meta.date_source = "mtime"
            return et_meta

    meta = PhotoMetadata(path=path)
    try:
        with Image.open(path) as img:
            meta.width, meta.height = img.size
            exif = img.getexif()
            if exif:
                make = exif.get(TAG_MAKE)
                model = exif.get(TAG_MODEL)
                if make:
                    meta.camera_make = str(make).strip().rstrip("\x00")
                if model:
                    meta.camera_model = str(model).strip().rstrip("\x00")

                exif_ifd = exif.get_ifd(TAG_EXIF_OFFSET) if hasattr(exif, "get_ifd") else {}
                raw_dt = (
                    exif_ifd.get(TAG_DATETIME_ORIGINAL)
                    or exif_ifd.get(TAG_DATETIME_DIGITIZED)
                    or exif.get(TAG_DATETIME_ORIGINAL)
                    or exif.get(TAG_DATETIME)
                )
                parsed_dt = _parse_exif_datetime(raw_dt)
                if parsed_dt is not None:
                    meta.taken_at = parsed_dt
                    meta.date_source = "exif"

                gps_ifd = exif.get_ifd(TAG_GPS_INFO) if hasattr(exif, "get_ifd") else {}
                if not gps_ifd and TAG_GPS_INFO in exif and isinstance(exif[TAG_GPS_INFO], dict):
                    gps_ifd = exif[TAG_GPS_INFO]
                if gps_ifd:
                    gps_named = {
                        GPS_TAG_MAP.get(k, str(k)): v for k, v in gps_ifd.items()
                    }
                    lat = _dms_to_decimal(
                        gps_named.get("GPSLatitude"), gps_named.get("GPSLatitudeRef")
                    )
                    lon = _dms_to_decimal(
                        gps_named.get("GPSLongitude"), gps_named.get("GPSLongitudeRef")
                    )
                    if lat is not None and lon is not None:
                        meta.latitude = lat
                        meta.longitude = lon
    except Exception:
        # Unreadable image or unsupported format (e.g. HEIC without pillow-heif)
        pass

    if meta.taken_at is None and fallback_mtime:
        meta.taken_at = datetime.fromtimestamp(path.stat().st_mtime)
        meta.date_source = "mtime"

    return meta


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points in kilometers."""
    earth_radius_km = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return earth_radius_km * c


def cluster_photos(
    photos: list[PhotoMetadata],
    gap_hours: float = DEFAULT_GAP_HOURS,
    gap_km: float = DEFAULT_GAP_KM,
) -> list[EventCluster]:
    """Group photos into event clusters by time gaps and optional GPS distance."""
    dated = [p for p in photos if p.taken_at is not None]
    undated = [p for p in photos if p.taken_at is None]

    dated.sort(key=lambda p: (p.taken_at, str(p.path)))

    clusters: list[EventCluster] = []
    current_photos: list[PhotoMetadata] = []
    last_gps: tuple[float, float] | None = None

    for photo in dated:
        if not current_photos:
            current_photos = [photo]
            if photo.latitude is not None and photo.longitude is not None:
                last_gps = (photo.latitude, photo.longitude)
            else:
                last_gps = None
            continue

        prev = current_photos[-1]
        assert prev.taken_at is not None and photo.taken_at is not None
        hours_diff = (photo.taken_at - prev.taken_at).total_seconds() / 3600.0

        split_by_time = hours_diff > gap_hours
        split_by_location = False
        if (
            gap_km > 0
            and last_gps is not None
            and photo.latitude is not None
            and photo.longitude is not None
        ):
            dist = haversine_km(last_gps[0], last_gps[1], photo.latitude, photo.longitude)
            if dist > gap_km:
                split_by_location = True

        if split_by_time or split_by_location:
            clusters.append(EventCluster(cluster_id=len(clusters) + 1, photos=current_photos))
            current_photos = [photo]
            if photo.latitude is not None and photo.longitude is not None:
                last_gps = (photo.latitude, photo.longitude)
            else:
                last_gps = None
        else:
            current_photos.append(photo)
            if photo.latitude is not None and photo.longitude is not None:
                last_gps = (photo.latitude, photo.longitude)

    if current_photos:
        clusters.append(EventCluster(cluster_id=len(clusters) + 1, photos=current_photos))

    if undated:
        undated.sort(key=lambda p: str(p.path))
        clusters.append(EventCluster(cluster_id=len(clusters) + 1, photos=undated))

    return clusters


def merge_small_clusters(
    clusters: list[EventCluster],
    min_size: int,
    max_gap_days: float = MAX_MERGE_GAP_DAYS,
) -> list[EventCluster]:
    """Merge clusters smaller than min_size into the nearest neighbor in time.

    Undated photos are left alone, as are small clusters with no neighbor
    within max_gap_days.
    """
    if min_size <= 1:
        return clusters

    def is_dated(c: EventCluster) -> bool:
        return all(p.taken_at is not None for p in c.photos)

    groups = [list(c.photos) for c in clusters if is_dated(c)]
    max_gap = max_gap_days * 86400

    while True:
        best = None  # (size, gap, left index of the pair to merge)
        for i, group in enumerate(groups):
            if len(group) >= min_size:
                continue
            for left in (i - 1, i):
                if left < 0 or left + 1 >= len(groups):
                    continue
                gap = (groups[left + 1][0].taken_at - groups[left][-1].taken_at).total_seconds()
                if gap <= max_gap and (best is None or (len(group), gap) < best[:2]):
                    best = (len(group), gap, left)
        if best is None:
            break
        left = best[2]
        groups[left:left + 2] = [groups[left] + groups[left + 1]]

    groups += [c.photos for c in clusters if not is_dated(c)]
    return [EventCluster(cluster_id=i, photos=g) for i, g in enumerate(groups, 1)]


def reverse_geocode_nominatim(
    lat: float,
    lon: float,
    cache: dict[tuple[float, float], str | None],
    timeout: float = 5.0,
) -> str | None:
    """Opt-in reverse geocoding via OpenStreetMap Nominatim (never called by default)."""
    key = (round(lat, 2), round(lon, 2))
    if key in cache:
        return cache[key]
    params = urllib.parse.urlencode({"format": "jsonv2", "lat": key[0], "lon": key[1], "zoom": 10})
    url = f"https://nominatim.openstreetmap.org/reverse?{params}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "photo-event-sorter/1.0 (local CLI)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        addr = data.get("address", {})
        parts = [
            addr.get("park")
            or addr.get("tourism")
            or addr.get("city")
            or addr.get("town")
            or addr.get("village")
            or addr.get("county"),
            addr.get("state") or addr.get("country"),
        ]
        hint = ", ".join(p for p in parts if p)
        cache[key] = hint or None
        return cache[key]
    except Exception:
        cache[key] = None
        return None


def select_representative_photos(
    photos: list[PhotoMetadata], max_samples: int = DEFAULT_MAX_SAMPLES
) -> list[PhotoMetadata]:
    """Select up to max_samples evenly spaced photos from a cluster."""
    if max_samples <= 0 or not photos:
        return []
    if len(photos) <= max_samples:
        return list(photos)
    if max_samples == 1:
        return [photos[len(photos) // 2]]
    step = (len(photos) - 1) / float(max_samples - 1)
    indices = [round(i * step) for i in range(max_samples)]
    return [photos[idx] for idx in indices]


def encode_image_for_ollama(path: Path, max_edge: int = MAX_SAMPLE_EDGE) -> str | None:
    """Resize an image in memory and return a base64-encoded JPEG string."""
    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((max_edge, max_edge))
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=82)
            return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


def sanitize_slug(raw_name: str, max_length: int = 48) -> str:
    """Convert an AI or fallback event name into a filesystem-safe slug."""
    cleaned = raw_name.strip().lower()
    # Take first line if model returned extra lines
    cleaned = cleaned.splitlines()[0] if cleaned else ""
    # Remove surrounding quotes or markdown formatting
    cleaned = cleaned.strip("\"'`*_# .:-")
    # Remove leading YYYY-MM prefix if model echoed it
    cleaned = re.sub(r"^\d{4}[-_]\d{2}[-_\s]*", "", cleaned)
    # Replace non-alphanumeric runs with underscores
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip("_")
    return cleaned or "event"


def build_cluster_folder_name(cluster: EventCluster, event_slug: str) -> str:
    """Build YYYY-MM_<event_name> or unknown-date_<event_name>."""
    if cluster.start_time is not None:
        prefix = cluster.start_time.strftime("%Y-%m")
    else:
        prefix = "unknown-date"
    return f"{prefix}_{event_slug}"


def deterministic_event_name(cluster: EventCluster) -> str:
    """Generate a deterministic name without AI (--no-ai mode or fallback)."""
    if cluster.location_hint:
        return sanitize_slug(cluster.location_hint)
    if cluster.start_time is None:
        return "unsorted"
    date_part = cluster.start_time.strftime("%Y-%m-%d")
    if cluster.centroid is not None:
        lat, lon = cluster.centroid
        return sanitize_slug(f"{date_part}_gps_{lat:.2f}_{lon:.2f}")
    return sanitize_slug(f"{date_part}_event")


class OllamaNamingError(Exception):
    """Raised when every attempt to name a cluster with Ollama has failed."""


def describe_ollama_error(exc: Exception) -> str:
    """Turn an exception into a message that includes Ollama's own explanation."""
    if isinstance(exc, urllib.error.HTTPError):
        try:
            raw = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            raw = ""
        try:
            parsed = json.loads(raw)
            detail = parsed.get("error", raw) if isinstance(parsed, dict) else raw
        except json.JSONDecodeError:
            detail = raw
        if isinstance(detail, dict):
            detail = detail.get("message") or json.dumps(detail)
        return f"HTTP {exc.code} {exc.reason}: {detail or '(empty response body)'}"
    if isinstance(exc, urllib.error.URLError):
        return f"Could not reach Ollama: {exc.reason}"
    return f"{type(exc).__name__}: {exc}"


def unload_ollama_model(
    model: str,
    ollama_url: str,
    progress_cb: Callable[[str], None] | None = None,
) -> None:
    """Ask Ollama to unload the model, so the next request loads a fresh copy."""
    req = urllib.request.Request(
        ollama_url.rstrip("/") + "/api/generate",
        data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp.read()
        if progress_cb is not None:
            progress_cb("    Unloaded the model; the next request will reload it.")
        time.sleep(2)  # give Ollama a moment to shut the model process down
    except (OSError, http.client.HTTPException) as exc:
        if progress_cb is not None:
            progress_cb(f"    Could not unload model: {describe_ollama_error(exc)}")


def suggest_event_name_ollama(
    cluster: EventCluster,
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    max_samples: int = DEFAULT_MAX_SAMPLES,
    timeout: float = 120.0,
    retries: int = DEFAULT_RETRIES,
    num_ctx: int | None = None,
    progress_cb: Callable[[str], None] | None = None,
    num_gpu: int | None = None,
) -> str:
    """Ask a local Ollama vision model for a short event name, retrying on failure.

    Each retry sends fewer and smaller images. If Ollama reports a context
    problem, the context window (num_ctx) is also increased.
    """
    meta_lines = [f"Photo count: {len(cluster.photos)}"]
    if cluster.start_time and cluster.end_time:
        meta_lines.append(
            f"Date range: {cluster.start_time.strftime('%Y-%m-%d %H:%M')} to "
            f"{cluster.end_time.strftime('%Y-%m-%d %H:%M')}"
        )
    if cluster.location_hint:
        meta_lines.append(f"Location hint: {cluster.location_hint}")
    elif cluster.centroid is not None:
        lat, lon = cluster.centroid
        meta_lines.append(f"GPS centroid: {lat:.4f}, {lon:.4f}")

    prompt = (
        "You are naming a photo album folder for a single event.\n"
        "Look at the attached representative photos and metadata, then respond with ONLY "
        "a short 2 to 4 word event name in lowercase (for example: yosemite hike, "
        "birthday dinner, beach sunset, museum visit).\n"
        "Do not include the year or month, punctuation, or explanation.\n\n"
        + "\n".join(meta_lines)
    )

    endpoint = ollama_url.rstrip("/") + "/api/chat"
    attempts = max(0, retries) + 1
    sample_count = max_samples
    max_edge = MAX_SAMPLE_EDGE
    last_error = "unknown error"

    for attempt in range(1, attempts + 1):
        samples = select_representative_photos(cluster.photos, max_samples=sample_count)
        encoded_images = [
            b64 for p in samples if (b64 := encode_image_for_ollama(p.path, max_edge)) is not None
        ]
        if not encoded_images:
            # The sampled files may be unreadable; try the rest of the cluster.
            for p in cluster.photos if max_samples > 0 else []:
                b64 = encode_image_for_ollama(p.path, max_edge)
                if b64 is not None:
                    encoded_images = [b64]
                    samples = [p]
                    break
        if not encoded_images:
            return deterministic_event_name(cluster)

        payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "messages": [{"role": "user", "content": prompt, "images": encoded_images}],
        }
        options: dict[str, Any] = {
            "num_predict": 30,  # an album name only needs a few tokens
            "temperature": 0.2 + 0.2 * (attempt - 1),  # vary each retry
            "repeat_penalty": 1.1 + 0.1 * (attempt - 1),  # discourage loops
        }
        if num_ctx:
            options["num_ctx"] = num_ctx
        if num_gpu is not None:
            options["num_gpu"] = num_gpu
        payload["options"] = options

        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        status = None
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = ""
            if isinstance(body, dict):
                message = body.get("message")
                if isinstance(message, dict):
                    content = str(message.get("content") or "")
                elif "response" in body:
                    content = str(body.get("response") or "")
            slug = sanitize_slug(content)
            if slug != "event":
                return slug
            # Empty or garbled text (e.g. "!!!!!") leaves nothing to name with.
            last_error = f"Ollama returned an unusable name: {content[:200]!r}"
            unload_ollama_model(model, ollama_url, progress_cb)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            status = getattr(exc, "code", None)
            last_error = describe_ollama_error(exc)

        if progress_cb is not None:
            progress_cb(
                f"  Attempt {attempt}/{attempts} failed "
                f"[images={len(encoded_images)}, max_edge={max_edge}px, "
                f"num_ctx={num_ctx or 'server default'}, "
                f"files={', '.join(p.path.name for p in samples)}]\n"
                f"    {last_error}"
            )

        # A looping model can stay broken for every later request: reload it.
        if "token repeat limit" in last_error:
            unload_ollama_model(model, ollama_url, progress_cb)

        # 401/403/404 (e.g. model not pulled) will not be fixed by retrying.
        if status in (401, 403, 404) or attempt == attempts:
            break

        lowered = last_error.lower()
        if "memory" in lowered:
            num_ctx = None
        elif "context" in lowered:
            num_ctx = min((num_ctx or 4096) * 2, max(16384, num_ctx or 0))
        sample_count = min(sample_count, max(1, len(encoded_images) // 2))
        max_edge = RETRY_EDGES[min(attempt - 1, len(RETRY_EDGES) - 1)]
        time.sleep(min(2 ** (attempt - 1), 10))

    raise OllamaNamingError(last_error)


def resolve_collision(dest_path: Path, planned_targets: set[Path]) -> Path:
    """Return a non-colliding destination path by appending _1, _2, ... if needed."""
    candidate = dest_path
    counter = 1
    while candidate.exists() or candidate in planned_targets:
        candidate = dest_path.with_name(f"{dest_path.stem}_{counter}{dest_path.suffix}")
        counter += 1
    return candidate


def assign_unique_folder_names(clusters: list[EventCluster]) -> None:
    """Ensure distinct clusters do not collide on the exact same folder name."""
    used: dict[str, int] = {}
    for cluster in clusters:
        base = cluster.folder_name
        count = used.get(base, 0)
        if count == 0:
            used[base] = 1
        else:
            used[base] = count + 1
            cluster.folder_name = f"{base}_{count + 1}"


def plan_and_apply(
    clusters: list[EventCluster],
    output_dir: Path,
    mode: str = "copy",
    dry_run: bool = False,
    model_used: str = "none",
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Plan file operations, execute them unless dry_run, and build manifest data."""
    if mode not in ("copy", "move"):
        raise ValueError(f"Unsupported mode: {mode}")

    assign_unique_folder_names(clusters)
    planned_targets: set[Path] = set()
    file_entries: list[dict[str, Any]] = []
    cluster_entries: list[dict[str, Any]] = []

    for cluster in clusters:
        cluster_dir = output_dir / cluster.folder_name
        cluster_entries.append(
            {
                "cluster_id": cluster.cluster_id,
                "folder_name": cluster.folder_name,
                "raw_event_name": cluster.raw_event_name,
                "photo_count": len(cluster.photos),
                "start_time": cluster.start_time.isoformat() if cluster.start_time else None,
                "end_time": cluster.end_time.isoformat() if cluster.end_time else None,
                "centroid": list(cluster.centroid) if cluster.centroid else None,
                "location_hint": cluster.location_hint,
            }
        )

        if not dry_run:
            cluster_dir.mkdir(parents=True, exist_ok=True)

        for photo in cluster.photos:
            initial_target = cluster_dir / photo.path.name
            target = resolve_collision(initial_target, planned_targets)
            planned_targets.add(target)

            if not dry_run:
                if mode == "copy":
                    shutil.copy2(photo.path, target)
                else:
                    shutil.move(str(photo.path), str(target))

            file_entries.append(
                {
                    "source": str(photo.path),
                    "destination": str(target),
                    "cluster_id": cluster.cluster_id,
                    "folder_name": cluster.folder_name,
                    "metadata": photo.to_summary_dict(),
                }
            )

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "dry_run": dry_run,
        "model": model_used,
        "output_dir": str(output_dir),
        "total_photos": len(file_entries),
        "total_clusters": len(cluster_entries),
        "clusters": cluster_entries,
        "files": file_entries,
    }

    if not dry_run:
        target_manifest = manifest_path or (output_dir / "sort_manifest.json")
        target_manifest.parent.mkdir(parents=True, exist_ok=True)
        target_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


@dataclass
class SortConfig:
    input_dirs: list[Path]
    output_dir: Path
    recursive: bool = True
    gap_hours: float = DEFAULT_GAP_HOURS
    gap_km: float = DEFAULT_GAP_KM
    fallback_mtime: bool = False
    use_exiftool: bool = False
    geocode: bool = False
    model: str = DEFAULT_MODEL
    ollama_url: str = DEFAULT_OLLAMA_URL
    max_samples: int = DEFAULT_MAX_SAMPLES
    no_ai: bool = False
    mode: str = "copy"
    dry_run: bool = False
    manifest_path: Path | None = None
    auto_install_heif: bool = True
    retries: int = DEFAULT_RETRIES
    num_ctx: int | None = None
    num_gpu: int | None = None
    min_cluster_size: int = 0


def run_sort(
    config: SortConfig,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute the full scan -> extract -> cluster -> name -> organize pipeline."""

    def _log(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    _log("Scanning input folders...")
    photo_paths = scan_photos(config.input_dirs, recursive=config.recursive)
    if not photo_paths:
        _log("No supported photos found.")
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "mode": config.mode,
            "dry_run": config.dry_run,
            "model": "none (--no-ai)" if config.no_ai else config.model,
            "output_dir": str(config.output_dir),
            "total_photos": 0,
            "total_clusters": 0,
            "clusters": [],
            "files": [],
        }

    if any(p.suffix.lower() in (".heic", ".heif") for p in photo_paths):
        ensure_heif_support(auto_install=config.auto_install_heif, progress_cb=_log)

    _log(f"Found {len(photo_paths)} photo(s). Extracting metadata...")
    photos = [
        extract_metadata(
            p,
            fallback_mtime=config.fallback_mtime,
            use_exiftool=config.use_exiftool,
        )
        for p in photo_paths
    ]

    clusters = cluster_photos(photos, gap_hours=config.gap_hours, gap_km=config.gap_km)
    clusters = merge_small_clusters(clusters, config.min_cluster_size)
    _log(f"Grouped into {len(clusters)} event cluster(s).")

    geocode_cache: dict[tuple[float, float], str | None] = {}
    for idx, cluster in enumerate(clusters, start=1):
        if config.geocode and cluster.centroid is not None:
            lat, lon = cluster.centroid
            cluster.location_hint = reverse_geocode_nominatim(lat, lon, geocode_cache)

        if config.no_ai:
            slug = deterministic_event_name(cluster)
        else:
            _log(
                f"Naming cluster {idx}/{len(clusters)} ({len(cluster.photos)} photo(s)) "
                f"with {config.model}..."
            )
            try:
                slug = suggest_event_name_ollama(
                    cluster,
                    model=config.model,
                    ollama_url=config.ollama_url,
                    max_samples=config.max_samples,
                    retries=config.retries,
                    num_ctx=config.num_ctx,
                    num_gpu=config.num_gpu,
                    progress_cb=_log,
                )
            except OllamaNamingError as exc:
                _log(
                    f"Warning: Ollama naming failed for cluster {cluster.cluster_id} ({exc}); "
                    "falling back to deterministic name."
                )
                slug = deterministic_event_name(cluster)

        cluster.raw_event_name = slug
        cluster.folder_name = build_cluster_folder_name(cluster, slug)

    model_label = "none (--no-ai)" if config.no_ai else config.model
    manifest = plan_and_apply(
        clusters=clusters,
        output_dir=config.output_dir,
        mode=config.mode,
        dry_run=config.dry_run,
        model_used=model_label,
        manifest_path=config.manifest_path,
    )

    action = "DRY-RUN" if config.dry_run else config.mode.upper()
    for c in manifest["clusters"]:
        _log(f"  [{action}] {c['folder_name']} ({c['photo_count']} photo(s))")

    if not config.dry_run:
        manifest_dest = config.manifest_path or (config.output_dir / "sort_manifest.json")
        _log(f"Done. Manifest written to: {manifest_dest}")
    else:
        _log("Dry run complete. No files were modified.")

    return manifest


def print_recommended_models() -> None:
    print("Recommended local Ollama vision models:\n")
    for item in RECOMMENDED_MODELS:
        print(f"  {item['name']:<22} {item['size']:<14} {item['notes']}")
    print("\nPull a model with: ollama pull <model_name>")
    print("Any custom Ollama vision model can also be passed via --model <name>.")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sort photos into YYYY-MM_<event_name> folders using EXIF metadata and local Ollama vision models."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        type=Path,
        help="One or more input directories (or files) containing photos.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination root directory for sorted event folders.",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Only scan top-level files in each --input directory.",
    )
    parser.add_argument(
        "--gap-hours",
        type=float,
        default=DEFAULT_GAP_HOURS,
        help=f"Hours between photos to start a new event cluster (default: {DEFAULT_GAP_HOURS}).",
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=0,
        help=(
            "Merge clusters with fewer photos than this into the nearest one in time, "
            f"up to {MAX_MERGE_GAP_DAYS} days away (default: 0, off)."
        ),
    )
    parser.add_argument(
        "--gap-km",
        type=float,
        default=DEFAULT_GAP_KM,
        help=f"Kilometers between GPS-tagged photos to start a new event cluster; 0 disables (default: {DEFAULT_GAP_KM}).",
    )
    parser.add_argument(
        "--fallback-mtime",
        action="store_true",
        help="Use file modification time when EXIF date is missing (otherwise grouped into unknown-date).",
    )
    parser.add_argument(
        "--use-exiftool",
        action="store_true",
        help="Prefer exiftool for metadata extraction when installed on PATH.",
    )
    parser.add_argument(
        "--geocode",
        action="store_true",
        help="Opt-in reverse geocoding of cluster GPS centroids via OpenStreetMap Nominatim (makes network requests).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Local Ollama vision model name (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help=f"Base URL for local Ollama server (default: {DEFAULT_OLLAMA_URL}).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=DEFAULT_MAX_SAMPLES,
        help=f"Max representative photos sent per cluster to Ollama (default: {DEFAULT_MAX_SAMPLES}).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_RETRIES,
        help=f"Retries per cluster if Ollama fails (default: {DEFAULT_RETRIES}).",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        help="Ollama context window size in tokens (default: server setting).",
    )
    parser.add_argument(
        "--num-gpu",
        type=int,
        help="Model layers to offload to the GPU; 0 runs on CPU (default: server setting).",
    )
    parser.add_argument(
        "--no-ai",
        action="store_true",
        help="Skip Ollama and generate deterministic date/location-based folder names.",
    )
    parser.add_argument(
        "--mode",
        choices=("copy", "move"),
        default="copy",
        help="Copy (safe default) or move photos into event folders.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned event folders and file operations without modifying the filesystem.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Custom path for sort_manifest.json (defaults to <output>/sort_manifest.json).",
    )
    parser.add_argument(
        "--no-auto-install",
        action="store_true",
        help="Do not automatically install pillow-heif via pip when HEIC/HEIF photos are found.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List recommended small local Ollama vision models and exit.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_models:
        print_recommended_models()
        return 0

    if not args.input or not args.output:
        parser.error("--input and --output are required unless --list-models is specified.")

    config = SortConfig(
        input_dirs=args.input,
        output_dir=args.output,
        recursive=not args.no_recursive,
        gap_hours=args.gap_hours,
        gap_km=args.gap_km,
        min_cluster_size=args.min_cluster_size,
        fallback_mtime=args.fallback_mtime,
        use_exiftool=args.use_exiftool,
        geocode=args.geocode,
        model=args.model,
        ollama_url=args.ollama_url,
        max_samples=args.max_samples,
        no_ai=args.no_ai,
        mode=args.mode,
        dry_run=args.dry_run,
        manifest_path=args.manifest,
        auto_install_heif=not args.no_auto_install,
        retries=args.retries,
        num_ctx=args.num_ctx,
        num_gpu=args.num_gpu,
    )
    run_sort(config, progress_cb=print)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
