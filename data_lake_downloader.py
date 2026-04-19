#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import logging
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx


DEFAULT_PLANETARY_COMPUTER_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
DEFAULT_AWS_STAC = "https://earth-search.aws.element84.com/v1"


@dataclass
class DownloadTask:
    job_name: str
    kind: str  # http | s3 | gcs
    source: str
    local_path: Path
    url: str | None = None
    bucket: str | None = None
    key: str | None = None
    request_payer: str | None = None
    region_name: str | None = None
    aws_auth_mode: str | None = None
    gcs_path: str | None = None
    gcs_token: str | None = None
    http_trust_env: bool | None = None
    meta: dict[str, Any] | None = None


class DownloaderError(RuntimeError):
    pass


@dataclass(frozen=True)
class ResolutionFilter:
    target_m: float | None = None
    tolerance_m: float = 0.0
    min_m: float | None = None
    max_m: float | None = None
    metadata_required: bool = True
    probe_local_raster: bool = True


@dataclass(frozen=True)
class ComposeOptions:
    source_bands: tuple[str, ...]
    stack_filename: str
    rgb_enabled: bool
    rgb_bands: tuple[str, ...]
    rgb_filename: str
    require_scl: bool
    scl_band: str
    write_ingest_manifest: bool
    ingest_manifest_filename: str


RESOLUTION_METADATA_KEYS = (
    "gsd",
    "proj:gsd",
    "eo:gsd",
    "spatial_resolution",
    "resolution",
    "pixel_size",
)


PREFERRED_RASTER_SUFFIX_ORDER = (
    ".tif",
    ".tiff",
    ".jp2",
    ".img",
    ".vrt",
    ".nc",
)


def _logger(verbose: bool) -> logging.Logger:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("data_lake_downloader")


def _read_job_file(path: Path) -> list[dict[str, Any]]:
    payload: Any
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except Exception as exc:
            raise DownloaderError(
                "YAML config requires pyyaml. Install with: pip install pyyaml"
            ) from exc
        payload = yaml.safe_load(text)
    else:
        payload = json.loads(text)

    if isinstance(payload, list):
        jobs = payload
    elif isinstance(payload, dict):
        if "jobs" not in payload or not isinstance(payload["jobs"], list):
            raise DownloaderError("Config object must contain key `jobs` as list.")
        jobs = payload["jobs"]
    else:
        raise DownloaderError("Config must be a list of jobs or an object with `jobs`.")
    return jobs


def _compile_pattern(pattern: str | None) -> re.Pattern[str] | None:
    if not pattern:
        return None
    return re.compile(pattern)


def _match_filters(path_or_key: str, include: re.Pattern[str] | None, exclude: re.Pattern[str] | None) -> bool:
    if include is not None and include.search(path_or_key) is None:
        return False
    if exclude is not None and exclude.search(path_or_key) is not None:
        return False
    return True


def _safe_suffix_from_href(href: str, fallback: str = ".bin") -> str:
    parsed = urlparse(href)
    suffix = Path(parsed.path).suffix
    return suffix if suffix else fallback


def _normalize_remote_relpath(raw: str) -> str:
    normalized = raw.replace("\\", "/").strip()
    normalized = normalized.lstrip("/")
    if not normalized:
        raise DownloaderError(f"Invalid empty remote path: {raw!r}")
    parts: list[str] = []
    for part in normalized.split("/"):
        token = part.strip()
        if token in {"", "."}:
            continue
        if token == "..":
            raise DownloaderError(f"Unsafe remote path segment `..` in: {raw!r}")
        if ":" in token:
            raise DownloaderError(f"Unsafe remote path segment with ':' in: {raw!r}")
        parts.append(token)
    if not parts:
        raise DownloaderError(f"Invalid remote path after normalization: {raw!r}")
    return "/".join(parts)


def _safe_local_path(output_dir: Path, relpath: str) -> Path:
    normalized = _normalize_remote_relpath(relpath)
    candidate = (output_dir / normalized).resolve()
    base = output_dir.resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise DownloaderError(
            f"Resolved path escapes output_dir. output_dir={base} relpath={relpath!r} resolved={candidate}"
        ) from exc
    return candidate


def _parse_bool(value: Any, *, default: bool, field_name: str) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise DownloaderError(f"Invalid boolean value for `{field_name}`: {value!r}")


def _parse_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        match = re.search(r"-?\d+(?:\.\d+)?", text)
        if not match:
            return None
        return float(match.group(0))
    return None


def _parse_positive_float(value: Any) -> float | None:
    parsed = _parse_float(value)
    if parsed is None:
        return None
    if parsed == 0:
        return None
    return abs(parsed)


def _extract_resolution_from_value(value: Any) -> float | None:
    scalar = _parse_positive_float(value)
    if scalar is not None:
        return scalar

    if isinstance(value, (list, tuple)):
        vals = [_extract_resolution_from_value(v) for v in value]
        vals = [v for v in vals if v is not None]
        if not vals:
            return None
        return float(sum(vals) / len(vals))

    if isinstance(value, dict):
        for key in RESOLUTION_METADATA_KEYS:
            if key in value:
                candidate = _extract_resolution_from_value(value[key])
                if candidate is not None:
                    return candidate
        x = _extract_resolution_from_value(value.get("x"))
        y = _extract_resolution_from_value(value.get("y"))
        if x is not None and y is not None:
            return float((x + y) / 2.0)
        if x is not None:
            return x
        if y is not None:
            return y
        for key in ("value", "avg", "mean"):
            candidate = _extract_resolution_from_value(value.get(key))
            if candidate is not None:
                return candidate
    return None


def _resolution_filter_to_dict(resolution_filter: ResolutionFilter | None) -> dict[str, Any] | None:
    if resolution_filter is None:
        return None
    return {
        "target_m": resolution_filter.target_m,
        "tolerance_m": resolution_filter.tolerance_m,
        "min_m": resolution_filter.min_m,
        "max_m": resolution_filter.max_m,
        "metadata_required": resolution_filter.metadata_required,
        "probe_local_raster": resolution_filter.probe_local_raster,
    }


def _build_resolution_filter(job: dict[str, Any], name: str) -> ResolutionFilter | None:
    target_raw = job.get("resolution_m", job.get("target_resolution_m"))
    min_raw = job.get("resolution_min_m")
    max_raw = job.get("resolution_max_m")
    tolerance_raw = job.get("resolution_tolerance_m", 0.0)

    if target_raw is None and min_raw is None and max_raw is None:
        return None

    def parse_positive_field(raw: Any, field_name: str) -> float | None:
        if raw is None:
            return None
        parsed = _parse_float(raw)
        if parsed is None or parsed <= 0:
            raise DownloaderError(f"[{name}] `{field_name}` must be a positive number.")
        return float(parsed)

    target_m = parse_positive_field(target_raw, "resolution_m")
    min_m = parse_positive_field(min_raw, "resolution_min_m")
    max_m = parse_positive_field(max_raw, "resolution_max_m")

    tolerance_m = _parse_float(tolerance_raw)
    if tolerance_m is None or tolerance_m < 0:
        raise DownloaderError(f"[{name}] `resolution_tolerance_m` must be a number >= 0.")
    tolerance_m = float(tolerance_m)

    if min_m is not None and max_m is not None and min_m > max_m:
        raise DownloaderError(f"[{name}] `resolution_min_m` cannot be greater than `resolution_max_m`.")

    metadata_required = _parse_bool(
        job.get("resolution_metadata_required"),
        default=True,
        field_name="resolution_metadata_required",
    )
    probe_local_raster = _parse_bool(
        job.get("resolution_probe_local_raster"),
        default=True,
        field_name="resolution_probe_local_raster",
    )

    return ResolutionFilter(
        target_m=target_m,
        tolerance_m=tolerance_m,
        min_m=min_m,
        max_m=max_m,
        metadata_required=metadata_required,
        probe_local_raster=probe_local_raster,
    )


def _parse_band_list(value: Any, field_name: str, *, default: list[str] | None = None) -> tuple[str, ...]:
    raw_values: list[str]
    if value is None:
        raw_values = list(default or [])
    elif isinstance(value, str):
        raw_values = [part.strip() for part in value.split(",")]
    elif isinstance(value, list):
        raw_values = [str(part).strip() for part in value]
    else:
        raise DownloaderError(f"`{field_name}` must be list or comma-separated string.")

    cleaned = [token.upper() for token in raw_values if token and token.strip()]
    if not cleaned:
        raise DownloaderError(f"`{field_name}` cannot be empty.")
    return tuple(cleaned)


def _parse_safe_filename(value: Any, field_name: str, default: str) -> str:
    raw = str(value).strip() if value is not None else default
    if not raw:
        raise DownloaderError(f"`{field_name}` cannot be empty.")
    if "/" in raw or "\\" in raw or raw in {".", ".."}:
        raise DownloaderError(f"`{field_name}` must be a file name, not a path.")
    return raw


def _build_compose_options(job: dict[str, Any], name: str) -> ComposeOptions | None:
    enabled = _parse_bool(
        job.get("compose_multiband_tif"),
        default=False,
        field_name="compose_multiband_tif",
    )
    if not enabled:
        return None

    source_bands = _parse_band_list(
        job.get("compose_source_bands"),
        "compose_source_bands",
        default=["B02", "B03", "B04", "B08"],
    )
    rgb_enabled = _parse_bool(
        job.get("compose_rgb_enabled"),
        default=True,
        field_name="compose_rgb_enabled",
    )
    rgb_bands = _parse_band_list(
        job.get("compose_rgb_bands"),
        "compose_rgb_bands",
        default=["B04", "B03", "B02"],
    )
    stack_filename = _parse_safe_filename(
        job.get("compose_stack_filename"),
        "compose_stack_filename",
        "stack_10m.tif",
    )
    rgb_filename = _parse_safe_filename(
        job.get("compose_rgb_filename"),
        "compose_rgb_filename",
        "rgb.tif",
    )
    require_scl = _parse_bool(
        job.get("compose_require_scl"),
        default=False,
        field_name="compose_require_scl",
    )
    scl_band = str(job.get("compose_scl_band", "SCL")).strip().upper() or "SCL"
    write_ingest_manifest = _parse_bool(
        job.get("compose_write_ingest_manifest"),
        default=True,
        field_name="compose_write_ingest_manifest",
    )
    ingest_manifest_filename = _parse_safe_filename(
        job.get("compose_ingest_manifest_filename"),
        "compose_ingest_manifest_filename",
        "_ingest_manifest.json",
    )

    if not _has_rasterio():
        raise DownloaderError(
            f"[{name}] compose_multiband_tif requires rasterio. Install with: pip install rasterio"
        )

    return ComposeOptions(
        source_bands=source_bands,
        stack_filename=stack_filename,
        rgb_enabled=rgb_enabled,
        rgb_bands=rgb_bands,
        rgb_filename=rgb_filename,
        require_scl=require_scl,
        scl_band=scl_band,
        write_ingest_manifest=write_ingest_manifest,
        ingest_manifest_filename=ingest_manifest_filename,
    )


def _to_container_data_uri(path: Path, cwd: Path) -> str:
    data_root = (cwd / "data").resolve()
    resolved = path.resolve()
    try:
        rel = resolved.relative_to(data_root)
    except ValueError:
        return str(resolved)
    return f"/data/{rel.as_posix()}"


def _suffix_priority(path: Path) -> int:
    suffix = path.suffix.lower()
    if suffix in PREFERRED_RASTER_SUFFIX_ORDER:
        return PREFERRED_RASTER_SUFFIX_ORDER.index(suffix)
    return len(PREFERRED_RASTER_SUFFIX_ORDER) + 100


def _find_band_file(item_dir: Path, band_name: str) -> Path | None:
    target = band_name.strip().lower()
    if not target:
        return None
    matches: list[Path] = []
    for entry in item_dir.iterdir():
        if not entry.is_file():
            continue
        if entry.stem.strip().lower() == target:
            matches.append(entry)
    if not matches:
        return None
    matches.sort(key=lambda p: (_suffix_priority(p), p.name.lower()))
    return matches[0]


def _parse_item_json_metadata(item_json_path: Path) -> dict[str, Any]:
    if not item_json_path.exists():
        return {}
    try:
        payload = json.loads(item_json_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    return payload


def _extract_item_core_metadata(item_payload: dict[str, Any]) -> tuple[str | None, list[float] | None, str | None]:
    properties = item_payload.get("properties")
    if not isinstance(properties, dict):
        properties = {}
    timestamp = properties.get("datetime")
    if not isinstance(timestamp, str) or not timestamp.strip():
        timestamp = None
    bbox_raw = item_payload.get("bbox")
    bbox: list[float] | None = None
    if isinstance(bbox_raw, list) and len(bbox_raw) == 4:
        try:
            bbox = [float(v) for v in bbox_raw]
        except (TypeError, ValueError):
            bbox = None
    epsg = properties.get("proj:epsg")
    if isinstance(epsg, int):
        crs = f"EPSG:{epsg}"
    elif isinstance(epsg, str) and epsg.strip().isdigit():
        crs = f"EPSG:{epsg.strip()}"
    else:
        crs = "EPSG:4326" if bbox is not None else None
    return timestamp, bbox, crs


def _compose_item_multiband_products(
    *,
    output_dir: Path,
    item_manifests: list[dict[str, Any]],
    tasks: list[DownloadTask],
    options: ComposeOptions,
    log: logging.Logger,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    try:
        import rasterio  # type: ignore
    except Exception as exc:
        raise DownloaderError("compose_multiband_tif requires rasterio.") from exc

    item_ids: list[str] = []
    for item in item_manifests:
        if isinstance(item, dict) and isinstance(item.get("item_id"), str):
            item_ids.append(str(item["item_id"]))
    if not item_ids:
        seen: set[str] = set()
        for task in tasks:
            if not isinstance(task.meta, dict):
                continue
            item_id = task.meta.get("item_id")
            if isinstance(item_id, str) and item_id not in seen:
                seen.add(item_id)
                item_ids.append(item_id)

    composed_files: list[dict[str, Any]] = []
    compose_skipped_files: list[dict[str, Any]] = []
    ingest_samples: list[dict[str, Any]] = []
    cwd = Path.cwd().resolve()

    for item_id in item_ids:
        item_dir = _safe_local_path(output_dir, item_id)
        if not item_dir.exists() or not item_dir.is_dir():
            compose_skipped_files.append(
                {"item_id": item_id, "reason": "item_dir_missing", "item_dir": str(item_dir)}
            )
            continue

        band_paths: dict[str, Path] = {}
        missing_bands: list[str] = []
        for band in options.source_bands:
            path = _find_band_file(item_dir, band)
            if path is None:
                missing_bands.append(band)
            else:
                band_paths[band] = path
        if missing_bands:
            compose_skipped_files.append(
                {
                    "item_id": item_id,
                    "reason": "missing_source_bands",
                    "missing_bands": missing_bands,
                    "item_dir": str(item_dir),
                }
            )
            continue

        scl_path = _find_band_file(item_dir, options.scl_band)
        if options.require_scl and scl_path is None:
            compose_skipped_files.append(
                {
                    "item_id": item_id,
                    "reason": "missing_scl",
                    "required_scl_band": options.scl_band,
                    "item_dir": str(item_dir),
                }
            )
            continue

        stack_path = _safe_local_path(output_dir, f"{item_id}/{options.stack_filename}")
        _ensure_parent(stack_path)
        try:
            first_path = band_paths[options.source_bands[0]]
            with rasterio.open(first_path) as src0:
                profile = src0.profile.copy()
                base_width = src0.width
                base_height = src0.height
                base_crs = src0.crs
                base_transform = src0.transform

            profile.update(count=len(options.source_bands))
            if not profile.get("compress"):
                profile["compress"] = "deflate"

            with rasterio.open(stack_path, "w", **profile) as dst:
                for idx, band in enumerate(options.source_bands, start=1):
                    src_path = band_paths[band]
                    with rasterio.open(src_path) as src_band:
                        if (
                            src_band.width != base_width
                            or src_band.height != base_height
                            or src_band.crs != base_crs
                            or src_band.transform != base_transform
                        ):
                            raise RuntimeError(
                                f"Grid mismatch for item={item_id} band={band}: "
                                f"shape={src_band.width}x{src_band.height} crs={src_band.crs}"
                            )
                        dst.write(src_band.read(1), idx)
                        dst.set_band_description(idx, band)
        except Exception as exc:
            compose_skipped_files.append(
                {
                    "item_id": item_id,
                    "reason": "compose_stack_failed",
                    "error": str(exc),
                    "item_dir": str(item_dir),
                }
            )
            continue

        rgb_path: Path | None = None
        if options.rgb_enabled:
            rgb_missing: list[str] = []
            rgb_band_paths: list[Path] = []
            for band in options.rgb_bands:
                path = band_paths.get(band) or _find_band_file(item_dir, band)
                if path is None:
                    rgb_missing.append(band)
                else:
                    rgb_band_paths.append(path)
            if rgb_missing:
                compose_skipped_files.append(
                    {
                        "item_id": item_id,
                        "reason": "missing_rgb_bands",
                        "missing_bands": rgb_missing,
                        "item_dir": str(item_dir),
                    }
                )
            else:
                rgb_path = _safe_local_path(output_dir, f"{item_id}/{options.rgb_filename}")
                _ensure_parent(rgb_path)
                try:
                    with rasterio.open(stack_path) as src_stack:
                        rgb_profile = src_stack.profile.copy()
                    rgb_profile.update(count=3)
                    if not rgb_profile.get("compress"):
                        rgb_profile["compress"] = "deflate"
                    with rasterio.open(rgb_path, "w", **rgb_profile) as dst_rgb:
                        for idx, src_path in enumerate(rgb_band_paths, start=1):
                            with rasterio.open(src_path) as src_band:
                                dst_rgb.write(src_band.read(1), idx)
                                dst_rgb.set_band_description(idx, options.rgb_bands[idx - 1])
                except Exception as exc:
                    rgb_path = None
                    compose_skipped_files.append(
                        {
                            "item_id": item_id,
                            "reason": "compose_rgb_failed",
                            "error": str(exc),
                            "item_dir": str(item_dir),
                        }
                    )

        composed_record = {
            "item_id": item_id,
            "stack_path": str(stack_path),
            "source_bands": list(options.source_bands),
            "source_files": {band: str(path) for band, path in band_paths.items()},
            "rgb_path": str(rgb_path) if rgb_path else None,
            "rgb_bands": list(options.rgb_bands) if rgb_path else [],
            "scl_path": str(scl_path) if scl_path is not None else None,
        }
        composed_files.append(composed_record)

        if options.write_ingest_manifest:
            item_payload = _parse_item_json_metadata(item_dir / "item.json")
            timestamp, bbox, crs = _extract_item_core_metadata(item_payload)
            metadata: dict[str, Any] = {"bands": list(options.source_bands)}
            if timestamp is not None:
                metadata["timestamp"] = timestamp
            if bbox is not None:
                metadata["bbox"] = bbox
            if crs is not None:
                metadata["crs"] = crs
            if scl_path is not None:
                metadata["scl_uri"] = _to_container_data_uri(scl_path, cwd=cwd)

            ingest_samples.append(
                {
                    "patch_id": item_id,
                    "image_uri": _to_container_data_uri(rgb_path or stack_path, cwd=cwd),
                    "tensor_uri": _to_container_data_uri(stack_path, cwd=cwd),
                    "metadata": metadata,
                }
            )

    ingest_manifest_path: str | None = None
    if options.write_ingest_manifest:
        ingest_manifest = {"samples": ingest_samples}
        manifest_path = output_dir / options.ingest_manifest_filename
        manifest_path.write_text(
            json.dumps(ingest_manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        ingest_manifest_path = str(manifest_path)
        log.info(
            "compose ingest manifest written: %s samples=%d",
            ingest_manifest_path,
            len(ingest_samples),
        )

    return composed_files, compose_skipped_files, ingest_manifest_path


def _resolution_matches(resolution_m: float | None, resolution_filter: ResolutionFilter) -> bool:
    if resolution_m is None:
        return not resolution_filter.metadata_required
    if resolution_filter.target_m is not None:
        if abs(resolution_m - resolution_filter.target_m) > resolution_filter.tolerance_m:
            return False
    if resolution_filter.min_m is not None and resolution_m < resolution_filter.min_m:
        return False
    if resolution_filter.max_m is not None and resolution_m > resolution_filter.max_m:
        return False
    return True


def _resolution_mismatch_reason(resolution_m: float | None, resolution_filter: ResolutionFilter) -> str:
    if resolution_m is None:
        return "missing_resolution_metadata"
    if resolution_filter.target_m is not None:
        if abs(resolution_m - resolution_filter.target_m) > resolution_filter.tolerance_m:
            return (
                f"resolution_outside_target: got={resolution_m:.6f} "
                f"target={resolution_filter.target_m:.6f} +/- {resolution_filter.tolerance_m:.6f}"
            )
    if resolution_filter.min_m is not None and resolution_m < resolution_filter.min_m:
        return f"resolution_below_min: got={resolution_m:.6f} min={resolution_filter.min_m:.6f}"
    if resolution_filter.max_m is not None and resolution_m > resolution_filter.max_m:
        return f"resolution_above_max: got={resolution_m:.6f} max={resolution_filter.max_m:.6f}"
    return "resolution_filtered"


def _extract_resolution_from_mapping(
    mapping: dict[str, Any], source_prefix: str
) -> tuple[float | None, str | None]:
    for key in RESOLUTION_METADATA_KEYS:
        if key in mapping:
            value = _extract_resolution_from_value(mapping.get(key))
            if value is not None:
                return value, f"{source_prefix}.{key}"

    raster_bands = mapping.get("raster:bands")
    if isinstance(raster_bands, list):
        for idx, band in enumerate(raster_bands):
            if not isinstance(band, dict):
                continue
            for key in RESOLUTION_METADATA_KEYS:
                if key in band:
                    value = _extract_resolution_from_value(band.get(key))
                    if value is not None:
                        return value, f"{source_prefix}.raster:bands[{idx}].{key}"
            x = _extract_resolution_from_value(band.get("x"))
            y = _extract_resolution_from_value(band.get("y"))
            if x is not None or y is not None:
                chosen = x if y is None else y if x is None else (x + y) / 2.0
                return float(chosen), f"{source_prefix}.raster:bands[{idx}].(x,y)"

    return None, None


def _extract_resolution_from_stac_asset(asset: Any, item: Any) -> tuple[float | None, str | None]:
    asset_extra = getattr(asset, "extra_fields", None)
    if isinstance(asset_extra, dict):
        value, source = _extract_resolution_from_mapping(asset_extra, "asset.extra_fields")
        if value is not None:
            return value, source

    item_props = getattr(item, "properties", None)
    if isinstance(item_props, dict):
        value, source = _extract_resolution_from_mapping(item_props, "item.properties")
        if value is not None:
            return value, source

        proj_transform = item_props.get("proj:transform")
        if isinstance(proj_transform, (list, tuple)) and len(proj_transform) >= 6:
            x = _parse_float(proj_transform[0])
            y = _parse_float(proj_transform[4])
            if x is not None or y is not None:
                x = abs(x) if x is not None else None
                y = abs(y) if y is not None else None
                if x is not None and y is not None:
                    return float((x + y) / 2.0), "item.properties.proj:transform"
                return (x if x is not None else y), "item.properties.proj:transform"

    return None, None


def _probe_local_raster_resolution_m(path: Path, log: logging.Logger) -> float | None:
    if not path.exists():
        return None
    suffix = path.suffix.lower()
    if suffix not in {".tif", ".tiff", ".jp2", ".img", ".vrt", ".nc", ".hdf", ".h5"}:
        return None
    try:
        import rasterio  # type: ignore
    except Exception:
        return None

    try:
        with rasterio.open(path) as ds:
            x_res = abs(float(ds.transform.a))
            y_res = abs(float(ds.transform.e))
            if x_res <= 0 or y_res <= 0:
                res = getattr(ds, "res", None)
                if isinstance(res, (list, tuple)) and len(res) >= 2:
                    x_res = abs(float(res[0]))
                    y_res = abs(float(res[1]))
            if x_res <= 0 or y_res <= 0:
                return None

            crs = getattr(ds, "crs", None)
            if crs is not None and bool(getattr(crs, "is_geographic", False)):
                bounds = getattr(ds, "bounds", None)
                if bounds is None:
                    return None
                lat_mid = float((bounds.top + bounds.bottom) / 2.0)
                lat_rad = math.radians(lat_mid)
                meters_per_deg_lat = 111132.92 - (559.82 * math.cos(2 * lat_rad)) + (1.175 * math.cos(4 * lat_rad))
                meters_per_deg_lon = (111412.84 * math.cos(lat_rad)) - (93.5 * math.cos(3 * lat_rad))
                x_m = x_res * abs(meters_per_deg_lon)
                y_m = y_res * abs(meters_per_deg_lat)
                return float((x_m + y_m) / 2.0)
            return float((x_res + y_res) / 2.0)
    except Exception as exc:
        log.debug("Failed to probe local raster resolution for %s: %s", path, exc)
        return None


def _has_rasterio() -> bool:
    try:
        import rasterio  # type: ignore  # noqa: F401
    except Exception:
        return False
    return True


def _resolve_task_resolution_m(
    task: DownloadTask,
    resolution_filter: ResolutionFilter | None,
    log: logging.Logger,
) -> tuple[float | None, str | None]:
    if task.meta:
        meta_value = task.meta.get("resolution_m")
        parsed = _extract_resolution_from_value(meta_value)
        if parsed is not None:
            source = str(task.meta.get("resolution_source", "task.meta.resolution_m"))
            return parsed, source
    if resolution_filter is None or not resolution_filter.probe_local_raster:
        return None, None
    probed = _probe_local_raster_resolution_m(task.local_path, log=log)
    if probed is None:
        return None, None
    return probed, "local_raster_probe"


def _load_query(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, str):
        try:
            parsed = json.loads(obj)
        except json.JSONDecodeError as exc:
            raise DownloaderError(f"Query string must be valid JSON: {obj}") from exc
        if not isinstance(parsed, dict):
            raise DownloaderError("Query JSON must decode to object/dict.")
        return parsed
    raise DownloaderError("Query must be object or JSON string.")


def _collect_stac_tasks(
    job: dict[str, Any],
    log: logging.Logger,
    resolution_filter: ResolutionFilter | None,
) -> tuple[list[DownloadTask], list[dict[str, Any]], list[dict[str, Any]]]:
    try:
        from pystac_client import Client  # type: ignore
    except Exception as exc:
        raise DownloaderError("pystac-client is required. Install with: pip install pystac-client") from exc

    name = str(job.get("name", "stac_job"))
    source = str(job.get("source", "")).strip().lower()
    output_dir = Path(str(job["output_dir"])).resolve()
    collections = job.get("collections")
    if not isinstance(collections, list) or not collections:
        raise DownloaderError(f"[{name}] `collections` must be a non-empty list for STAC jobs.")
    assets = job.get("assets")
    if assets is not None and (not isinstance(assets, list) or not assets):
        raise DownloaderError(f"[{name}] `assets` must be a non-empty list when provided.")

    if source == "planetary_computer_stac":
        stac_api = str(job.get("stac_api") or DEFAULT_PLANETARY_COMPUTER_STAC)
        sign_urls = bool(job.get("sign_urls", True))
    elif source == "aws_stac":
        stac_api = str(job.get("stac_api") or DEFAULT_AWS_STAC)
        sign_urls = bool(job.get("sign_urls", False))
    else:
        stac_api = str(job.get("stac_api") or "")
        if not stac_api:
            raise DownloaderError(f"[{name}] generic_stac requires `stac_api`.")
        sign_urls = bool(job.get("sign_urls", False))

    search_kwargs: dict[str, Any] = {
        "collections": collections,
        "bbox": job.get("bbox"),
        "datetime": job.get("datetime"),
        "query": _load_query(job.get("query")),
        "ids": job.get("ids"),
    }
    search_kwargs = {k: v for k, v in search_kwargs.items() if v is not None and v != {}}
    max_items = int(job.get("max_items", 100))
    if max_items <= 0:
        raise DownloaderError(f"[{name}] `max_items` must be > 0.")

    log.info("[%s] STAC search endpoint=%s collections=%s", name, stac_api, collections)
    client = Client.open(stac_api)
    search = client.search(**search_kwargs)
    items_iter = itertools.islice(search.items(), max_items)

    include = _compile_pattern(job.get("include"))
    exclude = _compile_pattern(job.get("exclude"))
    save_item_json = bool(job.get("save_item_json", True))
    http_trust_env = _parse_bool(
        job.get("http_trust_env"),
        default=True,
        field_name="http_trust_env",
    )
    tasks: list[DownloadTask] = []
    item_manifests: list[dict[str, Any]] = []
    resolution_skips: list[dict[str, Any]] = []

    matched_count = 0
    for item in items_iter:
        matched_count += 1
        signed_item = item
        if sign_urls:
            try:
                import planetary_computer  # type: ignore

                signed_item = planetary_computer.sign(item)
            except Exception as exc:
                raise DownloaderError(
                    f"[{name}] failed to sign Planetary Computer item `{item.id}`: {exc}"
                ) from exc

        item_dir = _safe_local_path(output_dir, item.id)
        item_assets = signed_item.assets
        selected_asset_keys = list(item_assets.keys()) if assets is None else [str(k) for k in assets]
        selected: list[str] = []
        item_resolution_skips: list[dict[str, Any]] = []
        for asset_key in selected_asset_keys:
            if asset_key not in item_assets:
                continue
            asset = item_assets[asset_key]
            href = str(asset.href)
            if not _match_filters(href, include=include, exclude=exclude):
                continue

            resolution_m, resolution_source = _extract_resolution_from_stac_asset(asset=asset, item=item)
            if resolution_filter is not None and not _resolution_matches(resolution_m, resolution_filter):
                reason = _resolution_mismatch_reason(resolution_m, resolution_filter)
                skip_record = {
                    "stage": "pre_download_stac",
                    "item_id": item.id,
                    "asset_key": asset_key,
                    "href": href,
                    "resolution_m": resolution_m,
                    "resolution_source": resolution_source,
                    "reason": reason,
                }
                resolution_skips.append(skip_record)
                item_resolution_skips.append(skip_record)
                continue

            suffix = _safe_suffix_from_href(href)
            local_path = _safe_local_path(output_dir, f"{item.id}/{asset_key}{suffix}")
            meta: dict[str, Any] = {"item_id": item.id, "asset_key": asset_key}
            if resolution_m is not None:
                meta["resolution_m"] = resolution_m
            if resolution_source is not None:
                meta["resolution_source"] = resolution_source
            tasks.append(
                DownloadTask(
                    job_name=name,
                    kind="http",
                    source=source,
                    url=href,
                    local_path=local_path,
                    http_trust_env=http_trust_env,
                    meta=meta,
                )
            )
            selected.append(asset_key)

        item_manifest = {
            "item_id": item.id,
            "collection": item.collection_id,
            "assets_selected": selected,
            "datetime": item.datetime.isoformat() if item.datetime else None,
            "bbox": item.bbox,
        }
        if item_resolution_skips:
            item_manifest["resolution_skipped_assets"] = item_resolution_skips
        if save_item_json:
            item_dir.mkdir(parents=True, exist_ok=True)
            item_json_path = item_dir / "item.json"
            item_json_path.write_text(
                json.dumps(signed_item.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            item_manifest["item_json_path"] = str(item_json_path)
        item_manifests.append(item_manifest)
    log.info("[%s] matched items=%d", name, matched_count)
    if resolution_filter is not None:
        log.info("[%s] resolution pre-filter skipped=%d", name, len(resolution_skips))
    return tasks, item_manifests, resolution_skips


def _collect_aws_s3_tasks(
    job: dict[str, Any],
    log: logging.Logger,
    resolution_filter: ResolutionFilter | None,
) -> tuple[list[DownloadTask], list[dict[str, Any]], list[dict[str, Any]]]:
    try:
        import boto3  # type: ignore
    except Exception as exc:
        raise DownloaderError(
            "boto3 and botocore are required for aws_s3 jobs. Install with: pip install boto3"
        ) from exc

    name = str(job.get("name", "aws_s3_job"))
    bucket = str(job.get("bucket", "")).strip()
    if not bucket:
        raise DownloaderError(f"[{name}] aws_s3 job requires `bucket`.")
    prefix = str(job.get("prefix", "")).lstrip("/")
    output_dir = Path(str(job["output_dir"])).resolve()
    max_files = int(job.get("max_files", 1000))
    request_payer = str(job.get("request_payer", "")).strip().lower() or None
    region_name = str(job.get("region_name", "")).strip() or None
    auth_mode = str(job.get("auth_mode", "unsigned")).strip().lower()
    if auth_mode not in {"unsigned", "default"}:
        raise DownloaderError(f"[{name}] aws_s3 `auth_mode` must be `unsigned` or `default`.")

    include = _compile_pattern(job.get("include"))
    exclude = _compile_pattern(job.get("exclude"))

    if resolution_filter is not None:
        log.info(
            "[%s] resolution filter enabled: aws_s3 objects will be screened after download using local metadata",
            name,
        )

    s3 = _make_s3_client(auth_mode=auth_mode, region_name=region_name)
    paginator = s3.get_paginator("list_objects_v2")

    list_kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix}
    if request_payer == "requester":
        list_kwargs["RequestPayer"] = "requester"

    tasks: list[DownloadTask] = []
    listed = 0
    for page in paginator.paginate(**list_kwargs):
        for obj in page.get("Contents", []):
            key = str(obj.get("Key", ""))
            if not key or key.endswith("/"):
                continue
            if not _match_filters(key, include=include, exclude=exclude):
                continue
            local_path = _safe_local_path(output_dir, key)
            tasks.append(
                DownloadTask(
                    job_name=name,
                    kind="s3",
                    source="aws_s3",
                    local_path=local_path,
                    bucket=bucket,
                    key=key,
                    request_payer=request_payer,
                    region_name=region_name,
                    aws_auth_mode=auth_mode,
                    meta={"size": int(obj.get("Size", 0))},
                )
            )
            listed += 1
            if listed >= max_files:
                break
        if listed >= max_files:
            break
    log.info("[%s] listed s3 objects=%d bucket=%s prefix=%s", name, len(tasks), bucket, prefix)
    return tasks, [], []


def _collect_gcp_gcs_tasks(
    job: dict[str, Any],
    log: logging.Logger,
    resolution_filter: ResolutionFilter | None,
) -> tuple[list[DownloadTask], list[dict[str, Any]], list[dict[str, Any]]]:
    try:
        import gcsfs  # type: ignore
    except Exception as exc:
        raise DownloaderError("gcsfs is required for gcp_gcs jobs. Install with: pip install gcsfs") from exc

    name = str(job.get("name", "gcp_gcs_job"))
    bucket = str(job.get("bucket", "")).strip()
    if not bucket:
        raise DownloaderError(f"[{name}] gcp_gcs job requires `bucket`.")
    prefix = str(job.get("prefix", "")).strip().lstrip("/")
    output_dir = Path(str(job["output_dir"])).resolve()
    max_files = int(job.get("max_files", 1000))
    token_raw = job.get("token", "anon")
    token = None if str(token_raw).strip().lower() in {"default", "google_default", "none"} else token_raw
    include = _compile_pattern(job.get("include"))
    exclude = _compile_pattern(job.get("exclude"))

    if resolution_filter is not None:
        log.info(
            "[%s] resolution filter enabled: gcp_gcs objects will be screened after download using local metadata",
            name,
        )

    fs = gcsfs.GCSFileSystem(token=token)
    root = f"{bucket}/{prefix}".rstrip("/") if prefix else bucket
    pending_dirs: list[str] = [root]

    tasks: list[DownloadTask] = []
    while pending_dirs and len(tasks) < max_files:
        current_dir = pending_dirs.pop()
        entries = fs.ls(current_dir, detail=True)
        for entry in entries:
            entry_name = str(entry.get("name", ""))
            entry_type = str(entry.get("type", ""))
            if not entry_name:
                continue
            if entry_type in {"directory", "dir"}:
                pending_dirs.append(entry_name)
                continue
            rel_key = entry_name[len(bucket) + 1 :] if entry_name.startswith(f"{bucket}/") else entry_name
            if not _match_filters(rel_key, include=include, exclude=exclude):
                continue
            local_path = _safe_local_path(output_dir, rel_key)
            tasks.append(
                DownloadTask(
                    job_name=name,
                    kind="gcs",
                    source="gcp_gcs",
                    local_path=local_path,
                    gcs_path=entry_name,
                    gcs_token=str(token_raw),
                )
            )
            if len(tasks) >= max_files:
                break

    log.info("[%s] listed gcs objects=%d bucket=%s prefix=%s", name, len(tasks), bucket, prefix)
    return tasks, [], []


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _make_s3_client(auth_mode: str, region_name: str | None):
    try:
        import boto3  # type: ignore
        from botocore import UNSIGNED  # type: ignore
        from botocore.client import Config  # type: ignore
    except Exception as exc:
        raise DownloaderError(
            "boto3 and botocore are required for aws_s3 jobs. Install with: pip install boto3"
        ) from exc
    if auth_mode == "unsigned":
        return boto3.client("s3", config=Config(signature_version=UNSIGNED), region_name=region_name)
    return boto3.client("s3", region_name=region_name)


def _is_retryable_http_error(exc: Exception) -> bool:
    if isinstance(exc, httpx.TimeoutException):
        return True
    if isinstance(exc, httpx.ConnectError):
        return True
    if isinstance(exc, httpx.ReadError):
        return True
    if isinstance(exc, httpx.RemoteProtocolError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return code in {408, 425, 429, 500, 502, 503, 504}
    return False


def _is_retryable_s3_error(exc: Exception) -> bool:
    try:
        from botocore.exceptions import ClientError  # type: ignore
    except Exception:
        ClientError = Exception  # type: ignore
    if isinstance(exc, ClientError):
        code = str(exc.response.get("Error", {}).get("Code", "")).lower()
        retryable_codes = {
            "requesttimeout",
            "throttling",
            "slowdown",
            "internalerror",
            "serviceunavailable",
            "requesttimeoutextended",
        }
        if code in retryable_codes:
            return True
        status_code = int(exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0) or 0)
        return status_code in {408, 425, 429, 500, 502, 503, 504}
    return False


def _is_retryable_gcs_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(token in text for token in ["timeout", "temporar", "429", "500", "502", "503", "504"])


def _download_http(task: DownloadTask, timeout_seconds: float, retries: int, chunk_size: int) -> int:
    assert task.url is not None
    tmp_path = task.local_path.with_suffix(task.local_path.suffix + ".part")
    trust_env = True if task.http_trust_env is None else bool(task.http_trust_env)
    for attempt in range(1, retries + 1):
        try:
            _ensure_parent(task.local_path)
            with httpx.stream(
                "GET",
                task.url,
                timeout=timeout_seconds,
                follow_redirects=True,
                trust_env=trust_env,
            ) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as fp:
                    for chunk in resp.iter_bytes(chunk_size=chunk_size):
                        if chunk:
                            fp.write(chunk)
            tmp_path.replace(task.local_path)
            return int(task.local_path.stat().st_size)
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt == retries or not _is_retryable_http_error(exc):
                raise
            time.sleep(min(2**attempt, 10))
    return 0


def _download_s3(task: DownloadTask, retries: int) -> int:
    assert task.bucket is not None and task.key is not None
    tmp_path = task.local_path.with_suffix(task.local_path.suffix + ".part")
    extra_args: dict[str, Any] = {}
    if task.request_payer == "requester":
        extra_args["RequestPayer"] = "requester"

    for attempt in range(1, retries + 1):
        try:
            _ensure_parent(task.local_path)
            s3 = _make_s3_client(auth_mode=task.aws_auth_mode or "unsigned", region_name=task.region_name)
            s3.download_file(
                task.bucket,
                task.key,
                str(tmp_path),
                ExtraArgs=extra_args or None,
            )
            tmp_path.replace(task.local_path)
            return int(task.local_path.stat().st_size)
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt == retries or not _is_retryable_s3_error(exc):
                raise
            time.sleep(min(2**attempt, 10))
    return 0


def _download_gcs(task: DownloadTask, retries: int, chunk_size: int) -> int:
    assert task.gcs_path is not None
    try:
        import gcsfs  # type: ignore
    except Exception as exc:
        raise DownloaderError("gcsfs is required for gcp_gcs jobs. Install with: pip install gcsfs") from exc

    tmp_path = task.local_path.with_suffix(task.local_path.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            _ensure_parent(task.local_path)
            token_raw = task.gcs_token if task.gcs_token is not None else "anon"
            token = None if str(token_raw).strip().lower() in {"default", "google_default", "none"} else token_raw
            fs = gcsfs.GCSFileSystem(token=token)
            with fs.open(task.gcs_path, "rb") as src, tmp_path.open("wb") as dst:
                while True:
                    block = src.read(chunk_size)
                    if not block:
                        break
                    dst.write(block)
            tmp_path.replace(task.local_path)
            return int(task.local_path.stat().st_size)
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt == retries or not _is_retryable_gcs_error(exc):
                raise
            time.sleep(min(2**attempt, 10))
    return 0


def _write_job_manifest(
    output_dir: Path,
    job: dict[str, Any],
    tasks: list[DownloadTask],
    item_manifests: list[dict[str, Any]],
    downloaded_files: list[dict[str, Any]],
    resolution_skipped_files: list[dict[str, Any]],
    composed_files: list[dict[str, Any]],
    compose_skipped_files: list[dict[str, Any]],
    ingest_manifest_path: str | None,
    failures: list[dict[str, Any]],
    resolution_filter: ResolutionFilter | None,
    compose_options: ComposeOptions | None,
) -> Path:
    payload = {
        "job": job,
        "planned_files": len(tasks),
        "downloaded_files": downloaded_files,
        "resolution_filter": _resolution_filter_to_dict(resolution_filter),
        "resolution_skipped_files": resolution_skipped_files,
        "compose_options": (
            {
                "source_bands": list(compose_options.source_bands),
                "stack_filename": compose_options.stack_filename,
                "rgb_enabled": compose_options.rgb_enabled,
                "rgb_bands": list(compose_options.rgb_bands),
                "rgb_filename": compose_options.rgb_filename,
                "require_scl": compose_options.require_scl,
                "scl_band": compose_options.scl_band,
                "write_ingest_manifest": compose_options.write_ingest_manifest,
                "ingest_manifest_filename": compose_options.ingest_manifest_filename,
            }
            if compose_options is not None
            else None
        ),
        "composed_files": composed_files,
        "compose_skipped_files": compose_skipped_files,
        "ingest_manifest_path": ingest_manifest_path,
        "failures": failures,
        "stac_items": item_manifests,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "_download_manifest.json"
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path


def _run_job(
    job: dict[str, Any],
    workers: int,
    timeout_seconds: float,
    retries: int,
    chunk_size: int,
    dry_run: bool,
    log: logging.Logger,
) -> dict[str, Any]:
    source = str(job.get("source", "")).strip().lower()
    name = str(job.get("name", source or "job"))
    output_dir = Path(str(job["output_dir"])).resolve()
    resolution_filter = _build_resolution_filter(job, name=name)
    compose_options = _build_compose_options(job, name=name)
    if compose_options is not None and source not in {"planetary_computer_stac", "aws_stac", "generic_stac"}:
        raise DownloaderError(
            f"[{name}] compose_multiband_tif currently supports STAC jobs only."
        )
    if (
        resolution_filter is not None
        and source in {"aws_s3", "gcp_gcs"}
        and resolution_filter.probe_local_raster
        and not _has_rasterio()
    ):
        raise DownloaderError(
            f"[{name}] resolution screening for `{source}` requires rasterio for local file probing. "
            "Install with: pip install rasterio"
        )

    if source in {"planetary_computer_stac", "aws_stac", "generic_stac"}:
        tasks, item_manifests, resolution_skipped_files = _collect_stac_tasks(
            job, log=log, resolution_filter=resolution_filter
        )
    elif source == "aws_s3":
        tasks, item_manifests, resolution_skipped_files = _collect_aws_s3_tasks(
            job, log=log, resolution_filter=resolution_filter
        )
    elif source == "gcp_gcs":
        tasks, item_manifests, resolution_skipped_files = _collect_gcp_gcs_tasks(
            job, log=log, resolution_filter=resolution_filter
        )
    else:
        raise DownloaderError(
            f"[{name}] unsupported source `{source}`. "
            "Use one of: planetary_computer_stac, aws_stac, generic_stac, aws_s3, gcp_gcs"
        )

    if dry_run:
        log.info("[%s] dry-run planned files=%d", name, len(tasks))
        return {
            "job_name": name,
            "source": source,
            "planned_files": len(tasks),
            "downloaded_files": 0,
            "resolution_skipped_files": len(resolution_skipped_files),
            "composed_files": 0,
            "compose_skipped_files": 0,
            "ingest_manifest_path": None,
            "failed_files": 0,
            "manifest_path": None,
        }

    skip_existing = bool(job.get("skip_existing", True))
    tasks_to_download = tasks
    if skip_existing:
        tasks_to_download = [t for t in tasks if not t.local_path.exists()]
        log.info("[%s] skip_existing enabled: %d skipped", name, len(tasks) - len(tasks_to_download))

    downloaded_files: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    composed_files: list[dict[str, Any]] = []
    compose_skipped_files: list[dict[str, Any]] = []
    ingest_manifest_path: str | None = None

    def run_one(task: DownloadTask) -> dict[str, Any]:
        if task.kind == "http":
            size = _download_http(task, timeout_seconds=timeout_seconds, retries=retries, chunk_size=chunk_size)
        elif task.kind == "s3":
            size = _download_s3(task, retries=retries)
        elif task.kind == "gcs":
            size = _download_gcs(task, retries=retries, chunk_size=chunk_size)
        else:
            raise DownloaderError(f"Unknown task kind: {task.kind}")

        resolved_resolution_m, resolved_resolution_source = _resolve_task_resolution_m(
            task=task,
            resolution_filter=resolution_filter,
            log=log,
        )
        if resolution_filter is not None and not _resolution_matches(resolved_resolution_m, resolution_filter):
            reason = _resolution_mismatch_reason(resolved_resolution_m, resolution_filter)
            task.local_path.unlink(missing_ok=True)
            return {
                "status": "resolution_skipped",
                "stage": "post_download_probe",
                "path": str(task.local_path),
                "source": task.source,
                "downloaded_size_bytes": size,
                "resolution_m": resolved_resolution_m,
                "resolution_source": resolved_resolution_source,
                "reason": reason,
                "meta": task.meta or {},
            }

        return {
            "status": "downloaded",
            "path": str(task.local_path),
            "size_bytes": size,
            "source": task.source,
            "resolution_m": resolved_resolution_m,
            "resolution_source": resolved_resolution_source,
            "meta": task.meta or {},
        }

    def collect_result(record: dict[str, Any]) -> None:
        status = str(record.pop("status", "downloaded"))
        if status == "resolution_skipped":
            resolution_skipped_files.append(record)
            return
        downloaded_files.append(record)

    fail_fast = bool(job.get("fail_fast", False))

    if workers <= 1:
        for task in tasks_to_download:
            try:
                collect_result(run_one(task))
            except Exception as exc:
                failures.append({"path": str(task.local_path), "error": str(exc)})
                if fail_fast:
                    break
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            task_iter = iter(tasks_to_download)
            in_flight: dict[concurrent.futures.Future[dict[str, Any]], DownloadTask] = {}

            def submit_next() -> bool:
                try:
                    task = next(task_iter)
                except StopIteration:
                    return False
                future = executor.submit(run_one, task)
                in_flight[future] = task
                return True

            for _ in range(workers):
                if not submit_next():
                    break

            stop_submitting = False
            while in_flight:
                done, _ = concurrent.futures.wait(
                    in_flight.keys(),
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for future in done:
                    task = in_flight.pop(future)
                    try:
                        collect_result(future.result())
                    except Exception as exc:
                        failures.append({"path": str(task.local_path), "error": str(exc)})
                        if fail_fast:
                            stop_submitting = True
                while not stop_submitting and len(in_flight) < workers:
                    if not submit_next():
                        break

    if compose_options is not None:
        composed_files, compose_skipped_files, ingest_manifest_path = _compose_item_multiband_products(
            output_dir=output_dir,
            item_manifests=item_manifests,
            tasks=tasks,
            options=compose_options,
            log=log,
        )

    manifest_path = _write_job_manifest(
        output_dir=output_dir,
        job=job,
        tasks=tasks,
        item_manifests=item_manifests,
        downloaded_files=downloaded_files,
        resolution_skipped_files=resolution_skipped_files,
        composed_files=composed_files,
        compose_skipped_files=compose_skipped_files,
        ingest_manifest_path=ingest_manifest_path,
        failures=failures,
        resolution_filter=resolution_filter,
        compose_options=compose_options,
    )
    log.info(
        "[%s] done planned=%d downloaded=%d resolution_skipped=%d composed=%d compose_skipped=%d failed=%d manifest=%s",
        name,
        len(tasks),
        len(downloaded_files),
        len(resolution_skipped_files),
        len(composed_files),
        len(compose_skipped_files),
        len(failures),
        manifest_path,
    )
    return {
        "job_name": name,
        "source": source,
        "planned_files": len(tasks),
        "downloaded_files": len(downloaded_files),
        "resolution_skipped_files": len(resolution_skipped_files),
        "composed_files": len(composed_files),
        "compose_skipped_files": len(compose_skipped_files),
        "ingest_manifest_path": ingest_manifest_path,
        "failed_files": len(failures),
        "manifest_path": str(manifest_path),
    }


def _example_config() -> dict[str, Any]:
    return {
        "jobs": [
            {
                "name": "pc_s2_fuzhou_jan2023_scl_20m",
                "source": "planetary_computer_stac",
                "stac_api": DEFAULT_PLANETARY_COMPUTER_STAC,
                "collections": ["sentinel-2-l2a"],
                "bbox": [119.2, 26.0, 119.4, 26.2],
                "datetime": "2023-01-01/2023-01-31",
                "query": {"eo:cloud_cover": {"lt": 10}},
                "assets": ["SCL"],
                "resolution_m": 20,
                "resolution_tolerance_m": 1.0,
                "resolution_metadata_required": True,
                "max_items": 20,
                "save_item_json": True,
                "output_dir": "./data/raw/pc/s2_fuzhou_jan2023",
                "skip_existing": True,
                "http_trust_env": False,
            },
            {
                "name": "pc_s2_fuzhou_jan2023_reflectance_10m",
                "source": "planetary_computer_stac",
                "stac_api": DEFAULT_PLANETARY_COMPUTER_STAC,
                "collections": ["sentinel-2-l2a"],
                "bbox": [119.2, 26.0, 119.4, 26.2],
                "datetime": "2023-01-01/2023-01-31",
                "query": {"eo:cloud_cover": {"lt": 10}},
                "assets": ["B02", "B03", "B04", "B08"],
                "resolution_m": 10,
                "resolution_tolerance_m": 0.5,
                "resolution_metadata_required": True,
                "max_items": 20,
                "save_item_json": True,
                "output_dir": "./data/raw/pc/s2_fuzhou_jan2023",
                "skip_existing": True,
                "http_trust_env": False,
                "compose_multiband_tif": True,
                "compose_source_bands": ["B02", "B03", "B04", "B08"],
                "compose_stack_filename": "stack_10m.tif",
                "compose_rgb_enabled": True,
                "compose_rgb_bands": ["B04", "B03", "B02"],
                "compose_rgb_filename": "rgb.tif",
                "compose_require_scl": True,
                "compose_scl_band": "SCL",
                "compose_write_ingest_manifest": True,
                "compose_ingest_manifest_filename": "_ingest_manifest.json",
            },
            {
                "name": "aws_s2_l2a_cogs",
                "source": "aws_stac",
                "stac_api": DEFAULT_AWS_STAC,
                "collections": ["sentinel-2-l2a"],
                "bbox": [119.2, 26.0, 119.4, 26.2],
                "datetime": "2023-01-01/2023-01-31",
                "query": {"eo:cloud_cover": {"lt": 10}},
                "assets": ["red", "green", "blue"],
                "max_items": 20,
                "output_dir": "./data/raw/aws/s2_fuzhou_jan2023",
                "skip_existing": True,
                "fail_fast": False,
            },
            {
                "name": "gcp_public_bucket_example",
                "source": "gcp_gcs",
                "bucket": "gcp-public-data-sentinel-2",
                "prefix": "tiles/49/Q/EG/",
                "include": ".*(B02|B03|B04|SCL).*\\.(jp2|tif)$",
                "token": "anon",
                "max_files": 200,
                "resolution_min_m": 9.5,
                "resolution_max_m": 10.5,
                "output_dir": "./data/raw/gcp/s2_tiles",
                "skip_existing": True,
            },
            {
                "name": "aws_public_bucket_prefix_example",
                "source": "aws_s3",
                "bucket": "noaa-goes16",
                "prefix": "ABI-L2-CMIPF/2024/001/00/",
                "include": ".*\\.nc$",
                "auth_mode": "unsigned",
                "max_files": 50,
                "output_dir": "./data/raw/aws/goes16",
                "skip_existing": True,
            },
        ]
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Batch downloader for cloud-native data lakes: "
            "AWS Open Data, Microsoft Planetary Computer, Google Cloud Public Datasets."
        )
    )
    parser.add_argument("--job-file", type=str, default="", help="Path to jobs JSON/YAML config.")
    parser.add_argument(
        "--write-example",
        type=str,
        default="",
        help="Write example config file then exit.",
    )
    parser.add_argument("--workers", type=int, default=8, help="Parallel workers per job.")
    parser.add_argument("--timeout-seconds", type=float, default=120.0, help="HTTP timeout seconds.")
    parser.add_argument("--retries", type=int, default=3, help="Download retries.")
    parser.add_argument("--chunk-size", type=int, default=1024 * 1024, help="Streaming chunk size in bytes.")
    parser.add_argument("--dry-run", action="store_true", help="Only list/plan downloads, do not fetch files.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logs.")
    args = parser.parse_args()

    log = _logger(args.verbose)
    if args.write_example:
        example_path = Path(args.write_example).resolve()
        example_path.parent.mkdir(parents=True, exist_ok=True)
        example_path.write_text(json.dumps(_example_config(), ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("Example config written: %s", example_path)
        return 0

    if not args.job_file:
        parser.print_help()
        return 1

    job_file = Path(args.job_file).resolve()
    if not job_file.exists():
        raise DownloaderError(f"Job file not found: {job_file}")

    jobs = _read_job_file(job_file)
    if not jobs:
        raise DownloaderError("Job file contains no jobs.")

    all_results: list[dict[str, Any]] = []
    started = time.time()
    for i, job in enumerate(jobs, start=1):
        if not isinstance(job, dict):
            raise DownloaderError(f"Job #{i} must be an object.")
        if "output_dir" not in job:
            raise DownloaderError(f"Job #{i} missing required `output_dir`.")
        result = _run_job(
            job=job,
            workers=max(1, int(job.get("workers", args.workers))),
            timeout_seconds=float(job.get("timeout_seconds", args.timeout_seconds)),
            retries=max(1, int(job.get("retries", args.retries))),
            chunk_size=max(1024, int(job.get("chunk_size", args.chunk_size))),
            dry_run=args.dry_run,
            log=log,
        )
        all_results.append(result)

    summary = {
        "job_count": len(all_results),
        "elapsed_seconds": round(time.time() - started, 2),
        "results": all_results,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    has_failures = any(r["failed_files"] > 0 for r in all_results)
    return 2 if has_failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except DownloaderError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
