from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import array_bounds, from_bounds
    from rasterio.warp import calculate_default_transform, reproject, transform_bounds

    _RASTERIO_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - exercised only when rasterio is absent.
    rasterio = None  # type: ignore[assignment]
    Resampling = None  # type: ignore[assignment]
    array_bounds = None  # type: ignore[assignment]
    from_bounds = None  # type: ignore[assignment]
    calculate_default_transform = None  # type: ignore[assignment]
    reproject = None  # type: ignore[assignment]
    transform_bounds = None  # type: ignore[assignment]
    _RASTERIO_IMPORT_ERROR = exc


def _parse_time(value: str) -> datetime:
    normalized = value.replace("Z", "+00:00")
    return datetime.fromisoformat(normalized)


def _to_utc_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass
class IngestPipelineOptions:
    profile: str = "compatible"
    strict_geospatial_inputs: bool = True
    require_cloud_mask: bool = True
    allow_cloud_mask_fallback: bool = True
    enable_ard: bool = True
    reflectance_scale: float = 10000.0
    enable_cloud_mask: bool = True
    cloud_mask_classes: list[int] = field(default_factory=lambda: [3, 8, 9, 10, 11])
    cloud_brightness_threshold: float = 0.8
    cloud_whiteness_threshold: float = 0.08
    grid_target_width: int = 0
    grid_target_height: int = 0
    target_resolution: float = 0.0
    resampling: str = "bilinear"
    time_bucket: str = "none"
    cube_crs: str = "EPSG:4326"


@dataclass
class PipelineResult:
    array: np.ndarray
    metadata: dict[str, Any]
    source_uri: str
    source_kind: str
    report: dict[str, Any]
    quality_masks: dict[str, np.ndarray] = field(default_factory=dict)


class IngestPipelineProcessor:
    def __init__(self, options: IngestPipelineOptions) -> None:
        self.options = options

    def prepare_sample(
        self,
        image_uri: str,
        tensor_uri: str | None,
        metadata: dict[str, Any],
        cube_store,
    ) -> PipelineResult:
        source_path = self._resolve_source_path(image_uri=image_uri, tensor_uri=tensor_uri, data_root=cube_store.data_root)
        if source_path and self._is_geospatial_source(source_path):
            return self._process_geospatial_source(
                source_path=source_path,
                metadata=metadata,
                data_root=cube_store.data_root,
            )

        if self._is_strict_production():
            raise RuntimeError(
                "Production ingest requires georeferenced raster input (.tif/.tiff/.jp2) readable by rasterio."
            )

        array, source_uri, source_kind = cube_store.load_patch_array(
            image_uri=image_uri,
            tensor_uri=tensor_uri,
        )
        return self.process(
            array=array,
            metadata=metadata,
            source_uri=source_uri,
            source_kind=source_kind,
        )

    def process(
        self,
        array: np.ndarray,
        metadata: dict[str, Any],
        source_uri: str,
        source_kind: str,
    ) -> PipelineResult:
        arr = np.asarray(array)
        arr = self._ensure_hwc(arr)
        arr = arr.astype(np.float32, copy=False)

        stage_report: dict[str, Any] = {}
        out_metadata = dict(metadata)
        quality_masks: dict[str, np.ndarray] = {}

        arr, ard_report = self._run_ard_stage(arr)
        stage_report["ard"] = ard_report

        arr, cloud_mask, cloud_report = self._run_cloud_stage_fallback_with_mask(arr)
        stage_report["cloud_mask"] = cloud_report
        if cloud_mask is not None:
            quality_masks["cloud_mask"] = cloud_mask

        arr, grid_report, out_metadata = self._run_gridding_stage_fallback(arr, out_metadata)
        quality_masks = self._resize_quality_masks_to_array(quality_masks, arr)
        stage_report["gridding"] = grid_report

        format_report = {
                "output_layout": "HWC",
                "target_store": "zarr",
                "stac_index_ready": True,
                "quality_masks": sorted(quality_masks),
            }
        stage_report["format_index"] = format_report

        out_metadata["_ingest_pipeline"] = stage_report
        return PipelineResult(
            array=arr.astype(np.float32, copy=False),
            metadata=out_metadata,
            source_uri=source_uri,
            source_kind=source_kind,
            report=stage_report,
            quality_masks=quality_masks,
        )

    def _process_geospatial_source(
        self,
        source_path: Path,
        metadata: dict[str, Any],
        data_root: Path,
    ) -> PipelineResult:
        if rasterio is None:
            raise RuntimeError(
                f"rasterio is required for production ingest pipeline: {_RASTERIO_IMPORT_ERROR}"
            )

        with rasterio.open(source_path) as src:
            if src.crs is None or src.transform is None:
                if self._is_strict_production():
                    raise RuntimeError("Source raster lacks CRS/transform; cannot run production gridding.")
            band_indexes = self._resolve_band_indexes(src.count, metadata.get("band_indexes"))
            arr_chw = src.read(band_indexes, out_dtype="float32")
            arr = np.transpose(arr_chw, (1, 2, 0))
            arr, ard_report = self._run_ard_stage(arr)

            cloud_mask, cloud_source = self._load_cloud_mask(
                src=src,
                metadata=metadata,
                target_shape=arr.shape[:2],
                data_root=data_root,
            )
            quality_masks: dict[str, np.ndarray] = {}
            if cloud_mask is None and self.options.allow_cloud_mask_fallback and self.options.enable_cloud_mask:
                arr, derived_cloud_mask, cloud_report = self._run_cloud_stage_fallback_with_mask(arr)
                cloud_report.update(
                    {
                        "fallback_reason": "missing_cloud_mask_uri_or_scl_uri",
                        "explicit_mask_required": bool(
                            self.options.require_cloud_mask and self._is_strict_production()
                        ),
                        "explicit_mask_source": cloud_source,
                        "production_fallback": bool(self._is_strict_production()),
                    }
                )
                if derived_cloud_mask is not None:
                    quality_masks["cloud_mask"] = derived_cloud_mask
            else:
                arr, cloud_report = self._apply_cloud_mask(
                    arr=arr,
                    cloud_mask=cloud_mask,
                    cloud_source=cloud_source,
                )
                if cloud_mask is not None:
                    quality_masks["cloud_mask"] = cloud_mask.astype(np.uint8, copy=False)

            arr, grid_report, out_metadata, quality_masks = self._reproject_and_grid(
                arr=arr,
                src=src,
                metadata=metadata,
                quality_masks=quality_masks,
            )

        report = {
            "ard": ard_report,
            "cloud_mask": cloud_report,
            "gridding": grid_report,
            "format_index": {
                "output_layout": "HWC",
                "target_store": "zarr",
                "stac_index_ready": True,
                "quality_masks": sorted(quality_masks),
            },
        }
        out_metadata["_ingest_pipeline"] = report
        return PipelineResult(
            array=arr,
            metadata=out_metadata,
            source_uri=str(source_path),
            source_kind="geospatial_raster",
            report=report,
            quality_masks=quality_masks,
        )

    def _run_ard_stage(self, arr: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        report: dict[str, Any] = {"enabled": self.options.enable_ard}
        out = arr.astype(np.float32, copy=False)
        if self.options.enable_ard:
            scale = float(self.options.reflectance_scale) if self.options.reflectance_scale > 0 else 10000.0
            max_val = float(np.max(out)) if out.size else 0.0
            if max_val > 2.0:
                out = out / scale
            out = out.clip(0.0, 1.0)
            report["method"] = "reflectance-normalization"
            report["scale"] = scale
            report["max_before"] = max_val
        else:
            out = out.clip(0.0, 1.0)
            report["method"] = "disabled"
        return out.astype(np.float32, copy=False), report

    def _run_cloud_stage_fallback(self, arr: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        out, _, report = self._run_cloud_stage_fallback_with_mask(arr)
        return out, report

    def _run_cloud_stage_fallback_with_mask(
        self,
        arr: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
        if self.options.enable_cloud_mask and arr.shape[2] >= 3:
            rgb = arr[..., :3]
            brightness = np.mean(rgb, axis=2)
            whiteness = np.max(rgb, axis=2) - np.min(rgb, axis=2)
            mask = (brightness >= self.options.cloud_brightness_threshold) & (
                whiteness <= self.options.cloud_whiteness_threshold
            )
            masked_pixels = int(np.count_nonzero(mask))
            if masked_pixels > 0:
                out = arr.copy()
                out[mask] = 0.0
            else:
                out = arr
            report = {
                "method": "fallback-fmask-like",
                "source": "heuristic_rgb",
                "asset_role": "derived_cloud_mask",
                "derived": True,
                "masked_pixels": masked_pixels,
                "masked_ratio": float(masked_pixels / mask.size),
            }
            return out.astype(np.float32, copy=False), mask.astype(np.uint8), report

        if self.options.require_cloud_mask and self._is_strict_production():
            raise RuntimeError("Cloud mask is required in production mode but no cloud mask source was provided.")
        return (
            arr.astype(np.float32, copy=False),
            None,
            {"method": "disabled", "source": "none", "masked_pixels": 0},
        )

    def _load_cloud_mask(
        self,
        src,
        metadata: dict[str, Any],
        target_shape: tuple[int, int],
        data_root: Path,
    ) -> tuple[np.ndarray | None, str]:
        if rasterio is None:
            return None, "none"

        cloud_mask_uri = metadata.get("cloud_mask_uri")
        scl_uri = metadata.get("scl_uri")
        if isinstance(cloud_mask_uri, str) and cloud_mask_uri.strip():
            mask = self._read_mask_to_source_grid(
                mask_uri=cloud_mask_uri.strip(),
                src=src,
                target_shape=target_shape,
                classes=None,
                data_root=data_root,
            )
            return mask, "cloud_mask_uri"

        if isinstance(scl_uri, str) and scl_uri.strip():
            mask = self._read_mask_to_source_grid(
                mask_uri=scl_uri.strip(),
                src=src,
                target_shape=target_shape,
                classes=self.options.cloud_mask_classes,
                data_root=data_root,
            )
            return mask, "scl_uri"

        return None, "none"

    def _read_mask_to_source_grid(
        self,
        mask_uri: str,
        src,
        target_shape: tuple[int, int],
        classes: list[int] | None,
        data_root: Path,
    ) -> np.ndarray:
        if rasterio is None:
            raise RuntimeError("rasterio is required to read cloud mask.")
        mask_path = self._resolve_source_path(image_uri=mask_uri, tensor_uri=None, data_root=data_root)
        if mask_path is None or not mask_path.exists():
            raise RuntimeError(f"Cloud mask source not found: {mask_uri}")
        with rasterio.open(mask_path) as ms:
            mask_arr = ms.read(1)
            if ms.crs != src.crs or ms.transform != src.transform or mask_arr.shape != target_shape:
                dst_mask = np.zeros(target_shape, dtype=mask_arr.dtype)
                reproject(
                    source=mask_arr,
                    destination=dst_mask,
                    src_transform=ms.transform,
                    src_crs=ms.crs,
                    dst_transform=src.transform,
                    dst_crs=src.crs,
                    resampling=Resampling.nearest,
                )
                mask_arr = dst_mask
        if classes:
            return np.isin(mask_arr, np.asarray(classes)).astype(np.uint8)
        return (mask_arr > 0).astype(np.uint8)

    def _apply_cloud_mask(
        self,
        arr: np.ndarray,
        cloud_mask: np.ndarray | None,
        cloud_source: str,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if cloud_mask is None:
            if self.options.require_cloud_mask and self._is_strict_production():
                raise RuntimeError("Production ingest requires cloud mask (`cloud_mask_uri` or `scl_uri`).")
            return arr.astype(np.float32, copy=False), {
                "method": "none",
                "source": cloud_source,
                "masked_pixels": 0,
                "masked_ratio": 0.0,
            }

        mask = cloud_mask.astype(bool)
        out = arr.copy()
        out[mask] = 0.0
        masked_pixels = int(np.count_nonzero(mask))
        return out.astype(np.float32, copy=False), {
            "method": "explicit-mask",
            "source": cloud_source,
            "masked_pixels": masked_pixels,
            "masked_ratio": float(masked_pixels / mask.size),
        }

    def _reproject_and_grid(
        self,
        arr: np.ndarray,
        src,
        metadata: dict[str, Any],
        quality_masks: dict[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
        if rasterio is None:
            raise RuntimeError("rasterio is required for gridding.")
        if src.crs is None or src.transform is None:
            raise RuntimeError("Source raster has no CRS/transform.")

        src_crs = src.crs
        src_transform = src.transform
        src_height, src_width = arr.shape[:2]
        dst_crs = self.options.cube_crs
        resolution = float(self.options.target_resolution) if self.options.target_resolution > 0 else None

        if self.options.grid_target_width > 0 and self.options.grid_target_height > 0:
            src_bounds = src.bounds
            bounds_dst = transform_bounds(src_crs, dst_crs, *src_bounds, densify_pts=21)
            dst_transform = from_bounds(
                left=bounds_dst[0],
                bottom=bounds_dst[1],
                right=bounds_dst[2],
                top=bounds_dst[3],
                width=int(self.options.grid_target_width),
                height=int(self.options.grid_target_height),
            )
            dst_width = int(self.options.grid_target_width)
            dst_height = int(self.options.grid_target_height)
        else:
            dst_transform, dst_width, dst_height = calculate_default_transform(
                src_crs,
                dst_crs,
                src_width,
                src_height,
                *src.bounds,
                resolution=resolution,
            )

        dst = np.zeros((dst_height, dst_width, arr.shape[2]), dtype=np.float32)
        resampling = self._resolve_resampling()
        for band_idx in range(arr.shape[2]):
            reproject(
                source=arr[:, :, band_idx],
                destination=dst[:, :, band_idx],
                src_transform=src_transform,
                src_crs=src_crs,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                resampling=resampling,
            )

        reprojected_quality_masks: dict[str, np.ndarray] = {}
        if quality_masks:
            for name, mask in quality_masks.items():
                mask_arr = np.asarray(mask)
                if mask_arr.ndim == 3 and mask_arr.shape[-1] == 1:
                    mask_arr = mask_arr[..., 0]
                if mask_arr.shape != (src_height, src_width):
                    continue
                dst_mask = np.zeros((dst_height, dst_width), dtype=np.uint8)
                reproject(
                    source=mask_arr.astype(np.uint8, copy=False),
                    destination=dst_mask,
                    src_transform=src_transform,
                    src_crs=src_crs,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    resampling=Resampling.nearest,
                )
                reprojected_quality_masks[name] = (dst_mask > 0).astype(np.uint8)

        left, bottom, right, top = array_bounds(dst_height, dst_width, dst_transform)
        bbox = [float(left), float(bottom), float(right), float(top)]

        out_metadata = dict(metadata)
        out_metadata["crs"] = dst_crs
        out_metadata["bbox"] = bbox
        timestamp_before = out_metadata.get("timestamp")
        timestamp_after = self._bucket_time(str(timestamp_before)) if isinstance(timestamp_before, str) else timestamp_before
        if isinstance(timestamp_after, str):
            out_metadata["timestamp"] = timestamp_after

        report = {
            "method": "rasterio-reproject",
            "input_crs": str(src_crs),
            "output_crs": dst_crs,
            "input_shape": [src_height, src_width, arr.shape[2]],
            "output_shape": [dst_height, dst_width, arr.shape[2]],
            "resampling": self.options.resampling,
            "target_resolution": resolution,
            "time_bucket": self.options.time_bucket,
            "input_timestamp": timestamp_before,
            "output_timestamp": timestamp_after,
            "quality_masks_reprojected": sorted(reprojected_quality_masks),
        }
        return dst.astype(np.float32, copy=False), report, out_metadata, reprojected_quality_masks

    def _run_gridding_stage_fallback(
        self,
        arr: np.ndarray,
        metadata: dict[str, Any],
    ) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
        out = arr
        out_metadata = dict(metadata)
        original_shape = list(out.shape)

        target_w = int(self.options.grid_target_width or 0)
        target_h = int(self.options.grid_target_height or 0)
        if target_w > 0 and target_h > 0 and (target_w != out.shape[1] or target_h != out.shape[0]):
            out = self._resize_nearest(out, target_h, target_w)
            resized = True
        else:
            resized = False

        out_metadata["crs"] = self.options.cube_crs
        timestamp_before = out_metadata.get("timestamp")
        timestamp_after = self._bucket_time(str(timestamp_before)) if isinstance(timestamp_before, str) else timestamp_before
        if isinstance(timestamp_after, str):
            out_metadata["timestamp"] = timestamp_after

        report = {
            "method": "fallback-nearest-grid",
            "input_shape": original_shape,
            "output_shape": list(out.shape),
            "resized": resized,
            "output_crs": self.options.cube_crs,
            "time_bucket": self.options.time_bucket,
            "input_timestamp": timestamp_before,
            "output_timestamp": timestamp_after,
        }
        return out.astype(np.float32, copy=False), report, out_metadata

    def _bucket_time(self, value: str) -> str:
        bucket = self.options.time_bucket.strip().lower()
        if bucket == "none":
            return value
        try:
            dt = _parse_time(value).astimezone(timezone.utc)
        except Exception:
            return value
        if bucket == "day":
            dt2 = dt.replace(hour=0, minute=0, second=0, microsecond=0)
            return _to_utc_z(dt2)
        if bucket == "month":
            dt2 = dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
            return _to_utc_z(dt2)
        return value

    def _resolve_resampling(self):
        if Resampling is None:
            raise RuntimeError("rasterio is required for resampling.")
        mapping = {
            "nearest": Resampling.nearest,
            "bilinear": Resampling.bilinear,
            "cubic": Resampling.cubic,
            "average": Resampling.average,
        }
        return mapping.get(self.options.resampling.strip().lower(), Resampling.bilinear)

    def _resolve_band_indexes(self, band_count: int, configured: Any) -> list[int]:
        if isinstance(configured, list):
            values: list[int] = []
            for item in configured:
                try:
                    idx = int(item)
                except (TypeError, ValueError):
                    continue
                if 1 <= idx <= band_count:
                    values.append(idx)
            if values:
                return values
        return list(range(1, band_count + 1))

    def _is_strict_production(self) -> bool:
        return self.options.profile.strip().lower() == "production" and self.options.strict_geospatial_inputs

    @staticmethod
    def _is_geospatial_source(path: Path) -> bool:
        return path.suffix.lower() in {".tif", ".tiff", ".jp2"}

    @staticmethod
    def _ensure_hwc(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 2:
            return arr[..., None]
        if arr.ndim != 3:
            raise RuntimeError(f"Unsupported array dimensions for pipeline: {arr.shape}")
        if arr.shape[0] <= 16 and arr.shape[-1] > 16:
            return np.transpose(arr, (1, 2, 0))
        return arr

    @staticmethod
    def _resize_nearest(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
        in_h, in_w, _ = arr.shape
        if in_h == out_h and in_w == out_w:
            return arr
        y_idx = np.clip((np.arange(out_h) * in_h / out_h).astype(np.int64), 0, in_h - 1)
        x_idx = np.clip((np.arange(out_w) * in_w / out_w).astype(np.int64), 0, in_w - 1)
        return arr[y_idx][:, x_idx]

    def _resize_quality_masks_to_array(
        self,
        quality_masks: dict[str, np.ndarray],
        arr: np.ndarray,
    ) -> dict[str, np.ndarray]:
        if not quality_masks:
            return {}
        out_h, out_w = arr.shape[:2]
        resized: dict[str, np.ndarray] = {}
        for name, mask in quality_masks.items():
            mask_arr = np.asarray(mask)
            if mask_arr.ndim == 3 and mask_arr.shape[-1] == 1:
                mask_arr = mask_arr[..., 0]
            if mask_arr.ndim != 2:
                continue
            if mask_arr.shape != (out_h, out_w):
                mask_arr = self._resize_nearest(mask_arr[..., None], out_h, out_w)[..., 0]
            resized[name] = (mask_arr > 0).astype(np.uint8)
        return resized

    @staticmethod
    def _resolve_source_path(image_uri: str, tensor_uri: str | None, data_root: Path) -> Path | None:
        for uri in [tensor_uri, image_uri]:
            if not uri:
                continue
            normalized = str(uri).replace("\\", "/").strip()
            if not normalized:
                continue
            candidates: list[Path] = []
            direct = Path(uri)
            if direct.is_absolute():
                candidates.append(direct)
            if normalized.startswith("/data/"):
                candidates.append(data_root / normalized.removeprefix("/data/").lstrip("/"))
            else:
                candidates.append(data_root / normalized.lstrip("/"))
            for candidate in candidates:
                try:
                    resolved = candidate.resolve(strict=True)
                except FileNotFoundError:
                    continue
                if resolved.is_file():
                    return resolved
        return None
