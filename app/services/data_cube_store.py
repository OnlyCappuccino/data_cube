from __future__ import annotations

import base64
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import zarr


def _utc_now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _parse_time(value: str) -> datetime:
    normalized = value.replace("Z", "+00:00")
    return datetime.fromisoformat(normalized)


class LocalDataCubeStore:
    def __init__(self, cube_store_path: str, data_root: str, cube_crs: str = "EPSG:4326") -> None:
        self.cube_store_path = Path(cube_store_path).resolve()
        self.data_root = Path(data_root).resolve()
        self.cube_crs = cube_crs
        self.cube_store_path.parent.mkdir(parents=True, exist_ok=True)
        self.data_root.mkdir(parents=True, exist_ok=True)
        self._ensure_root()

    def _ensure_root(self) -> None:
        root = zarr.open_group(str(self.cube_store_path), mode="a")
        root.require_group("patches")
        if "time_axis_json" not in root.attrs:
            root.attrs["time_axis_json"] = "[]"
        root.attrs["cube_crs"] = self.cube_crs

    def upsert_patch(
        self,
        patch_id: str,
        image_uri: str,
        tensor_uri: str | None,
        metadata: dict[str, Any],
        array_override: np.ndarray | None = None,
        source_uri_override: str | None = None,
        source_kind_override: str | None = None,
        quality_masks: dict[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        if array_override is None:
            array, source_uri, source_kind = self._load_patch_array(image_uri=image_uri, tensor_uri=tensor_uri)
        else:
            array = np.asarray(array_override)
            source_uri = str(source_uri_override or image_uri or tensor_uri or "in-memory-array")
            source_kind = str(source_kind_override or "preprocessed_array")
        array = self._normalize_array(array)
        array = self._to_hwc(array)

        timestamp = self._extract_timestamp(metadata)
        x_index = self._extract_coord(metadata, ("x", "x_index", "tile_x"), default=0)
        y_index = self._extract_coord(metadata, ("y", "y_index", "tile_y"), default=0)
        height, width, channels = int(array.shape[0]), int(array.shape[1]), int(array.shape[2])
        patch_crs, patch_bbox_original, patch_bbox_cube = self._extract_patch_geospatial(
            metadata=metadata,
            width=width,
            height=height,
            x_index=x_index,
            y_index=y_index,
        )
        self._register_time(timestamp)

        root = zarr.open_group(str(self.cube_store_path), mode="a")
        patches = root.require_group("patches")
        if patch_id in patches:
            del patches[patch_id]
        patch_group = patches.create_group(patch_id)
        patch_group.create_array(
            "array",
            data=array,
            chunks=self._default_chunks(array.shape),
            overwrite=True,
        )
        patch_group.attrs["patch_id"] = patch_id
        patch_group.attrs["stored_at"] = _utc_now_iso()
        patch_group.attrs["source_uri"] = source_uri
        patch_group.attrs["source_kind"] = source_kind
        patch_group.attrs["shape"] = list(array.shape)
        patch_group.attrs["dtype"] = str(array.dtype)
        patch_group.attrs["metadata_json"] = json.dumps(metadata, ensure_ascii=False)
        patch_group.attrs["timestamp"] = timestamp
        patch_group.attrs["x_index"] = x_index
        patch_group.attrs["y_index"] = y_index
        patch_group.attrs["height"] = height
        patch_group.attrs["width"] = width
        patch_group.attrs["channels"] = channels
        patch_group.attrs["crs"] = patch_crs
        patch_group.attrs["bbox"] = [float(v) for v in patch_bbox_original]
        patch_group.attrs["bbox_cube"] = [float(v) for v in patch_bbox_cube]
        patch_group.attrs["cube_crs"] = self.cube_crs
        quality_mask_info = self._write_quality_masks(
            patch_group=patch_group,
            patch_id=patch_id,
            quality_masks=quality_masks or {},
            expected_shape=(height, width),
        )

        return {
            "cube_uri": f"cube://patches/{patch_id}",
            "shape": [height, width, channels],
            "dtype": str(array.dtype),
            "source_uri": source_uri,
            "source_kind": source_kind,
            "timestamp": timestamp,
            "x_index": x_index,
            "y_index": y_index,
            "crs": patch_crs,
            "bbox": [float(v) for v in patch_bbox_original],
            "bbox_cube": [float(v) for v in patch_bbox_cube],
            "quality_masks": quality_mask_info,
        }

    def load_patch_array(
        self,
        image_uri: str,
        tensor_uri: str | None,
    ) -> tuple[np.ndarray, str, str]:
        array, source_uri, source_kind = self._load_patch_array(image_uri=image_uri, tensor_uri=tensor_uri)
        array = self._normalize_array(array)
        array = self._to_hwc(array)
        return array, source_uri, source_kind

    def get_patch_meta(self, patch_id: str) -> dict[str, Any]:
        root = zarr.open_group(str(self.cube_store_path), mode="r")
        patches = root.get("patches")
        if patches is None or patch_id not in patches:
            raise KeyError(f"Patch not found in cube: {patch_id}")
        patch_group = patches[patch_id]
        attrs = dict(patch_group.attrs)
        metadata = self._json_to_dict(attrs.get("metadata_json"))
        array_obj = patch_group["array"]
        quality_masks = self._read_quality_mask_meta(patch_group, patch_id)
        return {
            "patch_id": patch_id,
            "cube_uri": f"cube://patches/{patch_id}",
            "shape": list(array_obj.shape),
            "dtype": str(array_obj.dtype),
            "stored_at": attrs.get("stored_at"),
            "source_uri": attrs.get("source_uri"),
            "source_kind": attrs.get("source_kind"),
            "timestamp": attrs.get("timestamp"),
            "x_index": int(attrs.get("x_index", 0)),
            "y_index": int(attrs.get("y_index", 0)),
            "crs": attrs.get("crs", self.cube_crs),
            "bbox": [float(v) for v in attrs.get("bbox", [])],
            "bbox_cube": [float(v) for v in attrs.get("bbox_cube", [])],
            "cube_crs": attrs.get("cube_crs", self.cube_crs),
            "quality_masks": quality_masks,
            "metadata": metadata,
        }

    def read_patch_array(self, patch_id: str) -> np.ndarray:
        root = zarr.open_group(str(self.cube_store_path), mode="r")
        patches = root.get("patches")
        if patches is None or patch_id not in patches:
            raise KeyError(f"Patch not found in cube: {patch_id}")
        arr = patches[patch_id]["array"]
        return np.asarray(arr)

    def delete_patch(self, patch_id: str) -> dict[str, Any]:
        root = zarr.open_group(str(self.cube_store_path), mode="a")
        patches = root.require_group("patches")
        if patch_id not in patches:
            return {
                "patch_id": patch_id,
                "patch_deleted": False,
                "array_shape": None,
                "array_dtype": None,
                "array_nbytes": 0,
                "remaining_patches": len(list(patches.keys())),
            }

        patch_group = patches[patch_id]
        array_shape: list[int] | None = None
        array_dtype: str | None = None
        array_nbytes = 0
        if "array" in patch_group:
            array_obj = patch_group["array"]
            array_shape = [int(dim) for dim in array_obj.shape]
            array_dtype = str(array_obj.dtype)
            array_nbytes = int(np.prod(array_obj.shape, dtype=np.int64)) * int(array_obj.dtype.itemsize)

        del patches[patch_id]
        self._compact_time_axis(root)

        return {
            "patch_id": patch_id,
            "patch_deleted": True,
            "array_shape": array_shape,
            "array_dtype": array_dtype,
            "array_nbytes": array_nbytes,
            "remaining_patches": len(list(patches.keys())),
        }

    def purge_all_patches(self) -> dict[str, Any]:
        root = zarr.open_group(str(self.cube_store_path), mode="a")
        patches = root.require_group("patches")
        patch_ids = list(patches.keys())
        array_nbytes = 0
        for patch_id in patch_ids:
            patch_group = patches[patch_id]
            if "array" in patch_group:
                array_obj = patch_group["array"]
                array_nbytes += int(np.prod(array_obj.shape, dtype=np.int64)) * int(array_obj.dtype.itemsize)
            del patches[patch_id]
        root.attrs["time_axis_json"] = "[]"
        return {
            "patches_deleted": len(patch_ids),
            "array_nbytes_deleted": int(array_nbytes),
            "remaining_patches": 0,
        }

    def render_patch_preview_png(self, patch_id: str) -> bytes:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Pillow is required for cube preview rendering.") from exc

        arr = self.read_patch_array(patch_id)
        img_arr = self._array_to_preview_rgb(arr)
        img = Image.fromarray(img_arr, mode="RGB")
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        return buffer.getvalue()

    def query_window(
        self,
        x_min: int,
        y_min: int,
        x_max: int,
        y_max: int,
        time_start: str | None = None,
        time_end: str | None = None,
        channel_indices: list[int] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if x_max <= x_min or y_max <= y_min:
            raise RuntimeError("Invalid window range: x_max/y_max must be larger than min.")

        start_dt = _parse_time(time_start) if time_start else None
        end_dt = _parse_time(time_end) if time_end else None
        if start_dt and end_dt and end_dt < start_dt:
            raise RuntimeError("Invalid time range: time_end is before time_start.")

        root = zarr.open_group(str(self.cube_store_path), mode="r")
        patches = root.get("patches")
        if patches is None:
            empty = np.empty((0, y_max - y_min, x_max - x_min, 0), dtype=np.float32)
            meta = self._window_meta(x_min, y_min, x_max, y_max, [], [], 0)
            return empty, meta

        selected_entries: list[dict[str, Any]] = []
        for patch_id in patches.keys():
            pg = patches[patch_id]
            attrs = dict(pg.attrs)
            timestamp = str(attrs.get("timestamp", ""))
            if not timestamp:
                continue
            try:
                ts = _parse_time(timestamp)
            except ValueError:
                continue
            if start_dt and ts < start_dt:
                continue
            if end_dt and ts > end_dt:
                continue

            px = int(attrs.get("x_index", 0))
            py = int(attrs.get("y_index", 0))
            ph = int(attrs.get("height", 0))
            pw = int(attrs.get("width", 0))
            pc = int(attrs.get("channels", 0))
            if ph <= 0 or pw <= 0 or pc <= 0:
                continue
            if not self._has_overlap(px, py, pw, ph, x_min, y_min, x_max, y_max):
                continue

            selected_entries.append(
                {
                    "patch_id": patch_id,
                    "timestamp": timestamp,
                    "x_index": px,
                    "y_index": py,
                    "width": pw,
                    "height": ph,
                    "channels": pc,
                    "array": np.asarray(pg["array"]),
                }
            )

        time_axis = sorted({entry["timestamp"] for entry in selected_entries}, key=_parse_time)
        time_to_slot = {value: idx for idx, value in enumerate(time_axis)}

        if channel_indices:
            output_channels = len(channel_indices)
        else:
            output_channels = max((entry["channels"] for entry in selected_entries), default=0)

        output = np.full(
            (len(time_axis), y_max - y_min, x_max - x_min, output_channels),
            fill_value=0.0,
            dtype=np.float32,
        )

        contributing: list[dict[str, Any]] = []
        for entry in selected_entries:
            t_slot = time_to_slot[entry["timestamp"]]
            arr = self._to_hwc(np.asarray(entry["array"])).astype(np.float32, copy=False)

            wx0 = max(x_min, entry["x_index"])
            wy0 = max(y_min, entry["y_index"])
            wx1 = min(x_max, entry["x_index"] + entry["width"])
            wy1 = min(y_max, entry["y_index"] + entry["height"])
            if wx1 <= wx0 or wy1 <= wy0:
                continue

            src_x0 = wx0 - entry["x_index"]
            src_y0 = wy0 - entry["y_index"]
            src_x1 = src_x0 + (wx1 - wx0)
            src_y1 = src_y0 + (wy1 - wy0)
            dst_x0 = wx0 - x_min
            dst_y0 = wy0 - y_min
            dst_x1 = dst_x0 + (wx1 - wx0)
            dst_y1 = dst_y0 + (wy1 - wy0)

            if channel_indices:
                for out_idx, channel_idx in enumerate(channel_indices):
                    if 0 <= channel_idx < arr.shape[2]:
                        output[t_slot, dst_y0:dst_y1, dst_x0:dst_x1, out_idx] = arr[
                            src_y0:src_y1, src_x0:src_x1, channel_idx
                        ]
            else:
                c = min(arr.shape[2], output_channels)
                if c > 0:
                    output[t_slot, dst_y0:dst_y1, dst_x0:dst_x1, :c] = arr[
                        src_y0:src_y1, src_x0:src_x1, :c
                    ]

            contributing.append(
                {
                    "patch_id": entry["patch_id"],
                    "timestamp": entry["timestamp"],
                    "x_index": entry["x_index"],
                    "y_index": entry["y_index"],
                    "width": entry["width"],
                    "height": entry["height"],
                    "channels": entry["channels"],
                }
            )

        meta = self._window_meta(
            x_min=x_min,
            y_min=y_min,
            x_max=x_max,
            y_max=y_max,
            time_axis=time_axis,
            contributing_patches=contributing,
            output_channels=output_channels,
            extra={
                "query_mode": "pixel_grid",
                "cube_crs": self.cube_crs,
            },
        )
        return output, meta

    def query_window_geo(
        self,
        bbox: list[float],
        bbox_crs: str,
        out_width: int,
        out_height: int,
        time_start: str | None = None,
        time_end: str | None = None,
        channel_indices: list[int] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if len(bbox) != 4:
            raise RuntimeError("bbox must have exactly 4 values: minx,miny,maxx,maxy")
        if out_width <= 0 or out_height <= 0:
            raise RuntimeError("out_width and out_height must be positive.")
        qminx, qminy, qmaxx, qmaxy = [float(v) for v in bbox]
        if qmaxx <= qminx or qmaxy <= qminy:
            raise RuntimeError("Invalid bbox: max must be larger than min.")

        bbox_cube = self._transform_bbox([qminx, qminy, qmaxx, qmaxy], src_crs=bbox_crs, dst_crs=self.cube_crs)
        cminx, cminy, cmaxx, cmaxy = bbox_cube

        start_dt = _parse_time(time_start) if time_start else None
        end_dt = _parse_time(time_end) if time_end else None
        if start_dt and end_dt and end_dt < start_dt:
            raise RuntimeError("Invalid time range: time_end is before time_start.")

        root = zarr.open_group(str(self.cube_store_path), mode="r")
        patches = root.get("patches")
        if patches is None:
            empty = np.zeros((0, out_height, out_width, 0), dtype=np.float32)
            meta = self._window_meta(
                x_min=0,
                y_min=0,
                x_max=out_width,
                y_max=out_height,
                time_axis=[],
                contributing_patches=[],
                output_channels=0,
                extra={
                    "query_mode": "bbox_crs",
                    "query_bbox": [qminx, qminy, qmaxx, qmaxy],
                    "query_crs": bbox_crs,
                    "cube_bbox": [cminx, cminy, cmaxx, cmaxy],
                    "cube_crs": self.cube_crs,
                },
            )
            return empty, meta

        selected_entries: list[dict[str, Any]] = []
        for patch_id in patches.keys():
            pg = patches[patch_id]
            attrs = dict(pg.attrs)
            timestamp = str(attrs.get("timestamp", ""))
            if not timestamp:
                continue
            try:
                ts = _parse_time(timestamp)
            except ValueError:
                continue
            if start_dt and ts < start_dt:
                continue
            if end_dt and ts > end_dt:
                continue

            patch_bbox_cube = attrs.get("bbox_cube")
            if not isinstance(patch_bbox_cube, (list, tuple)) or len(patch_bbox_cube) != 4:
                continue
            pminx, pminy, pmaxx, pmaxy = [float(v) for v in patch_bbox_cube]
            if pmaxx <= pminx or pmaxy <= pminy:
                continue
            if not self._has_bbox_overlap([pminx, pminy, pmaxx, pmaxy], [cminx, cminy, cmaxx, cmaxy]):
                continue

            arr = self._to_hwc(np.asarray(pg["array"])).astype(np.float32, copy=False)
            ph, pw, pc = arr.shape
            if ph <= 0 or pw <= 0 or pc <= 0:
                continue
            selected_entries.append(
                {
                    "patch_id": patch_id,
                    "timestamp": timestamp,
                    "bbox_cube": [pminx, pminy, pmaxx, pmaxy],
                    "array": arr,
                    "height": ph,
                    "width": pw,
                    "channels": pc,
                }
            )

        time_axis = sorted({entry["timestamp"] for entry in selected_entries}, key=_parse_time)
        time_to_slot = {value: idx for idx, value in enumerate(time_axis)}

        if channel_indices:
            output_channels = len(channel_indices)
        else:
            output_channels = max((entry["channels"] for entry in selected_entries), default=0)

        output = np.zeros((len(time_axis), out_height, out_width, output_channels), dtype=np.float32)
        contributing: list[dict[str, Any]] = []

        query_dx = (cmaxx - cminx) / out_width
        query_dy = (cmaxy - cminy) / out_height

        for entry in sorted(selected_entries, key=lambda item: (item["timestamp"], item["patch_id"])):
            t_slot = time_to_slot[entry["timestamp"]]
            pminx, pminy, pmaxx, pmaxy = entry["bbox_cube"]
            arr = entry["array"]

            ov_minx = max(cminx, pminx)
            ov_miny = max(cminy, pminy)
            ov_maxx = min(cmaxx, pmaxx)
            ov_maxy = min(cmaxy, pmaxy)
            if ov_maxx <= ov_minx or ov_maxy <= ov_miny:
                continue

            col0 = max(0, int(np.floor((ov_minx - cminx) / query_dx)))
            col1 = min(out_width, int(np.ceil((ov_maxx - cminx) / query_dx)))
            row0 = max(0, int(np.floor((cmaxy - ov_maxy) / query_dy)))
            row1 = min(out_height, int(np.ceil((cmaxy - ov_miny) / query_dy)))
            if col1 <= col0 or row1 <= row0:
                continue

            cols = np.arange(col0, col1, dtype=np.float32)
            rows = np.arange(row0, row1, dtype=np.float32)
            xs = cminx + (cols + 0.5) * query_dx
            ys = cmaxy - (rows + 0.5) * query_dy
            grid_x, grid_y = np.meshgrid(xs, ys)

            src_col = np.floor((grid_x - pminx) / (pmaxx - pminx) * entry["width"]).astype(np.int64)
            src_row = np.floor((pmaxy - grid_y) / (pmaxy - pminy) * entry["height"]).astype(np.int64)

            valid = (
                (src_col >= 0)
                & (src_col < entry["width"])
                & (src_row >= 0)
                & (src_row < entry["height"])
            )

            clipped_col = np.clip(src_col, 0, entry["width"] - 1)
            clipped_row = np.clip(src_row, 0, entry["height"] - 1)
            sampled = arr[clipped_row, clipped_col, :]

            sampled_out = np.zeros((row1 - row0, col1 - col0, output_channels), dtype=np.float32)
            if channel_indices:
                for out_idx, channel_idx in enumerate(channel_indices):
                    if 0 <= channel_idx < sampled.shape[2]:
                        sampled_out[..., out_idx] = sampled[..., channel_idx]
            else:
                c = min(sampled.shape[2], output_channels)
                if c > 0:
                    sampled_out[..., :c] = sampled[..., :c]

            subview = output[t_slot, row0:row1, col0:col1, :]
            subview[:] = np.where(valid[..., None], sampled_out, subview)

            contributing.append(
                {
                    "patch_id": entry["patch_id"],
                    "timestamp": entry["timestamp"],
                    "bbox_cube": [pminx, pminy, pmaxx, pmaxy],
                    "shape": [entry["height"], entry["width"], entry["channels"]],
                }
            )

        meta = self._window_meta(
            x_min=0,
            y_min=0,
            x_max=out_width,
            y_max=out_height,
            time_axis=time_axis,
            contributing_patches=contributing,
            output_channels=output_channels,
            extra={
                "query_mode": "bbox_crs",
                "query_bbox": [qminx, qminy, qmaxx, qmaxy],
                "query_crs": bbox_crs,
                "cube_bbox": [cminx, cminy, cmaxx, cmaxy],
                "cube_crs": self.cube_crs,
                "output_width": out_width,
                "output_height": out_height,
            },
        )
        return output, meta

    def _window_meta(
        self,
        x_min: int,
        y_min: int,
        x_max: int,
        y_max: int,
        time_axis: list[str],
        contributing_patches: list[dict[str, Any]],
        output_channels: int,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "layout": "T,X,Y,C",
            "time_axis": time_axis,
            "x_range": [x_min, x_max],
            "y_range": [y_min, y_max],
            "window_shape": [len(time_axis), y_max - y_min, x_max - x_min, output_channels],
            "dtype": "float32",
            "fill_value": 0.0,
            "contributing_patches": contributing_patches,
        }
        if extra:
            payload.update(extra)
        return payload

    def _load_patch_array(
        self,
        image_uri: str,
        tensor_uri: str | None,
    ) -> tuple[np.ndarray, str, str]:
        if tensor_uri:
            loaded = self._try_load_tensor_uri(tensor_uri)
            if loaded is not None:
                return loaded
        return self._load_image_uri(image_uri)

    def _try_load_tensor_uri(self, tensor_uri: str) -> tuple[np.ndarray, str, str] | None:
        resolved = self._resolve_path_if_exists(tensor_uri)
        if resolved is None:
            return None
        suffix = resolved.suffix.lower()
        if suffix == ".npy":
            array = np.load(resolved, allow_pickle=False)
            return np.asarray(array), str(resolved), "npy"
        if suffix == ".npz":
            with np.load(resolved, allow_pickle=False) as data:
                if not data.files:
                    raise RuntimeError(f"NPZ has no arrays: {resolved}")
                array = data[data.files[0]]
            return np.asarray(array), str(resolved), "npz"
        if suffix == ".zarr":
            array_obj = zarr.open(str(resolved), mode="r")
            return np.asarray(array_obj), str(resolved), "zarr"

        image_like = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        if suffix in image_like:
            return self._load_image_from_file(resolved), str(resolved), "image_from_tensor_uri"
        return None

    def _load_image_uri(self, image_uri: str) -> tuple[np.ndarray, str, str]:
        if image_uri.startswith("data:"):
            encoded = image_uri.split(",", maxsplit=1)
            if len(encoded) != 2:
                raise RuntimeError("Invalid data URL image_uri.")
            content = base64.b64decode(encoded[1])
            return self._load_image_from_bytes(content), "data-url", "image_data_url"
        if image_uri.startswith("http://") or image_uri.startswith("https://"):
            try:
                resp = httpx.get(image_uri, timeout=60.0)
            except httpx.HTTPError as exc:
                raise RuntimeError(f"Failed to download image_uri: {exc}") from exc
            if resp.status_code >= 400:
                raise RuntimeError(f"Failed to download image_uri: HTTP {resp.status_code}")
            return self._load_image_from_bytes(resp.content), image_uri, "image_http"

        resolved = self._resolve_path_if_exists(image_uri)
        if resolved is None:
            raise RuntimeError(f"Image URI not found in data root: {image_uri}")
        return self._load_image_from_file(resolved), str(resolved), "image_file"

    def _resolve_path_if_exists(self, uri: str) -> Path | None:
        normalized = uri.replace("\\", "/").strip()
        if not normalized:
            return None

        candidates: list[Path] = []
        direct = Path(uri)
        if direct.is_absolute():
            candidates.append(direct)
        if normalized.startswith("/data/"):
            relative = normalized.removeprefix("/data/").lstrip("/")
            candidates.append(self.data_root / relative)
        else:
            candidates.append(self.data_root / normalized.lstrip("/"))

        for candidate in candidates:
            try:
                resolved = candidate.resolve(strict=True)
            except FileNotFoundError:
                continue
            if resolved.is_file():
                return resolved
        return None

    @staticmethod
    def _load_image_from_file(path: Path) -> np.ndarray:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Pillow is required to ingest image files into cube.") from exc
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            return np.asarray(rgb)

    @staticmethod
    def _load_image_from_bytes(content: bytes) -> np.ndarray:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Pillow is required to ingest image bytes into cube.") from exc
        with Image.open(io.BytesIO(content)) as img:
            rgb = img.convert("RGB")
            return np.asarray(rgb)

    @staticmethod
    def _normalize_array(arr: np.ndarray) -> np.ndarray:
        normalized = np.asarray(arr)
        if normalized.ndim == 0:
            raise RuntimeError("Cube array must have at least 1 dimension.")
        if normalized.dtype == np.dtype("O"):
            raise RuntimeError("Object dtype is not supported for cube storage.")
        return normalized

    @staticmethod
    def _to_hwc(arr: np.ndarray) -> np.ndarray:
        array = np.asarray(arr)
        if array.ndim == 2:
            return array[..., None]
        if array.ndim != 3:
            raise RuntimeError(f"Unsupported array dimensions for cube patch: {array.shape}")
        if array.shape[0] <= 16 and array.shape[-1] > 16:
            return np.transpose(array, (1, 2, 0))
        return array

    @staticmethod
    def _default_chunks(shape: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(max(1, min(dim, 256)) for dim in shape)

    def _write_quality_masks(
        self,
        patch_group: Any,
        patch_id: str,
        quality_masks: dict[str, np.ndarray],
        expected_shape: tuple[int, int],
    ) -> dict[str, dict[str, Any]]:
        if "quality_masks" in patch_group:
            del patch_group["quality_masks"]
        mask_group = patch_group.create_group("quality_masks")
        written: dict[str, dict[str, Any]] = {}
        for raw_name, raw_mask in quality_masks.items():
            name = self._safe_quality_mask_name(raw_name)
            if not name:
                continue
            mask = np.asarray(raw_mask)
            if mask.ndim == 3 and mask.shape[-1] == 1:
                mask = mask[..., 0]
            if mask.ndim != 2:
                raise RuntimeError(f"Quality mask '{name}' must be 2D, got shape {mask.shape}.")
            if tuple(mask.shape) != expected_shape:
                raise RuntimeError(
                    f"Quality mask '{name}' shape {mask.shape} does not match patch shape {expected_shape}."
                )
            mask = (mask > 0).astype(np.uint8)
            mask_group.create_array(
                name,
                data=mask,
                chunks=self._default_chunks(mask.shape),
                overwrite=True,
            )
            mask_group[name].attrs["mask_name"] = name
            mask_group[name].attrs["stored_at"] = _utc_now_iso()
            mask_group[name].attrs["value_semantics"] = "1=masked_invalid_or_cloud, 0=valid_candidate_pixel"
            written[name] = {
                "cube_uri": f"cube://patches/{patch_id}/quality_masks/{name}",
                "shape": [int(mask.shape[0]), int(mask.shape[1])],
                "dtype": str(mask.dtype),
                "masked_pixels": int(np.count_nonzero(mask)),
                "masked_ratio": float(np.count_nonzero(mask) / mask.size) if mask.size else 0.0,
            }
        return written

    @staticmethod
    def _safe_quality_mask_name(value: str) -> str:
        name = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(value).strip().lower())
        return name.strip("_")

    @staticmethod
    def _read_quality_mask_meta(patch_group: Any, patch_id: str) -> dict[str, dict[str, Any]]:
        if "quality_masks" not in patch_group:
            return {}
        mask_group = patch_group["quality_masks"]
        info: dict[str, dict[str, Any]] = {}
        for name in mask_group.keys():
            mask_obj = mask_group[name]
            mask_arr = np.asarray(mask_obj)
            info[str(name)] = {
                "cube_uri": f"cube://patches/{patch_id}/quality_masks/{name}",
                "shape": [int(dim) for dim in mask_obj.shape],
                "dtype": str(mask_obj.dtype),
                "masked_pixels": int(np.count_nonzero(mask_arr)),
                "masked_ratio": float(np.count_nonzero(mask_arr) / mask_arr.size) if mask_arr.size else 0.0,
            }
        return info

    @staticmethod
    def _json_to_dict(value: Any) -> dict[str, Any]:
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return {}
        if isinstance(value, dict):
            return value
        return {}

    @staticmethod
    def _array_to_preview_rgb(arr: np.ndarray) -> np.ndarray:
        array = np.asarray(arr)
        while array.ndim > 3:
            array = array[0]

        if array.ndim == 2:
            array = np.stack([array, array, array], axis=-1)
        elif array.ndim == 3:
            if array.shape[0] in {1, 3, 4} and array.shape[-1] not in {1, 3, 4}:
                array = np.transpose(array, (1, 2, 0))
            if array.shape[-1] == 1:
                array = np.repeat(array, 3, axis=-1)
            elif array.shape[-1] >= 3:
                array = array[..., :3]
            else:
                raise RuntimeError(f"Unsupported channel shape for preview: {array.shape}")
        else:
            raise RuntimeError(f"Unsupported array shape for preview: {array.shape}")

        if array.dtype != np.uint8:
            array_f = array.astype(np.float32)
            mn = float(np.min(array_f))
            mx = float(np.max(array_f))
            if mx - mn <= 1e-12:
                array = np.zeros_like(array_f, dtype=np.uint8)
            else:
                scaled = (array_f - mn) / (mx - mn)
                array = (scaled * 255.0).clip(0, 255).astype(np.uint8)
        return array

    @staticmethod
    def _extract_timestamp(metadata: dict[str, Any]) -> str:
        for key in ("timestamp", "time", "datetime", "acquired_at"):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                _parse_time(value.strip())
                return value.strip()
        return _utc_now_iso()

    @staticmethod
    def _extract_coord(metadata: dict[str, Any], keys: tuple[str, ...], default: int) -> int:
        for key in keys:
            value = metadata.get(key)
            if value is None:
                continue
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
        return default

    def _register_time(self, timestamp: str) -> None:
        root = zarr.open_group(str(self.cube_store_path), mode="a")
        raw = root.attrs.get("time_axis_json", "[]")
        axis: list[str] = []
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    axis = [str(item) for item in parsed]
            except json.JSONDecodeError:
                axis = []
        if timestamp not in axis:
            axis.append(timestamp)
            root.attrs["time_axis_json"] = json.dumps(axis, ensure_ascii=False)

    def _compact_time_axis(self, root: Any) -> None:
        patches = root.get("patches")
        patch_timestamps: set[str] = set()
        if patches is not None:
            for patch_id in patches.keys():
                attrs = dict(patches[patch_id].attrs)
                timestamp = attrs.get("timestamp")
                if isinstance(timestamp, str) and timestamp.strip():
                    patch_timestamps.add(timestamp.strip())

        raw = root.attrs.get("time_axis_json", "[]")
        axis: list[str] = []
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    axis = [str(item) for item in parsed]
            except json.JSONDecodeError:
                axis = []

        compacted = [timestamp for timestamp in axis if timestamp in patch_timestamps]
        if compacted != axis:
            root.attrs["time_axis_json"] = json.dumps(compacted, ensure_ascii=False)

    def _extract_patch_geospatial(
        self,
        metadata: dict[str, Any],
        width: int,
        height: int,
        x_index: int,
        y_index: int,
    ) -> tuple[str, list[float], list[float]]:
        crs = str(metadata.get("crs") or self.cube_crs)
        bbox_value = metadata.get("bbox")
        bbox = self._parse_bbox(bbox_value)
        if bbox is None:
            bbox = [float(x_index), float(y_index), float(x_index + width), float(y_index + height)]
            crs = self.cube_crs
        bbox_cube = self._transform_bbox(bbox, src_crs=crs, dst_crs=self.cube_crs)
        return crs, bbox, bbox_cube

    @staticmethod
    def _parse_bbox(value: Any) -> list[float] | None:
        if isinstance(value, str):
            parts = [p.strip() for p in value.split(",")]
            if len(parts) != 4:
                return None
            try:
                return [float(p) for p in parts]
            except ValueError:
                return None
        if isinstance(value, (list, tuple)) and len(value) == 4:
            try:
                return [float(v) for v in value]
            except (TypeError, ValueError):
                return None
        return None

    def _transform_bbox(self, bbox: list[float], src_crs: str, dst_crs: str) -> list[float]:
        if src_crs == dst_crs:
            return [float(v) for v in bbox]
        try:
            from pyproj import Transformer
        except ImportError as exc:
            raise RuntimeError(
                "pyproj is required for CRS transformation. Install dependency: pyproj"
            ) from exc
        minx, miny, maxx, maxy = [float(v) for v in bbox]
        transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
        xs, ys = transformer.transform(
            [minx, maxx, minx, maxx],
            [miny, miny, maxy, maxy],
        )
        return [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]

    @staticmethod
    def _has_bbox_overlap(a: list[float], b: list[float]) -> bool:
        return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])

    @staticmethod
    def _has_overlap(
        px: int,
        py: int,
        pw: int,
        ph: int,
        wx0: int,
        wy0: int,
        wx1: int,
        wy1: int,
    ) -> bool:
        return not (px + pw <= wx0 or px >= wx1 or py + ph <= wy0 or py >= wy1)
