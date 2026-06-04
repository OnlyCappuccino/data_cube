from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(tz=timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _bbox_to_polygon(bbox: list[float]) -> dict[str, Any]:
    minx, miny, maxx, maxy = [float(v) for v in bbox]
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [minx, miny],
                [maxx, miny],
                [maxx, maxy],
                [minx, maxy],
                [minx, miny],
            ]
        ],
    }


class StacCatalogIndex:
    def __init__(self, catalog_path: str) -> None:
        self.catalog_path = Path(catalog_path).resolve()
        self.catalog_path.parent.mkdir(parents=True, exist_ok=True)

    def upsert_item(
        self,
        patch_id: str,
        image_uri: str,
        cube_info: dict[str, Any],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        payload = self._read_catalog()
        items = payload.setdefault("items", {})
        cube_bbox = cube_info.get("bbox_cube") or cube_info.get("bbox") or [0.0, 0.0, 0.0, 0.0]
        timestamp = str(metadata.get("timestamp") or cube_info.get("timestamp") or _utc_now_iso())
        cube_uri = str(cube_info.get("cube_uri") or f"cube://patches/{patch_id}")

        item = {
            "type": "Feature",
            "stac_version": "1.0.0",
            "id": patch_id,
            "bbox": [float(v) for v in cube_bbox],
            "geometry": _bbox_to_polygon([float(v) for v in cube_bbox]),
            "properties": {
                "datetime": timestamp,
                "crs": str(metadata.get("crs") or cube_info.get("crs") or "EPSG:4326"),
                "cube_crs": str(cube_info.get("cube_crs") or "EPSG:4326"),
                "updated_at": _utc_now_iso(),
            },
            "assets": {
                "raw_image": {"href": image_uri, "type": "image/*"},
                "cube_patch": {"href": cube_uri, "type": "application/zarr"},
            },
        }
        ingest_pipeline = metadata.get("_ingest_pipeline") if isinstance(metadata.get("_ingest_pipeline"), dict) else {}
        cloud_report = ingest_pipeline.get("cloud_mask") if isinstance(ingest_pipeline.get("cloud_mask"), dict) else {}
        if cloud_report:
            item["properties"]["quality:cloud_mask_method"] = cloud_report.get("method")
            item["properties"]["quality:cloud_mask_source"] = cloud_report.get("source")
            item["properties"]["quality:cloud_mask_derived"] = bool(cloud_report.get("derived", False))
            item["properties"]["quality:cloud_mask_ratio"] = cloud_report.get("masked_ratio")
        quality_masks = cube_info.get("quality_masks")
        if isinstance(quality_masks, dict):
            for mask_name, mask_info in quality_masks.items():
                if not isinstance(mask_info, dict):
                    continue
                item["assets"][f"quality_mask_{mask_name}"] = {
                    "href": str(mask_info.get("cube_uri") or ""),
                    "type": "application/zarr",
                    "roles": ["quality-mask", str(mask_name)],
                    "title": f"Quality mask: {mask_name}",
                }
        items[patch_id] = item
        self._write_catalog(payload)
        return {"catalog_path": str(self.catalog_path), "item_id": patch_id}

    def delete_item(self, patch_id: str) -> dict[str, Any]:
        payload = self._read_catalog()
        items = payload.setdefault("items", {})
        removed = patch_id in items
        if removed:
            del items[patch_id]
        if removed or self.catalog_path.exists():
            self._write_catalog(payload)
        return {
            "catalog_path": str(self.catalog_path),
            "item_id": patch_id,
            "item_deleted": removed,
            "remaining_items": len(items),
        }

    def purge_all_items(self) -> dict[str, Any]:
        payload = self._read_catalog()
        items = payload.setdefault("items", {})
        deleted = len(items)
        payload["items"] = {}
        self._write_catalog(payload)
        return {
            "catalog_path": str(self.catalog_path),
            "items_deleted": deleted,
            "remaining_items": 0,
        }

    def _read_catalog(self) -> dict[str, Any]:
        if not self.catalog_path.exists():
            return {
                "stac_version": "1.0.0",
                "type": "Catalog",
                "id": "semantic-data-cube",
                "description": "Local STAC-like index for ingested patches.",
                "items": {},
            }
        try:
            parsed = json.loads(self.catalog_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        return {
            "stac_version": "1.0.0",
            "type": "Catalog",
            "id": "semantic-data-cube",
            "description": "Local STAC-like index for ingested patches.",
            "items": {},
        }

    def _write_catalog(self, payload: dict[str, Any]) -> None:
        self.catalog_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
