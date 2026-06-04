from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

from app.config import Settings, get_settings
from app.db.task_store import TaskStore
from app.graph.factory import create_graph_repository
from app.schemas import (
    DeleteCreateRequest,
    IngestCreateRequest,
    OpenRecognitionCreateRequest,
    PurgeAllRequest,
    QueryCreateRequest,
    TaskAcceptedResponse,
    TaskStatusResponse,
)
from app.services.data_cube_store import LocalDataCubeStore
from app.services.delete_service import DeleteService
from app.services.stac_index import StacCatalogIndex


def _to_status_response(task, progress: dict[str, Any] | None = None) -> TaskStatusResponse:
    return TaskStatusResponse(
        task_id=task.task_id,
        task_type=task.task_type,
        status=task.status,
        attempts=task.attempts,
        max_attempts=task.max_attempts,
        error=task.error,
        result=task.result,
        progress=progress,
        created_at=task.created_at,
        updated_at=task.updated_at,
    )


def _resolve_manifest_path(manifest_path: str, data_root: Path) -> Path | None:
    normalized = manifest_path.replace("\\", "/").strip()
    if not normalized:
        return None

    candidates: list[Path] = []
    path_obj = Path(manifest_path)
    if path_obj.is_absolute():
        candidates.append(path_obj)
    if normalized.startswith("/data/"):
        relative = normalized.removeprefix("/data/").lstrip("/")
        candidates.append(data_root / relative)
    else:
        candidates.append(data_root / normalized.lstrip("/"))
        candidates.append(Path(normalized))

    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except FileNotFoundError:
            continue
        if resolved.is_file():
            return resolved
    return None


def _try_count_manifest_samples(manifest_path: str, data_root: Path) -> int | None:
    resolved = _resolve_manifest_path(manifest_path, data_root)
    if resolved is None:
        return None
    try:
        content = json.loads(resolved.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    samples = content.get("samples")
    if not isinstance(samples, list):
        return None
    return len(samples)


def _to_non_negative_int(value: Any) -> int | None:
    if not isinstance(value, (int, float)):
        return None
    number = int(value)
    if number < 0:
        return None
    return number


def _build_ingest_progress(task, task_store: TaskStore, data_root: Path) -> dict[str, Any] | None:
    if task.task_type != "ingest":
        return None

    result = task.result if isinstance(task.result, dict) else {}
    payload = task.payload if isinstance(task.payload, dict) else {}

    total_count = _to_non_negative_int(result.get("total_count"))
    if total_count is None:
        total_count = _to_non_negative_int(payload.get("expected_total_count"))

    processed_count = _to_non_negative_int(result.get("processed_count"))
    success_count = _to_non_negative_int(result.get("success_count")) or 0
    failure_count = _to_non_negative_int(result.get("failure_count")) or 0
    if processed_count is None and (success_count > 0 or failure_count > 0):
        processed_count = success_count + failure_count

    if processed_count is None:
        start_patch_mapping_count = _to_non_negative_int(payload.get("start_patch_mapping_count")) or 0
        current_patch_mapping_count = task_store.get_patch_mapping_count()
        processed_count = max(0, current_patch_mapping_count - start_patch_mapping_count)

    if total_count is None:
        manifest_path = payload.get("manifest_path")
        if isinstance(manifest_path, str) and manifest_path:
            total_count = _try_count_manifest_samples(manifest_path, data_root)

    if task.status in {"completed", "failed", "canceled"} and total_count is None:
        total_count = processed_count

    current_patch_id = result.get("current_patch_id") if isinstance(result.get("current_patch_id"), str) else None
    if not current_patch_id:
        latest_mapping = task_store.get_latest_patch_mapping()
        if latest_mapping is not None:
            current_patch_id = latest_mapping.get("patch_id")

    progress_percent = None
    if total_count is not None and total_count > 0:
        progress_percent = round(min(100.0, (float(processed_count) / float(total_count)) * 100.0), 2)

    now_utc = datetime.now(timezone.utc)
    started_at = task.created_at.astimezone(timezone.utc)
    elapsed_seconds = max(0.0, (now_utc - started_at).total_seconds())
    throughput_per_hour = None
    eta_seconds = None
    if elapsed_seconds > 0 and processed_count > 0:
        throughput_per_hour = round(float(processed_count) / elapsed_seconds * 3600.0, 2)
        if total_count is not None and total_count > processed_count:
            remaining = total_count - processed_count
            eta_seconds = int(round(remaining / (float(processed_count) / elapsed_seconds)))

    progress: dict[str, Any] = {
        "processed_count": processed_count,
        "success_count": success_count,
        "failure_count": failure_count,
        "current_patch_id": current_patch_id,
        "elapsed_seconds": int(round(elapsed_seconds)),
    }
    if total_count is not None:
        progress["total_count"] = total_count
    if progress_percent is not None:
        progress["progress_percent"] = progress_percent
    if throughput_per_hour is not None:
        progress["throughput_per_hour"] = throughput_per_hour
    if eta_seconds is not None:
        progress["eta_seconds"] = eta_seconds
    if isinstance(result.get("last_error"), str) and result.get("last_error"):
        progress["last_error"] = result["last_error"]
    return progress


def _build_open_recognition_progress(task) -> dict[str, Any] | None:
    if task.task_type != "open_recognition":
        return None
    result = task.result if isinstance(task.result, dict) else {}
    progress: dict[str, Any] = {}
    for key in (
        "manifest_path",
        "total_count",
        "processed_count",
        "success_count",
        "failure_count",
        "current_patch_id",
        "last_error",
    ):
        if key in result:
            progress[key] = result[key]
    total = _to_non_negative_int(progress.get("total_count"))
    processed = _to_non_negative_int(progress.get("processed_count"))
    if total is not None and total > 0 and processed is not None:
        progress["progress_percent"] = round(min(100.0, float(processed) / float(total) * 100.0), 2)
    return progress or None


def _build_task_progress(task, task_store: TaskStore, data_root: Path) -> dict[str, Any] | None:
    return _build_ingest_progress(task, task_store=task_store, data_root=data_root) or _build_open_recognition_progress(task)


def _resolve_image_path(image_uri: str, data_root: Path) -> Path:
    normalized = image_uri.replace("\\", "/").strip()
    if not normalized:
        raise HTTPException(status_code=400, detail="image_uri is required.")

    candidates: list[Path] = []
    uri_path = Path(image_uri)
    if uri_path.is_absolute():
        candidates.append(uri_path)

    if normalized.startswith("/data/"):
        relative = normalized.removeprefix("/data/").lstrip("/")
        candidates.append(data_root / relative)
    else:
        candidates.append(data_root / normalized.lstrip("/"))

    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except FileNotFoundError:
            continue
        if not resolved.is_file():
            continue
        if resolved.is_relative_to(data_root):
            return resolved
    raise HTTPException(status_code=404, detail=f"Image not found under data root: {image_uri}")


def _build_preview_response(path: Path) -> Response:
    if path.suffix.lower() not in {".tif", ".tiff"}:
        return FileResponse(path)

    try:
        from PIL import Image
    except ImportError as exc:
        raise HTTPException(
            status_code=500,
            detail="Pillow is required to preview TIFF images.",
        ) from exc

    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            buffer = io.BytesIO()
            rgb.save(buffer, format="PNG")
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to render TIFF preview: {exc}") from exc
    return Response(content=buffer.getvalue(), media_type="image/png")


def _augment_query_results_with_preview(
    result: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not isinstance(result, dict):
        return result
    rows = result.get("results")
    if not isinstance(rows, list):
        return result
    enriched: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            enriched.append({"raw": row})
            continue
        image_uri = row.get("image_uri")
        preview_url = (
            f"/v1/image-preview?image_uri={quote(image_uri, safe='')}"
            if isinstance(image_uri, str) and image_uri
            else None
        )
        item = dict(row)
        if preview_url:
            item["preview_url"] = preview_url
        if isinstance(item.get("patch_id"), str) and item["patch_id"]:
            patch_id = item["patch_id"]
            item["cube_meta_url"] = f"/v1/cube/{quote(patch_id, safe='')}/meta"
            item["cube_preview_url"] = f"/v1/cube/{quote(patch_id, safe='')}/preview"
            item["cube_array_url"] = f"/v1/cube/{quote(patch_id, safe='')}/array"
        enriched.append(item)
    updated = dict(result)
    updated["results"] = enriched
    return updated


def _window_slice_to_png_bytes(window_txyc: np.ndarray, t_index: int = 0) -> bytes:
    if window_txyc.ndim != 4:
        raise RuntimeError(f"Expected 4D array [T,Y,X,C], got shape={window_txyc.shape}")
    if window_txyc.shape[0] <= 0:
        raise RuntimeError("No time slices in window result.")
    if t_index < 0 or t_index >= window_txyc.shape[0]:
        raise RuntimeError(f"t_index out of range: {t_index}")

    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required for window preview rendering.") from exc

    arr = np.asarray(window_txyc[t_index])
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3:
        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        elif arr.shape[-1] >= 3:
            arr = arr[..., :3]
        else:
            raise RuntimeError(f"Unsupported channel shape for preview: {arr.shape}")
    else:
        raise RuntimeError(f"Unsupported slice shape for preview: {arr.shape}")

    if arr.dtype != np.uint8:
        arr_f = arr.astype(np.float32)
        mn = float(np.min(arr_f))
        mx = float(np.max(arr_f))
        if mx - mn <= 1e-12:
            arr = np.zeros_like(arr_f, dtype=np.uint8)
        else:
            arr = ((arr_f - mn) / (mx - mn) * 255.0).clip(0, 255).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB")
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def create_app(
    settings: Settings | None = None,
    task_store: TaskStore | None = None,
    delete_service: DeleteService | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    task_store = task_store or TaskStore(settings.task_db_path)
    data_root = Path(settings.data_root).resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    cube_store = LocalDataCubeStore(
        cube_store_path=settings.cube_store_path,
        data_root=settings.data_root,
        cube_crs=settings.cube_crs,
    )
    ui_index = Path(__file__).resolve().parent / "ui" / "index.html"
    app = FastAPI(title=settings.app_name, version="0.1.0")
    managed_graph_repository = None
    resolved_delete_service = delete_service

    def _get_delete_service() -> DeleteService:
        nonlocal managed_graph_repository
        nonlocal resolved_delete_service
        if resolved_delete_service is not None:
            return resolved_delete_service
        managed_graph_repository = create_graph_repository(settings)
        resolved_delete_service = DeleteService(
            graph_repository=managed_graph_repository,
            cube_store=cube_store,
            task_store=task_store,
            stac_index=StacCatalogIndex(settings.stac_catalog_path),
        )
        return resolved_delete_service

    @app.on_event("shutdown")
    def _close_managed_graph_repository() -> None:
        nonlocal managed_graph_repository
        if managed_graph_repository is not None:
            managed_graph_repository.close()
            managed_graph_repository = None

    @app.get("/healthz")
    def healthz() -> dict[str, str | bool]:
        return {"status": "ok", "ui_ready": ui_index.exists()}

    @app.get("/ui", response_class=HTMLResponse)
    def ui_page() -> Response:
        if not ui_index.exists():
            raise HTTPException(status_code=500, detail="UI file not found.")
        return FileResponse(ui_index)

    @app.get("/v1/image-preview")
    def image_preview(
        image_uri: str = Query(..., min_length=1),
    ) -> Response:
        resolved = _resolve_image_path(image_uri, data_root)
        return _build_preview_response(resolved)

    @app.get("/v1/cube/{patch_id}/meta")
    def cube_patch_meta(patch_id: str) -> dict[str, Any]:
        try:
            return cube_store.get_patch_meta(patch_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/cube/{patch_id}/array")
    def cube_patch_array(
        patch_id: str,
        fmt: str = Query(default="npy", pattern="^(npy|json)$"),
    ) -> Response:
        try:
            array = cube_store.read_patch_array(patch_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if fmt == "json":
            payload = {
                "patch_id": patch_id,
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "data": array.tolist(),
            }
            return JSONResponse(content=payload)
        buffer = io.BytesIO()
        np.save(buffer, array)
        return Response(
            content=buffer.getvalue(),
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{patch_id}.npy"'},
        )

    @app.get("/v1/cube/{patch_id}/preview")
    def cube_patch_preview(patch_id: str) -> Response:
        try:
            content = cube_store.render_patch_preview_png(patch_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return Response(content=content, media_type="image/png")

    @app.get("/v1/cube/window")
    def cube_window(
        x_min: int = Query(...),
        y_min: int = Query(...),
        x_max: int = Query(...),
        y_max: int = Query(...),
        time_start: str | None = Query(default=None),
        time_end: str | None = Query(default=None),
        channels: str | None = Query(default=None, description="Comma-separated channel indices"),
        fmt: str = Query(default="npy", pattern="^(npy|json)$"),
    ) -> Response:
        channel_indices: list[int] | None = None
        if channels:
            try:
                channel_indices = [int(item.strip()) for item in channels.split(",") if item.strip() != ""]
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="channels must be comma-separated integers.") from exc

        try:
            array, meta = cube_store.query_window(
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                time_start=time_start,
                time_end=time_end,
                channel_indices=channel_indices,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if fmt == "json":
            payload = dict(meta)
            payload["data"] = array.tolist()
            return JSONResponse(content=payload)

        buffer = io.BytesIO()
        np.save(buffer, array)
        return Response(
            content=buffer.getvalue(),
            media_type="application/octet-stream",
            headers={"Content-Disposition": 'attachment; filename="cube_window.npy"'},
        )

    @app.get("/v1/cube/window-geo")
    def cube_window_geo(
        bbox: str = Query(..., description="minx,miny,maxx,maxy"),
        crs: str = Query(default="EPSG:4326"),
        out_width: int = Query(default=256, ge=1, le=4096),
        out_height: int = Query(default=256, ge=1, le=4096),
        time_start: str | None = Query(default=None),
        time_end: str | None = Query(default=None),
        channels: str | None = Query(default=None, description="Comma-separated channel indices"),
        fmt: str = Query(default="npy", pattern="^(npy|json)$"),
    ) -> Response:
        parts = [item.strip() for item in bbox.split(",")]
        if len(parts) != 4:
            raise HTTPException(status_code=400, detail="bbox must be minx,miny,maxx,maxy")
        try:
            bbox_values = [float(item) for item in parts]
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="bbox must contain numeric values") from exc

        channel_indices: list[int] | None = None
        if channels:
            try:
                channel_indices = [int(item.strip()) for item in channels.split(",") if item.strip() != ""]
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="channels must be comma-separated integers.") from exc

        try:
            array, meta = cube_store.query_window_geo(
                bbox=bbox_values,
                bbox_crs=crs,
                out_width=out_width,
                out_height=out_height,
                time_start=time_start,
                time_end=time_end,
                channel_indices=channel_indices,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if fmt == "json":
            payload = dict(meta)
            payload["data"] = array.tolist()
            return JSONResponse(content=payload)

        buffer = io.BytesIO()
        np.save(buffer, array)
        return Response(
            content=buffer.getvalue(),
            media_type="application/octet-stream",
            headers={"Content-Disposition": 'attachment; filename="cube_window_geo.npy"'},
        )

    @app.get("/v1/cube/window-geo-preview")
    def cube_window_geo_preview(
        bbox: str = Query(..., description="minx,miny,maxx,maxy"),
        crs: str = Query(default="EPSG:4326"),
        out_width: int = Query(default=256, ge=1, le=4096),
        out_height: int = Query(default=256, ge=1, le=4096),
        t_index: int = Query(default=0, ge=0),
        time_start: str | None = Query(default=None),
        time_end: str | None = Query(default=None),
        channels: str | None = Query(default=None, description="Comma-separated channel indices"),
    ) -> Response:
        parts = [item.strip() for item in bbox.split(",")]
        if len(parts) != 4:
            raise HTTPException(status_code=400, detail="bbox must be minx,miny,maxx,maxy")
        try:
            bbox_values = [float(item) for item in parts]
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="bbox must contain numeric values") from exc

        channel_indices: list[int] | None = None
        if channels:
            try:
                channel_indices = [int(item.strip()) for item in channels.split(",") if item.strip() != ""]
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="channels must be comma-separated integers.") from exc

        try:
            array, _ = cube_store.query_window_geo(
                bbox=bbox_values,
                bbox_crs=crs,
                out_width=out_width,
                out_height=out_height,
                time_start=time_start,
                time_end=time_end,
                channel_indices=channel_indices,
            )
            content = _window_slice_to_png_bytes(array, t_index=t_index)
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return Response(content=content, media_type="image/png")

    @app.delete("/v1/patches/{patch_id}")
    def delete_patch(
        patch_id: str,
        delete_orphan_concepts: bool = Query(default=True),
    ) -> dict[str, Any]:
        service = _get_delete_service()
        return service.delete_patch(
            patch_id=patch_id,
            delete_orphan_concepts=delete_orphan_concepts,
        )

    @app.post("/v1/admin/purge-all")
    def purge_all_data(req: PurgeAllRequest) -> dict[str, Any]:
        service = _get_delete_service()
        return service.purge_all(delete_task_history=bool(req.delete_task_history))

    @app.get("/v1/admin/graph-summary")
    def graph_summary() -> dict[str, Any]:
        service = _get_delete_service()
        return service.graph_summary()

    @app.post("/v1/ingest", response_model=TaskAcceptedResponse)
    def create_ingest_job(req: IngestCreateRequest) -> TaskAcceptedResponse:
        ingest_payload: dict[str, Any] = {
            "manifest_path": req.manifest_path,
            "start_patch_mapping_count": task_store.get_patch_mapping_count(),
        }
        expected_total_count = _try_count_manifest_samples(req.manifest_path, data_root)
        if expected_total_count is not None:
            ingest_payload["expected_total_count"] = expected_total_count
        task = task_store.create_task(
            task_type="ingest",
            payload=ingest_payload,
            max_attempts=req.max_attempts or settings.default_max_attempts,
        )
        return TaskAcceptedResponse(task_id=task.task_id, status=task.status)

    @app.get("/v1/ingest/{job_id}", response_model=TaskStatusResponse)
    def get_ingest_job(job_id: str) -> TaskStatusResponse:
        task = task_store.get_task(job_id)
        if not task or task.task_type != "ingest":
            raise HTTPException(status_code=404, detail="Ingest job not found.")
        return _to_status_response(
            task,
            progress=_build_ingest_progress(task, task_store=task_store, data_root=data_root),
        )

    @app.post("/v1/query", response_model=TaskAcceptedResponse)
    def create_query_job(req: QueryCreateRequest) -> TaskAcceptedResponse:
        task = task_store.create_task(
            task_type="query",
            payload={
                "query_text": req.query_text,
                "top_k": req.top_k,
                "filters": req.filters,
            },
            max_attempts=req.max_attempts or settings.default_max_attempts,
        )
        return TaskAcceptedResponse(task_id=task.task_id, status=task.status)

    @app.get("/v1/query/{request_id}", response_model=TaskStatusResponse)
    def get_query_job(request_id: str) -> TaskStatusResponse:
        task = task_store.get_task(request_id)
        if not task or task.task_type != "query":
            raise HTTPException(status_code=404, detail="Query request not found.")
        response = _to_status_response(task)
        response.result = _augment_query_results_with_preview(response.result)
        return response

    @app.post("/v1/open-recognition", response_model=TaskAcceptedResponse)
    def create_open_recognition_job(req: OpenRecognitionCreateRequest) -> TaskAcceptedResponse:
        payload: dict[str, Any] = {
            "manifest_path": req.manifest_path,
        }
        if req.max_terms_per_image is not None:
            payload["max_terms_per_image"] = req.max_terms_per_image
        expected_total_count = _try_count_manifest_samples(req.manifest_path, data_root)
        if expected_total_count is not None:
            payload["expected_total_count"] = expected_total_count
        task = task_store.create_task(
            task_type="open_recognition",
            payload=payload,
            max_attempts=req.max_attempts or settings.default_max_attempts,
        )
        return TaskAcceptedResponse(task_id=task.task_id, status=task.status)

    @app.get("/v1/open-recognition/{task_id}", response_model=TaskStatusResponse)
    def get_open_recognition_job(task_id: str) -> TaskStatusResponse:
        task = task_store.get_task(task_id)
        if not task or task.task_type != "open_recognition":
            raise HTTPException(status_code=404, detail="Open recognition task not found.")
        return _to_status_response(task, progress=_build_open_recognition_progress(task))

    @app.post("/v1/delete", response_model=TaskAcceptedResponse)
    def create_delete_job(req: DeleteCreateRequest) -> TaskAcceptedResponse:
        task = task_store.create_task(
            task_type="delete_patch",
            payload={
                "patch_id": req.patch_id,
                "delete_orphan_concepts": bool(req.delete_orphan_concepts),
            },
            max_attempts=req.max_attempts or settings.default_max_attempts,
        )
        return TaskAcceptedResponse(task_id=task.task_id, status=task.status)

    @app.get("/v1/delete/{job_id}", response_model=TaskStatusResponse)
    def get_delete_job(job_id: str) -> TaskStatusResponse:
        task = task_store.get_task(job_id)
        if not task or task.task_type != "delete_patch":
            raise HTTPException(status_code=404, detail="Delete job not found.")
        return _to_status_response(task)

    @app.get("/v1/tasks/{task_id}", response_model=TaskStatusResponse)
    def get_any_task(task_id: str) -> TaskStatusResponse:
        task = task_store.get_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="Task not found.")
        response = _to_status_response(
            task,
            progress=_build_task_progress(task, task_store=task_store, data_root=data_root),
        )
        if task.task_type == "query":
            response.result = _augment_query_results_with_preview(response.result)
        return response

    @app.post("/v1/tasks/{task_id}/cancel", response_model=TaskStatusResponse)
    def cancel_task(task_id: str) -> TaskStatusResponse:
        task = task_store.request_cancel(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="Task not found.")
        response = _to_status_response(
            task,
            progress=_build_task_progress(task, task_store=task_store, data_root=data_root),
        )
        if task.task_type == "query":
            response.result = _augment_query_results_with_preview(response.result)
        return response

    return app


app = create_app()
