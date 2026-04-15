from __future__ import annotations

from fastapi import FastAPI, HTTPException

from app.config import Settings, get_settings
from app.db.task_store import TaskStore
from app.schemas import (
    IngestCreateRequest,
    QueryCreateRequest,
    TaskAcceptedResponse,
    TaskStatusResponse,
)


def _to_status_response(task) -> TaskStatusResponse:
    return TaskStatusResponse(
        task_id=task.task_id,
        task_type=task.task_type,
        status=task.status,
        attempts=task.attempts,
        max_attempts=task.max_attempts,
        error=task.error,
        result=task.result,
        created_at=task.created_at,
        updated_at=task.updated_at,
    )


def create_app(settings: Settings | None = None, task_store: TaskStore | None = None) -> FastAPI:
    settings = settings or get_settings()
    task_store = task_store or TaskStore(settings.task_db_path)
    app = FastAPI(title=settings.app_name, version="0.1.0")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/ingest", response_model=TaskAcceptedResponse)
    def create_ingest_job(req: IngestCreateRequest) -> TaskAcceptedResponse:
        task = task_store.create_task(
            task_type="ingest",
            payload={"manifest_path": req.manifest_path},
            max_attempts=req.max_attempts or settings.default_max_attempts,
        )
        return TaskAcceptedResponse(task_id=task.task_id, status=task.status)

    @app.get("/v1/ingest/{job_id}", response_model=TaskStatusResponse)
    def get_ingest_job(job_id: str) -> TaskStatusResponse:
        task = task_store.get_task(job_id)
        if not task or task.task_type != "ingest":
            raise HTTPException(status_code=404, detail="Ingest job not found.")
        return _to_status_response(task)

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
        return _to_status_response(task)

    return app


app = create_app()

