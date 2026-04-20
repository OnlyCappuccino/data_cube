from __future__ import annotations

import time
from typing import Any

from app.db.task_store import TaskStore
from app.services.delete_service import DeleteService
from app.services.ingest_service import IngestService
from app.services.model_gateway_client import RetryableModelError
from app.services.query_service import QueryService


class WorkerRunner:
    def __init__(
        self,
        task_store: TaskStore,
        ingest_service: IngestService,
        query_service: QueryService,
        delete_service: DeleteService | None = None,
        poll_interval_seconds: float = 1.0,
    ) -> None:
        self.task_store = task_store
        self.ingest_service = ingest_service
        self.query_service = query_service
        self.delete_service = delete_service
        self.poll_interval_seconds = poll_interval_seconds
        self._stopped = False

    def stop(self) -> None:
        self._stopped = True

    def run_forever(self) -> None:
        while not self._stopped:
            did_work = self.process_once()
            if not did_work:
                time.sleep(self.poll_interval_seconds)

    def process_once(self) -> bool:
        task = self.task_store.claim_next_task()
        if not task:
            return False

        try:
            result = self._dispatch(task.task_type, task.payload)
            self.task_store.mark_completed(task.task_id, result)
            return True
        except RetryableModelError as exc:
            self.task_store.mark_retry(task.task_id, str(exc))
            return True
        except Exception as exc:
            self.task_store.mark_failed(task.task_id, str(exc))
            return True

    def _dispatch(self, task_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        if task_type == "ingest":
            manifest_path = str(payload["manifest_path"])
            return self.ingest_service.process_manifest(manifest_path)
        if task_type == "query":
            return self.query_service.process_query(
                query_text=str(payload["query_text"]),
                top_k=int(payload.get("top_k", 10)),
                filters=payload.get("filters") or {},
            )
        if task_type == "delete_patch":
            if self.delete_service is None:
                raise ValueError("Delete service is not configured in worker.")
            return self.delete_service.delete_patch(
                patch_id=str(payload["patch_id"]),
                delete_orphan_concepts=bool(payload.get("delete_orphan_concepts", True)),
            )
        raise ValueError(f"Unknown task type: {task_type}")
