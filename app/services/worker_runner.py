from __future__ import annotations

import inspect
import logging
import time
from typing import Any, Callable

from app.db.task_store import TaskStore
from app.domain import TaskCancelledError
from app.services.delete_service import DeleteService
from app.services.ingest_service import IngestService
from app.services.model_gateway_client import RetryableModelError
from app.services.open_recognition_service import OpenRecognitionService
from app.services.query_service import QueryService

LOGGER = logging.getLogger(__name__)


class WorkerRunner:
    def __init__(
        self,
        task_store: TaskStore,
        ingest_service: IngestService,
        query_service: QueryService,
        delete_service: DeleteService | None = None,
        open_recognition_service: OpenRecognitionService | None = None,
        poll_interval_seconds: float = 1.0,
    ) -> None:
        self.task_store = task_store
        self.ingest_service = ingest_service
        self.query_service = query_service
        self.delete_service = delete_service
        self.open_recognition_service = open_recognition_service
        self.poll_interval_seconds = poll_interval_seconds
        self._stopped = False

    def stop(self) -> None:
        self._stopped = True

    def run_forever(self) -> None:
        LOGGER.info("worker started (poll_interval_seconds=%s)", self.poll_interval_seconds)
        while not self._stopped:
            did_work = self.process_once()
            if not did_work:
                time.sleep(self.poll_interval_seconds)

    def process_once(self) -> bool:
        task = self.task_store.claim_next_task()
        if not task:
            return False

        def should_cancel() -> bool:
            return self.task_store.is_cancel_requested(task.task_id)

        if should_cancel():
            self.task_store.mark_canceled(task.task_id)
            LOGGER.info("task already canceled before execution task_id=%s task_type=%s", task.task_id, task.task_type)
            return True

        LOGGER.info("claimed task task_id=%s task_type=%s", task.task_id, task.task_type)
        try:
            result = self._dispatch(
                task_id=task.task_id,
                task_type=task.task_type,
                payload=task.payload,
                should_cancel=should_cancel,
            )
            if should_cancel():
                self.task_store.mark_canceled(task.task_id)
                LOGGER.info("canceled task task_id=%s task_type=%s", task.task_id, task.task_type)
                return True

            updated = self.task_store.mark_completed(task.task_id, result)
            if updated:
                LOGGER.info("completed task task_id=%s task_type=%s", task.task_id, task.task_type)
            else:
                if should_cancel():
                    self.task_store.mark_canceled(task.task_id)
                    LOGGER.info("canceled task task_id=%s task_type=%s", task.task_id, task.task_type)
                else:
                    LOGGER.warning(
                        "task state changed before completion update task_id=%s task_type=%s",
                        task.task_id,
                        task.task_type,
                    )
            return True
        except TaskCancelledError as exc:
            self.task_store.mark_canceled(task.task_id, str(exc))
            LOGGER.info("task canceled during execution task_id=%s task_type=%s", task.task_id, task.task_type)
            return True
        except RetryableModelError as exc:
            if should_cancel():
                self.task_store.mark_canceled(task.task_id)
                LOGGER.info("task canceled after retryable failure task_id=%s task_type=%s", task.task_id, task.task_type)
                return True
            self.task_store.mark_retry(task.task_id, str(exc))
            LOGGER.warning(
                "retryable task failure task_id=%s task_type=%s error=%s",
                task.task_id,
                task.task_type,
                exc,
            )
            return True
        except Exception as exc:
            if should_cancel():
                self.task_store.mark_canceled(task.task_id)
                LOGGER.info("task canceled after exception task_id=%s task_type=%s", task.task_id, task.task_type)
                return True
            self.task_store.mark_failed(task.task_id, str(exc))
            LOGGER.exception(
                "failed task task_id=%s task_type=%s error=%s",
                task.task_id,
                task.task_type,
                exc,
            )
            return True

    def _dispatch(
        self,
        task_id: str,
        task_type: str,
        payload: dict[str, Any],
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        if task_type == "ingest":
            manifest_path = str(payload["manifest_path"])
            process_manifest = self.ingest_service.process_manifest
            parameters = inspect.signature(process_manifest).parameters
            if "progress_callback" in parameters:
                def _progress_callback(progress_payload: dict[str, Any]) -> None:
                    try:
                        self.task_store.update_task_progress(task_id, progress_payload)
                    except Exception:
                        LOGGER.exception(
                            "failed to persist ingest progress task_id=%s",
                            task_id,
                        )

                return process_manifest(
                    manifest_path,
                    should_cancel=should_cancel,
                    progress_callback=_progress_callback,
                )
            return process_manifest(manifest_path, should_cancel=should_cancel)
        if task_type == "query":
            return self.query_service.process_query(
                query_text=str(payload["query_text"]),
                top_k=int(payload.get("top_k", 10)),
                filters=payload.get("filters") or {},
                should_cancel=should_cancel,
            )
        if task_type == "open_recognition":
            if self.open_recognition_service is None:
                raise ValueError("Open recognition service is not configured in worker.")

            def _progress_callback(progress_payload: dict[str, Any]) -> None:
                try:
                    self.task_store.update_task_progress(task_id, progress_payload)
                except Exception:
                    LOGGER.exception(
                        "failed to persist open recognition progress task_id=%s",
                        task_id,
                    )

            return self.open_recognition_service.process_manifest(
                manifest_path=str(payload["manifest_path"]),
                max_terms_per_image=(
                    int(payload["max_terms_per_image"])
                    if payload.get("max_terms_per_image") is not None
                    else None
                ),
                should_cancel=should_cancel,
                progress_callback=_progress_callback,
            )
        if task_type == "delete_patch":
            if self.delete_service is None:
                raise ValueError("Delete service is not configured in worker.")
            return self.delete_service.delete_patch(
                patch_id=str(payload["patch_id"]),
                delete_orphan_concepts=bool(payload.get("delete_orphan_concepts", True)),
                should_cancel=should_cancel,
            )
        raise ValueError(f"Unknown task type: {task_type}")
