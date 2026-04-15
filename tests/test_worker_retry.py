from pathlib import Path

from app.db.task_store import TASK_STATUS_COMPLETED, TASK_STATUS_PENDING, TaskStore
from app.services.model_gateway_client import RetryableModelError
from app.services.worker_runner import WorkerRunner


class FlakyIngestService:
    def __init__(self):
        self.calls = 0

    def process_manifest(self, manifest_path: str):
        self.calls += 1
        if self.calls == 1:
            raise RetryableModelError("temporary model timeout")
        return {"manifest_path": manifest_path, "success_count": 1, "failure_count": 0}


class NoopQueryService:
    def process_query(self, query_text: str, top_k: int, filters: dict):
        del query_text
        del top_k
        del filters
        return {"results": []}


def test_worker_retries_then_completes(tmp_path: Path):
    db_path = tmp_path / "tasks.db"
    store = TaskStore(str(db_path))
    task = store.create_task(
        task_type="ingest",
        payload={"manifest_path": "manifest.json"},
        max_attempts=2,
    )

    runner = WorkerRunner(
        task_store=store,
        ingest_service=FlakyIngestService(),
        query_service=NoopQueryService(),
        poll_interval_seconds=0.01,
    )

    runner.process_once()
    after_first = store.get_task(task.task_id)
    assert after_first is not None
    assert after_first.status == TASK_STATUS_PENDING
    assert after_first.attempts == 1

    runner.process_once()
    after_second = store.get_task(task.task_id)
    assert after_second is not None
    assert after_second.status == TASK_STATUS_COMPLETED
    assert after_second.result is not None

