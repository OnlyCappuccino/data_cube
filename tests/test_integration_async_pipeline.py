import json
from pathlib import Path

from app.db.task_store import TASK_STATUS_COMPLETED, TaskStore
from app.graph.inmemory_repo import InMemoryGraphRepository
from app.services.ingest_service import IngestService
from app.services.model_gateway_client import LocalModelGatewayClient
from app.services.query_service import QueryService
from app.services.worker_runner import WorkerRunner


def test_async_ingest_and_query_pipeline(tmp_path: Path):
    manifest = {
        "samples": [
            {
                "patch_id": "patch-a",
                "image_uri": "/images/flood_building_a.png",
                "tensor_uri": "/tensors/patch-a.zarr",
                "metadata": {"atoms": ["water", "building", "road"]},
            },
            {
                "patch_id": "patch-b",
                "image_uri": "/images/cloud_only_b.png",
                "tensor_uri": "/tensors/patch-b.zarr",
                "metadata": {"atoms": ["cloud"]},
            },
        ]
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    store = TaskStore(str(tmp_path / "tasks.db"))
    repo = InMemoryGraphRepository()
    model = LocalModelGatewayClient()
    ingest_service = IngestService(repo, model, store)
    query_service = QueryService(repo, model, prefetch_limit=50)
    runner = WorkerRunner(store, ingest_service, query_service, poll_interval_seconds=0.01)

    ingest_task = store.create_task(
        task_type="ingest",
        payload={"manifest_path": str(manifest_path)},
        max_attempts=2,
    )
    query_task = store.create_task(
        task_type="query",
        payload={
            "query_text": "城市内涝水淹建筑，去除云层阴影",
            "top_k": 3,
            "filters": {},
        },
        max_attempts=2,
    )

    for _ in range(5):
        runner.process_once()

    ingest_done = store.get_task(ingest_task.task_id)
    query_done = store.get_task(query_task.task_id)
    assert ingest_done is not None
    assert query_done is not None
    assert ingest_done.status == TASK_STATUS_COMPLETED
    assert query_done.status == TASK_STATUS_COMPLETED
    assert query_done.result is not None
    assert query_done.result["results"]
    assert query_done.result["results"][0]["patch_id"] == "patch-a"

