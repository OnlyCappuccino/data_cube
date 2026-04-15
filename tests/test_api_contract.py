from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.db.task_store import TaskStore
from app.main import create_app


def test_api_creates_and_reads_async_tasks(tmp_path: Path):
    db_path = tmp_path / "tasks.db"
    settings = Settings(task_db_path=str(db_path))
    store = TaskStore(str(db_path))
    app = create_app(settings=settings, task_store=store)
    client = TestClient(app)

    ingest_resp = client.post("/v1/ingest", json={"manifest_path": "demo.json"})
    assert ingest_resp.status_code == 200
    ingest_task_id = ingest_resp.json()["task_id"]

    ingest_status = client.get(f"/v1/ingest/{ingest_task_id}")
    assert ingest_status.status_code == 200
    assert ingest_status.json()["status"] == "pending"

    query_resp = client.post(
        "/v1/query",
        json={"query_text": "城市内涝水淹建筑", "top_k": 5, "filters": {}},
    )
    assert query_resp.status_code == 200
    query_task_id = query_resp.json()["task_id"]

    query_status = client.get(f"/v1/query/{query_task_id}")
    assert query_status.status_code == 200
    assert query_status.json()["status"] == "pending"

