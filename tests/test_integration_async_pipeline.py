import json
from pathlib import Path

from PIL import Image

from app.db.task_store import TASK_STATUS_COMPLETED, TaskStore
from app.graph.inmemory_repo import InMemoryGraphRepository
from app.services.data_cube_store import LocalDataCubeStore
from app.services.ingest_service import IngestService
from app.services.model_gateway_client import LocalModelGatewayClient
from app.services.query_service import QueryService
from app.services.stub_models import clip_embed_text
from app.services.worker_runner import WorkerRunner


def test_async_ingest_and_query_pipeline(tmp_path: Path):
    images_dir = tmp_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    img_a = images_dir / "flood_building_a.png"
    img_b = images_dir / "cloud_only_b.png"
    Image.new("RGB", (128, 128), color="blue").save(img_a)
    Image.new("RGB", (128, 128), color="gray").save(img_b)

    manifest = {
        "samples": [
            {
                "patch_id": "patch-a",
                "image_uri": str(img_a),
                "metadata": {"atoms": ["water", "building", "road"]},
            },
            {
                "patch_id": "patch-b",
                "image_uri": str(img_b),
                "metadata": {"atoms": ["cloud"]},
            },
        ]
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    store = TaskStore(str(tmp_path / "tasks.db"))
    repo = InMemoryGraphRepository()
    model = LocalModelGatewayClient()
    cube_store = LocalDataCubeStore(
        cube_store_path=str(tmp_path / "cube.zarr"),
        data_root=str(tmp_path),
    )
    ingest_service = IngestService(
        graph_repository=repo,
        model_gateway=model,
        task_store=store,
        cube_store=cube_store,
    )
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
            "query_text": "Urban flood with buildings, exclude cloud and shadow",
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

    cube_meta = cube_store.get_patch_meta("patch-a")
    assert cube_meta["shape"] == [128, 128, 3]


class RecordingAtomEmbeddingGateway:
    def __init__(self) -> None:
        self.embedded_terms: list[str] = []

    def extract_atomic_semantics(self, image_uri: str, metadata: dict):
        del image_uri
        del metadata
        return ["water_body", "building"]

    def embed_image(self, image_uri: str):
        return clip_embed_text(f"image::{image_uri}")

    def embed_text(self, text: str):
        self.embedded_terms.append(text)
        return clip_embed_text(text)


def test_async_ingest_embeds_extracted_atoms_with_clip_text_encoder(tmp_path: Path):
    images_dir = tmp_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    img_a = images_dir / "flood_building_a.png"
    Image.new("RGB", (128, 128), color="blue").save(img_a)

    manifest = {
        "samples": [
            {
                "patch_id": "patch-a",
                "image_uri": str(img_a),
                "metadata": {},
            }
        ]
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    store = TaskStore(str(tmp_path / "tasks.db"))
    repo = InMemoryGraphRepository()
    model = RecordingAtomEmbeddingGateway()
    cube_store = LocalDataCubeStore(
        cube_store_path=str(tmp_path / "cube.zarr"),
        data_root=str(tmp_path),
    )
    ingest_service = IngestService(
        graph_repository=repo,
        model_gateway=model,
        task_store=store,
        cube_store=cube_store,
    )

    result = ingest_service.process_manifest(str(manifest_path))

    assert result["success_count"] == 1
    assert model.embedded_terms == ["water_body", "building"]
