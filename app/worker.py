from __future__ import annotations

from app.config import get_settings
from app.db.task_store import TaskStore
from app.graph.factory import create_graph_repository
from app.services.data_cube_store import LocalDataCubeStore
from app.services.ingest_service import IngestService
from app.services.model_gateway_client import HttpModelGatewayClient, LocalModelGatewayClient
from app.services.query_service import QueryService
from app.services.worker_runner import WorkerRunner


def main() -> None:
    settings = get_settings()
    task_store = TaskStore(settings.task_db_path)
    graph_repository = create_graph_repository(settings)
    cube_store = LocalDataCubeStore(
        cube_store_path=settings.cube_store_path,
        data_root=settings.data_root,
        cube_crs=settings.cube_crs,
    )

    if settings.model_gateway_mode.lower() == "local":
        model_gateway = LocalModelGatewayClient()
    else:
        model_gateway = HttpModelGatewayClient(settings.model_gateway_url)

    ingest_service = IngestService(
        graph_repository=graph_repository,
        model_gateway=model_gateway,
        task_store=task_store,
        cube_store=cube_store,
    )
    query_service = QueryService(
        graph_repository=graph_repository,
        model_gateway=model_gateway,
        prefetch_limit=settings.query_prefetch_limit,
        atom_similarity_top_k=settings.atom_alignment_top_k,
        atom_similarity_threshold=settings.atom_alignment_score_threshold,
    )

    runner = WorkerRunner(
        task_store=task_store,
        ingest_service=ingest_service,
        query_service=query_service,
        poll_interval_seconds=settings.task_poll_interval_seconds,
    )
    try:
        runner.run_forever()
    finally:
        graph_repository.close()


if __name__ == "__main__":
    main()
