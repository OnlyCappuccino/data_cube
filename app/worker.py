from __future__ import annotations

from app.config import get_settings
from app.db.task_store import TaskStore
from app.graph.factory import create_graph_repository
from app.services.data_cube_store import LocalDataCubeStore
from app.services.delete_service import DeleteService
from app.services.ingest_service import IngestService
from app.services.ingest_pipeline import IngestPipelineOptions, IngestPipelineProcessor
from app.services.model_gateway_client import HttpModelGatewayClient, LocalModelGatewayClient
from app.services.ontology import load_ontology
from app.services.query_service import QueryService
from app.services.semantic_evidence_builder import SemanticEvidenceBuilder
from app.services.stac_index import StacCatalogIndex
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

    ingest_pipeline = IngestPipelineProcessor(
        IngestPipelineOptions(
            profile=settings.ingest_pipeline_profile,
            strict_geospatial_inputs=settings.ingest_strict_geospatial_inputs,
            require_cloud_mask=settings.ingest_require_cloud_mask,
            enable_ard=settings.ingest_enable_ard,
            reflectance_scale=settings.ingest_reflectance_scale,
            enable_cloud_mask=settings.ingest_enable_cloud_mask,
            cloud_brightness_threshold=settings.ingest_cloud_brightness_threshold,
            cloud_whiteness_threshold=settings.ingest_cloud_whiteness_threshold,
            grid_target_width=settings.ingest_grid_target_width,
            grid_target_height=settings.ingest_grid_target_height,
            target_resolution=settings.ingest_target_resolution,
            resampling=settings.ingest_resampling,
            time_bucket=settings.ingest_time_bucket,
            cube_crs=settings.cube_crs,
        )
    )
    stac_index = StacCatalogIndex(settings.stac_catalog_path)
    ontology = load_ontology(settings.ontology_path)
    evidence_builder = SemanticEvidenceBuilder(
        ontology=ontology,
        model_gateway=model_gateway,
        candidate_top_m=settings.evidence_candidate_top_m,
        present_threshold=settings.evidence_present_threshold,
        absent_threshold=settings.evidence_absent_threshold,
        relation_accept_threshold=settings.relation_accept_threshold,
        relation_uncertain_threshold=settings.relation_uncertain_threshold,
        relation_strong_threshold=settings.relation_strong_threshold,
    )

    ingest_service = IngestService(
        graph_repository=graph_repository,
        model_gateway=model_gateway,
        ontology=ontology,
        evidence_builder=evidence_builder,
        task_store=task_store,
        cube_store=cube_store,
        preprocessor=ingest_pipeline,
        stac_index=stac_index,
    )
    query_service = QueryService(
        graph_repository=graph_repository,
        model_gateway=model_gateway,
        ontology=ontology,
        prefetch_limit=settings.query_prefetch_limit,
        concept_similarity_top_k=settings.concept_alignment_top_k,
        concept_similarity_threshold=settings.concept_alignment_score_threshold,
        present_threshold=settings.evidence_present_threshold,
        relation_accept_threshold=settings.relation_accept_threshold,
        relation_uncertain_threshold=settings.relation_uncertain_threshold,
        relation_strong_threshold=settings.relation_strong_threshold,
        strong_exclude_threshold=settings.query_strong_exclude_threshold,
        negative_penalty_threshold=settings.query_negative_penalty_threshold,
    )
    delete_service = DeleteService(
        graph_repository=graph_repository,
        cube_store=cube_store,
        task_store=task_store,
        stac_index=stac_index,
    )

    runner = WorkerRunner(
        task_store=task_store,
        ingest_service=ingest_service,
        query_service=query_service,
        delete_service=delete_service,
        poll_interval_seconds=settings.task_poll_interval_seconds,
    )
    try:
        runner.run_forever()
    finally:
        graph_repository.close()


if __name__ == "__main__":
    main()
