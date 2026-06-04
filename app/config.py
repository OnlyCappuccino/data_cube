from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        protected_namespaces=(),
        extra="ignore",
    )

    app_name: str = "Semantic Data Cube"
    task_db_path: str = "./runtime/tasks.db"
    task_poll_interval_seconds: float = 1.0
    default_max_attempts: int = 3

    model_gateway_mode: str = "http"
    model_gateway_url: str = "http://localhost:8010"

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"
    neo4j_database: str = "neo4j"
    graph_backend: str = "neo4j"  # neo4j | memory

    query_default_top_k: int = 10
    query_prefetch_limit: int = 200
    concept_alignment_top_k: int = 3
    concept_alignment_score_threshold: float = 0.2
    ontology_path: str = "./config/ontology.yaml"
    evidence_candidate_top_m: int = 8
    evidence_present_threshold: float = 0.34
    evidence_absent_threshold: float = 0.25
    relation_accept_threshold: float = 0.65
    relation_uncertain_threshold: float = 0.45
    relation_strong_threshold: float = 0.8
    query_strong_exclude_threshold: float = 0.85
    query_negative_penalty_threshold: float = 0.55
    use_label_metadata_for_evidence: bool = False
    # Main semantic evidence provider. "probe" uses a trained patch-level concept probe bank;
    # "typed_fusion" keeps the ontology-driven fusion without probe support.
    semantic_evidence_provider: str = "multilabel_cnn_probe"
    concept_probe_model_path: str = "./runtime/concept_probes.json"
    concept_probe_enabled: bool = False
    concept_probe_train_labels_path: str = "./data/benchmark_labels.csv"
    concept_probe_present_threshold: float = 0.65
    concept_probe_absent_threshold: float = 0.35
    concept_probe_min_positive: int = 5
    concept_probe_min_negative: int = 5
    # Paper-ready primary evidence provider: a single pretrained CNN with a multilabel head.
    multilabel_cnn_enabled: bool = True
    multilabel_cnn_model_path: str = "./runtime/multilabel_cnn_probe.pt"
    multilabel_cnn_arch: str = "efficientnet_b3"
    multilabel_cnn_image_size: int = 300
    multilabel_cnn_pretrained: bool = True
    multilabel_cnn_epochs: int = 12
    multilabel_cnn_batch_size: int = 16
    multilabel_cnn_learning_rate: float = 0.0001
    multilabel_cnn_weight_decay: float = 0.0001
    multilabel_cnn_val_ratio: float = 0.2
    multilabel_cnn_num_workers: int = 2
    multilabel_cnn_device: str = "auto"
    multilabel_cnn_freeze_backbone_epochs: int = 2
    # MLLM evidence is optional. The paper-ready default treats VLLM as query/explanation layer,
    # while patch semantics come from concept probes + metadata + ontology rules.
    mllm_evidence_enabled: bool = False
    # CLIP remains useful for candidate recall/vector retrieval; it is not allowed to create hard facts alone.
    clip_evidence_enabled: bool = True
    open_recognition_mllm_weight: float = 0.65
    open_recognition_clip_weight: float = 0.35
    open_recognition_present_threshold: float = 0.65
    open_recognition_uncertain_threshold: float = 0.45
    open_recognition_max_terms: int = 12
    data_root: str = "./data"
    cube_store_path: str = "./runtime/cube.zarr"
    cube_crs: str = "EPSG:4326"
    ingest_enable_ard: bool = True
    ingest_pipeline_profile: str = "production"
    ingest_strict_geospatial_inputs: bool = True
    ingest_require_cloud_mask: bool = True
    ingest_allow_cloud_mask_fallback: bool = True
    ingest_enable_cloud_mask: bool = True
    ingest_reflectance_scale: float = 10000.0
    ingest_cloud_brightness_threshold: float = 0.8
    ingest_cloud_whiteness_threshold: float = 0.08
    ingest_grid_target_width: int = 0
    ingest_grid_target_height: int = 0
    ingest_target_resolution: float = 0.0
    ingest_resampling: str = "bilinear"
    ingest_time_bucket: str = "none"
    ingest_model_concurrency: int = 1
    stac_catalog_path: str = "./runtime/stac_catalog.json"

    def ensure_dirs(self) -> None:
        db_parent = Path(self.task_db_path).resolve().parent
        db_parent.mkdir(parents=True, exist_ok=True)
        stac_parent = Path(self.stac_catalog_path).resolve().parent
        stac_parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
