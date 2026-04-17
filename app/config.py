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

    query_default_top_k: int = 10
    query_prefetch_limit: int = 200
    atom_alignment_top_k: int = 3
    atom_alignment_score_threshold: float = 0.2
    data_root: str = "./data"
    cube_store_path: str = "./runtime/cube.zarr"
    cube_crs: str = "EPSG:4326"

    def ensure_dirs(self) -> None:
        db_parent = Path(self.task_db_path).resolve().parent
        db_parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
