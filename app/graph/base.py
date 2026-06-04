from __future__ import annotations

from typing import Protocol

from app.domain import CandidatePatch, PatchRecord, SemanticConceptMatch


class GraphRepository(Protocol):
    def ensure_schema(self) -> None: ...

    def upsert_patch(self, patch: PatchRecord) -> None: ...

    def get_known_concepts(self) -> set[str]: ...

    def search_similar_concepts(
        self,
        query_embedding: list[float],
        limit: int,
        min_score: float,
    ) -> list[SemanticConceptMatch]: ...

    def query_candidates(
        self,
        required_concept_groups: list[list[str]],
        required_relation_groups: list[dict[str, list[str]]],
        query_embedding: list[float],
        prefetch_limit: int,
        limit: int,
        filters: dict[str, object] | None = None,
        present_threshold: float = 0.75,
        relation_threshold: float = 0.65,
    ) -> list[CandidatePatch]: ...

    def query_graph_candidates(
        self,
        required_concept_groups: list[list[str]],
        required_relation_groups: list[dict[str, list[str]]],
        limit: int,
        filters: dict[str, object] | None = None,
        present_threshold: float = 0.75,
        relation_threshold: float = 0.65,
    ) -> list[CandidatePatch]: ...


    def get_patch_embeddings(self, patch_ids: list[str] | None = None) -> dict[str, list[float]]: ...

    def get_patches(self, patch_ids: list[str] | None = None, limit: int | None = None) -> list[CandidatePatch]: ...

    def graph_summary(self) -> dict[str, object]: ...

    def delete_patch(self, patch_id: str, delete_orphan_concepts: bool = True) -> dict[str, object]: ...

    def purge_all(self) -> dict[str, object]: ...

    def close(self) -> None: ...
