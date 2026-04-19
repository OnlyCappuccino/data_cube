from __future__ import annotations

from typing import Protocol

from app.domain import CandidatePatch, PatchRecord, SemanticAtomMatch


class GraphRepository(Protocol):
    def ensure_schema(self) -> None: ...

    def upsert_patch(self, patch: PatchRecord) -> None: ...

    def get_known_atoms(self) -> set[str]: ...

    def search_similar_atoms(
        self,
        query_embedding: list[float],
        limit: int,
        min_score: float,
    ) -> list[SemanticAtomMatch]: ...

    def query_candidates(
        self,
        required_atom_groups: list[list[str]],
        excluded_atom_groups: list[list[str]],
        required_relation_groups: list[dict[str, list[str]]],
        excluded_relation_groups: list[dict[str, list[str]]],
        query_embedding: list[float],
        prefetch_limit: int,
        limit: int,
        filters: dict[str, object] | None = None,
    ) -> list[CandidatePatch]: ...

    def delete_patch(self, patch_id: str, delete_orphan_atoms: bool = True) -> dict[str, object]: ...

    def close(self) -> None: ...
