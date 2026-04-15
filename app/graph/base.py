from __future__ import annotations

from typing import Protocol

from app.domain import CandidatePatch, PatchRecord


class GraphRepository(Protocol):
    def ensure_schema(self) -> None: ...

    def upsert_patch(self, patch: PatchRecord) -> None: ...

    def get_known_atoms(self) -> set[str]: ...

    def query_candidates(
        self,
        required_atoms: list[str],
        excluded_atoms: list[str],
        query_embedding: list[float],
        prefetch_limit: int,
        limit: int,
        filters: dict[str, object] | None = None,
    ) -> list[CandidatePatch]: ...

    def close(self) -> None: ...

