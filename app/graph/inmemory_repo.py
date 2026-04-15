from __future__ import annotations

from dataclasses import asdict

from app.domain import CandidatePatch, PatchRecord


class InMemoryGraphRepository:
    def __init__(self) -> None:
        self._patches: dict[str, PatchRecord] = {}

    def ensure_schema(self) -> None:
        return None

    def upsert_patch(self, patch: PatchRecord) -> None:
        self._patches[patch.patch_id] = patch

    def get_known_atoms(self) -> set[str]:
        atoms: set[str] = set()
        for patch in self._patches.values():
            atoms.update(patch.atoms)
        return atoms

    def query_candidates(
        self,
        required_atoms: list[str],
        excluded_atoms: list[str],
        query_embedding: list[float],
        prefetch_limit: int,
        limit: int,
        filters: dict[str, object] | None = None,
    ) -> list[CandidatePatch]:
        del query_embedding
        del prefetch_limit
        del filters

        candidates: list[CandidatePatch] = []
        for patch in self._patches.values():
            atom_set = set(patch.atoms)
            if any(atom not in atom_set for atom in required_atoms):
                continue
            if any(atom in atom_set for atom in excluded_atoms):
                continue
            candidates.append(CandidatePatch(**asdict(patch), vector_score=None))

        return candidates[:limit]

    def close(self) -> None:
        return None

