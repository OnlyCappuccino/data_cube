from __future__ import annotations

from app.domain import CandidatePatch, PatchRecord, SemanticAtomMatch
from app.services.vector_math import cosine_similarity


class InMemoryGraphRepository:
    def __init__(self) -> None:
        self._patches: dict[str, PatchRecord] = {}
        self._atom_embeddings: dict[str, list[float]] = {}

    def ensure_schema(self) -> None:
        return None

    def upsert_patch(self, patch: PatchRecord) -> None:
        self._patches[patch.patch_id] = patch
        for atom_name in patch.atoms:
            embedding = patch.atom_embeddings.get(atom_name)
            if embedding:
                self._atom_embeddings[atom_name] = list(embedding)

    def get_known_atoms(self) -> set[str]:
        atoms: set[str] = set()
        for patch in self._patches.values():
            atoms.update(patch.atoms)
        return atoms

    def search_similar_atoms(
        self,
        query_embedding: list[float],
        limit: int,
        min_score: float,
    ) -> list[SemanticAtomMatch]:
        matches: list[SemanticAtomMatch] = []
        for atom_name, atom_embedding in self._atom_embeddings.items():
            score = cosine_similarity(query_embedding, atom_embedding)
            if score >= min_score:
                matches.append(SemanticAtomMatch(atom_name=atom_name, score=score))
        matches.sort(key=lambda item: item.score, reverse=True)
        return matches[:limit]

    def query_candidates(
        self,
        required_atom_groups: list[list[str]],
        excluded_atom_groups: list[list[str]],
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
            if any(not atom_set.intersection(group) for group in required_atom_groups):
                continue
            if any(atom_set.intersection(group) for group in excluded_atom_groups):
                continue
            candidates.append(
                CandidatePatch(
                    patch_id=patch.patch_id,
                    image_uri=patch.image_uri,
                    tensor_uri=patch.tensor_uri,
                    metadata=patch.metadata,
                    embedding=patch.embedding,
                    atoms=patch.atoms,
                    vector_score=None,
                )
            )

        return candidates[:limit]

    def close(self) -> None:
        return None
