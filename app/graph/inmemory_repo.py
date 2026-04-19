from __future__ import annotations

from app.domain import AtomRelation, CandidatePatch, PatchRecord, SemanticAtomMatch
from app.services.vector_math import cosine_similarity


class InMemoryGraphRepository:
    def __init__(self) -> None:
        self._patches: dict[str, PatchRecord] = {}
        self._atom_embeddings: dict[str, list[float]] = {}
        self._patch_relations: dict[str, list[AtomRelation]] = {}

    def ensure_schema(self) -> None:
        return None

    def upsert_patch(self, patch: PatchRecord) -> None:
        self._patches[patch.patch_id] = patch
        self._patch_relations[patch.patch_id] = list(patch.atom_relations)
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
        required_relation_groups: list[dict[str, list[str]]],
        excluded_relation_groups: list[dict[str, list[str]]],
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
            rels = self._patch_relations.get(patch.patch_id, [])
            if any(
                not self._matches_relation_group(rels, group)
                for group in required_relation_groups
            ):
                continue
            if any(
                self._matches_relation_group(rels, group)
                for group in excluded_relation_groups
            ):
                continue
            candidates.append(
                CandidatePatch(
                    patch_id=patch.patch_id,
                    image_uri=patch.image_uri,
                    tensor_uri=patch.tensor_uri,
                    metadata=patch.metadata,
                    embedding=patch.embedding,
                    atoms=patch.atoms,
                    atom_relations=list(rels),
                    vector_score=None,
                )
            )

        return candidates[:limit]

    @staticmethod
    def _matches_relation_group(
        rels: list[AtomRelation],
        group: dict[str, list[str]],
    ) -> bool:
        source_atoms = set(group.get("source_atoms", []))
        target_atoms = set(group.get("target_atoms", []))
        relations = set(group.get("relations", []))
        if not source_atoms or not target_atoms or not relations:
            return False
        for rel in rels:
            if (
                rel.source_atom in source_atoms
                and rel.target_atom in target_atoms
                and rel.relation in relations
            ):
                return True
        return False

    def delete_patch(self, patch_id: str, delete_orphan_atoms: bool = True) -> dict[str, object]:
        removed_patch = patch_id in self._patches
        if removed_patch:
            del self._patches[patch_id]
        removed_relations = len(self._patch_relations.pop(patch_id, []))
        if delete_orphan_atoms:
            still_used_atoms: set[str] = set()
            for patch in self._patches.values():
                still_used_atoms.update(patch.atoms)
            orphan_atoms = [name for name in list(self._atom_embeddings.keys()) if name not in still_used_atoms]
            for atom_name in orphan_atoms:
                del self._atom_embeddings[atom_name]
        return {
            "patch_deleted": removed_patch,
            "relations_deleted": removed_relations,
            "remaining_patches": len(self._patches),
        }

    def close(self) -> None:
        return None
