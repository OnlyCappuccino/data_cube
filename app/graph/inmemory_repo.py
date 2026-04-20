from __future__ import annotations

from app.domain import CandidatePatch, PatchRecord, RelationEvidence, SemanticConceptMatch
from app.services.vector_math import cosine_similarity


class InMemoryGraphRepository:
    def __init__(self) -> None:
        self._patches: dict[str, PatchRecord] = {}
        self._concept_embeddings: dict[str, list[float]] = {}

    def ensure_schema(self) -> None:
        return None

    def upsert_patch(self, patch: PatchRecord) -> None:
        self._patches[patch.patch_id] = patch
        for concept_name, embedding in patch.concept_embeddings.items():
            self._concept_embeddings[concept_name] = list(embedding)
        for evidence in patch.semantic_evidence:
            if evidence.concept_embedding:
                self._concept_embeddings[evidence.concept] = list(evidence.concept_embedding)

    def get_known_concepts(self) -> set[str]:
        concepts: set[str] = set()
        for patch in self._patches.values():
            for evidence in patch.semantic_evidence:
                concepts.add(evidence.concept)
        return concepts

    def search_similar_concepts(
        self,
        query_embedding: list[float],
        limit: int,
        min_score: float,
    ) -> list[SemanticConceptMatch]:
        matches: list[SemanticConceptMatch] = []
        for concept_name, concept_embedding in self._concept_embeddings.items():
            score = cosine_similarity(query_embedding, concept_embedding)
            if score >= min_score:
                matches.append(SemanticConceptMatch(concept_name=concept_name, score=score))
        matches.sort(key=lambda item: item.score, reverse=True)
        return matches[:limit]

    @staticmethod
    def _matches_relation_group(
        rels: list[RelationEvidence],
        group: dict[str, list[str]],
        relation_threshold: float,
    ) -> bool:
        source_concepts = set(group.get("source_concepts", []))
        target_concepts = set(group.get("target_concepts", []))
        relations = set(group.get("relations", []))
        if not source_concepts or not target_concepts or not relations:
            return False
        for rel in rels:
            confidence = rel.confidence if rel.confidence is not None else 0.0
            if rel.status == "absent" or confidence < relation_threshold:
                continue
            if (
                rel.source_concept in source_concepts
                and rel.target_concept in target_concepts
                and rel.relation in relations
            ):
                return True
        return False

    @staticmethod
    def _parse_bbox(raw: object) -> tuple[float, float, float, float] | None:
        if isinstance(raw, (list, tuple)) and len(raw) == 4:
            try:
                return (
                    float(raw[0]),
                    float(raw[1]),
                    float(raw[2]),
                    float(raw[3]),
                )
            except (TypeError, ValueError):
                return None
        return None

    @staticmethod
    def _bbox_intersects(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
        return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])

    def _passes_filters(self, metadata: dict[str, object], filters: dict[str, object] | None) -> bool:
        if not filters:
            return True
        timestamp = metadata.get("timestamp")
        time_start = filters.get("time_start")
        time_end = filters.get("time_end")
        if isinstance(time_start, str):
            if not isinstance(timestamp, str) or timestamp < time_start:
                return False
        if isinstance(time_end, str):
            if not isinstance(timestamp, str) or timestamp > time_end:
                return False

        filter_bbox = self._parse_bbox(filters.get("bbox"))
        if filter_bbox is not None:
            patch_bbox = self._parse_bbox(metadata.get("bbox"))
            if patch_bbox is None or not self._bbox_intersects(patch_bbox, filter_bbox):
                return False

        filter_sensor = filters.get("sensor")
        if isinstance(filter_sensor, str):
            sensor = metadata.get("sensor")
            if not isinstance(sensor, str) or sensor != filter_sensor:
                return False

        filter_crs = filters.get("crs")
        if isinstance(filter_crs, str):
            crs = metadata.get("crs")
            if not isinstance(crs, str) or crs != filter_crs:
                return False

        min_quality = filters.get("min_quality_score")
        if isinstance(min_quality, (int, float)):
            quality = metadata.get("quality_score")
            if not isinstance(quality, (int, float)) or float(quality) < float(min_quality):
                return False

        max_cloud = filters.get("max_cloud_ratio")
        if isinstance(max_cloud, (int, float)):
            cloud_ratio = metadata.get("cloud_ratio")
            if not isinstance(cloud_ratio, (int, float)) or float(cloud_ratio) > float(max_cloud):
                return False
        return True

    @staticmethod
    def _collect_present_concepts(patch: PatchRecord, present_threshold: float) -> set[str]:
        return {
            item.concept
            for item in patch.semantic_evidence
            if item.status == "present" and (item.fused_confidence or item.confidence) >= present_threshold
        }

    @staticmethod
    def _to_candidate_patch(
        patch: PatchRecord,
        vector_score: float | None,
    ) -> CandidatePatch:
        return CandidatePatch(
            patch_id=patch.patch_id,
            image_uri=patch.image_uri,
            tensor_uri=patch.tensor_uri,
            metadata=patch.metadata,
            embedding=patch.embedding,
            semantic_evidence=list(patch.semantic_evidence),
            relation_evidence=list(patch.relation_evidence),
            vector_score=vector_score,
        )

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
    ) -> list[CandidatePatch]:
        del prefetch_limit

        candidates: list[CandidatePatch] = []
        for patch in self._patches.values():
            if not self._passes_filters(patch.metadata, filters):
                continue
            present_concepts = self._collect_present_concepts(patch, present_threshold)
            if any(not present_concepts.intersection(group) for group in required_concept_groups):
                continue
            if any(
                not self._matches_relation_group(patch.relation_evidence, group, relation_threshold)
                for group in required_relation_groups
            ):
                continue
            vector_score = cosine_similarity(query_embedding, patch.embedding)
            candidates.append(self._to_candidate_patch(patch, vector_score=vector_score))

        candidates.sort(key=lambda item: item.vector_score or -1.0, reverse=True)
        return candidates[:limit]

    def query_graph_candidates(
        self,
        required_concept_groups: list[list[str]],
        required_relation_groups: list[dict[str, list[str]]],
        limit: int,
        filters: dict[str, object] | None = None,
        present_threshold: float = 0.75,
        relation_threshold: float = 0.65,
    ) -> list[CandidatePatch]:
        if not required_concept_groups and not required_relation_groups:
            return []
        candidates: list[CandidatePatch] = []
        for patch in self._patches.values():
            if not self._passes_filters(patch.metadata, filters):
                continue
            present_concepts = self._collect_present_concepts(patch, present_threshold)
            if any(not present_concepts.intersection(group) for group in required_concept_groups):
                continue
            if any(
                not self._matches_relation_group(patch.relation_evidence, group, relation_threshold)
                for group in required_relation_groups
            ):
                continue
            candidates.append(self._to_candidate_patch(patch, vector_score=None))
        candidates.sort(key=lambda item: item.patch_id)
        return candidates[:limit]

    def delete_patch(self, patch_id: str, delete_orphan_concepts: bool = True) -> dict[str, object]:
        removed = self._patches.pop(patch_id, None)
        if removed is None:
            return {
                "patch_deleted": False,
                "relations_deleted": 0,
                "evidence_deleted": 0,
                "remaining_patches": len(self._patches),
            }
        relations_deleted = len(removed.relation_evidence)
        evidence_deleted = len(removed.semantic_evidence)
        if delete_orphan_concepts:
            still_used: set[str] = set()
            for patch in self._patches.values():
                still_used.update(ev.concept for ev in patch.semantic_evidence)
            orphan_concepts = [name for name in list(self._concept_embeddings.keys()) if name not in still_used]
            for concept_name in orphan_concepts:
                del self._concept_embeddings[concept_name]
        return {
            "patch_deleted": True,
            "relations_deleted": relations_deleted,
            "evidence_deleted": evidence_deleted,
            "remaining_patches": len(self._patches),
        }

    def close(self) -> None:
        return None
