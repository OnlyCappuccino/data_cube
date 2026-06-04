from __future__ import annotations

from app.domain import CandidatePatch, PatchRecord, RelationEvidence, SemanticConceptMatch, SemanticEvidence
from app.services.vector_math import cosine_similarity


class InMemoryGraphRepository:
    def __init__(self) -> None:
        self._patches: dict[str, PatchRecord] = {}
        self._concept_embeddings: dict[str, list[float]] = {}

    def ensure_schema(self) -> None:
        return None

    @staticmethod
    def _normalize_similarity(score: float) -> float:
        return max(0.0, min(1.0, (float(score) + 1.0) / 2.0))

    @staticmethod
    def _evidence_confidence(evidence: SemanticEvidence) -> float:
        raw_score = evidence.fused_confidence if evidence.fused_confidence is not None else evidence.confidence
        return max(0.0, min(1.0, float(raw_score)))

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
            if item.status == "present"
        }

    @staticmethod
    def _graph_score_for_patch(
        patch: PatchRecord,
        required_concept_groups: list[list[str]],
        present_threshold: float,
    ) -> float:
        if not required_concept_groups:
            return 0.0
        group_scores: list[float] = []
        for group in required_concept_groups:
            matches = [
                InMemoryGraphRepository._evidence_confidence(item)
                for item in patch.semantic_evidence
                if item.status == "present"
                and item.concept in set(group)
            ]
            if not matches:
                return 0.0
            group_scores.append(max(matches))
        return float(sum(group_scores) / len(group_scores))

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
            vector_score = self._normalize_similarity(cosine_similarity(query_embedding, patch.embedding))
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
        scored_candidates: list[tuple[float, CandidatePatch]] = []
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
            graph_score = self._graph_score_for_patch(patch, required_concept_groups, present_threshold)
            scored_candidates.append((graph_score, self._to_candidate_patch(patch, vector_score=None)))
        scored_candidates.sort(key=lambda item: (-item[0], item[1].patch_id))
        return [item[1] for item in scored_candidates[:limit]]


    def get_patch_embeddings(self, patch_ids: list[str] | None = None) -> dict[str, list[float]]:
        wanted = set(patch_ids) if patch_ids is not None else None
        return {
            patch_id: list(patch.embedding)
            for patch_id, patch in self._patches.items()
            if wanted is None or patch_id in wanted
        }

    def get_patches(self, patch_ids: list[str] | None = None, limit: int | None = None) -> list[CandidatePatch]:
        wanted = set(patch_ids) if patch_ids is not None else None
        rows = [
            self._to_candidate_patch(patch, vector_score=None)
            for patch_id, patch in sorted(self._patches.items())
            if wanted is None or patch_id in wanted
        ]
        if limit is not None and limit > 0:
            rows = rows[: int(limit)]
        return rows

    def graph_summary(self) -> dict[str, object]:
        label_counts = {"Patch": len(self._patches), "Concept": len(self._concept_embeddings)}
        evidence_status_counts: dict[str, int] = {}
        source_counts: dict[str, int] = {}
        top_concepts: dict[tuple[str, str], int] = {}
        patch_rows: list[dict[str, object]] = []
        relation_count = 0
        for patch_id, patch in sorted(self._patches.items()):
            present_count = 0
            uncertain_count = 0
            absent_count = 0
            relation_count += len(patch.relation_evidence)
            for evidence in patch.semantic_evidence:
                status = evidence.status or "unknown"
                evidence_status_counts[status] = evidence_status_counts.get(status, 0) + 1
                source = evidence.source or "unknown"
                source_counts[source] = source_counts.get(source, 0) + 1
                key = (evidence.concept, status)
                top_concepts[key] = top_concepts.get(key, 0) + 1
                if status == "present":
                    present_count += 1
                elif status == "uncertain":
                    uncertain_count += 1
                elif status == "absent":
                    absent_count += 1
            patch_rows.append(
                {
                    "patch_id": patch_id,
                    "evidence_count": len(patch.semantic_evidence),
                    "present_count": present_count,
                    "uncertain_count": uncertain_count,
                    "absent_count": absent_count,
                }
            )
        label_counts["SemanticEvidence"] = sum(evidence_status_counts.values())
        relation_counts = {"EVIDENCE_RELATION": relation_count} if relation_count else {}
        zero_present = sum(1 for row in patch_rows if int(row["present_count"]) == 0)
        top_concept_rows = [
            {"concept": concept, "status": status, "count": count}
            for (concept, status), count in sorted(top_concepts.items(), key=lambda item: item[1], reverse=True)[:50]
        ]
        return {
            "label_counts": label_counts,
            "relationship_counts": relation_counts,
            "evidence_status_counts": evidence_status_counts,
            "evidence_source_counts": source_counts,
            "patch_count": len(self._patches),
            "zero_present_patch_count": zero_present,
            "sample_patches": sorted(patch_rows, key=lambda row: (int(row["present_count"]), str(row["patch_id"])))[:20],
            "top_concepts": top_concept_rows,
        }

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

    def purge_all(self) -> dict[str, object]:
        patches_before = len(self._patches)
        evidence_before = sum(len(patch.semantic_evidence) for patch in self._patches.values())
        relations_before = sum(len(patch.relation_evidence) for patch in self._patches.values())
        concepts_before = len(self._concept_embeddings)
        self._patches.clear()
        self._concept_embeddings.clear()
        return {
            "patches_deleted": patches_before,
            "evidence_deleted": evidence_before,
            "relations_deleted": relations_before,
            "concepts_deleted": concepts_before,
            "remaining_patches": 0,
        }

    def close(self) -> None:
        return None
