from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from app.domain import ConceptRef, RelationEvidence, SemanticEvidence
from app.services.model_gateway_client import ModelGateway
from app.services.ontology import Ontology
from app.services.semantic_graph import canonicalize_relation, dedupe_relations, parse_relations_from_metadata
from app.services.vector_math import cosine_similarity


@dataclass
class EvidenceBuildResult:
    image_embedding: list[float]
    candidate_concepts: list[str]
    semantic_evidence: list[SemanticEvidence]
    accepted_evidence: list[SemanticEvidence]
    uncertain_evidence: list[SemanticEvidence]
    relation_evidence: list[RelationEvidence]
    unresolved_terms: list[str]


class SemanticEvidenceBuilder:
    def __init__(
        self,
        ontology: Ontology,
        model_gateway: ModelGateway,
        candidate_top_m: int = 24,
        present_threshold: float = 0.75,
        absent_threshold: float = 0.25,
        relation_accept_threshold: float = 0.65,
        relation_uncertain_threshold: float = 0.45,
        relation_strong_threshold: float = 0.8,
    ) -> None:
        self.ontology = ontology
        self.model_gateway = model_gateway
        self.candidate_top_m = max(1, int(candidate_top_m))
        self.present_threshold = float(present_threshold)
        self.absent_threshold = float(absent_threshold)
        self.relation_accept_threshold = float(relation_accept_threshold)
        self.relation_uncertain_threshold = float(relation_uncertain_threshold)
        self.relation_strong_threshold = float(relation_strong_threshold)
        self._concept_embedding_cache: dict[str, list[float]] = {}
        self._evidence_id_namespace = uuid.uuid5(uuid.NAMESPACE_URL, "semantic-evidence-builder.v1")

    def _concept_embedding(self, concept_name: str) -> list[float]:
        if concept_name not in self._concept_embedding_cache:
            self._concept_embedding_cache[concept_name] = self.model_gateway.embed_text(concept_name)
        return self._concept_embedding_cache[concept_name]

    def _metadata_score(self, concept_name: str, metadata: dict[str, Any]) -> float:
        metadata_concepts: set[str] = set()
        explicit_concepts = metadata.get("concepts")
        if isinstance(explicit_concepts, list):
            for value in explicit_concepts:
                resolved = self.ontology.resolve(str(value))
                if isinstance(resolved, ConceptRef):
                    metadata_concepts.add(resolved.name)
        if concept_name in metadata_concepts:
            return 0.9

        legacy_atoms = metadata.get("atoms")
        if isinstance(legacy_atoms, list):
            for value in legacy_atoms:
                resolved = self.ontology.resolve(str(value))
                if isinstance(resolved, ConceptRef):
                    metadata_concepts.add(resolved.name)
        if concept_name in metadata_concepts:
            return 0.9

        return 0.5

    @staticmethod
    def _quality_score(metadata: dict[str, Any]) -> float:
        cloud_ratio = metadata.get("cloud_ratio")
        invalid_ratio = metadata.get("invalid_ratio")
        geo_valid = metadata.get("geo_validity")
        reproject_ok = metadata.get("reproject_success_rate")

        cloud_component = 1.0 - float(cloud_ratio) if isinstance(cloud_ratio, (int, float)) else 0.5
        invalid_component = 1.0 - float(invalid_ratio) if isinstance(invalid_ratio, (int, float)) else 0.5
        geo_component = float(geo_valid) if isinstance(geo_valid, (int, float)) else 0.5
        reproject_component = float(reproject_ok) if isinstance(reproject_ok, (int, float)) else 0.5

        score = 0.25 * cloud_component + 0.25 * invalid_component + 0.25 * geo_component + 0.25 * reproject_component
        return max(0.0, min(1.0, score))

    def _fuse_confidence(
        self,
        clip_score: float,
        mllm_presence_score: float,
        metadata_score: float,
        quality_score: float,
    ) -> float:
        score = 0.10 * clip_score + 0.45 * mllm_presence_score + 0.30 * metadata_score + 0.15 * quality_score
        return max(0.0, min(1.0, score))

    @staticmethod
    def _safe_patch_bbox(metadata: dict[str, Any]) -> list[float] | None:
        bbox = metadata.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return None
        try:
            return [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _presence_score_from_mllm(raw_item: SemanticEvidence | None) -> float:
        if raw_item is None:
            return 0.5
        raw_confidence = float(raw_item.confidence) if isinstance(raw_item.confidence, (int, float)) else 0.5
        status = (raw_item.status or "uncertain").strip().lower()
        if status == "present":
            return max(0.0, min(1.0, raw_confidence))
        if status == "absent":
            return max(0.0, min(1.0, 1.0 - raw_confidence))
        return 0.5

    def _status_from_confidence(self, score: float) -> str:
        if score >= self.present_threshold:
            return "present"
        if score <= self.absent_threshold:
            return "absent"
        return "uncertain"

    def _stable_evidence_id(
        self,
        patch_id: str,
        concept_name: str,
        source: str,
        run_id: str,
    ) -> str:
        key = f"patch={patch_id}|concept={concept_name}|source={source}|run={run_id}"
        return str(uuid.uuid5(self._evidence_id_namespace, key))

    def _recall_candidate_concepts(self, image_embedding: list[float]) -> tuple[list[str], dict[str, float]]:
        scored: list[tuple[str, float]] = []
        for concept_name in self.ontology.list_concept_names():
            score = cosine_similarity(image_embedding, self._concept_embedding(concept_name))
            clip_score = max(0.0, min(1.0, (score + 1.0) / 2.0))
            scored.append((concept_name, clip_score))
        scored.sort(key=lambda item: item[1], reverse=True)
        top = scored[: self.candidate_top_m]
        return [name for name, _ in top], {name: score for name, score in top}

    def build(
        self,
        image_uri: str,
        metadata: dict[str, Any],
        patch_id: str | None = None,
        run_id: str | None = None,
        prompt_version: str = "semantic_evidence_builder.v1",
    ) -> EvidenceBuildResult:
        image_embedding = self.model_gateway.embed_image(image_uri)
        candidate_concepts, clip_scores = self._recall_candidate_concepts(image_embedding)
        raw_evidence, raw_relations, unresolved_terms = self.model_gateway.extract_semantic_evidence(
            image_uri=image_uri,
            metadata=metadata,
            candidate_concepts=candidate_concepts,
        )
        active_patch_id = str(patch_id or metadata.get("patch_id") or "")
        active_run_id = str(run_id or uuid.uuid4())
        patch_bbox = self._safe_patch_bbox(metadata)
        geometry_level = "patch" if patch_bbox is not None else "none"
        quality_score = self._quality_score(metadata)

        raw_by_concept: dict[str, SemanticEvidence] = {}
        for item in raw_evidence:
            resolved = self.ontology.resolve(item.concept)
            if isinstance(resolved, ConceptRef):
                raw_by_concept[resolved.name] = item
            else:
                unresolved_terms.append(item.concept)

        semantic_evidence: list[SemanticEvidence] = []
        for concept_name in candidate_concepts:
            ontology_concept = self.ontology.get(concept_name)
            if ontology_concept is None:
                unresolved_terms.append(concept_name)
                continue
            raw_item = raw_by_concept.get(concept_name)
            clip_score = clip_scores.get(concept_name, 0.5)
            mllm_presence_score = self._presence_score_from_mllm(raw_item)
            metadata_score = self._metadata_score(concept_name, metadata)
            fused = self._fuse_confidence(
                clip_score=clip_score,
                mllm_presence_score=mllm_presence_score,
                metadata_score=metadata_score,
                quality_score=quality_score,
            )
            if raw_item is not None and isinstance(raw_item.confidence, (int, float)):
                raw_status = (raw_item.status or "uncertain").strip().lower()
                raw_conf = float(raw_item.confidence)
                if raw_status == "present" and raw_conf >= 0.8:
                    fused = max(fused, min(1.0, self.present_threshold + 0.01))
                elif raw_status == "absent" and raw_conf >= 0.8:
                    fused = min(fused, max(0.0, self.absent_threshold - 0.01))
            status = self._status_from_confidence(fused)
            source = (
                str(raw_item.source).strip()
                if raw_item is not None and raw_item.source is not None
                else "semantic_evidence_builder"
            ) or "semantic_evidence_builder"
            evidence_id = self._stable_evidence_id(
                patch_id=active_patch_id,
                concept_name=concept_name,
                source=source,
                run_id=active_run_id,
            )
            concept_embedding = self._concept_embedding(concept_name)
            semantic_evidence.append(
                SemanticEvidence(
                    evidence_id=evidence_id,
                    concept=concept_name,
                    status=status,
                    confidence=fused,
                    patch_id=active_patch_id or None,
                    run_id=active_run_id,
                    prompt_version=prompt_version,
                    raw_label=raw_item.raw_label if raw_item is not None else concept_name,
                    evidence_text=raw_item.evidence_text if raw_item is not None else None,
                    location_region=raw_item.location_region if raw_item is not None else None,
                    bbox=None,
                    geometry_level=geometry_level,
                    evidence_scope="patch",
                    spatial_verified=False,
                    patch_bbox=patch_bbox,
                    model_version=raw_item.model_version if raw_item is not None else None,
                    source=source,
                    clip_score=clip_score,
                    mllm_score=mllm_presence_score,
                    metadata_score=metadata_score,
                    quality_score=quality_score,
                    fused_confidence=fused,
                    concept_type=ontology_concept.concept_type,
                    concept_negative=ontology_concept.negative,
                    concept_embedding=concept_embedding,
                )
            )

        relation_evidence: list[RelationEvidence] = []
        semantic_map = {item.concept: item for item in semantic_evidence}
        for rel in raw_relations + parse_relations_from_metadata(metadata):
            normalized = canonicalize_relation(
                source_concept=rel.source_concept,
                relation=rel.relation,
                target_concept=rel.target_concept,
                confidence=rel.confidence,
                provenance=rel.provenance or "mllm",
                status=rel.status or "uncertain",
            )
            if normalized is None:
                continue
            if normalized.source_concept not in semantic_map or normalized.target_concept not in semantic_map:
                continue
            if not self.ontology.relation_allowed(
                source_concept=normalized.source_concept,
                relation=normalized.relation,
                target_concept=normalized.target_concept,
            ):
                continue
            source_ev = semantic_map[normalized.source_concept]
            target_ev = semantic_map[normalized.target_concept]
            relation_conf = float(normalized.confidence) if isinstance(normalized.confidence, (int, float)) else None
            raw_status = (normalized.status or "uncertain").strip().lower()
            if source_ev.status == "absent" or target_ev.status == "absent":
                normalized.status = "absent"
                normalized.confidence = min(source_ev.confidence, target_ev.confidence)
            elif raw_status == "absent":
                normalized.status = "absent"
                normalized.confidence = relation_conf if relation_conf is not None else 0.5
            elif relation_conf is None:
                normalized.status = "uncertain"
                normalized.confidence = 0.5
            elif relation_conf >= self.relation_strong_threshold:
                normalized.status = "present"
                normalized.evidence_level = "strong_semantic"
                normalized.confidence = relation_conf
            elif relation_conf >= self.relation_accept_threshold:
                normalized.status = "present"
                normalized.evidence_level = "semantic"
                normalized.confidence = relation_conf
            elif relation_conf >= self.relation_uncertain_threshold:
                normalized.status = "uncertain"
                normalized.confidence = relation_conf
            else:
                continue
            normalized.relation_id = normalized.relation_id or str(uuid.uuid4())
            normalized.patch_id = active_patch_id or normalized.patch_id
            normalized.source_evidence_id = source_ev.evidence_id
            normalized.target_evidence_id = target_ev.evidence_id
            normalized.source = normalized.source or "semantic_evidence_builder"
            normalized.evidence_text = normalized.evidence_text or normalized.provenance
            normalized.run_id = active_run_id
            normalized.model_version = normalized.model_version or source_ev.model_version or target_ev.model_version
            normalized.evidence_level = normalized.evidence_level or "semantic"
            normalized.spatial_verified = False
            normalized.geometry_level = "none"
            normalized.relation_basis = normalized.relation_basis or (
                "metadata" if (normalized.provenance or "").lower() == "metadata" else "mllm_text"
            )
            relation_evidence.append(normalized)

        relation_evidence = dedupe_relations(relation_evidence)
        accepted_evidence = [item for item in semantic_evidence if item.status == "present"]
        uncertain_evidence = [item for item in semantic_evidence if item.status == "uncertain"]
        unresolved_unique = sorted({item for item in unresolved_terms if str(item).strip()})
        return EvidenceBuildResult(
            image_embedding=image_embedding,
            candidate_concepts=candidate_concepts,
            semantic_evidence=semantic_evidence,
            accepted_evidence=accepted_evidence,
            uncertain_evidence=uncertain_evidence,
            relation_evidence=relation_evidence,
            unresolved_terms=unresolved_unique,
        )
