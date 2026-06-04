from __future__ import annotations

from dataclasses import asdict
from typing import Any, Callable

from app.domain import RelationEvidence, SemanticEvidence, TaskCancelledError
from app.graph.base import GraphRepository
from app.services.model_gateway_client import ModelGateway
from app.services.ontology import Ontology
from app.services.semantic_graph import parse_relation_constraints_from_query_text
from app.services.vector_math import cosine_similarity


class QueryService:
    def __init__(
        self,
        graph_repository: GraphRepository,
        model_gateway: ModelGateway,
        ontology: Ontology,
        prefetch_limit: int = 200,
        concept_similarity_top_k: int = 3,
        concept_similarity_threshold: float = 0.2,
        present_threshold: float = 0.75,
        relation_accept_threshold: float = 0.65,
        relation_uncertain_threshold: float = 0.45,
        relation_strong_threshold: float = 0.8,
        strong_exclude_threshold: float = 0.85,
        negative_penalty_threshold: float = 0.55,
    ) -> None:
        self.graph_repository = graph_repository
        self.model_gateway = model_gateway
        self.ontology = ontology
        self.prefetch_limit = prefetch_limit
        self.concept_similarity_top_k = concept_similarity_top_k
        self.concept_similarity_threshold = concept_similarity_threshold
        self.present_threshold = present_threshold
        self.relation_accept_threshold = relation_accept_threshold
        self.relation_uncertain_threshold = relation_uncertain_threshold
        self.relation_strong_threshold = relation_strong_threshold
        self.strong_exclude_threshold = strong_exclude_threshold
        self.negative_penalty_threshold = negative_penalty_threshold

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

    @staticmethod
    def _normalize_similarity(score: float) -> float:
        return max(0.0, min(1.0, (float(score) + 1.0) / 2.0))

    def _align_term(
        self,
        term: str,
        known_concepts: set[str],
    ) -> tuple[dict[str, Any], bool]:
        resolved = self.ontology.resolve(term)
        if hasattr(resolved, "name"):
            concept_name = resolved.name
            if concept_name in known_concepts:
                return (
                    {
                        "query_term": term,
                        "matches": [{"concept_name": concept_name, "score": 1.0}],
                    },
                    False,
                )
        term_embedding = self.model_gateway.embed_text(term)
        matches = self.graph_repository.search_similar_concepts(
            query_embedding=term_embedding,
            limit=self.concept_similarity_top_k,
            min_score=self.concept_similarity_threshold,
        )
        if not matches:
            return {"query_term": term, "matches": []}, True
        return (
            {
                "query_term": term,
                "matches": [{"concept_name": match.concept_name, "score": match.score} for match in matches],
            },
            False,
        )

    def _align_terms(
        self,
        terms: list[str],
        known_concepts: set[str],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        aligned: list[dict[str, Any]] = []
        unmatched: list[str] = []
        for term in terms:
            alignment, is_unmatched = self._align_term(term, known_concepts)
            aligned.append(alignment)
            if is_unmatched:
                unmatched.append(term)
        return aligned, unmatched

    def _align_relation_constraints(
        self,
        relations: list[RelationEvidence],
        known_concepts: set[str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, list[str]]]]:
        aligned: list[dict[str, Any]] = []
        unmatched: list[dict[str, Any]] = []
        groups: list[dict[str, list[str]]] = []
        for relation in relations:
            src_alignment, src_unmatched = self._align_term(relation.source_concept, known_concepts)
            tgt_alignment, tgt_unmatched = self._align_term(relation.target_concept, known_concepts)
            source_concepts = [item["concept_name"] for item in src_alignment["matches"]]
            target_concepts = [item["concept_name"] for item in tgt_alignment["matches"]]
            allowed_pairs = [
                (src, tgt)
                for src in source_concepts
                for tgt in target_concepts
                if self.ontology.relation_allowed(src, relation.relation, tgt)
            ]
            source_concepts = sorted({src for src, _ in allowed_pairs})
            target_concepts = sorted({tgt for _, tgt in allowed_pairs})
            group = {
                "source_concepts": source_concepts,
                "target_concepts": target_concepts,
                "relations": [relation.relation],
            }
            relation_payload = {
                "source_concept": relation.source_concept,
                "relation": relation.relation,
                "target_concept": relation.target_concept,
                "confidence": relation.confidence,
                "provenance": relation.provenance,
                "status": relation.status,
            }
            aligned.append(
                {
                    "query_relation": relation_payload,
                    "source_alignment": src_alignment,
                    "target_alignment": tgt_alignment,
                    "group": group,
                }
            )
            if src_unmatched or tgt_unmatched or not source_concepts or not target_concepts:
                unmatched.append(
                    {
                        "query_relation": relation_payload,
                        "source_unmatched": src_unmatched or not source_concepts,
                        "target_unmatched": tgt_unmatched or not target_concepts,
                    }
                )
                continue
            groups.append(group)
        return aligned, unmatched, groups

    @staticmethod
    def _collect_best_evidence_by_concept(semantic_evidence: list[SemanticEvidence]) -> dict[str, SemanticEvidence]:
        concept_map: dict[str, SemanticEvidence] = {}
        for ev in semantic_evidence:
            confidence = ev.fused_confidence if ev.fused_confidence is not None else ev.confidence
            current = concept_map.get(ev.concept)
            if current is None:
                concept_map[ev.concept] = ev
                continue
            current_conf = current.fused_confidence if current.fused_confidence is not None else current.confidence
            if confidence > current_conf:
                concept_map[ev.concept] = ev
        return concept_map

    @staticmethod
    def _collect_present_evidence_by_concept(
        semantic_evidence: list[SemanticEvidence],
        present_threshold: float,
    ) -> dict[str, SemanticEvidence]:
        concept_map: dict[str, SemanticEvidence] = {}
        for ev in semantic_evidence:
            if (ev.status or "").strip().lower() != "present":
                continue
            confidence = ev.fused_confidence if ev.fused_confidence is not None else ev.confidence
            current = concept_map.get(ev.concept)
            if current is None:
                concept_map[ev.concept] = ev
                continue
            current_conf = current.fused_confidence if current.fused_confidence is not None else current.confidence
            if confidence > current_conf:
                concept_map[ev.concept] = ev
        return concept_map

    def _semantic_score(
        self,
        required_alignments: list[dict[str, Any]],
        evidence_map: dict[str, SemanticEvidence],
    ) -> tuple[float, list[dict[str, Any]]]:
        matched: list[dict[str, Any]] = []
        scores: list[float] = []
        for alignment in required_alignments:
            matched_concepts: list[dict[str, Any]] = []
            for item in alignment["matches"]:
                concept_name = item["concept_name"]
                evidence = evidence_map.get(concept_name)
                if evidence is None:
                    continue
                confidence = evidence.fused_confidence if evidence.fused_confidence is not None else evidence.confidence
                matched_concepts.append(
                    {
                        "concept": concept_name,
                        "confidence": confidence,
                        "status": evidence.status,
                    }
                )
                scores.append(confidence)
            if matched_concepts:
                matched.append(
                    {
                        "query_term": alignment["query_term"],
                        "matched_concepts": matched_concepts,
                    }
                )
        if not scores:
            return 0.0, matched
        return float(sum(scores) / len(scores)), matched

    @staticmethod
    def _relation_match(rel: RelationEvidence, group: dict[str, list[str]], relation_threshold: float) -> bool:
        confidence = rel.confidence if rel.confidence is not None else 0.0
        return (
            rel.status != "absent"
            and confidence >= relation_threshold
            and rel.source_concept in group.get("source_concepts", [])
            and rel.target_concept in group.get("target_concepts", [])
            and rel.relation in group.get("relations", [])
        )

    @staticmethod
    def _relation_in_group(rel: RelationEvidence, group: dict[str, list[str]]) -> bool:
        return (
            rel.source_concept in group.get("source_concepts", [])
            and rel.target_concept in group.get("target_concepts", [])
            and rel.relation in group.get("relations", [])
        )

    def _relation_score(
        self,
        aligned_required_relations: list[dict[str, Any]],
        relations: list[RelationEvidence],
    ) -> tuple[float, list[dict[str, Any]]]:
        matched_payload: list[dict[str, Any]] = []
        scores: list[float] = []
        for item in aligned_required_relations:
            group = item["group"]
            matched_relations: list[dict[str, Any]] = []
            uncertain_relations: list[dict[str, Any]] = []
            for rel in relations:
                if rel.status == "absent":
                    continue
                conf = rel.confidence if rel.confidence is not None else 0.0
                if not self._relation_in_group(rel, group):
                    continue
                relation_payload = {
                    "source_concept": rel.source_concept,
                    "relation": rel.relation,
                    "target_concept": rel.target_concept,
                    "confidence": conf,
                    "status": rel.status,
                    "provenance": rel.provenance,
                    "relation_basis": rel.relation_basis,
                    "evidence_level": rel.evidence_level,
                    "spatial_verified": rel.spatial_verified,
                    "strength": (
                        "strong"
                        if conf >= self.relation_strong_threshold
                        else ("weak" if conf >= self.relation_accept_threshold else "uncertain")
                    ),
                }
                if conf >= self.relation_accept_threshold:
                    matched_relations.append(relation_payload)
                    scores.append(conf)
                elif conf >= self.relation_uncertain_threshold:
                    uncertain_relations.append(relation_payload)
            if matched_relations or uncertain_relations:
                matched_payload.append(
                    {
                        "query_relation": item["query_relation"],
                        "matched_relations": matched_relations,
                        "uncertain_relations": uncertain_relations,
                    }
                )
        if not scores:
            return 0.0, matched_payload
        return float(sum(scores) / len(scores)), matched_payload

    def _compute_negative_penalty(
        self,
        aligned_excluded: list[dict[str, Any]],
        aligned_excluded_relations: list[dict[str, Any]],
        evidence_map: dict[str, SemanticEvidence],
        relation_evidence: list[RelationEvidence],
    ) -> tuple[bool, float, list[dict[str, Any]]]:
        strong_exclude = False
        penalty = 0.0
        negative_evidence: list[dict[str, Any]] = []

        for alignment in aligned_excluded:
            for item in alignment["matches"]:
                concept_name = item["concept_name"]
                evidence = evidence_map.get(concept_name)
                if evidence is None:
                    continue
                conf = evidence.fused_confidence if evidence.fused_confidence is not None else evidence.confidence
                status = (evidence.status or "").strip().lower()
                if status == "present":
                    if conf >= self.strong_exclude_threshold:
                        strong_exclude = True
                    elif conf >= self.negative_penalty_threshold:
                        penalty += min(0.25, conf * 0.2)
                elif status == "uncertain":
                    if conf >= self.negative_penalty_threshold:
                        penalty += min(0.10, conf * 0.08)
                else:
                    continue
                negative_evidence.append(
                    {
                        "type": "concept",
                        "query_term": alignment["query_term"],
                        "concept": concept_name,
                        "confidence": conf,
                        "status": status or evidence.status,
                    }
                )

        for alignment in aligned_excluded_relations:
            group = alignment["group"]
            for rel in relation_evidence:
                if not self._relation_match(rel, group, self.negative_penalty_threshold):
                    continue
                conf = rel.confidence if rel.confidence is not None else 0.0
                rel_status = (rel.status or "").strip().lower()
                if rel_status == "present":
                    if conf >= self.strong_exclude_threshold:
                        strong_exclude = True
                    elif conf >= self.negative_penalty_threshold:
                        penalty += min(0.2, conf * 0.15)
                elif rel_status == "uncertain":
                    if conf >= self.negative_penalty_threshold:
                        penalty += min(0.08, conf * 0.06)
                else:
                    continue
                negative_evidence.append(
                    {
                        "type": "relation",
                        "query_relation": alignment["query_relation"],
                        "source_concept": rel.source_concept,
                        "relation": rel.relation,
                        "target_concept": rel.target_concept,
                        "confidence": conf,
                        "status": rel.status,
                    }
                )
        return strong_exclude, penalty, negative_evidence

    @staticmethod
    def _merge_candidate_lists(*candidate_lists: list[Any]) -> list[Any]:
        merged: dict[str, Any] = {}
        for rows in candidate_lists:
            for row in rows:
                existing = merged.get(row.patch_id)
                if existing is None:
                    merged[row.patch_id] = row
                    continue
                existing_score = existing.vector_score if existing.vector_score is not None else -1.0
                incoming_score = row.vector_score if row.vector_score is not None else -1.0
                if incoming_score > existing_score:
                    merged[row.patch_id] = row
        return list(merged.values())

    def _normalize_query_relation_intent(
        self,
        relations: list[RelationEvidence],
        query_text: str,
    ) -> list[RelationEvidence]:
        flood_intent = any(
            token in (query_text or "").lower()
            for token in ("内涝", "洪水", "洪涝", "积水", "水淹", "淹没", "flood", "inundat", "ponding")
        )
        normalized: list[RelationEvidence] = []
        seen: set[tuple[str, str, str, str]] = set()
        for relation in relations:
            src_ref = self.ontology.resolve(relation.source_concept)
            tgt_ref = self.ontology.resolve(relation.target_concept)
            src = src_ref.name if hasattr(src_ref, "name") else relation.source_concept
            tgt = tgt_ref.name if hasattr(tgt_ref, "name") else relation.target_concept
            rel_name = relation.relation
            if (
                flood_intent
                and src == "flood_water"
                and tgt in {"building", "road"}
                and rel_name in {"visually_associated_with", "contextually_related_to", "cooccurs_with"}
            ):
                rel_name = "suspected_inundation"
            item = RelationEvidence(
                source_concept=src,
                relation=rel_name,
                target_concept=tgt,
                confidence=relation.confidence,
                provenance=relation.provenance,
                status=relation.status,
                relation_id=relation.relation_id,
                patch_id=relation.patch_id,
                source_evidence_id=relation.source_evidence_id,
                target_evidence_id=relation.target_evidence_id,
                source=relation.source,
                evidence_text=relation.evidence_text,
                run_id=relation.run_id,
                model_version=relation.model_version,
                evidence_level=relation.evidence_level,
                spatial_verified=relation.spatial_verified,
                relation_basis=relation.relation_basis,
                geometry_level=relation.geometry_level,
            )
            key = (item.source_concept, item.relation, item.target_concept, item.status or "present")
            if key in seen:
                continue
            seen.add(key)
            normalized.append(item)
        return normalized

    def process_query(
        self,
        query_text: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        def _check_cancel() -> None:
            if should_cancel is not None and should_cancel():
                raise TaskCancelledError("Task canceled by user.")

        _check_cancel()
        spec = self.model_gateway.decompose_task(query_text)
        ontology_text_matches = self.ontology.match_query_text(query_text)
        ontology_names = set(self.ontology.list_concept_names())
        has_cjk_query = any("\u4e00" <= ch <= "\u9fff" for ch in query_text or "")
        # Query semantics come from ontology aliases as well as the LLM parser.
        # This keeps task concepts configurable instead of hard-coded in Python.
        if ontology_text_matches.required and has_cjk_query:
            # Local LLMs often return malformed mixed tokens for Chinese phrases, e.g. `water_淹`.
            # When ontology aliases matched the same query text, keep canonical ontology concepts
            # and drop unresolved OOV fragments so they do not become extra AND filters.
            canonical_required: list[str] = []
            for term in spec.required_concepts:
                resolved = self.ontology.resolve(term)
                if hasattr(resolved, "name"):
                    concept_name = resolved.name
                else:
                    concept_name = term if term in ontology_names else ""
                if concept_name and concept_name not in canonical_required:
                    canonical_required.append(concept_name)
            for concept_name in sorted(ontology_text_matches.required):
                if concept_name not in canonical_required and concept_name not in spec.excluded_concepts:
                    canonical_required.append(concept_name)
            spec.required_concepts = canonical_required
        elif not spec.required_concepts:
            for concept_name in sorted(ontology_text_matches.required):
                if concept_name not in spec.required_concepts and concept_name not in spec.excluded_concepts:
                    spec.required_concepts.append(concept_name)

        for concept_name in sorted(ontology_text_matches.excluded):
            if concept_name not in spec.excluded_concepts:
                spec.excluded_concepts.append(concept_name)
        for concept_name in sorted(set(spec.excluded_concepts)):
            if concept_name in spec.required_concepts:
                spec.required_concepts = [item for item in spec.required_concepts if item != concept_name]

        relation_keys = {
            (rel.source_concept, rel.relation, rel.target_concept)
            for rel in spec.required_relations
        }
        for relation in parse_relation_constraints_from_query_text(query_text):
            key = (relation.source_concept, relation.relation, relation.target_concept)
            if key not in relation_keys:
                spec.required_relations.append(relation)
                relation_keys.add(key)
        spec.required_relations = self._normalize_query_relation_intent(spec.required_relations, query_text)
        spec.excluded_relations = self._normalize_query_relation_intent(spec.excluded_relations, query_text)

        # If a compound/derived task concept is matched from ontology aliases, avoid over-constraining
        # the query by also requiring every atomic support concept separately. The derived concept's
        # own evidence already encodes its support/inhibitor rule. This is generic: it uses ontology
        # derived rules, not task-specific concept names.
        derived_required = {
            item
            for item in spec.required_concepts
            if (self.ontology.get(item) is not None and self.ontology.get(item).fusion_policy == "derived_rule")
        }
        if derived_required:
            rule_by_concept = {rule.concept: rule for rule in self.ontology.derived_rules}

            def _collect_atomic_supports(concept_name: str, seen: set[str] | None = None) -> set[str]:
                seen = seen or set()
                if concept_name in seen:
                    return set()
                seen.add(concept_name)
                rule = rule_by_concept.get(concept_name)
                if rule is None:
                    return set()
                out: set[str] = set()
                for dep in rule.supports:
                    if dep.kind != "concept" or not dep.concept:
                        continue
                    dep_meta = self.ontology.get(dep.concept)
                    if dep_meta is None:
                        continue
                    if dep_meta.fusion_policy == "derived_rule":
                        out.update(_collect_atomic_supports(dep.concept, seen))
                    else:
                        out.add(dep.concept)
                return out

            derived_supports: set[str] = set()
            for concept_name in derived_required:
                derived_supports.update(_collect_atomic_supports(concept_name))
            spec.required_concepts = [
                item for item in spec.required_concepts if item not in derived_supports or item in derived_required
            ]

        known_concepts = set(self.ontology.list_concept_names()) | self.graph_repository.get_known_concepts()
        _check_cancel()

        aligned_required, unmatched_required = self._align_terms(spec.required_concepts, known_concepts)
        aligned_excluded, unmatched_excluded = self._align_terms(spec.excluded_concepts, known_concepts)
        aligned_required_relations, unmatched_required_relations, required_relation_groups = (
            self._align_relation_constraints(spec.required_relations, known_concepts)
        )
        aligned_excluded_relations, unmatched_excluded_relations, _ = self._align_relation_constraints(
            spec.excluded_relations,
            known_concepts,
        )
        _check_cancel()

        query_embedding = self.model_gateway.embed_text(query_text)
        required_concept_groups = [
            [match["concept_name"] for match in alignment["matches"]]
            for alignment in aligned_required
            if alignment["matches"]
        ]
        candidate_limit = max(top_k * 5, top_k)
        vector_candidates = self.graph_repository.query_candidates(
            required_concept_groups=[],
            required_relation_groups=[],
            query_embedding=query_embedding,
            prefetch_limit=self.prefetch_limit,
            limit=candidate_limit,
            filters=filters,
            present_threshold=self.present_threshold,
            relation_threshold=self.relation_accept_threshold,
        )
        _check_cancel()
        graph_candidates: list[Any] = []
        if required_concept_groups:
            graph_candidates = self.graph_repository.query_graph_candidates(
                required_concept_groups=required_concept_groups,
                required_relation_groups=required_relation_groups,
                limit=candidate_limit,
                filters=filters,
                present_threshold=self.present_threshold,
                relation_threshold=self.relation_accept_threshold,
            )
        candidates = self._merge_candidate_lists(vector_candidates, graph_candidates)
        _check_cancel()

        reranked: list[dict[str, Any]] = []
        for candidate in candidates:
            _check_cancel()
            evidence_map_all = self._collect_best_evidence_by_concept(candidate.semantic_evidence)
            present_evidence_map = self._collect_present_evidence_by_concept(
                candidate.semantic_evidence,
                present_threshold=self.present_threshold,
            )
            semantic_score, matched_concepts = self._semantic_score(aligned_required, present_evidence_map)
            relation_score, matched_relations = self._relation_score(
                aligned_required_relations,
                candidate.relation_evidence,
            )
            if required_concept_groups and len(matched_concepts) < len(required_concept_groups):
                continue
            vector_score = (
                max(0.0, min(1.0, float(candidate.vector_score)))
                if candidate.vector_score is not None
                else self._normalize_similarity(cosine_similarity(query_embedding, candidate.embedding))
            )
            quality_score = self._quality_score(candidate.metadata)
            strong_exclude, negative_penalty, negative_evidence = self._compute_negative_penalty(
                aligned_excluded=aligned_excluded,
                aligned_excluded_relations=aligned_excluded_relations,
                evidence_map=evidence_map_all,
                relation_evidence=candidate.relation_evidence,
            )
            if strong_exclude:
                continue
            final_score = (
                0.40 * vector_score
                + 0.25 * semantic_score
                + 0.20 * relation_score
                + 0.15 * quality_score
                - negative_penalty
            )
            reranked.append(
                {
                    "patch_id": candidate.patch_id,
                    "image_uri": candidate.image_uri,
                    "tensor_uri": candidate.tensor_uri,
                    "metadata": candidate.metadata,
                    "score": final_score,
                    "matched_concepts": matched_concepts,
                    "semantic_evidence": [
                        {
                            "evidence_id": ev.evidence_id,
                            "concept": ev.concept,
                            "status": ev.status,
                            "confidence": ev.fused_confidence if ev.fused_confidence is not None else ev.confidence,
                            "clip_score": ev.clip_score,
                            "mllm_score": ev.mllm_score,
                            "mllm_raw_status": ev.mllm_raw_status,
                            "mllm_raw_confidence": ev.mllm_raw_confidence,
                            "mllm_presence_score": ev.mllm_presence_score,
                            "source": ev.source,
                            "evidence_type": ev.evidence_type,
                            "probe_score": ev.probe_score,
                            "probe_model_version": ev.probe_model_version,
                            "evidence_scope": ev.evidence_scope,
                            "geometry_level": ev.geometry_level,
                            "spatial_verified": ev.spatial_verified,
                            "patch_bbox": ev.patch_bbox,
                        }
                        for ev in candidate.semantic_evidence
                    ],
                    "relation_evidence": [
                        {
                            "source_concept": rel.source_concept,
                            "relation": rel.relation,
                            "target_concept": rel.target_concept,
                            "confidence": rel.confidence,
                            "status": rel.status,
                            "provenance": rel.provenance,
                            "evidence_level": rel.evidence_level,
                            "relation_basis": rel.relation_basis,
                            "spatial_verified": rel.spatial_verified,
                            "geometry_level": rel.geometry_level,
                        }
                        for rel in candidate.relation_evidence
                    ],
                    "negative_evidence": negative_evidence,
                    "score_breakdown": {
                        "vector_score": vector_score,
                        "semantic_evidence_score": semantic_score,
                        "relation_evidence_score": relation_score,
                        "quality_score": quality_score,
                        "negative_penalty": negative_penalty,
                        "final_score": final_score,
                    },
                    "explanation": {
                        "matched_concepts": matched_concepts,
                        "matched_relations": matched_relations,
                    },
                }
            )
        reranked.sort(key=lambda item: item["score"], reverse=True)
        unresolved_terms = sorted(
            set(
                spec.unresolved_terms
                + unmatched_required
                + unmatched_excluded
                + [
                    rel["query_relation"]["source_concept"]
                    for rel in unmatched_required_relations + unmatched_excluded_relations
                    if rel.get("source_unmatched")
                ]
                + [
                    rel["query_relation"]["target_concept"]
                    for rel in unmatched_required_relations + unmatched_excluded_relations
                    if rel.get("target_unmatched")
                ]
            )
        )
        return {
            "query_text": query_text,
            "task_spec": asdict(spec),
            "aligned_concepts": {
                "required": aligned_required,
                "excluded": aligned_excluded,
            },
            "aligned_relations": {
                "required": aligned_required_relations,
                "excluded": aligned_excluded_relations,
            },
            "unmatched_concepts": {
                "required": unmatched_required,
                "excluded": unmatched_excluded,
            },
            "unmatched_relations": {
                "required": unmatched_required_relations,
                "excluded": unmatched_excluded_relations,
            },
            "unresolved_terms": unresolved_terms,
            "results": reranked[:top_k],
            "candidate_count": len(candidates),
            "candidate_breakdown": {
                "vector_candidates": len(vector_candidates),
                "graph_candidates": len(graph_candidates),
                "union_candidates": len(candidates),
            },
        }
