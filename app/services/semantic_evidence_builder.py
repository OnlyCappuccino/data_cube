from __future__ import annotations

import re
import threading
import uuid
from dataclasses import dataclass
from typing import Any

from app.domain import ConceptRef, RelationEvidence, SemanticEvidence
from app.services.model_gateway_client import ModelGateway
from app.services.ontology import DerivedConceptRule, DerivedDependency, MetadataCondition, Ontology
from app.services.concept_probe import ConceptProbeBank, ProbePrediction
from app.services.multilabel_cnn_probe import MultiLabelCnnProbeBank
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


@dataclass
class EvidenceVote:
    concept: str
    source: str
    evidence_type: str
    presence_score: float | None
    status: str | None
    confidence: float | None
    available: bool
    evidence_text: str | None = None


class SemanticEvidenceBuilder:
    def __init__(
        self,
        ontology: Ontology,
        model_gateway: ModelGateway,
        candidate_top_m: int = 8,
        present_threshold: float = 0.75,
        absent_threshold: float = 0.25,
        relation_accept_threshold: float = 0.65,
        relation_uncertain_threshold: float = 0.45,
        relation_strong_threshold: float = 0.8,
        use_label_metadata_for_evidence: bool = False,
        concept_probe_bank: ConceptProbeBank | None = None,
        multilabel_cnn_probe_bank: MultiLabelCnnProbeBank | None = None,
        enable_mllm_evidence: bool = True,
        enable_clip_evidence: bool = True,
    ) -> None:
        self.ontology = ontology
        self.model_gateway = model_gateway
        self.candidate_top_m = max(1, min(int(candidate_top_m), 32))
        self.present_threshold = float(present_threshold)
        self.absent_threshold = float(absent_threshold)
        self.relation_accept_threshold = float(relation_accept_threshold)
        self.relation_uncertain_threshold = float(relation_uncertain_threshold)
        self.relation_strong_threshold = float(relation_strong_threshold)
        self.use_label_metadata_for_evidence = bool(use_label_metadata_for_evidence)
        self.concept_probe_bank = concept_probe_bank
        self.multilabel_cnn_probe_bank = multilabel_cnn_probe_bank
        self.enable_mllm_evidence = bool(enable_mllm_evidence)
        self.enable_clip_evidence = bool(enable_clip_evidence)
        self._concept_embedding_cache: dict[str, list[float]] = {}
        self._concept_embedding_lock = threading.Lock()
        self._evidence_id_namespace = uuid.uuid5(uuid.NAMESPACE_URL, "semantic-evidence-builder.v3")
        # Label/benchmark fields are blocked by default to prevent experimental leakage.
        self._blocked_label_metadata_keys = {
            "atoms",
            "concept_presence",
            "concepts",
            "excluded_concepts",
            "negative_concepts",
            "present_concepts",
            "required_concepts",
            "absent_concepts",
            "auto_labels",
            "official_label",
            "official_labels",
            "visual_gold_label",
            "visual_gold_labels",
            "gold_label",
            "gold_labels",
            "label",
            "labels",
            "ground_truth",
            "gt",
            "hard_negative_type",
            "is_flooded_building",
            "has_building",
            "has_flood_water",
            "has_shadow",
            "has_dark_roof",
            "has_cloud",
            "label_status",
            "visual_label",
            "official_is_flooded_building",
            "official_has_flood_water",
            "official_has_building",
            "hard_negative",
            "benchmark_label",
        }

    @staticmethod
    def _as_unit_float(value: Any) -> float | None:
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        if isinstance(value, (int, float)):
            score = float(value)
        elif isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            try:
                score = float(text)
            except ValueError:
                return None
        else:
            return None
        if score != score or score in {float("inf"), float("-inf")}:
            return None
        return max(0.0, min(1.0, score))

    @staticmethod
    def _as_bool(value: Any) -> bool | None:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return float(value) != 0.0
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"1", "true", "yes", "y", "t", "on", "present", "post"}:
                return True
            if text in {"0", "false", "no", "n", "f", "off", "absent", "pre"}:
                return False
        return None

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

    def _concept_embedding(self, concept_name: str) -> list[float]:
        cached = self._concept_embedding_cache.get(concept_name)
        if cached is not None:
            return cached
        with self._concept_embedding_lock:
            cached = self._concept_embedding_cache.get(concept_name)
            if cached is not None:
                return cached
            embedding = self.model_gateway.embed_text(concept_name)
            self._concept_embedding_cache[concept_name] = embedding
            return embedding

    def _resolve_term_list(self, values: Any) -> set[str]:
        if not isinstance(values, list):
            return set()
        resolved: set[str] = set()
        for item in values:
            concept_ref = self.ontology.resolve(str(item))
            if isinstance(concept_ref, ConceptRef):
                resolved.add(concept_ref.name)
        return resolved

    def _metadata_condition_matches(self, condition: MetadataCondition, metadata: dict[str, Any]) -> bool:
        value = metadata.get(condition.field)
        if value is None:
            return False
        if condition.truthy is not None:
            bool_value = self._as_bool(value)
            if bool_value is None or bool_value is not condition.truthy:
                return False
        if condition.equals is not None and value != condition.equals:
            return False
        text = str(value).lower()
        if condition.contains_any and not any(token in text for token in condition.contains_any):
            return False
        if condition.regex is not None and re.search(condition.regex, text, flags=re.I) is None:
            return False
        return True

    def _collect_metadata_presence_votes(self, metadata: dict[str, Any]) -> dict[str, float]:
        votes: dict[str, tuple[float, int]] = {}

        def _set_vote(concept_name: str, vote: float, priority: int) -> None:
            current = votes.get(concept_name)
            if current is None or priority >= current[1]:
                votes[concept_name] = (max(0.0, min(1.0, vote)), priority)

        # Safe, config-defined context votes.
        for rule in self.ontology.metadata_signal_rules:
            if self.ontology.get(rule.concept) is None:
                continue
            all_ok = all(self._metadata_condition_matches(cond, metadata) for cond in rule.all_of)
            any_ok = True if not rule.any_of else any(self._metadata_condition_matches(cond, metadata) for cond in rule.any_of)
            if all_ok and any_ok:
                _set_vote(rule.concept, rule.value, priority=80)
            elif rule.absent_value is not None and (rule.all_of or rule.any_of):
                _set_vote(rule.concept, rule.absent_value, priority=40)

        # Optional debug mode: allow label-like metadata. Keep disabled for experiments.
        if self.use_label_metadata_for_evidence:
            present_concepts = set()
            absent_concepts = set()
            for key in ("concepts", "atoms", "required_concepts", "present_concepts"):
                present_concepts |= self._resolve_term_list(metadata.get(key))
            for key in ("excluded_concepts", "absent_concepts", "negative_concepts"):
                absent_concepts |= self._resolve_term_list(metadata.get(key))
            for concept in present_concepts:
                _set_vote(concept, 1.0, priority=100)
            for concept in absent_concepts:
                _set_vote(concept, 0.0, priority=100)

            concept_presence = metadata.get("concept_presence")
            if isinstance(concept_presence, dict):
                for key, raw_value in concept_presence.items():
                    concept_ref = self.ontology.resolve(str(key))
                    if not isinstance(concept_ref, ConceptRef):
                        continue
                    bool_vote = self._as_bool(raw_value)
                    if bool_vote is not None:
                        _set_vote(concept_ref.name, 1.0 if bool_vote else 0.0, priority=90)
                        continue
                    prob = self._as_unit_float(raw_value)
                    if prob is None:
                        continue
                    if prob >= 0.75:
                        _set_vote(concept_ref.name, 1.0, priority=90)
                    elif prob <= 0.25:
                        _set_vote(concept_ref.name, 0.0, priority=90)

            for concept_name in self.ontology.list_concept_names():
                key = f"has_{concept_name}"
                if key not in metadata:
                    continue
                vote_bool = self._as_bool(metadata.get(key))
                if vote_bool is not None:
                    _set_vote(concept_name, 1.0 if vote_bool else 0.0, priority=70)

        return {concept: vote for concept, (vote, _) in votes.items()}

    def _metadata_presence_score(self, concept_name: str, metadata_votes: dict[str, float]) -> float | None:
        return metadata_votes.get(concept_name)

    @staticmethod
    def _mllm_presence_vote(raw_item: SemanticEvidence | None) -> float | None:
        if raw_item is None:
            return None
        status = (raw_item.status or "uncertain").strip().lower()
        if not isinstance(raw_item.confidence, (int, float)):
            return None
        conf = max(0.0, min(1.0, float(raw_item.confidence)))
        if status == "present":
            return conf
        if status == "absent":
            return 1.0 - conf
        # Unknown/uncertain is unavailable, not a positive 0.5 vote.
        return None

    @staticmethod
    def _raw_mllm_confidence(raw_item: SemanticEvidence | None) -> float | None:
        if raw_item is None or not isinstance(raw_item.confidence, (int, float)):
            return None
        return max(0.0, min(1.0, float(raw_item.confidence)))

    @staticmethod
    def _raw_mllm_status(raw_item: SemanticEvidence | None) -> str | None:
        if raw_item is None or raw_item.status is None:
            return None
        return str(raw_item.status).strip().lower() or None

    def _probe_prediction(
        self,
        concept_name: str,
        image_embedding: list[float],
        image_uri: str | None = None,
        cnn_predictions: dict[str, ProbePrediction] | None = None,
    ) -> ProbePrediction | None:
        # Primary provider for the paper-ready implementation: multilabel CNN patch probe.
        # It predicts calibrated concept probabilities from the actual patch image.
        if cnn_predictions is not None:
            pred = cnn_predictions.get(concept_name)
            if pred is not None:
                return pred
        elif self.multilabel_cnn_probe_bank is not None and image_uri:
            pred = self.multilabel_cnn_probe_bank.predict(concept_name, image_uri)
            if pred is not None:
                return pred
        # Backward-compatible legacy provider: logistic probes over stored patch embeddings.
        if self.concept_probe_bank is not None:
            return self.concept_probe_bank.predict(concept_name, image_embedding)
        return None

    @staticmethod
    def _fuse_presence_confidence(
        *,
        clip_vote: float | None,
        mllm_vote: float | None,
        metadata_vote: float | None,
        probe_vote: float | None,
        fusion_policy: str,
    ) -> float | None:
        policy = (fusion_policy or "atomic_visual").strip().lower()
        if policy == "context_only":
            return metadata_vote

        # Generic source-role fusion:
        # - probe/mllm/metadata are verifier/context sources and may support or oppose presence.
        # - clip is a candidate source: high scores can support weakly, low scores are not negative evidence.
        supports: list[tuple[float, float, str]] = []
        oppositions: list[tuple[float, float, str]] = []

        def _add_verifier(vote: float | None, weight: float, name: str) -> None:
            if vote is None:
                return
            vote_clamped = max(0.0, min(1.0, float(vote)))
            if vote_clamped >= 0.75:
                supports.append((vote_clamped, weight, name))
            elif vote_clamped <= 0.25:
                oppositions.append((1.0 - vote_clamped, weight, f"{name}_absent"))

        if policy == "negative_visual":
            _add_verifier(probe_vote, 0.55, "probe")
            _add_verifier(mllm_vote, 0.45, "mllm")
            _add_verifier(metadata_vote, 0.25, "metadata")
            clip_weight = 0.20
        else:
            _add_verifier(probe_vote, 0.60, "probe")
            _add_verifier(mllm_vote, 0.45, "mllm")
            _add_verifier(metadata_vote, 0.25, "metadata")
            clip_weight = 0.20

        # CLIP only supports when it is sufficiently high. It never opposes.
        if clip_vote is not None and float(clip_vote) >= 0.55:
            supports.append((max(0.0, min(1.0, float(clip_vote))), clip_weight, "clip"))

        if not supports and oppositions:
            return 0.0
        if not supports:
            return None

        support_sum = sum(score * weight for score, weight, _ in supports)
        support_weight = sum(weight for _, weight, _ in supports)
        if support_weight <= 0.0:
            return None
        fused = support_sum / support_weight

        # High-confidence verifier evidence should not be dragged down by weak candidate sources.
        high_verifier = [
            score
            for score, _weight, source in supports
            if source in {"probe", "mllm", "metadata"} and score >= 0.85
        ]
        if high_verifier:
            fused = max(fused, max(high_verifier))

        verifier_supports = [
            score
            for score, _weight, source in supports
            if source in {"probe", "mllm", "metadata"}
        ]
        verifier_oppositions = [
            opposition
            for opposition, _weight, source in oppositions
            if source in {"probe_absent", "mllm_absent", "metadata_absent"}
        ]

        # Explicit opposition from verifier/context sources penalizes; missing or low CLIP does not.
        penalty = 0.0
        for opposition, weight, _source in oppositions:
            penalty += opposition * weight
        if penalty > 0.0:
            fused = fused * max(0.0, 1.0 - penalty)
        if verifier_oppositions and not verifier_supports:
            fused = min(fused, max(0.0, 1.0 - max(verifier_oppositions)))

        # If only CLIP supports, keep it as a candidate, not a hard fact.
        only_clip = all(source == "clip" for _score, _weight, source in supports)
        if only_clip:
            fused = min(fused, 0.70)

        return max(0.0, min(1.0, fused))

    def _status_from_confidence(self, score: float) -> str:
        if score >= self.present_threshold:
            return "present"
        if score <= self.absent_threshold:
            return "absent"
        return "uncertain"

    @staticmethod
    def _status_from_rule_score(score: float, rule: DerivedConceptRule) -> str:
        if score >= rule.present_threshold:
            return "present"
        if score >= rule.uncertain_threshold:
            return "uncertain"
        return "absent"

    def _apply_presence_safety_rules(
        self,
        *,
        concept_name: str,
        fused: float,
        raw_item: SemanticEvidence | None,
        metadata: dict[str, Any],
        metadata_votes: dict[str, float],
    ) -> float:
        # Flood water is an event/context concept in remote-sensing evidence.
        # A single visual-only source can propose it as a candidate, but should
        # not turn it into a hard fact without event or temporal-change context.
        if concept_name == "flood_water":
            event_context = metadata_votes.get("flood_event_context")
            temporal_change = self._metadata_rule_signal("temporal_change_water", metadata, metadata_votes)
            has_context = (event_context is not None and event_context >= 0.75) or (
                temporal_change is not None and temporal_change >= 0.45
            )
            if not has_context:
                return min(fused, 0.55)
        del raw_item
        return fused

    def _stable_evidence_id(self, patch_id: str, concept_name: str, source: str, run_id: str) -> str:
        key = f"patch={patch_id}|concept={concept_name}|source={source}|run={run_id}"
        return str(uuid.uuid5(self._evidence_id_namespace, key))

    def _recall_candidate_concepts(self, image_embedding: list[float]) -> tuple[list[str], dict[str, float]]:
        scored: list[tuple[str, float]] = []
        for concept_name in self.ontology.list_concept_names():
            concept_meta = self.ontology.get(concept_name)
            if concept_meta is None:
                continue
            if concept_meta.fusion_policy not in {"atomic_visual", "negative_visual"}:
                continue
            sim = cosine_similarity(image_embedding, self._concept_embedding(concept_name))
            raw_clip_score = max(0.0, min(1.0, (sim + 1.0) / 2.0))
            scored.append((concept_name, raw_clip_score))
        scored.sort(key=lambda item: item[1], reverse=True)
        top = scored[: self.candidate_top_m]
        calibrated: dict[str, float] = {}
        total = len(top)
        for rank, (concept_name, raw_score) in enumerate(top):
            rank_score = 1.0 if total <= 1 else (1.0 - (float(rank) / float(total - 1)))
            calibrated_score = max(0.0, min(1.0, 0.55 * raw_score + 0.45 * rank_score))
            calibrated[concept_name] = calibrated_score
        return [name for name, _ in top], calibrated

    def _expand_candidate_concepts(self, *, base_candidates: list[str], metadata_votes: dict[str, float]) -> list[str]:
        expanded: list[str] = []
        seen: set[str] = set()

        def _push(concept_name: str | None) -> None:
            if not concept_name or concept_name in seen:
                return
            concept_meta = self.ontology.get(concept_name)
            if concept_meta is None:
                return
            # Derived concepts are normally inferred by ontology rules, but a trained probe may also
            # provide direct task-level evidence for them. Keep this configurable and generic.
            if concept_meta.fusion_policy == "derived_rule" and (
                (self.concept_probe_bank is None or concept_name not in self.concept_probe_bank.available_concepts())
                and (self.multilabel_cnn_probe_bank is None or concept_name not in self.multilabel_cnn_probe_bank.available_concepts())
            ):
                return
            seen.add(concept_name)
            expanded.append(concept_name)

        for concept_name in base_candidates:
            _push(concept_name)
        if self.concept_probe_bank is not None:
            for concept_name in sorted(self.concept_probe_bank.available_concepts()):
                _push(concept_name)
        if self.multilabel_cnn_probe_bank is not None:
            for concept_name in sorted(self.multilabel_cnn_probe_bank.available_concepts()):
                _push(concept_name)
        expansion_limit = max(self.candidate_top_m, min(self.candidate_top_m + 8, 32))
        for concept_name in sorted(metadata_votes.keys()):
            _push(concept_name)
            if len(expanded) >= expansion_limit:
                return expanded
        for (source_concept, _relation), targets in self.ontology.relation_rule_targets.items():
            _push(source_concept)
            if len(expanded) >= expansion_limit:
                return expanded
            for target_concept in sorted(targets):
                _push(target_concept)
                if len(expanded) >= expansion_limit:
                    return expanded
        for rule in self.ontology.derived_rules:
            for dep in rule.supports + rule.inhibitors:
                if dep.kind == "concept":
                    _push(dep.concept)
                    if len(expanded) >= expansion_limit:
                        return expanded
                elif dep.kind == "relation":
                    _push(dep.source)
                    _push(dep.target)
                    if len(expanded) >= expansion_limit:
                        return expanded
        return expanded

    @staticmethod
    def _presence_from_evidence(item: SemanticEvidence | None, *, uncertain_factor: float = 0.5) -> float | None:
        if item is None:
            return None
        raw = item.fused_confidence if item.fused_confidence is not None else item.confidence
        score = max(0.0, min(1.0, float(raw)))
        status = (item.status or "uncertain").strip().lower()
        if status == "present":
            return score
        if status == "uncertain":
            # Derived concepts already encode a soft aggregate score; keep that score usable for
            # higher-level derived rules. For atomic concepts, uncertain evidence remains weak.
            if item.concept_type == "derived":
                return score
            return score * uncertain_factor
        return 0.0

    def _metadata_rule_signal(self, key: str, metadata: dict[str, Any], metadata_votes: dict[str, float]) -> float | None:
        if not self.use_label_metadata_for_evidence and key in self._blocked_label_metadata_keys:
            return None
        concept_vote = metadata_votes.get(key)
        if concept_vote is not None:
            return concept_vote
        if key in metadata:
            bool_vote = self._as_bool(metadata.get(key))
            if bool_vote is not None:
                return 1.0 if bool_vote else 0.0
            float_vote = self._as_unit_float(metadata.get(key))
            if float_vote is not None:
                return float_vote
        auto_labels = metadata.get("auto_labels")
        if self.use_label_metadata_for_evidence and isinstance(auto_labels, dict) and key in auto_labels:
            bool_vote = self._as_bool(auto_labels.get(key))
            if bool_vote is not None:
                return 1.0 if bool_vote else 0.0
            float_vote = self._as_unit_float(auto_labels.get(key))
            if float_vote is not None:
                return float_vote
        return None

    @staticmethod
    def _evidence_confidence(item: SemanticEvidence) -> float:
        raw_score = item.fused_confidence if item.fused_confidence is not None else item.confidence
        return max(0.0, min(1.0, float(raw_score)))

    def _should_persist_evidence(self, item: SemanticEvidence) -> bool:
        status = (item.status or "").strip().lower()
        confidence = self._evidence_confidence(item)
        if status == "present":
            return True
        if item.evidence_type == "derived_rule":
            return status == "uncertain" and confidence >= 0.45
        if status == "uncertain" and item.mllm_raw_status is not None:
            return True
        if item.concept_negative and status in {"present", "uncertain"} and confidence >= 0.60:
            return True
        if status == "uncertain" and confidence >= 0.68:
            return True
        # Keep high-confidence absent negative/quality evidence for explanations, not every absent concept.
        if item.concept_negative and status == "absent" and confidence <= 0.20:
            return True
        return False

    def _dedupe_semantic_evidence(self, items: list[SemanticEvidence]) -> list[SemanticEvidence]:
        best_by_concept: dict[str, SemanticEvidence] = {}

        def _status_rank(item: SemanticEvidence) -> int:
            status = (item.status or "").strip().lower()
            if status == "present":
                return 3
            if status == "uncertain":
                return 2
            if status == "absent":
                return 1
            return 0

        def _source_rank(item: SemanticEvidence) -> int:
            if item.evidence_type == "derived_rule":
                return 4
            if item.mllm_raw_status in {"present", "absent"}:
                return 3
            if item.evidence_type == "concept_probe":
                return 2
            if item.metadata_score is not None:
                return 1
            return 0

        def _sort_key(item: SemanticEvidence) -> tuple[int, float, int]:
            return (_status_rank(item), self._evidence_confidence(item), _source_rank(item))

        for item in items:
            concept = str(item.concept or "").strip()
            if not concept:
                continue
            current = best_by_concept.get(concept)
            if current is None or _sort_key(item) > _sort_key(current):
                best_by_concept[concept] = item
        return list(best_by_concept.values())

    def _score_dependency(
        self,
        dep: DerivedDependency,
        evidence_map: dict[str, SemanticEvidence],
        metadata: dict[str, Any],
        metadata_votes: dict[str, float],
        relation_evidence: list[RelationEvidence],
    ) -> float | None:
        if dep.kind == "concept":
            return self._presence_from_evidence(evidence_map.get(dep.concept or ""))
        if dep.kind == "meta":
            return self._metadata_rule_signal(dep.field or "", metadata, metadata_votes)
        if dep.kind == "relation":
            matches: list[float] = []
            for rel in relation_evidence:
                if dep.source and rel.source_concept != dep.source:
                    continue
                if dep.target and rel.target_concept != dep.target:
                    continue
                if dep.relation and rel.relation != dep.relation:
                    continue
                if (rel.status or "present") == "absent":
                    continue
                conf = rel.confidence if isinstance(rel.confidence, (int, float)) else 0.5
                matches.append(max(0.0, min(1.0, float(conf))))
            return max(matches) if matches else None
        return None

    def _normalize_relations(
        self,
        *,
        raw_relations: list[RelationEvidence],
        metadata: dict[str, Any],
        semantic_evidence: list[SemanticEvidence],
        patch_id: str,
        run_id: str,
    ) -> list[RelationEvidence]:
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
            normalized.patch_id = patch_id or normalized.patch_id
            normalized.source_evidence_id = source_ev.evidence_id
            normalized.target_evidence_id = target_ev.evidence_id
            normalized.source = normalized.source or "semantic_evidence_builder"
            normalized.evidence_text = normalized.evidence_text or normalized.provenance
            normalized.run_id = run_id
            normalized.model_version = normalized.model_version or source_ev.model_version or target_ev.model_version
            normalized.evidence_level = normalized.evidence_level or "semantic"
            normalized.spatial_verified = False
            normalized.geometry_level = "none"
            normalized.relation_basis = normalized.relation_basis or (
                "metadata" if (normalized.provenance or "").lower() == "metadata" else "mllm_text"
            )
            relation_evidence.append(normalized)
        return dedupe_relations(relation_evidence)

    def infer_derived_concepts(
        self,
        *,
        base_evidence: list[SemanticEvidence],
        relation_evidence: list[RelationEvidence] | None = None,
        metadata: dict[str, Any],
        metadata_votes: dict[str, float],
        patch_id: str,
        run_id: str,
        prompt_version: str,
        quality_score: float,
    ) -> list[SemanticEvidence]:
        derived: list[SemanticEvidence] = []
        if not self.ontology.derived_rules:
            return derived
        relation_evidence = relation_evidence or []
        evidence_map = {item.concept: item for item in base_evidence}
        for rule in self.ontology.derived_rules:
            ontology_concept = self.ontology.get(rule.concept)
            if ontology_concept is None:
                continue
            support_sum = 0.0
            support_weight = 0.0
            penalty = 0.0
            components: list[str] = []
            for dep in rule.supports:
                vote = self._score_dependency(dep, evidence_map, metadata, metadata_votes, relation_evidence)
                if vote is None:
                    continue
                support_sum += dep.weight * vote
                support_weight += dep.weight
                components.append(f"support:{dep.kind}:{dep.concept or dep.field or dep.relation}:{vote:.3f}*{dep.weight:.3f}")
            if support_weight <= 0.0:
                continue
            base_score = support_sum / support_weight
            for dep in rule.inhibitors:
                vote = self._score_dependency(dep, evidence_map, metadata, metadata_votes, relation_evidence)
                if vote is None:
                    continue
                if dep.threshold is not None and vote < dep.threshold:
                    components.append(f"inhibitor_skipped:{dep.kind}:{dep.concept or dep.field or dep.relation}:{vote:.3f}<{dep.threshold:.3f}")
                    continue
                penalty += dep.weight * vote
                components.append(f"inhibitor:{dep.kind}:{dep.concept or dep.field or dep.relation}:{vote:.3f}*{dep.weight:.3f}")
            fused = max(0.0, min(1.0, base_score - penalty))
            status = self._status_from_rule_score(fused, rule)
            source = rule.source or "derived_rule"
            ev = SemanticEvidence(
                evidence_id=self._stable_evidence_id(patch_id=patch_id, concept_name=rule.concept, source=source, run_id=run_id),
                concept=rule.concept,
                status=status,
                confidence=fused,
                patch_id=patch_id or None,
                run_id=run_id,
                prompt_version=prompt_version,
                raw_label=rule.concept,
                evidence_text=f"derived_rule(base={base_score:.3f}; penalty={penalty:.3f}; {'; '.join(components)})",
                location_region=None,
                bbox=None,
                geometry_level="patch",
                evidence_scope="patch",
                spatial_verified=False,
                patch_bbox=self._safe_patch_bbox(metadata),
                model_version=None,
                source=source,
                clip_score=None,
                mllm_score=None,
                metadata_score=metadata_votes.get(rule.concept),
                quality_score=quality_score,
                fused_confidence=fused,
                concept_type=ontology_concept.concept_type,
                concept_negative=ontology_concept.negative,
                concept_embedding=self._concept_embedding(rule.concept),
                evidence_type="derived_rule",
                probe_score=None,
                probe_model_version=None,
            )
            derived.append(ev)
            evidence_map[rule.concept] = ev
        return derived

    def build(
        self,
        image_uri: str,
        metadata: dict[str, Any],
        patch_id: str | None = None,
        run_id: str | None = None,
        prompt_version: str = "concept_probe_evidence_builder.v1",
    ) -> EvidenceBuildResult:
        image_embedding = self.model_gateway.embed_image(image_uri)
        metadata_votes = self._collect_metadata_presence_votes(metadata)
        candidate_concepts, clip_scores = self._recall_candidate_concepts(image_embedding)
        candidate_concepts = self._expand_candidate_concepts(base_candidates=candidate_concepts, metadata_votes=metadata_votes)
        cnn_predictions: dict[str, ProbePrediction] = {}
        if self.multilabel_cnn_probe_bank is not None:
            cnn_predictions = self.multilabel_cnn_probe_bank.predict_many(image_uri, candidate_concepts)
        if self.enable_mllm_evidence:
            raw_evidence, raw_relations, unresolved_terms = self.model_gateway.extract_semantic_evidence(
                image_uri=image_uri,
                metadata=metadata,
                candidate_concepts=candidate_concepts,
            )
        else:
            raw_evidence, raw_relations, unresolved_terms = [], [], []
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
        existing_concepts: set[str] = set()
        for concept_name in candidate_concepts:
            ontology_concept = self.ontology.get(concept_name)
            if ontology_concept is None:
                unresolved_terms.append(concept_name)
                continue
            raw_item = raw_by_concept.get(concept_name)
            clip_vote = clip_scores.get(concept_name) if self.enable_clip_evidence else None
            mllm_vote = self._mllm_presence_vote(raw_item)
            metadata_vote = self._metadata_presence_score(concept_name, metadata_votes)
            probe_prediction = self._probe_prediction(
                concept_name,
                image_embedding,
                image_uri=image_uri,
                cnn_predictions=cnn_predictions,
            )
            probe_vote = probe_prediction.probability if probe_prediction is not None else None
            fused = self._fuse_presence_confidence(
                clip_vote=clip_vote,
                mllm_vote=mllm_vote,
                metadata_vote=metadata_vote,
                probe_vote=probe_vote,
                fusion_policy=ontology_concept.fusion_policy,
            )
            if fused is None:
                continue
            fused = self._apply_presence_safety_rules(
                concept_name=concept_name,
                fused=fused,
                raw_item=raw_item,
                metadata=metadata,
                metadata_votes=metadata_votes,
            )
            status = self._status_from_confidence(fused)
            source = "typed_evidence_fusion"
            if probe_prediction is not None and raw_item is None and metadata_vote is None:
                source = "concept_probe"
            elif probe_prediction is None and raw_item is not None and raw_item.source is not None:
                source = str(raw_item.source).strip() or "mllm"
            elif ontology_concept.fusion_policy == "context_only" and metadata_vote is not None:
                source = "metadata"
            evidence_text = raw_item.evidence_text if raw_item is not None else None
            if probe_prediction is not None:
                evidence_text = evidence_text or f"concept_probe_probability={probe_prediction.probability:.4f}; model={probe_prediction.model_version}"
            if source == "metadata" and not evidence_text:
                evidence_text = "metadata_presence_vote"
            semantic_evidence.append(
                SemanticEvidence(
                    evidence_id=self._stable_evidence_id(active_patch_id, concept_name, source, active_run_id),
                    concept=concept_name,
                    status=status,
                    confidence=fused,
                    patch_id=active_patch_id or None,
                    run_id=active_run_id,
                    prompt_version=prompt_version,
                    raw_label=raw_item.raw_label if raw_item is not None else concept_name,
                    evidence_text=evidence_text,
                    location_region=raw_item.location_region if raw_item is not None else None,
                    bbox=None,
                    geometry_level=geometry_level,
                    evidence_scope="patch",
                    spatial_verified=False,
                    patch_bbox=patch_bbox,
                    model_version=raw_item.model_version if raw_item is not None else None,
                    source=source,
                    clip_score=clip_vote,
                    mllm_score=self._raw_mllm_confidence(raw_item),
                    metadata_score=metadata_vote,
                    quality_score=quality_score,
                    fused_confidence=fused,
                    concept_type=ontology_concept.concept_type,
                    concept_negative=ontology_concept.negative,
                    concept_embedding=self._concept_embedding(concept_name),
                    evidence_type=("concept_probe" if probe_prediction is not None else ontology_concept.fusion_policy),
                    probe_score=probe_vote,
                    probe_model_version=probe_prediction.model_version if probe_prediction is not None else None,
                    mllm_raw_status=self._raw_mllm_status(raw_item),
                    mllm_raw_confidence=self._raw_mllm_confidence(raw_item),
                    mllm_presence_score=mllm_vote,
                )
            )
            existing_concepts.add(concept_name)

        for concept_name, metadata_vote in metadata_votes.items():
            if concept_name in existing_concepts:
                continue
            ontology_concept = self.ontology.get(concept_name)
            if ontology_concept is None or ontology_concept.fusion_policy == "derived_rule":
                continue
            fused = self._fuse_presence_confidence(
                clip_vote=None,
                mllm_vote=None,
                metadata_vote=metadata_vote,
                probe_vote=None,
                fusion_policy=ontology_concept.fusion_policy,
            )
            if fused is None:
                continue
            status = self._status_from_confidence(fused)
            semantic_evidence.append(
                SemanticEvidence(
                    evidence_id=self._stable_evidence_id(active_patch_id, concept_name, "metadata", active_run_id),
                    concept=concept_name,
                    status=status,
                    confidence=fused,
                    patch_id=active_patch_id or None,
                    run_id=active_run_id,
                    prompt_version=prompt_version,
                    raw_label=concept_name,
                    evidence_text="metadata_presence_vote",
                    location_region=None,
                    bbox=None,
                    geometry_level=geometry_level,
                    evidence_scope="patch",
                    spatial_verified=False,
                    patch_bbox=patch_bbox,
                    model_version=None,
                    source="metadata",
                    clip_score=None,
                    mllm_score=None,
                    metadata_score=metadata_vote,
                    quality_score=quality_score,
                    fused_confidence=fused,
                    concept_type=ontology_concept.concept_type,
                    concept_negative=ontology_concept.negative,
                    concept_embedding=self._concept_embedding(concept_name),
                    evidence_type=ontology_concept.fusion_policy,
                    probe_score=None,
                    probe_model_version=None,
                    mllm_raw_status=None,
                    mllm_raw_confidence=None,
                    mllm_presence_score=None,
                )
            )
            existing_concepts.add(concept_name)

        preliminary_relations = self._normalize_relations(
            raw_relations=raw_relations,
            metadata=metadata,
            semantic_evidence=semantic_evidence,
            patch_id=active_patch_id,
            run_id=active_run_id,
        )
        semantic_evidence.extend(
            self.infer_derived_concepts(
                base_evidence=semantic_evidence,
                relation_evidence=preliminary_relations,
                metadata=metadata,
                metadata_votes=metadata_votes,
                patch_id=active_patch_id,
                run_id=active_run_id,
                prompt_version=prompt_version,
                quality_score=quality_score,
            )
        )
        semantic_evidence = [item for item in semantic_evidence if self._should_persist_evidence(item)]
        semantic_evidence = self._dedupe_semantic_evidence(semantic_evidence)
        relation_evidence = self._normalize_relations(
            raw_relations=raw_relations,
            metadata=metadata,
            semantic_evidence=semantic_evidence,
            patch_id=active_patch_id,
            run_id=active_run_id,
        )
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
