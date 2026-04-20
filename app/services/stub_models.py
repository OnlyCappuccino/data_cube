from __future__ import annotations

import hashlib
import math
import random
from typing import Any

from app.domain import RelationEvidence, SemanticEvidence, TaskSpec
from app.services.semantic_graph import (
    canonicalize_relation,
    dedupe_relations,
    normalize_token,
    normalize_required_concepts_for_query_intent,
    parse_relation_constraints_from_query_text,
    parse_relations_from_metadata,
)

KEYWORD_TO_CONCEPT: dict[str, str] = {
    "water": "water_body",
    "flood": "flood_water",
    "inundat": "flood_water",
    "flood_water": "flood_water",
    "river": "river",
    "lake": "lake",
    "reservoir": "reservoir",
    "building": "building",
    "residence": "building",
    "road": "road",
    "street": "road",
    "forest": "forest",
    "vegetation": "vegetation",
    "crop": "farmland",
    "farmland": "farmland",
    "wetland": "wetland",
    "cloud": "cloud",
    "shadow": "shadow",
    "dark_roof": "dark_roof",
    "roof": "dark_roof",
    "urban": "urban_area",
    "soil": "bare_soil",
    "snow": "snow_ice",
    "ice": "snow_ice",
    "水": "water_body",
    "积水": "flood_water",
    "洪水": "flood_water",
    "洪涝": "flood_water",
    "内涝": "flood_water",
    "淹没": "flood_water",
    "建筑": "building",
    "道路": "road",
    "路": "road",
    "植被": "vegetation",
    "森林": "forest",
    "农田": "farmland",
    "云": "cloud",
    "阴影": "shadow",
    "屋顶": "dark_roof",
    "深色屋顶": "dark_roof",
    "城市": "urban_area",
}

NEGATION_HINTS = (
    "exclude",
    "without",
    "remove",
    "except",
    "排除",
    "去除",
    "不要",
    "不含",
    "剔除",
)


def _normalize(text: str) -> str:
    return text.strip().lower()


def _deterministic_vector(seed_text: str, dim: int = 512) -> list[float]:
    digest = hashlib.sha256(seed_text.encode("utf-8")).hexdigest()
    seed = int(digest[:16], 16)
    rng = random.Random(seed)
    values = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


def _extract_concepts_from_text(text: str) -> list[str]:
    raw = _normalize(text)
    found: list[str] = []
    for keyword, concept in KEYWORD_TO_CONCEPT.items():
        if keyword in raw:
            found.append(concept)
    out: list[str] = []
    seen: set[str] = set()
    for item in found:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _extract_excluded_concepts_from_text(text: str) -> list[str]:
    raw = _normalize(text)
    if not any(neg in raw for neg in NEGATION_HINTS):
        return []

    exclusion_segments: list[str] = []
    for neg in NEGATION_HINTS:
        start = 0
        while True:
            idx = raw.find(neg, start)
            if idx < 0:
                break
            tail = raw[idx + len(neg) :].strip()
            if tail:
                exclusion_segments.append(tail)
            start = idx + len(neg)

    excluded: list[str] = []
    for segment in exclusion_segments:
        excluded.extend(_extract_concepts_from_text(segment))

    out: list[str] = []
    seen: set[str] = set()
    for item in excluded:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def decompose_task_heuristic(text: str) -> TaskSpec:
    required_concepts = _extract_concepts_from_text(text)
    excluded_concepts = _extract_excluded_concepts_from_text(text)
    required_concepts = normalize_required_concepts_for_query_intent(
        query_text=text,
        required_concepts=required_concepts,
        excluded_concepts=excluded_concepts,
    )
    relation_hints = parse_relation_constraints_from_query_text(text)
    excluded_set = set(excluded_concepts)
    required_relations: list[RelationEvidence] = []
    excluded_relations: list[RelationEvidence] = []
    for relation in relation_hints:
        if relation.source_concept in excluded_set or relation.target_concept in excluded_set:
            excluded_relations.append(relation)
        else:
            required_relations.append(relation)
    reasoning = {
        "checkpoint": "mm-text-checkpoint-a",
        "strategy": "heuristic-decomposition-ontology",
        "raw_query": text,
    }
    return TaskSpec(
        required_concepts=sorted(set(required_concepts) - set(excluded_concepts)),
        excluded_concepts=sorted(set(excluded_concepts)),
        required_relations=required_relations,
        excluded_relations=excluded_relations,
        unresolved_terms=[],
        reasoning=reasoning,
    )


def extract_semantic_evidence_heuristic(
    image_uri: str,
    metadata: dict[str, Any] | None,
    candidate_concepts: list[str],
) -> tuple[list[SemanticEvidence], list[RelationEvidence], list[str]]:
    metadata = metadata or {}
    detected: list[str] = []
    explicit = metadata.get("concepts")
    if isinstance(explicit, list):
        for item in explicit:
            token = normalize_token(item)
            if token:
                detected.append(token)
    legacy_atoms = metadata.get("atoms")
    if isinstance(legacy_atoms, list):
        for item in legacy_atoms:
            token = normalize_token(item)
            mapped = KEYWORD_TO_CONCEPT.get(token, token)
            if mapped:
                detected.append(mapped)
    detected.extend(_extract_concepts_from_text(image_uri))

    detected_set = set(detected)
    evidence: list[SemanticEvidence] = []
    for concept in candidate_concepts:
        concept_name = normalize_token(concept)
        if not concept_name:
            continue
        present = concept_name in detected_set
        if present:
            status = "present"
            confidence = 0.82
        else:
            status = "absent"
            confidence = 0.82
        clip_score = confidence
        mllm_score = confidence
        evidence.append(
            SemanticEvidence(
                evidence_id=f"ev-{hashlib.md5(f'{image_uri}:{concept_name}'.encode('utf-8')).hexdigest()}",
                concept=concept_name,
                status=status,
                confidence=confidence,
                raw_label=concept_name,
                evidence_text="heuristic-evidence",
                source="stub-mm-vision",
                model_version="stub-vision-b",
                clip_score=clip_score,
                mllm_score=mllm_score,
                fused_confidence=confidence,
            )
        )

    relations = parse_relations_from_metadata(metadata)
    normalized_relations: list[RelationEvidence] = []
    for rel in relations:
        normalized = canonicalize_relation(
            source_concept=rel.source_concept,
            relation=rel.relation,
            target_concept=rel.target_concept,
            confidence=rel.confidence,
            provenance=rel.provenance or "metadata",
            status=rel.status or "present",
        )
        if normalized is not None:
            normalized_relations.append(normalized)
    unresolved_raw = metadata.get("unresolved_terms")
    unresolved_terms = [str(item) for item in unresolved_raw] if isinstance(unresolved_raw, list) else []
    return evidence, dedupe_relations(normalized_relations), unresolved_terms


def clip_embed_text(text: str) -> list[float]:
    return _deterministic_vector(f"clip:text:{text}")


def clip_embed_image(image_uri: str) -> list[float]:
    return _deterministic_vector(f"clip:image:{image_uri}")
