from __future__ import annotations

import re
from typing import Any

from app.domain import RelationEvidence

CONTROLLED_RELATIONS: set[str] = {
    "cooccurs_with",
    "visually_associated_with",
    "contextually_related_to",
    "suspected_inundation",
    "near_uncertain",
    "possible_confusion_with",
}

RELATION_ALIAS_MAP: dict[str, str] = {
    "cooccurs_with": "cooccurs_with",
    "co_occurs_with": "cooccurs_with",
    "cooccur_with": "cooccurs_with",
    "cooccurrence": "cooccurs_with",
    "visually_associated_with": "visually_associated_with",
    "visual_association": "visually_associated_with",
    "contextually_related_to": "contextually_related_to",
    "context_related": "contextually_related_to",
    "suspected_inundation": "suspected_inundation",
    "inundates": "suspected_inundation",
    "floods": "suspected_inundation",
    "flooded": "suspected_inundation",
    "submerges": "suspected_inundation",
    "near_uncertain": "near_uncertain",
    "adjacent_to": "near_uncertain",
    "next_to": "near_uncertain",
    "touches": "near_uncertain",
    "near": "near_uncertain",
    "possible_confusion_with": "possible_confusion_with",
    "confusable_with": "possible_confusion_with",
    "overlaps": "visually_associated_with",
    "inside": "contextually_related_to",
    "within": "contextually_related_to",
    "contains": "contextually_related_to",
    "intersects": "visually_associated_with",
    "covers": "contextually_related_to",
}

REVERSE_RELATION_MAP: dict[str, str] = {
    "inundated_by": "suspected_inundation",
    "covered_by": "contextually_related_to",
    "inside_of": "contextually_related_to",
}


def normalize_token(text: Any) -> str:
    token = str(text or "").strip().lower()
    token = re.sub(r"[^a-z0-9_\u4e00-\u9fff]+", "_", token)
    token = re.sub(r"_+", "_", token).strip("_")
    return token


def normalize_required_concepts_for_query_intent(
    query_text: str,
    required_concepts: list[str],
    excluded_concepts: list[str] | None = None,
) -> list[str]:
    """Generic deduplication only.

    Task-specific query normalization is handled by Ontology.match_query_text and ontology
    aliases/derived_rules. Python code should not contain flood- or dataset-specific rules.
    """
    del query_text, excluded_concepts
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in required_concepts:
        token = normalize_token(item)
        if token and token not in seen:
            seen.add(token)
            cleaned.append(token)
    return cleaned


def canonicalize_relation_token(raw: Any) -> tuple[str | None, bool]:
    token = normalize_token(raw)
    if not token:
        return None, False
    if token in CONTROLLED_RELATIONS:
        return token, False
    if token in RELATION_ALIAS_MAP:
        return RELATION_ALIAS_MAP[token], False
    if token in REVERSE_RELATION_MAP:
        return REVERSE_RELATION_MAP[token], True
    return None, False


def canonicalize_relation(
    source_concept: Any,
    relation: Any,
    target_concept: Any,
    confidence: float | None = None,
    provenance: str | None = None,
    status: str = "present",
) -> RelationEvidence | None:
    src = normalize_token(source_concept)
    tgt = normalize_token(target_concept)
    raw_relation = normalize_token(relation)
    rel, reverse = canonicalize_relation_token(relation)
    if not src or not tgt or rel is None:
        return None
    if reverse:
        src, tgt = tgt, src
    if raw_relation == "covers" and src in {"flood_water", "suspected_flood_water"} and tgt in {"building", "road"}:
        rel = "suspected_inundation"
    elif raw_relation == "covers" and src == "water_body" and tgt in {"building", "road"}:
        rel = "visually_associated_with"
    relation_basis = "metadata" if (provenance or "").lower() == "metadata" else "mllm_text"
    return RelationEvidence(
        source_concept=src,
        relation=rel,
        target_concept=tgt,
        confidence=confidence,
        provenance=provenance,
        status=status,
        evidence_level="semantic",
        spatial_verified=False,
        relation_basis=relation_basis,
        geometry_level="none",
    )


def dedupe_relations(relations: list[RelationEvidence]) -> list[RelationEvidence]:
    out: list[RelationEvidence] = []
    seen: set[tuple[str, str, str, str]] = set()
    for rel in relations:
        key = (rel.source_concept, rel.relation, rel.target_concept, rel.status)
        if key in seen:
            continue
        seen.add(key)
        out.append(rel)
    return out


def parse_relations_from_metadata(metadata: dict[str, Any]) -> list[RelationEvidence]:
    raw = metadata.get("spatial_relations") or metadata.get("relation_evidence")
    if not isinstance(raw, list):
        return []
    parsed: list[RelationEvidence] = []
    for item in raw:
        if isinstance(item, dict):
            src = item.get("source_concept") or item.get("source_atom") or item.get("subject") or item.get("head")
            tgt = item.get("target_concept") or item.get("target_atom") or item.get("object") or item.get("tail")
            rel = item.get("relation") or item.get("predicate")
            confidence_value = item.get("confidence")
            conf = float(confidence_value) if isinstance(confidence_value, (int, float)) else None
            status = normalize_token(item.get("status")) or "present"
            normalized = canonicalize_relation(src, rel, tgt, confidence=conf, provenance="metadata", status=status)
            if normalized is not None:
                normalized.relation_basis = "metadata"
                parsed.append(normalized)
        elif isinstance(item, str):
            m = re.match(r"^\s*([^\s,]+)\s+([^\s,]+)\s+([^\s,]+)\s*$", item)
            if not m:
                continue
            normalized = canonicalize_relation(m.group(1), m.group(2), m.group(3), provenance="metadata")
            if normalized is not None:
                parsed.append(normalized)
    return dedupe_relations(parsed)


def parse_relation_constraints_from_query_text(query_text: str) -> list[RelationEvidence]:
    """Extract a small set of high-value relation hints from natural language.

    The hints are deliberately conservative: flood/inundation intent is mapped to
    `flood_water -> suspected_inundation -> building`, while generic water near
    buildings remains a weak visual association.
    """
    text = str(query_text or "").lower()
    out: list[RelationEvidence] = []
    building_pattern = r"(建筑|建筑物|房屋|楼房|屋顶|building|house|residence|structure)"
    road_pattern = r"(道路|路面|公路|街道|road|street|highway)"
    flood_pattern = r"(内涝|洪水|洪涝|积水|水淹|淹没|flood|inundat|ponding|stormwater)"
    water_pattern = r"(水体|水面|地表水|普通水体|water|waterbody|surface_water)"

    if re.search(flood_pattern, text) and re.search(building_pattern, text):
        out.append(RelationEvidence("flood_water", "suspected_inundation", "building", confidence=0.8, provenance="query_hint"))
    if re.search(flood_pattern, text) and re.search(road_pattern, text):
        out.append(RelationEvidence("flood_water", "suspected_inundation", "road", confidence=0.72, provenance="query_hint"))
    if not out and re.search(water_pattern, text) and re.search(building_pattern, text):
        out.append(RelationEvidence("water_body", "visually_associated_with", "building", confidence=0.65, provenance="query_hint"))
    return dedupe_relations(out)
