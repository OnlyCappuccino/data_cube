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
}

REVERSE_RELATION_MAP: dict[str, str] = {
    "inundated_by": "suspected_inundation",
    "inside_of": "contextually_related_to",
}

FLOOD_HINT_PATTERN = re.compile(
    r"(积水|洪水|内涝|淹没|flood|inundat)",
    re.IGNORECASE,
)
WATER_HINT_PATTERN = re.compile(
    r"(水体|水面|water_body|surface_water|waterbody|\bwater\b)",
    re.IGNORECASE,
)
BUILDING_HINT_PATTERN = re.compile(
    r"(建筑|楼房|房屋|building|residence|residences)",
    re.IGNORECASE,
)
ROAD_HINT_PATTERN = re.compile(
    r"(道路|路面|公路|road|street|highway)",
    re.IGNORECASE,
)
CLOUD_SHADOW_HINT_PATTERN = re.compile(
    r"(云|云层|cloud).*(阴影|shadow)",
    re.IGNORECASE,
)


def normalize_token(text: Any) -> str:
    token = str(text or "").strip().lower()
    token = re.sub(r"[^a-z0-9_\u4e00-\u9fff]+", "_", token)
    token = re.sub(r"_+", "_", token).strip("_")
    return token


def has_flood_intent(query_text: str) -> bool:
    return FLOOD_HINT_PATTERN.search(query_text or "") is not None


def normalize_required_concepts_for_query_intent(
    query_text: str,
    required_concepts: list[str],
    excluded_concepts: list[str] | None = None,
) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in required_concepts:
        token = normalize_token(item)
        if not token or token in seen:
            continue
        seen.add(token)
        cleaned.append(token)

    if not has_flood_intent(query_text):
        return cleaned

    excluded: set[str] = set()
    if excluded_concepts:
        excluded = {
            normalize_token(item)
            for item in excluded_concepts
            if normalize_token(item)
        }

    adjusted = [item for item in cleaned if item != "water_body"]
    if "flood_water" not in adjusted and "flood_water" not in excluded:
        adjusted.append("flood_water")
    return adjusted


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
    if "inund" in token or "flood" in token or "淹" in token or "洪" in token:
        return "suspected_inundation", False
    if "shadow" in token or "cloud" in token or "阴影" in token or "云" in token:
        return "possible_confusion_with", False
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
    relation_token = normalize_token(relation)
    if relation_token == "covers":
        rel = "suspected_inundation" if src in {"water_body", "flood_water"} else "contextually_related_to"
        reverse = False
    elif relation_token == "covered_by":
        rel = "suspected_inundation" if tgt in {"water_body", "flood_water"} else "contextually_related_to"
        reverse = True
    else:
        rel, reverse = canonicalize_relation_token(relation)
    if not src or not tgt or rel is None:
        return None
    if reverse:
        src, tgt = tgt, src
    if src == tgt and rel == "suspected_inundation":
        return None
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
        key = (
            rel.source_concept,
            rel.relation,
            rel.target_concept,
            rel.status,
        )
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
            normalized = canonicalize_relation(
                src,
                rel,
                tgt,
                confidence=conf,
                provenance="metadata",
                status=status,
            )
            if normalized is not None:
                normalized.relation_basis = "metadata"
                parsed.append(normalized)
        elif isinstance(item, str):
            m = re.match(r"^\s*([^\s,]+)\s+([^\s,]+)\s+([^\s,]+)\s*$", item)
            if not m:
                continue
            normalized = canonicalize_relation(
                source_concept=m.group(1),
                relation=m.group(2),
                target_concept=m.group(3),
                provenance="metadata",
            )
            if normalized is not None:
                parsed.append(normalized)
    return dedupe_relations(parsed)


def parse_relation_constraints_from_query_text(query_text: str) -> list[RelationEvidence]:
    constraints: list[RelationEvidence] = []

    has_flood = FLOOD_HINT_PATTERN.search(query_text) is not None
    has_water = WATER_HINT_PATTERN.search(query_text) is not None
    has_building = BUILDING_HINT_PATTERN.search(query_text) is not None
    has_road = ROAD_HINT_PATTERN.search(query_text) is not None

    # Flood/inundation intent has higher priority and maps to flood_water.
    if has_flood and has_building:
        rel_obj = canonicalize_relation(
            source_concept="flood_water",
            relation="suspected_inundation",
            target_concept="building",
            confidence=None,
            provenance="query_text",
            status="uncertain",
        )
        if rel_obj is not None:
            constraints.append(rel_obj)
    if has_flood and has_road:
        rel_obj = canonicalize_relation(
            source_concept="flood_water",
            relation="suspected_inundation",
            target_concept="road",
            confidence=None,
            provenance="query_text",
            status="uncertain",
        )
        if rel_obj is not None:
            constraints.append(rel_obj)

    # Only use generic water hints when no flood intent is present.
    if not has_flood and has_water and has_building:
        rel_obj = canonicalize_relation(
            source_concept="water_body",
            relation="visually_associated_with",
            target_concept="building",
            confidence=None,
            provenance="query_text",
            status="uncertain",
        )
        if rel_obj is not None:
            constraints.append(rel_obj)
    if not has_flood and has_water and has_road:
        rel_obj = canonicalize_relation(
            source_concept="water_body",
            relation="cooccurs_with",
            target_concept="road",
            confidence=None,
            provenance="query_text",
            status="uncertain",
        )
        if rel_obj is not None:
            constraints.append(rel_obj)

    if CLOUD_SHADOW_HINT_PATTERN.search(query_text):
        rel_obj = canonicalize_relation(
            source_concept="cloud",
            relation="possible_confusion_with",
            target_concept="shadow",
            confidence=None,
            provenance="query_text",
            status="uncertain",
        )
        if rel_obj is not None:
            constraints.append(rel_obj)
    return dedupe_relations(constraints)
