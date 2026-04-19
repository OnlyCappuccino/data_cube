from __future__ import annotations

import re
from typing import Any

from app.domain import AtomRelation

CONTROLLED_ATOMS: set[str] = {
    "water_body",
    "building",
    "road",
    "vegetation",
    "forest",
    "farmland",
    "wetland",
    "cloud",
    "shadow",
    "bare_soil",
    "snow_ice",
    "urban_area",
    "river",
    "lake",
    "reservoir",
}

CONTROLLED_RELATIONS: set[str] = {
    "inundates",
    "adjacent_to",
    "overlaps",
    "inside",
    "contains",
    "near",
}

ATOM_ALIAS_MAP: dict[str, str] = {
    "water": "water_body",
    "flood": "water_body",
    "flooded": "water_body",
    "inundation": "water_body",
    "water_b": "water_body",
    "waterbody": "water_body",
    "river": "river",
    "lake": "lake",
    "reservoir": "reservoir",
    "building": "building",
    "built_up": "urban_area",
    "urban": "urban_area",
    "urban_area": "urban_area",
    "road": "road",
    "street": "road",
    "vegetation": "vegetation",
    "forest": "forest",
    "crop": "farmland",
    "farmland": "farmland",
    "wetland": "wetland",
    "cloud": "cloud",
    "clouds": "cloud",
    "shadow": "shadow",
    "snow": "snow_ice",
    "ice": "snow_ice",
    "soil": "bare_soil",
}

# Tokens that are usually product/file identifiers rather than semantic atoms.
NON_SEMANTIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^s\d[a-z]?$", re.IGNORECASE),            # s2a / s2b
    re.compile(r"^msil\d[a-z]?$", re.IGNORECASE),         # msil2a
    re.compile(r"^t\d{2}[a-z]{3}$", re.IGNORECASE),       # t50tmk
    re.compile(r"^r\d{3}$", re.IGNORECASE),               # r075
    re.compile(r"^b\d{1,2}$", re.IGNORECASE),             # b02/b08
    re.compile(r"^\d{6,}$"),                              # long numeric ids
)

RELATION_ALIAS_MAP: dict[str, str] = {
    "inundates": "inundates",
    "floods": "inundates",
    "flooded": "inundates",
    "covers": "inundates",
    "submerges": "inundates",
    "adjacent_to": "adjacent_to",
    "next_to": "adjacent_to",
    "touches": "adjacent_to",
    "overlaps": "overlaps",
    "inside": "inside",
    "within": "inside",
    "contains": "contains",
    "near": "near",
}

REVERSE_RELATION_MAP: dict[str, str] = {
    "inundated_by": "inundates",
    "covered_by": "inundates",
    "inside_of": "contains",
}

RELATION_HINT_PATTERNS: tuple[tuple[re.Pattern[str], tuple[str, str, str]], ...] = (
    (
        re.compile(r"(水体|积水|洪水|flood|inundat).*(建筑|building)", re.IGNORECASE),
        ("water_body", "inundates", "building"),
    ),
    (
        re.compile(r"(水体|积水|洪水|flood|inundat).*(道路|路面|road|street)", re.IGNORECASE),
        ("water_body", "inundates", "road"),
    ),
    (
        re.compile(r"(云|云层|cloud).*(阴影|shadow)", re.IGNORECASE),
        ("cloud", "adjacent_to", "shadow"),
    ),
)


def normalize_token(text: Any) -> str:
    token = str(text or "").strip().lower()
    token = re.sub(r"[^a-z0-9_\u4e00-\u9fff]+", "_", token)
    token = re.sub(r"_+", "_", token).strip("_")
    return token


def canonicalize_atom(raw: Any) -> str | None:
    token = normalize_token(raw)
    if not token:
        return None
    if token in CONTROLLED_ATOMS:
        return token
    if token in ATOM_ALIAS_MAP:
        return ATOM_ALIAS_MAP[token]
    for alias, canonical in ATOM_ALIAS_MAP.items():
        if alias and alias in token:
            return canonical
    # Hybrid mode: keep out-of-vocabulary semantic-like atoms instead of dropping.
    if _is_open_vocab_atom(token):
        return token
    return None


def _is_open_vocab_atom(token: str) -> bool:
    if len(token) < 2 or len(token) > 64:
        return False
    if token.isdigit():
        return False
    # At least one latin letter or Chinese character.
    if not re.search(r"[a-z\u4e00-\u9fff]", token, flags=re.IGNORECASE):
        return False
    for pattern in NON_SEMANTIC_PATTERNS:
        if pattern.match(token):
            return False
    return True


def canonicalize_atoms(raw_atoms: list[str]) -> tuple[list[str], list[str]]:
    canonical: list[str] = []
    dropped: list[str] = []
    seen: set[str] = set()
    for raw in raw_atoms:
        item = canonicalize_atom(raw)
        if item is None:
            dropped.append(str(raw))
            continue
        if item in seen:
            continue
        seen.add(item)
        canonical.append(item)
    return canonical, dropped


def _canonicalize_relation_token(raw: Any) -> tuple[str | None, bool]:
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
        return "inundates", False
    return None, False


def canonicalize_relation(
    source_atom: Any,
    relation: Any,
    target_atom: Any,
    confidence: float | None = None,
    provenance: str | None = None,
) -> AtomRelation | None:
    src = canonicalize_atom(source_atom)
    tgt = canonicalize_atom(target_atom)
    rel, reverse = _canonicalize_relation_token(relation)
    if src is None or tgt is None or rel is None:
        return None
    if reverse:
        src, tgt = tgt, src
    if src == tgt and rel == "inundates":
        return None
    return AtomRelation(
        source_atom=src,
        relation=rel,
        target_atom=tgt,
        confidence=confidence,
        provenance=provenance,
    )


def dedupe_relations(relations: list[AtomRelation]) -> list[AtomRelation]:
    out: list[AtomRelation] = []
    seen: set[tuple[str, str, str]] = set()
    for rel in relations:
        key = (rel.source_atom, rel.relation, rel.target_atom)
        if key in seen:
            continue
        seen.add(key)
        out.append(rel)
    return out


def parse_relations_from_metadata(metadata: dict[str, Any]) -> list[AtomRelation]:
    raw = metadata.get("spatial_relations") or metadata.get("atom_relations")
    if not isinstance(raw, list):
        return []
    parsed: list[AtomRelation] = []
    for item in raw:
        if isinstance(item, dict):
            src = item.get("source_atom") or item.get("subject") or item.get("head")
            tgt = item.get("target_atom") or item.get("object") or item.get("tail")
            rel = item.get("relation") or item.get("predicate")
            confidence_value = item.get("confidence")
            conf = None
            if isinstance(confidence_value, (int, float)):
                conf = float(confidence_value)
            normalized = canonicalize_relation(src, rel, tgt, confidence=conf, provenance="metadata")
            if normalized is not None:
                parsed.append(normalized)
        elif isinstance(item, str):
            m = re.match(r"^\s*([^\s,]+)\s+([^\s,]+)\s+([^\s,]+)\s*$", item)
            if not m:
                continue
            normalized = canonicalize_relation(
                source_atom=m.group(1),
                relation=m.group(2),
                target_atom=m.group(3),
                provenance="metadata",
            )
            if normalized is not None:
                parsed.append(normalized)
    return dedupe_relations(parsed)


def infer_relations_from_atoms(atoms: list[str], query_hint: str | None = None) -> list[AtomRelation]:
    atom_set = set(atoms)
    inferred: list[AtomRelation] = []
    if "water_body" in atom_set and "building" in atom_set:
        inferred.append(
            AtomRelation(
                source_atom="water_body",
                relation="inundates",
                target_atom="building",
                confidence=0.55,
                provenance="heuristic_cooccur",
            )
        )
    if "water_body" in atom_set and "road" in atom_set:
        inferred.append(
            AtomRelation(
                source_atom="water_body",
                relation="inundates",
                target_atom="road",
                confidence=0.5,
                provenance="heuristic_cooccur",
            )
        )
    if query_hint:
        for pattern, (src, rel, tgt) in RELATION_HINT_PATTERNS:
            if pattern.search(query_hint):
                inferred.append(
                    AtomRelation(
                        source_atom=src,
                        relation=rel,
                        target_atom=tgt,
                        confidence=0.8,
                        provenance="query_hint",
                    )
                )
    return dedupe_relations(inferred)


def parse_relation_constraints_from_query_text(query_text: str) -> list[AtomRelation]:
    constraints: list[AtomRelation] = []
    for pattern, (src, rel, tgt) in RELATION_HINT_PATTERNS:
        if pattern.search(query_text):
            constraints.append(
                AtomRelation(
                    source_atom=src,
                    relation=rel,
                    target_atom=tgt,
                    confidence=None,
                    provenance="query_text",
                )
            )
    return dedupe_relations(constraints)
