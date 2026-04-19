from __future__ import annotations

import hashlib
import math
import random
import re
from typing import Any

from app.domain import AtomRelation, TaskSpec
from app.services.semantic_graph import (
    canonicalize_atoms,
    canonicalize_relation,
    dedupe_relations,
    infer_relations_from_atoms,
    parse_relation_constraints_from_query_text,
    parse_relations_from_metadata,
)

KEYWORD_TO_ATOM: dict[str, str] = {
    "water": "water_body",
    "flood": "water_body",
    "inundat": "water_body",
    "river": "river",
    "lake": "lake",
    "reservoir": "reservoir",
    "building": "building",
    "road": "road",
    "street": "road",
    "forest": "forest",
    "vegetation": "vegetation",
    "crop": "farmland",
    "farmland": "farmland",
    "wetland": "wetland",
    "cloud": "cloud",
    "shadow": "shadow",
    "urban": "urban_area",
    "soil": "bare_soil",
    "snow": "snow_ice",
    "ice": "snow_ice",
    "水": "water_body",
    "积水": "water_body",
    "洪水": "water_body",
    "内涝": "water_body",
    "淹没": "water_body",
    "建筑": "building",
    "道路": "road",
    "路": "road",
    "植被": "vegetation",
    "森林": "forest",
    "农田": "farmland",
    "云": "cloud",
    "阴影": "shadow",
    "城": "urban_area",
}

NEGATION_HINTS = ("exclude", "without", "remove", "去除", "排除", "不要", "不含", "剔除")


def _normalize(text: str) -> str:
    return text.strip().lower()


def _deterministic_vector(seed_text: str, dim: int = 512) -> list[float]:
    digest = hashlib.sha256(seed_text.encode("utf-8")).hexdigest()
    seed = int(digest[:16], 16)
    rng = random.Random(seed)
    values = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


def _extract_atoms_from_text(text: str) -> list[str]:
    raw = _normalize(text)
    found: list[str] = []
    for keyword, atom in KEYWORD_TO_ATOM.items():
        if keyword in raw:
            found.append(atom)
    atoms, _ = canonicalize_atoms(found)
    return atoms


def _extract_excluded_atoms_from_text(text: str) -> list[str]:
    raw = _normalize(text)
    excluded: list[str] = []
    for keyword, atom in KEYWORD_TO_ATOM.items():
        if keyword not in raw:
            continue
        token_pattern = re.escape(keyword)
        if any(
            re.search(rf"{re.escape(neg)}.{{0,4}}{token_pattern}", raw, flags=re.IGNORECASE)
            for neg in NEGATION_HINTS
        ):
            excluded.append(atom)
    canonical, _ = canonicalize_atoms(excluded)
    return canonical


def decompose_task_heuristic(text: str) -> TaskSpec:
    required_atoms = _extract_atoms_from_text(text)
    excluded_atoms = _extract_excluded_atoms_from_text(text)
    required_relations = parse_relation_constraints_from_query_text(text)
    reasoning = {
        "checkpoint": "mm-text-checkpoint-a",
        "strategy": "heuristic-decomposition-controlled-vocab",
        "raw_query": text,
    }
    return TaskSpec(
        required_atoms=sorted(set(required_atoms) - set(excluded_atoms)),
        excluded_atoms=sorted(set(excluded_atoms)),
        required_relations=required_relations,
        excluded_relations=[],
        reasoning=reasoning,
    )


def extract_atomic_semantics_heuristic(
    image_uri: str,
    metadata: dict[str, Any] | None,
) -> list[str]:
    metadata = metadata or {}
    raw_atoms: list[str] = []
    explicit_atoms = metadata.get("atoms")
    if isinstance(explicit_atoms, list):
        raw_atoms.extend(str(item) for item in explicit_atoms if isinstance(item, str))
    raw_atoms.extend(_extract_atoms_from_text(image_uri))
    atoms, _ = canonicalize_atoms(raw_atoms)
    return sorted(atoms)


def extract_atom_relations_heuristic(
    image_uri: str,
    metadata: dict[str, Any] | None,
    atoms: list[str],
) -> list[AtomRelation]:
    del image_uri
    metadata = metadata or {}
    from_metadata = parse_relations_from_metadata(metadata)
    inferred = infer_relations_from_atoms(atoms, query_hint=str(metadata.get("relation_hint") or ""))
    merged = dedupe_relations(from_metadata + inferred)
    normalized: list[AtomRelation] = []
    for rel in merged:
        canonical = canonicalize_relation(
            rel.source_atom,
            rel.relation,
            rel.target_atom,
            confidence=rel.confidence,
            provenance=rel.provenance or "heuristic",
        )
        if canonical is not None:
            normalized.append(canonical)
    return dedupe_relations(normalized)


def clip_embed_text(text: str) -> list[float]:
    return _deterministic_vector(f"clip:text:{text}")


def clip_embed_image(image_uri: str) -> list[float]:
    return _deterministic_vector(f"clip:image:{image_uri}")
