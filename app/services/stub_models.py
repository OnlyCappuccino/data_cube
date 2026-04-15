from __future__ import annotations

import hashlib
import math
import random
from typing import Any

from app.domain import TaskSpec


CANONICAL_ATOMS = {
    "water": "water_body",
    "flood": "water_body",
    "洪涝": "water_body",
    "内涝": "water_body",
    "水": "water_body",
    "river": "water_body",
    "lake": "water_body",
    "building": "building",
    "建筑": "building",
    "楼": "building",
    "road": "road",
    "道路": "road",
    "vegetation": "vegetation",
    "植被": "vegetation",
    "cloud": "cloud",
    "云": "cloud",
    "shadow": "shadow",
    "阴影": "shadow",
}


def _normalize(text: str) -> str:
    return text.strip().lower()


def _deterministic_vector(seed_text: str, dim: int = 512) -> list[float]:
    digest = hashlib.sha256(seed_text.encode("utf-8")).hexdigest()
    seed = int(digest[:16], 16)
    rng = random.Random(seed)
    values = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


def decompose_task_heuristic(text: str) -> TaskSpec:
    raw = _normalize(text)
    required: set[str] = set()
    excluded: set[str] = set()

    for keyword, atom in CANONICAL_ATOMS.items():
        if keyword in raw:
            required.add(atom)

    exclusion_clues = ["非云", "无云", "去云", "排除云", "exclude cloud", "without cloud"]
    if any(clue in raw for clue in exclusion_clues) or (
        "云" in raw and any(marker in raw for marker in ["去除", "排除", "剔除", "不含"])
    ):
        required.discard("cloud")
        excluded.add("cloud")

    shadow_exclusion_clues = ["去除阴影", "排除阴影", "exclude shadow", "without shadow"]
    if any(clue in raw for clue in shadow_exclusion_clues) or (
        "阴影" in raw and any(marker in raw for marker in ["去除", "排除", "剔除", "不含"])
    ):
        required.discard("shadow")
        excluded.add("shadow")

    reasoning = {
        "checkpoint": "mm-text-checkpoint-a",
        "strategy": "heuristic-decomposition",
        "raw_query": text,
    }
    return TaskSpec(
        required_atoms=sorted(required),
        excluded_atoms=sorted(excluded),
        reasoning=reasoning,
    )


def extract_atomic_semantics_heuristic(
    image_uri: str,
    metadata: dict[str, Any] | None,
) -> list[str]:
    atoms: set[str] = set()
    normalized_uri = _normalize(image_uri)
    metadata = metadata or {}

    explicit_atoms = metadata.get("atoms")
    if isinstance(explicit_atoms, list):
        for item in explicit_atoms:
            if isinstance(item, str):
                key = _normalize(item)
                atoms.add(CANONICAL_ATOMS.get(key, key))

    for keyword, atom in CANONICAL_ATOMS.items():
        if keyword in normalized_uri:
            atoms.add(atom)

    if not atoms:
        atoms.add("unknown_scene")
    return sorted(atoms)


def clip_embed_text(text: str) -> list[float]:
    return _deterministic_vector(f"clip:text:{text}")


def clip_embed_image(image_uri: str) -> list[float]:
    return _deterministic_vector(f"clip:image:{image_uri}")
