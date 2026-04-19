from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class TaskRecord:
    task_id: str
    task_type: str
    status: str
    payload: dict[str, Any]
    result: dict[str, Any] | None
    error: str | None
    attempts: int
    max_attempts: int
    created_at: datetime
    updated_at: datetime


@dataclass
class TaskSpec:
    required_atoms: list[str] = field(default_factory=list)
    excluded_atoms: list[str] = field(default_factory=list)
    required_relations: list["AtomRelation"] = field(default_factory=list)
    excluded_relations: list["AtomRelation"] = field(default_factory=list)
    reasoning: dict[str, Any] = field(default_factory=dict)


@dataclass
class AtomRelation:
    source_atom: str
    relation: str
    target_atom: str
    confidence: float | None = None
    provenance: str | None = None


@dataclass
class PatchRecord:
    patch_id: str
    image_uri: str
    tensor_uri: str | None
    metadata: dict[str, Any]
    embedding: list[float]
    atoms: list[str]
    atom_embeddings: dict[str, list[float]] = field(default_factory=dict)
    atom_relations: list[AtomRelation] = field(default_factory=list)


@dataclass
class CandidatePatch:
    patch_id: str
    image_uri: str
    tensor_uri: str | None
    metadata: dict[str, Any]
    embedding: list[float]
    atoms: list[str]
    atom_relations: list[AtomRelation] = field(default_factory=list)
    vector_score: float | None = None


@dataclass
class SemanticAtomMatch:
    atom_name: str
    score: float
