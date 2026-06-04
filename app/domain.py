from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


class TaskCancelledError(RuntimeError):
    """Raised when a running async task was canceled by user request."""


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
    required_concepts: list[str] = field(default_factory=list)
    excluded_concepts: list[str] = field(default_factory=list)
    required_relations: list["RelationEvidence"] = field(default_factory=list)
    excluded_relations: list["RelationEvidence"] = field(default_factory=list)
    unresolved_terms: list[str] = field(default_factory=list)
    reasoning: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConceptRef:
    name: str
    concept_type: str | None = None
    negative: bool = False
    aliases: list[str] = field(default_factory=list)


@dataclass
class SemanticEvidence:
    evidence_id: str
    concept: str
    status: str
    confidence: float
    patch_id: str | None = None
    run_id: str | None = None
    prompt_version: str | None = None
    raw_label: str | None = None
    evidence_text: str | None = None
    location_region: str | None = None
    bbox: list[float] | None = None
    geometry_level: str | None = None
    evidence_scope: str = "patch"
    spatial_verified: bool = False
    patch_bbox: list[float] | None = None
    model_version: str | None = None
    source: str | None = None
    clip_score: float | None = None
    mllm_score: float | None = None
    metadata_score: float | None = None
    quality_score: float | None = None
    fused_confidence: float | None = None
    concept_type: str | None = None
    concept_negative: bool | None = None
    concept_embedding: list[float] | None = None
    evidence_type: str | None = None
    probe_score: float | None = None
    probe_model_version: str | None = None
    mllm_raw_status: str | None = None
    mllm_raw_confidence: float | None = None
    mllm_presence_score: float | None = None


@dataclass
class RelationEvidence:
    source_concept: str
    relation: str
    target_concept: str
    confidence: float | None = None
    provenance: str | None = None
    status: str = "present"
    relation_id: str | None = None
    patch_id: str | None = None
    source_evidence_id: str | None = None
    target_evidence_id: str | None = None
    source: str | None = None
    evidence_text: str | None = None
    run_id: str | None = None
    model_version: str | None = None
    evidence_level: str = "semantic"
    spatial_verified: bool = False
    relation_basis: str = "mllm_text"
    geometry_level: str = "none"


@dataclass
class UnresolvedAtom:
    term: str
    reason: str | None = None
    source: str | None = None


@dataclass
class PatchRecord:
    patch_id: str
    image_uri: str
    tensor_uri: str | None
    metadata: dict[str, Any]
    embedding: list[float]
    semantic_evidence: list[SemanticEvidence] = field(default_factory=list)
    relation_evidence: list[RelationEvidence] = field(default_factory=list)
    concept_embeddings: dict[str, list[float]] = field(default_factory=dict)
    unresolved_terms: list[str] = field(default_factory=list)


@dataclass
class CandidatePatch:
    patch_id: str
    image_uri: str
    tensor_uri: str | None
    metadata: dict[str, Any]
    embedding: list[float]
    semantic_evidence: list[SemanticEvidence] = field(default_factory=list)
    relation_evidence: list[RelationEvidence] = field(default_factory=list)
    vector_score: float | None = None


@dataclass
class SemanticConceptMatch:
    concept_name: str
    score: float
