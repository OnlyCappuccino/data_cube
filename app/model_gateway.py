from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.services.model_gateway_real import GatewayRuntimeSettings, RealModelGatewayBackend
from app.services.stub_models import (
    clip_embed_image,
    clip_embed_text,
    decompose_task_heuristic,
    extract_open_semantic_terms_heuristic,
    extract_semantic_evidence_heuristic,
)

app = FastAPI(title="Model Gateway", version="0.2.0")
logger = logging.getLogger("uvicorn.error")


class DecomposeRequest(BaseModel):
    text: str = Field(..., min_length=1)


class EvidenceExtractRequest(BaseModel):
    image_uri: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    candidate_concepts: list[str] = Field(default_factory=list)


class OpenSemanticTermsRequest(BaseModel):
    image_uri: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    max_terms: int = Field(default=12, ge=1, le=50)


class EmbedTextRequest(BaseModel):
    text: str


class EmbedImageRequest(BaseModel):
    image_uri: str


gateway_settings = GatewayRuntimeSettings()
real_backend = RealModelGatewayBackend(gateway_settings)


@app.on_event("startup")
def startup_prewarm() -> None:
    logger.info(
        "model gateway startup: backend=%s clip_backend=%s mm_vision_base_url=%s mm_vision_model=%s",
        gateway_settings.model_gateway_backend,
        gateway_settings.clip_backend,
        gateway_settings.mm_vision_base_url,
        gateway_settings.mm_vision_model,
    )
    if gateway_settings.model_gateway_backend.lower() != "real_local":
        return
    if gateway_settings.clip_backend.lower() != "remoteclip_local":
        return
    if not gateway_settings.clip_prewarm_on_startup:
        return
    try:
        real_backend.prewarm_clip()
    except Exception as exc:
        real_backend.set_clip_prewarm_error(str(exc))
        logger.exception("CLIP prewarm failed; service will continue without ready CLIP runtime")


@app.get("/healthz")
def healthz() -> dict[str, str]:
    payload: dict[str, str] = {
        "status": "ok",
        "backend": gateway_settings.model_gateway_backend,
    }
    if gateway_settings.model_gateway_backend.lower() == "real_local":
        payload["clip_backend"] = gateway_settings.clip_backend
        payload["clip_status"] = real_backend.clip_status()
        payload["clip_prewarm_on_startup"] = str(gateway_settings.clip_prewarm_on_startup).lower()
        clip_error = real_backend.clip_error()
        if clip_error:
            payload["clip_error"] = clip_error
    return payload


@app.post("/internal/decompose_task")
def decompose_task(req: DecomposeRequest) -> dict[str, Any]:
    if gateway_settings.model_gateway_backend.lower() == "real_local":
        try:
            return real_backend.decompose_task(req.text)
        except Exception as exc:
            logger.exception("MM-Text backend failed text_len=%s", len(req.text))
            raise HTTPException(status_code=502, detail=f"MM-Text backend failed: {exc}") from exc
    spec = decompose_task_heuristic(req.text)
    return {
        "required_concepts": spec.required_concepts,
        "excluded_concepts": spec.excluded_concepts,
        "required_relations": [
            {
                "source_concept": rel.source_concept,
                "relation": rel.relation,
                "target_concept": rel.target_concept,
                "confidence": rel.confidence,
                "provenance": rel.provenance,
                "status": rel.status,
            }
            for rel in spec.required_relations
        ],
        "excluded_relations": [
            {
                "source_concept": rel.source_concept,
                "relation": rel.relation,
                "target_concept": rel.target_concept,
                "confidence": rel.confidence,
                "provenance": rel.provenance,
                "status": rel.status,
            }
            for rel in spec.excluded_relations
        ],
        "unresolved_terms": spec.unresolved_terms,
        "reasoning": spec.reasoning,
    }


@app.post("/internal/extract_semantic_evidence")
def extract_semantic_evidence(req: EvidenceExtractRequest) -> dict[str, Any]:
    if gateway_settings.model_gateway_backend.lower() == "real_local":
        try:
            return real_backend.extract_semantic_evidence(req.image_uri, req.metadata, req.candidate_concepts)
        except Exception as exc:
            logger.exception(
                "MM-Vision backend failed image_uri=%s candidate_count=%s",
                req.image_uri,
                len(req.candidate_concepts),
            )
            raise HTTPException(status_code=502, detail=f"MM-Vision backend failed: {exc}") from exc
    evidence, relations, unresolved = extract_semantic_evidence_heuristic(
        image_uri=req.image_uri,
        metadata=req.metadata,
        candidate_concepts=req.candidate_concepts,
    )
    return {
        "semantic_evidence": [
            {
                "evidence_id": ev.evidence_id,
                "concept": ev.concept,
                "status": ev.status,
                "confidence": ev.confidence,
                "raw_label": ev.raw_label,
                "evidence_text": ev.evidence_text,
                "location_region": ev.location_region,
                "evidence_scope": ev.evidence_scope,
                "geometry_level": ev.geometry_level,
                "spatial_verified": ev.spatial_verified,
                "patch_bbox": ev.patch_bbox,
                "model_version": ev.model_version,
                "source": ev.source,
                "clip_score": ev.clip_score,
                "mllm_score": ev.mllm_score,
                "mllm_raw_status": ev.mllm_raw_status,
                "mllm_raw_confidence": ev.mllm_raw_confidence,
                "mllm_presence_score": ev.mllm_presence_score,
                "evidence_type": ev.evidence_type,
                "fused_confidence": ev.fused_confidence,
            }
            for ev in evidence
        ],
        "relation_evidence": [
            {
                "source_concept": rel.source_concept,
                "relation": rel.relation,
                "target_concept": rel.target_concept,
                "confidence": rel.confidence,
                "provenance": rel.provenance,
                "status": rel.status,
                "evidence_level": rel.evidence_level,
                "spatial_verified": rel.spatial_verified,
                "relation_basis": rel.relation_basis,
                "geometry_level": rel.geometry_level,
            }
            for rel in relations
        ],
        "unresolved_terms": unresolved,
        "reasoning": {
            "checkpoint": "mm-vision-checkpoint-b",
            "strategy": "heuristic-evidence-extraction",
        },
    }


@app.post("/internal/extract_open_semantic_terms")
def extract_open_semantic_terms(req: OpenSemanticTermsRequest) -> dict[str, Any]:
    if gateway_settings.model_gateway_backend.lower() == "real_local":
        try:
            return real_backend.extract_open_semantic_terms(req.image_uri, req.metadata, req.max_terms)
        except Exception as exc:
            logger.exception("MM-Vision open terms backend failed image_uri=%s", req.image_uri)
            raise HTTPException(status_code=502, detail=f"MM-Vision open terms backend failed: {exc}") from exc
    terms = extract_open_semantic_terms_heuristic(
        image_uri=req.image_uri,
        metadata=req.metadata,
        max_terms=req.max_terms,
    )
    return {
        "terms": terms,
        "reasoning": {
            "checkpoint": "mm-vision-checkpoint-b",
            "strategy": "heuristic-open-vocabulary-terms",
        },
    }


@app.post("/internal/embed_text")
def embed_text(req: EmbedTextRequest) -> dict[str, Any]:
    if gateway_settings.model_gateway_backend.lower() == "real_local":
        try:
            return real_backend.embed_text(req.text)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"CLIP text backend failed: {exc}") from exc
    return {"embedding": clip_embed_text(req.text), "model": "clip-text"}


@app.post("/internal/embed_image")
def embed_image(req: EmbedImageRequest) -> dict[str, Any]:
    if gateway_settings.model_gateway_backend.lower() == "real_local":
        try:
            return real_backend.embed_image(req.image_uri)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"CLIP image backend failed: {exc}") from exc
    return {"embedding": clip_embed_image(req.image_uri), "model": "clip-image"}
