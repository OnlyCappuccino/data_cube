from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.services.model_gateway_real import GatewayRuntimeSettings, RealModelGatewayBackend
from app.services.stub_models import (
    clip_embed_image,
    clip_embed_text,
    extract_atom_relations_heuristic,
    decompose_task_heuristic,
    extract_atomic_semantics_heuristic,
)

app = FastAPI(title="Model Gateway", version="0.1.0")
logger = logging.getLogger("uvicorn.error")


class DecomposeRequest(BaseModel):
    text: str = Field(..., min_length=1)


class ExtractRequest(BaseModel):
    image_uri: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class EmbedTextRequest(BaseModel):
    text: str


class EmbedImageRequest(BaseModel):
    image_uri: str


class ExtractRelationsRequest(BaseModel):
    image_uri: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    atoms: list[str] = Field(default_factory=list)


gateway_settings = GatewayRuntimeSettings()
real_backend = RealModelGatewayBackend(gateway_settings)


@app.on_event("startup")
def startup_prewarm() -> None:
    if gateway_settings.model_gateway_backend.lower() != "real_local":
        return
    if gateway_settings.clip_backend.lower() != "remoteclip_local":
        return
    if not gateway_settings.clip_prewarm_on_startup:
        return
    try:
        real_backend.prewarm_clip()
    except Exception as exc:
        # Keep the service online and expose failure via /healthz for diagnosis.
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
            raise HTTPException(status_code=502, detail=f"MM-Text backend failed: {exc}") from exc
    spec = decompose_task_heuristic(req.text)
    return {
        "required_atoms": spec.required_atoms,
        "excluded_atoms": spec.excluded_atoms,
        "required_relations": [
            {
                "source_atom": rel.source_atom,
                "relation": rel.relation,
                "target_atom": rel.target_atom,
                "confidence": rel.confidence,
                "provenance": rel.provenance,
            }
            for rel in spec.required_relations
        ],
        "excluded_relations": [
            {
                "source_atom": rel.source_atom,
                "relation": rel.relation,
                "target_atom": rel.target_atom,
                "confidence": rel.confidence,
                "provenance": rel.provenance,
            }
            for rel in spec.excluded_relations
        ],
        "reasoning": spec.reasoning,
    }


@app.post("/internal/extract_atomic_semantics")
def extract_atomic_semantics(req: ExtractRequest) -> dict[str, Any]:
    if gateway_settings.model_gateway_backend.lower() == "real_local":
        try:
            return real_backend.extract_atomic_semantics(req.image_uri, req.metadata)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"MM-Vision backend failed: {exc}") from exc
    atoms = extract_atomic_semantics_heuristic(req.image_uri, req.metadata)
    return {
        "atoms": atoms,
        "reasoning": {
            "checkpoint": "mm-vision-checkpoint-b",
            "strategy": "heuristic-atom-extraction",
        },
    }


@app.post("/internal/extract_atom_relations")
def extract_atom_relations(req: ExtractRelationsRequest) -> dict[str, Any]:
    if gateway_settings.model_gateway_backend.lower() == "real_local":
        try:
            return real_backend.extract_atom_relations(req.image_uri, req.metadata, req.atoms)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"MM-Vision relation backend failed: {exc}") from exc
    relations = extract_atom_relations_heuristic(req.image_uri, req.metadata, req.atoms)
    return {
        "relations": [
            {
                "source_atom": rel.source_atom,
                "relation": rel.relation,
                "target_atom": rel.target_atom,
                "confidence": rel.confidence,
                "provenance": rel.provenance,
            }
            for rel in relations
        ],
        "reasoning": {
            "checkpoint": "mm-vision-checkpoint-b",
            "strategy": "heuristic-relation-extraction",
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
