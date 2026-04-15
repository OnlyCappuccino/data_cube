from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.services.stub_models import (
    clip_embed_image,
    clip_embed_text,
    decompose_task_heuristic,
    extract_atomic_semantics_heuristic,
)

app = FastAPI(title="Model Gateway", version="0.1.0")


class DecomposeRequest(BaseModel):
    text: str = Field(..., min_length=1)


class ExtractRequest(BaseModel):
    image_uri: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class EmbedTextRequest(BaseModel):
    text: str


class EmbedImageRequest(BaseModel):
    image_uri: str


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/internal/decompose_task")
def decompose_task(req: DecomposeRequest) -> dict[str, Any]:
    spec = decompose_task_heuristic(req.text)
    return {
        "required_atoms": spec.required_atoms,
        "excluded_atoms": spec.excluded_atoms,
        "reasoning": spec.reasoning,
    }


@app.post("/internal/extract_atomic_semantics")
def extract_atomic_semantics(req: ExtractRequest) -> dict[str, Any]:
    atoms = extract_atomic_semantics_heuristic(req.image_uri, req.metadata)
    return {
        "atoms": atoms,
        "reasoning": {
            "checkpoint": "mm-vision-checkpoint-b",
            "strategy": "heuristic-atom-extraction",
        },
    }


@app.post("/internal/embed_text")
def embed_text(req: EmbedTextRequest) -> dict[str, Any]:
    return {"embedding": clip_embed_text(req.text), "model": "clip-text"}


@app.post("/internal/embed_image")
def embed_image(req: EmbedImageRequest) -> dict[str, Any]:
    return {"embedding": clip_embed_image(req.image_uri), "model": "clip-image"}

