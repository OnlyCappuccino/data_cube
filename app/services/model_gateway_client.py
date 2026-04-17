from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from app.domain import TaskSpec
from app.services.stub_models import (
    clip_embed_image,
    clip_embed_text,
    decompose_task_heuristic,
    extract_atomic_semantics_heuristic,
)


class RetryableModelError(RuntimeError):
    pass


class ModelGateway(Protocol):
    def decompose_task(self, text: str) -> TaskSpec: ...

    def extract_atomic_semantics(self, image_uri: str, metadata: dict[str, Any]) -> list[str]: ...

    def embed_image(self, image_uri: str) -> list[float]: ...

    def embed_text(self, text: str) -> list[float]: ...


@dataclass
class HttpModelGatewayClient:
    base_url: str
    timeout_seconds: float = 300.0

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url.rstrip('/')}{path}"
        try:
            resp = httpx.post(url, json=payload, timeout=self.timeout_seconds)
        except httpx.HTTPError as exc:
            raise RetryableModelError(f"Model gateway request failed: {exc}") from exc
        if resp.status_code >= 500:
            raise RetryableModelError(f"Model gateway temporary error: {resp.status_code}")
        if resp.status_code >= 400:
            raise RuntimeError(f"Model gateway request rejected: {resp.status_code} {resp.text}")
        return resp.json()

    def decompose_task(self, text: str) -> TaskSpec:
        payload = self._post("/internal/decompose_task", {"text": text})
        return TaskSpec(
            required_atoms=payload.get("required_atoms", []),
            excluded_atoms=payload.get("excluded_atoms", []),
            reasoning=payload.get("reasoning", {}),
        )

    def extract_atomic_semantics(self, image_uri: str, metadata: dict[str, Any]) -> list[str]:
        payload = self._post(
            "/internal/extract_atomic_semantics",
            {"image_uri": image_uri, "metadata": metadata},
        )
        atoms = payload.get("atoms", [])
        if not isinstance(atoms, list):
            raise RuntimeError("Model gateway returned invalid atom list.")
        return [str(atom) for atom in atoms]

    def embed_image(self, image_uri: str) -> list[float]:
        payload = self._post("/internal/embed_image", {"image_uri": image_uri})
        vector = payload.get("embedding", [])
        if not isinstance(vector, list):
            raise RuntimeError("Model gateway returned invalid image embedding.")
        return [float(x) for x in vector]

    def embed_text(self, text: str) -> list[float]:
        payload = self._post("/internal/embed_text", {"text": text})
        vector = payload.get("embedding", [])
        if not isinstance(vector, list):
            raise RuntimeError("Model gateway returned invalid text embedding.")
        return [float(x) for x in vector]


class LocalModelGatewayClient:
    def decompose_task(self, text: str) -> TaskSpec:
        return decompose_task_heuristic(text)

    def extract_atomic_semantics(self, image_uri: str, metadata: dict[str, Any]) -> list[str]:
        return extract_atomic_semantics_heuristic(image_uri, metadata)

    def embed_image(self, image_uri: str) -> list[float]:
        return clip_embed_image(image_uri)

    def embed_text(self, text: str) -> list[float]:
        return clip_embed_text(text)
