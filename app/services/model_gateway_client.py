from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from app.domain import AtomRelation, TaskSpec
from app.services.stub_models import (
    clip_embed_image,
    clip_embed_text,
    decompose_task_heuristic,
    extract_atom_relations_heuristic,
    extract_atomic_semantics_heuristic,
)


class RetryableModelError(RuntimeError):
    pass


class ModelGateway(Protocol):
    def decompose_task(self, text: str) -> TaskSpec: ...

    def extract_atomic_semantics(self, image_uri: str, metadata: dict[str, Any]) -> list[str]: ...

    def extract_atom_relations(
        self,
        image_uri: str,
        metadata: dict[str, Any],
        atoms: list[str],
    ) -> list[AtomRelation]: ...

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
        required_relations: list[AtomRelation] = []
        excluded_relations: list[AtomRelation] = []
        for item in payload.get("required_relations", []) or []:
            if not isinstance(item, dict):
                continue
            try:
                required_relations.append(
                    AtomRelation(
                        source_atom=str(item["source_atom"]),
                        relation=str(item["relation"]),
                        target_atom=str(item["target_atom"]),
                        confidence=float(item["confidence"]) if item.get("confidence") is not None else None,
                        provenance=str(item["provenance"]) if item.get("provenance") is not None else None,
                    )
                )
            except Exception:
                continue
        for item in payload.get("excluded_relations", []) or []:
            if not isinstance(item, dict):
                continue
            try:
                excluded_relations.append(
                    AtomRelation(
                        source_atom=str(item["source_atom"]),
                        relation=str(item["relation"]),
                        target_atom=str(item["target_atom"]),
                        confidence=float(item["confidence"]) if item.get("confidence") is not None else None,
                        provenance=str(item["provenance"]) if item.get("provenance") is not None else None,
                    )
                )
            except Exception:
                continue
        return TaskSpec(
            required_atoms=payload.get("required_atoms", []),
            excluded_atoms=payload.get("excluded_atoms", []),
            required_relations=required_relations,
            excluded_relations=excluded_relations,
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

    def extract_atom_relations(
        self,
        image_uri: str,
        metadata: dict[str, Any],
        atoms: list[str],
    ) -> list[AtomRelation]:
        payload = self._post(
            "/internal/extract_atom_relations",
            {"image_uri": image_uri, "metadata": metadata, "atoms": atoms},
        )
        relations = payload.get("relations", [])
        if not isinstance(relations, list):
            raise RuntimeError("Model gateway returned invalid relation list.")
        parsed: list[AtomRelation] = []
        for item in relations:
            if not isinstance(item, dict):
                continue
            source_atom = item.get("source_atom")
            relation = item.get("relation")
            target_atom = item.get("target_atom")
            if not isinstance(source_atom, str) or not isinstance(relation, str) or not isinstance(target_atom, str):
                continue
            confidence = item.get("confidence")
            parsed.append(
                AtomRelation(
                    source_atom=source_atom,
                    relation=relation,
                    target_atom=target_atom,
                    confidence=float(confidence) if isinstance(confidence, (int, float)) else None,
                    provenance=str(item["provenance"]) if item.get("provenance") is not None else None,
                )
            )
        return parsed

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

    def extract_atom_relations(
        self,
        image_uri: str,
        metadata: dict[str, Any],
        atoms: list[str],
    ) -> list[AtomRelation]:
        return extract_atom_relations_heuristic(image_uri, metadata, atoms)

    def embed_image(self, image_uri: str) -> list[float]:
        return clip_embed_image(image_uri)

    def embed_text(self, text: str) -> list[float]:
        return clip_embed_text(text)
