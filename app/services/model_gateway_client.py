from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Protocol

import httpx

from app.domain import RelationEvidence, SemanticEvidence, TaskSpec
from app.services.semantic_graph import normalize_required_concepts_for_query_intent
from app.services.stub_models import (
    clip_embed_image,
    clip_embed_text,
    decompose_task_heuristic,
    extract_open_semantic_terms_heuristic,
    extract_semantic_evidence_heuristic,
)


class RetryableModelError(RuntimeError):
    pass


class ModelGateway(Protocol):
    def decompose_task(self, text: str) -> TaskSpec: ...

    def extract_semantic_evidence(
        self,
        image_uri: str,
        metadata: dict[str, Any],
        candidate_concepts: list[str],
    ) -> tuple[list[SemanticEvidence], list[RelationEvidence], list[str]]: ...

    def extract_open_semantic_terms(
        self,
        image_uri: str,
        metadata: dict[str, Any],
        max_terms: int,
    ) -> list[dict[str, Any]]: ...

    def embed_image(self, image_uri: str) -> list[float]: ...

    def embed_text(self, text: str) -> list[float]: ...


def _parse_semantic_evidence(payload: Any) -> list[SemanticEvidence]:
    if not isinstance(payload, list):
        return []
    out: list[SemanticEvidence] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        concept = str(item.get("concept") or "").strip()
        status = str(item.get("status") or "uncertain").strip().lower()
        confidence_raw = item.get("confidence", 0.5)
        try:
            confidence = float(confidence_raw)
        except Exception:
            confidence = 0.5
        evidence_id = str(item.get("evidence_id") or "").strip()
        if not evidence_id:
            continue
        out.append(
            SemanticEvidence(
                evidence_id=evidence_id,
                concept=concept,
                status=status,
                confidence=confidence,
                patch_id=str(item.get("patch_id")) if item.get("patch_id") is not None else None,
                run_id=str(item.get("run_id")) if item.get("run_id") is not None else None,
                prompt_version=str(item.get("prompt_version")) if item.get("prompt_version") is not None else None,
                raw_label=str(item.get("raw_label")) if item.get("raw_label") is not None else None,
                evidence_text=str(item.get("evidence_text")) if item.get("evidence_text") is not None else None,
                location_region=str(item.get("location_region")) if item.get("location_region") is not None else None,
                bbox=[float(x) for x in item.get("bbox")] if isinstance(item.get("bbox"), list) else None,
                geometry_level=str(item.get("geometry_level")) if item.get("geometry_level") is not None else None,
                evidence_scope=str(item.get("evidence_scope")) if item.get("evidence_scope") is not None else "patch",
                spatial_verified=bool(item.get("spatial_verified", False)),
                patch_bbox=[float(x) for x in item.get("patch_bbox")] if isinstance(item.get("patch_bbox"), list) else None,
                model_version=str(item.get("model_version")) if item.get("model_version") is not None else None,
                source=str(item.get("source")) if item.get("source") is not None else None,
                clip_score=float(item["clip_score"]) if isinstance(item.get("clip_score"), (int, float)) else None,
                mllm_score=float(item["mllm_score"]) if isinstance(item.get("mllm_score"), (int, float)) else None,
                metadata_score=(
                    float(item["metadata_score"]) if isinstance(item.get("metadata_score"), (int, float)) else None
                ),
                quality_score=(
                    float(item["quality_score"]) if isinstance(item.get("quality_score"), (int, float)) else None
                ),
                fused_confidence=(
                    float(item["fused_confidence"])
                    if isinstance(item.get("fused_confidence"), (int, float))
                    else None
                ),
                concept_type=str(item.get("concept_type")) if item.get("concept_type") is not None else None,
                concept_negative=bool(item.get("concept_negative")) if item.get("concept_negative") is not None else None,
                evidence_type=str(item.get("evidence_type")) if item.get("evidence_type") is not None else None,
                probe_score=float(item["probe_score"]) if isinstance(item.get("probe_score"), (int, float)) else None,
                probe_model_version=str(item.get("probe_model_version")) if item.get("probe_model_version") is not None else None,
                mllm_raw_status=str(item.get("mllm_raw_status")) if item.get("mllm_raw_status") is not None else None,
                mllm_raw_confidence=(
                    float(item["mllm_raw_confidence"])
                    if isinstance(item.get("mllm_raw_confidence"), (int, float))
                    else None
                ),
                mllm_presence_score=(
                    float(item["mllm_presence_score"])
                    if isinstance(item.get("mllm_presence_score"), (int, float))
                    else None
                ),
            )
        )
    return out


def _parse_relation_evidence(payload: Any) -> list[RelationEvidence]:
    if not isinstance(payload, list):
        return []
    out: list[RelationEvidence] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        src = item.get("source_concept")
        rel = item.get("relation")
        tgt = item.get("target_concept")
        if not isinstance(src, str) or not isinstance(rel, str) or not isinstance(tgt, str):
            continue
        confidence_raw = item.get("confidence")
        confidence = float(confidence_raw) if isinstance(confidence_raw, (int, float)) else None
        out.append(
            RelationEvidence(
                source_concept=src,
                relation=rel,
                target_concept=tgt,
                confidence=confidence,
                provenance=str(item.get("provenance")) if item.get("provenance") is not None else None,
                status=str(item.get("status") or "present"),
                relation_id=str(item.get("relation_id")) if item.get("relation_id") is not None else None,
                patch_id=str(item.get("patch_id")) if item.get("patch_id") is not None else None,
                source_evidence_id=(
                    str(item.get("source_evidence_id")) if item.get("source_evidence_id") is not None else None
                ),
                target_evidence_id=(
                    str(item.get("target_evidence_id")) if item.get("target_evidence_id") is not None else None
                ),
                source=str(item.get("source")) if item.get("source") is not None else None,
                evidence_text=str(item.get("evidence_text")) if item.get("evidence_text") is not None else None,
                run_id=str(item.get("run_id")) if item.get("run_id") is not None else None,
                model_version=str(item.get("model_version")) if item.get("model_version") is not None else None,
                evidence_level=str(item.get("evidence_level")) if item.get("evidence_level") is not None else "semantic",
                spatial_verified=bool(item.get("spatial_verified", False)),
                relation_basis=str(item.get("relation_basis")) if item.get("relation_basis") is not None else "mllm_text",
                geometry_level=str(item.get("geometry_level")) if item.get("geometry_level") is not None else "none",
            )
        )
    return out


@dataclass
class HttpModelGatewayClient:
    base_url: str
    timeout_seconds: float = 300.0
    max_attempts: int = 5

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url.rstrip('/')}{path}"
        last_error: Exception | None = None
        for attempt in range(1, max(1, self.max_attempts) + 1):
            try:
                resp = httpx.post(url, json=payload, timeout=self.timeout_seconds)
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt >= self.max_attempts:
                    raise RetryableModelError(f"Model gateway request failed: {exc}") from exc
                time.sleep(min(30.0, 2.0 * attempt))
                continue
            if resp.status_code >= 500:
                detail = ""
                try:
                    body = resp.json()
                    if isinstance(body, dict):
                        detail_raw = body.get("detail")
                        detail = str(detail_raw) if detail_raw is not None else ""
                except Exception:
                    detail = resp.text
                detail = detail.strip()
                if len(detail) > 280:
                    detail = detail[:280] + "..."
                msg = f"Model gateway temporary error: {resp.status_code}"
                if detail:
                    msg = f"{msg} ({detail})"
                last_error = RetryableModelError(msg)
                if attempt >= self.max_attempts:
                    raise last_error
                time.sleep(min(30.0, 2.0 * attempt))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"Model gateway request rejected: {resp.status_code} {resp.text}")
            return resp.json()
        raise RetryableModelError(f"Model gateway request failed after retries: {last_error}")

    def decompose_task(self, text: str) -> TaskSpec:
        payload = self._post("/internal/decompose_task", {"text": text})
        required_relations = _parse_relation_evidence(payload.get("required_relations"))
        excluded_relations = _parse_relation_evidence(payload.get("excluded_relations"))
        unresolved_terms = payload.get("unresolved_terms")
        excluded_concepts = [str(item) for item in payload.get("excluded_concepts", []) if str(item)]
        required_concepts = normalize_required_concepts_for_query_intent(
            query_text=text,
            required_concepts=[str(item) for item in payload.get("required_concepts", []) if str(item)],
            excluded_concepts=excluded_concepts,
        )
        return TaskSpec(
            required_concepts=required_concepts,
            excluded_concepts=excluded_concepts,
            required_relations=required_relations,
            excluded_relations=excluded_relations,
            unresolved_terms=(
                [str(item) for item in unresolved_terms]
                if isinstance(unresolved_terms, list)
                else []
            ),
            reasoning=payload.get("reasoning", {}) if isinstance(payload.get("reasoning"), dict) else {},
        )

    def extract_semantic_evidence(
        self,
        image_uri: str,
        metadata: dict[str, Any],
        candidate_concepts: list[str],
    ) -> tuple[list[SemanticEvidence], list[RelationEvidence], list[str]]:
        payload = self._post(
            "/internal/extract_semantic_evidence",
            {"image_uri": image_uri, "metadata": metadata, "candidate_concepts": candidate_concepts},
        )
        evidence = _parse_semantic_evidence(payload.get("semantic_evidence"))
        relations = _parse_relation_evidence(payload.get("relation_evidence"))
        unresolved_raw = payload.get("unresolved_terms")
        unresolved = [str(item) for item in unresolved_raw] if isinstance(unresolved_raw, list) else []
        return evidence, relations, unresolved

    def embed_image(self, image_uri: str) -> list[float]:
        payload = self._post("/internal/embed_image", {"image_uri": image_uri})
        vector = payload.get("embedding", [])
        if not isinstance(vector, list):
            raise RuntimeError("Model gateway returned invalid image embedding.")
        return [float(x) for x in vector]

    def extract_open_semantic_terms(
        self,
        image_uri: str,
        metadata: dict[str, Any],
        max_terms: int,
    ) -> list[dict[str, Any]]:
        payload = self._post(
            "/internal/extract_open_semantic_terms",
            {"image_uri": image_uri, "metadata": metadata, "max_terms": max_terms},
        )
        terms = payload.get("terms", [])
        if not isinstance(terms, list):
            return []
        return [item for item in terms if isinstance(item, dict)]

    def embed_text(self, text: str) -> list[float]:
        payload = self._post("/internal/embed_text", {"text": text})
        vector = payload.get("embedding", [])
        if not isinstance(vector, list):
            raise RuntimeError("Model gateway returned invalid text embedding.")
        return [float(x) for x in vector]


class LocalModelGatewayClient:
    def decompose_task(self, text: str) -> TaskSpec:
        return decompose_task_heuristic(text)

    def extract_semantic_evidence(
        self,
        image_uri: str,
        metadata: dict[str, Any],
        candidate_concepts: list[str],
    ) -> tuple[list[SemanticEvidence], list[RelationEvidence], list[str]]:
        return extract_semantic_evidence_heuristic(
            image_uri=image_uri,
            metadata=metadata,
            candidate_concepts=candidate_concepts,
        )

    def extract_open_semantic_terms(
        self,
        image_uri: str,
        metadata: dict[str, Any],
        max_terms: int,
    ) -> list[dict[str, Any]]:
        return extract_open_semantic_terms_heuristic(
            image_uri=image_uri,
            metadata=metadata,
            max_terms=max_terms,
        )

    def embed_image(self, image_uri: str) -> list[float]:
        return clip_embed_image(image_uri)

    def embed_text(self, text: str) -> list[float]:
        return clip_embed_text(text)
