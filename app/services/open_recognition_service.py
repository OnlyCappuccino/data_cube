from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable

from app.domain import TaskCancelledError
from app.services.model_gateway_client import ModelGateway
from app.services.semantic_graph import normalize_token
from app.services.vector_math import cosine_similarity

LOGGER = logging.getLogger(__name__)


class OpenRecognitionService:
    def __init__(
        self,
        model_gateway: ModelGateway,
        data_root: str | Path,
        *,
        mllm_weight: float = 0.65,
        clip_weight: float = 0.35,
        present_threshold: float = 0.65,
        uncertain_threshold: float = 0.45,
        default_max_terms: int = 12,
    ) -> None:
        self.model_gateway = model_gateway
        self.data_root = Path(data_root).resolve()
        self.mllm_weight = max(0.0, float(mllm_weight))
        self.clip_weight = max(0.0, float(clip_weight))
        total = self.mllm_weight + self.clip_weight
        if total <= 0.0:
            self.mllm_weight = 0.65
            self.clip_weight = 0.35
        else:
            self.mllm_weight /= total
            self.clip_weight /= total
        self.present_threshold = float(present_threshold)
        self.uncertain_threshold = float(uncertain_threshold)
        self.default_max_terms = max(1, int(default_max_terms))

    def process_manifest(
        self,
        manifest_path: str,
        *,
        max_terms_per_image: int | None = None,
        should_cancel: Callable[[], bool] | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        path = self._resolve_manifest_path(manifest_path)
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        samples = data.get("samples")
        if not isinstance(samples, list):
            raise ValueError("Manifest format invalid: expected key 'samples' as list.")

        max_terms = max(1, int(max_terms_per_image or self.default_max_terms))
        total_count = len(samples)
        success_count = 0
        failure_count = 0
        results: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []

        def _check_cancel() -> None:
            if should_cancel is not None and should_cancel():
                raise TaskCancelledError("Open recognition task canceled by user.")

        def _emit_progress(index: int, current_patch_id: str | None = None, last_error: str | None = None) -> None:
            if progress_callback is None:
                return
            payload: dict[str, Any] = {
                "manifest_path": manifest_path,
                "task_type": "open_recognition",
                "total_count": total_count,
                "processed_count": index,
                "success_count": success_count,
                "failure_count": failure_count,
            }
            if current_patch_id:
                payload["current_patch_id"] = current_patch_id
            if last_error:
                payload["last_error"] = last_error
            progress_callback(payload)

        _emit_progress(0)
        for index, sample in enumerate(samples):
            current_patch_id: str | None = None
            try:
                _check_cancel()
                if not isinstance(sample, dict):
                    raise ValueError("Sample must be an object.")
                image_uri = str(sample["image_uri"])
                patch_id = str(sample.get("patch_id") or f"sample-{index}")
                current_patch_id = patch_id
                metadata = sample.get("metadata") or {}
                if not isinstance(metadata, dict):
                    raise ValueError("Sample metadata must be an object.")
                metadata = dict(metadata)
                metadata.setdefault("patch_id", patch_id)

                recognition = self.recognize_image(
                    image_uri=image_uri,
                    metadata=metadata,
                    patch_id=patch_id,
                    max_terms=max_terms,
                    should_cancel=should_cancel,
                )
                results.append(recognition)
                success_count += 1
                _emit_progress(index + 1, current_patch_id=patch_id)
            except TaskCancelledError:
                raise
            except Exception as exc:
                failure_count += 1
                LOGGER.exception("open recognition sample failed index=%s patch_id=%s", index, current_patch_id)
                failures.append({"index": str(index), "patch_id": current_patch_id, "error": str(exc)})
                _emit_progress(index + 1, current_patch_id=current_patch_id, last_error=str(exc))

        return {
            "manifest_path": manifest_path,
            "total_count": total_count,
            "processed_count": total_count,
            "success_count": success_count,
            "failure_count": failure_count,
            "max_terms_per_image": max_terms,
            "formula": f"F_open = {self.mllm_weight:.6g} * s_mllm + {self.clip_weight:.6g} * s_clip",
            "weights": {"mllm": self.mllm_weight, "clip": self.clip_weight},
            "thresholds": {
                "present": self.present_threshold,
                "uncertain": self.uncertain_threshold,
            },
            "results": results,
            "failures": failures,
        }

    def recognize_image(
        self,
        *,
        image_uri: str,
        metadata: dict[str, Any],
        patch_id: str,
        max_terms: int,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        if should_cancel is not None and should_cancel():
            raise TaskCancelledError("Open recognition task canceled by user.")
        image_embedding = self.model_gateway.embed_image(image_uri)
        raw_terms = self.model_gateway.extract_open_semantic_terms(
            image_uri=image_uri,
            metadata=metadata,
            max_terms=max_terms,
        )
        if should_cancel is not None and should_cancel():
            raise TaskCancelledError("Open recognition task canceled by user.")

        evidence: list[dict[str, Any]] = []
        for raw in raw_terms:
            term = normalize_token(raw.get("term") or raw.get("raw_label"))
            if not term:
                continue
            mllm_score = self._unit_float(raw.get("mllm_score", raw.get("confidence", 0.5)), default=0.5)
            text_embedding = self.model_gateway.embed_text(term)
            raw_cosine = cosine_similarity(image_embedding, text_embedding)
            clip_score = max(0.0, min(1.0, (raw_cosine + 1.0) / 2.0))
            f_open = self.fuse_open_score(mllm_score=mllm_score, clip_score=clip_score)
            evidence.append(
                {
                    "term": term,
                    "raw_label": str(raw.get("raw_label") or raw.get("term") or term),
                    "status": self.status_from_open_score(f_open),
                    "f_open": f_open,
                    "mllm_score": mllm_score,
                    "clip_score": clip_score,
                    "evidence_text": raw.get("evidence_text"),
                    "location_region": raw.get("location_region"),
                    "source": "open_vocab_clip_mllm",
                }
            )
            if should_cancel is not None and should_cancel():
                raise TaskCancelledError("Open recognition task canceled by user.")

        deduped = self._dedupe_evidence(evidence)
        deduped.sort(key=lambda item: float(item.get("f_open", 0.0)), reverse=True)
        return {
            "patch_id": patch_id,
            "image_uri": image_uri,
            "semantic_evidence": deduped,
        }

    def fuse_open_score(self, *, mllm_score: float, clip_score: float) -> float:
        fused = self.mllm_weight * self._clamp_unit(mllm_score) + self.clip_weight * self._clamp_unit(clip_score)
        return round(max(0.0, min(1.0, fused)), 6)

    def status_from_open_score(self, score: float) -> str:
        score = self._clamp_unit(score)
        if score >= self.present_threshold:
            return "present"
        if score >= self.uncertain_threshold:
            return "uncertain"
        return "absent"

    def _resolve_manifest_path(self, manifest_path: str) -> Path:
        normalized = manifest_path.replace("\\", "/").strip()
        candidates: list[Path] = []
        path_obj = Path(manifest_path)
        if path_obj.is_absolute():
            candidates.append(path_obj)
        if normalized.startswith("/data/"):
            candidates.append(self.data_root / normalized.removeprefix("/data/").lstrip("/"))
        else:
            candidates.append(self.data_root / normalized.lstrip("/"))
            candidates.append(Path(normalized))
        for candidate in candidates:
            try:
                resolved = candidate.resolve(strict=True)
            except FileNotFoundError:
                continue
            if resolved.is_file():
                return resolved
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    @staticmethod
    def _unit_float(value: Any, *, default: float) -> float:
        try:
            return OpenRecognitionService._clamp_unit(float(value))
        except Exception:
            return OpenRecognitionService._clamp_unit(default)

    @staticmethod
    def _clamp_unit(value: float) -> float:
        return max(0.0, min(1.0, float(value)))

    @staticmethod
    def _dedupe_evidence(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        best_by_term: dict[str, dict[str, Any]] = {}
        for item in items:
            term = normalize_token(item.get("term"))
            if not term:
                continue
            current = best_by_term.get(term)
            if current is None or float(item.get("f_open", 0.0)) > float(current.get("f_open", 0.0)):
                best_by_term[term] = item
        return list(best_by_term.values())
