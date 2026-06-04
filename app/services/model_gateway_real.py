from __future__ import annotations

import base64
import io
import json
import logging
import mimetypes
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.domain import RelationEvidence, SemanticEvidence
from app.services.semantic_graph import (
    canonicalize_relation,
    dedupe_relations,
    normalize_token,
    normalize_required_concepts_for_query_intent,
    parse_relation_constraints_from_query_text,
)

logger = logging.getLogger("uvicorn.error")


class GatewayRuntimeSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        protected_namespaces=(),
        extra="ignore",
    )

    model_gateway_backend: str = "stub"

    mm_text_base_url: str = "http://host.docker.internal:11434/v1"
    mm_text_api_key: str = "EMPTY"
    mm_text_model: str = "qwen2.5:14b-instruct"
    mm_text_timeout_seconds: float = 90.0
    mm_text_max_tokens: int = 512
    mm_chat_response_format: str = "text"

    mm_vision_base_url: str = "http://host.docker.internal:11434/v1"
    mm_vision_api_key: str = "EMPTY"
    mm_vision_model: str = "qwen2.5vl:7b"
    mm_vision_timeout_seconds: float = 240.0
    mm_vision_max_tokens: int = 800
    mm_vision_max_image_side: int = 1024
    mm_request_max_attempts: int = 2
    mm_request_retry_backoff_seconds: float = 2.0
    mm_request_retry_timeout_multiplier: float = 1.8
    mm_structured_parse_max_attempts: int = 2
    mm_structured_parse_retry_backoff_seconds: float = 0.5
    mm_json_repair_max_tokens: int = 512
    mm_force_json_for_structured_tasks: bool = True
    mm_debug_dump_on_parse_failure: bool = True
    mm_debug_dump_dir: str = "/runtime/debug/model_gateway"
    mm_debug_dump_max_chars: int = 20000

    clip_base_url: str = "http://host.docker.internal:9001"
    clip_text_endpoint: str = "/embed_text"
    clip_image_endpoint: str = "/embed_image"
    clip_timeout_seconds: float = 90.0
    clip_embedding_dim: int = 512
    clip_backend: str = "http"
    clip_processor_id: str = "openai/clip-vit-base-patch32"
    clip_model_id: str = "MVRL/remote-clip-vit-base-patch32"
    clip_device: str = "auto"
    clip_cache_dir: str | None = None
    clip_trust_remote_code: bool = False
    clip_prewarm_on_startup: bool = True
    clip_prewarm_progress_interval_seconds: int = 10


class DecomposeOutput(BaseModel):
    required_concepts: list[str] = Field(default_factory=list)
    excluded_concepts: list[str] = Field(default_factory=list)
    unresolved_terms: list[str] = Field(default_factory=list)
    reasoning: dict[str, Any] = Field(default_factory=dict)


class EvidenceExtractOutput(BaseModel):
    semantic_evidence: list[dict[str, Any]] = Field(default_factory=list)
    relation_evidence: list[dict[str, Any]] = Field(default_factory=list)
    unresolved_terms: list[str] = Field(default_factory=list)
    reasoning: dict[str, Any] = Field(default_factory=dict)


class RelationSchemaItem(BaseModel):
    source_concept: str
    relation: str
    target_concept: str
    confidence: float | None = None
    status: str | None = None
    evidence_level: str | None = None
    spatial_verified: bool | None = None
    relation_basis: str | None = None
    geometry_level: str | None = None


class DecomposeSchema(BaseModel):
    required_concepts: list[str] = Field(default_factory=list)
    excluded_concepts: list[str] = Field(default_factory=list)
    unresolved_terms: list[str] = Field(default_factory=list)
    required_relations: list[RelationSchemaItem] = Field(default_factory=list)
    excluded_relations: list[RelationSchemaItem] = Field(default_factory=list)
    reasoning: dict[str, Any] = Field(default_factory=dict)


class SemanticEvidenceSchemaItem(BaseModel):
    concept: str
    status: str = "uncertain"
    confidence: float = 0.5
    evidence_text: str | None = None
    raw_label: str | None = None
    location_region: str | None = None
    evidence_scope: str | None = None
    geometry_level: str | None = None
    spatial_verified: bool | None = None
    patch_bbox: list[float] | None = None


class EvidenceExtractSchema(BaseModel):
    semantic_evidence: list[SemanticEvidenceSchemaItem] = Field(default_factory=list)
    relation_evidence: list[RelationSchemaItem] = Field(default_factory=list)
    unresolved_terms: list[str] = Field(default_factory=list)
    reasoning: dict[str, Any] = Field(default_factory=dict)


class OpenSemanticTermSchemaItem(BaseModel):
    term: str
    raw_label: str | None = None
    mllm_score: float = 0.5
    evidence_text: str | None = None
    location_region: str | list[float] | None = None


class OpenSemanticTermsSchema(BaseModel):
    terms: list[OpenSemanticTermSchemaItem] = Field(default_factory=list)
    reasoning: dict[str, Any] = Field(default_factory=dict)


class JsonParseAfterRepairError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        raw_text: str,
        repaired_text: str | None,
        schema_hint: str,
        first_error: Exception,
        second_error: Exception | None,
    ) -> None:
        super().__init__(message)
        self.raw_text = raw_text
        self.repaired_text = repaired_text
        self.schema_hint = schema_hint
        self.first_error = first_error
        self.second_error = second_error


class RemoteClipRuntime:
    def __init__(self, torch_module, processor, tokenizer, model, device: str, processor_kind: str = "hf"):
        self.torch = torch_module
        self.processor = processor
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        self.processor_kind = processor_kind


class RealModelGatewayBackend:
    def __init__(self, settings: GatewayRuntimeSettings):
        self.settings = settings
        self._clip_runtime_lock = threading.Lock()
        self._clip_runtime: RemoteClipRuntime | None = None
        self._clip_prewarmed = False
        self._clip_ready = False
        self._clip_prewarm_error: str | None = None

    def decompose_task(self, text: str) -> dict[str, Any]:
        prompt = (
            "You are a geospatial semantic parser. Return JSON only with keys: "
            "required_concepts (string[]), excluded_concepts (string[]), unresolved_terms (string[]), "
            "required_relations (object[]), excluded_relations (object[]), reasoning (object). "
            "Relation object keys: source_concept, relation, target_concept, confidence (optional). "
            "Concept tokens must be concise snake_case tags. "
            "Use weak semantic relation names only: "
            "cooccurs_with, visually_associated_with, contextually_related_to, "
            "suspected_inundation, near_uncertain, possible_confusion_with."
        )
        decompose_messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": text},
        ]
        raw_content = ""
        decompose_schema_hint = (
            "{\"required_concepts\":[],\"excluded_concepts\":[],\"unresolved_terms\":[],"
            "\"required_relations\":[{\"source_concept\":\"\",\"relation\":\"\",\"target_concept\":\"\"}],"
            "\"excluded_relations\":[],\"reasoning\":{}}"
        )
        try:
            parsed, raw_content = self._call_structured_json_with_retry(
                request_label="mm_text_decompose",
                messages=decompose_messages,
                schema_hint=decompose_schema_hint,
                base_url=self.settings.mm_text_base_url,
                api_key=self.settings.mm_text_api_key,
                model=self.settings.mm_text_model,
                timeout=self.settings.mm_text_timeout_seconds,
                max_tokens=self.settings.mm_text_max_tokens,
                repair_max_tokens=self.settings.mm_text_max_tokens,
            )
        except Exception as exc:
            self._dump_parse_failure_artifact(
                stage="decompose_task",
                model=self.settings.mm_text_model,
                image_uri=None,
                candidate_concepts=None,
                metadata={"query_text": text},
                error=exc,
                raw_content=raw_content,
                repaired_content=(exc.repaired_text if isinstance(exc, JsonParseAfterRepairError) else None),
                schema_hint=(
                    exc.schema_hint if isinstance(exc, JsonParseAfterRepairError) else decompose_schema_hint
                ),
            )
            raise
        try:
            parsed = DecomposeSchema.model_validate(self._coerce_reasoning_payload(parsed)).model_dump()
        except ValidationError as exc:
            logger.warning("decompose_task schema validation failed, fallback to empty concepts: %s", exc)
            parsed = {
                "required_concepts": [],
                "excluded_concepts": [],
                "unresolved_terms": [],
                "required_relations": [],
                "excluded_relations": [],
                "reasoning": {"fallback": "schema_validation_failed"},
            }
        required_concepts = self._normalize_concepts(parsed.get("required_concepts"))
        excluded_concepts = self._normalize_concepts(parsed.get("excluded_concepts"))
        required_concepts = normalize_required_concepts_for_query_intent(
            query_text=text,
            required_concepts=required_concepts,
            excluded_concepts=excluded_concepts,
        )
        unresolved_terms = self._normalize_terms(parsed.get("unresolved_terms"))
        required_relations = self._normalize_relation_items(parsed.get("required_relations"), provenance="mm_text")
        excluded_relations = self._normalize_relation_items(parsed.get("excluded_relations"), provenance="mm_text")
        if not required_relations:
            required_relations = parse_relation_constraints_from_query_text(text)

        output = DecomposeOutput.model_validate(
            {
                "required_concepts": required_concepts,
                "excluded_concepts": excluded_concepts,
                "unresolved_terms": unresolved_terms,
                "reasoning": {
                    **(parsed.get("reasoning", {}) if isinstance(parsed.get("reasoning"), dict) else {}),
                },
            }
        )
        result = output.model_dump()
        result["required_relations"] = [self._relation_to_payload(item) for item in required_relations]
        result["excluded_relations"] = [self._relation_to_payload(item) for item in excluded_relations]
        return result

    def extract_semantic_evidence(
        self,
        image_uri: str,
        metadata: dict[str, Any],
        candidate_concepts: list[str],
    ) -> dict[str, Any]:
        prompt = (
            "You are a geospatial vision parser. Return JSON only with keys: "
            "semantic_evidence (object[]), relation_evidence (object[]), unresolved_terms (string[]), reasoning (object). "
            "Input candidate concepts are closed-world choices. "
            "Each semantic evidence object keys: concept, status(present|absent|uncertain), confidence, evidence_text(optional), raw_label(optional), location_region(optional). "
            "Each relation evidence object keys: source_concept, relation, target_concept, status(present|absent|uncertain), confidence(optional). "
            "Relations are weak semantic evidence only; do not output geometric/topology facts. "
            "Use relation names only from: cooccurs_with, visually_associated_with, contextually_related_to, "
            "suspected_inundation, near_uncertain, possible_confusion_with."
        )
        image_url = self._to_image_data_url_if_local(image_uri)
        metadata_text = json.dumps(metadata, ensure_ascii=False)
        candidates_text = json.dumps(candidate_concepts, ensure_ascii=False)

        evidence_messages = [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"candidate_concepts={candidates_text}\nmetadata={metadata_text}",
                    },
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            },
        ]
        raw_content = ""
        evidence_schema_hint = (
            "{\"semantic_evidence\":[{\"concept\":\"\",\"status\":\"uncertain\",\"confidence\":0.5}],"
            "\"relation_evidence\":[{\"source_concept\":\"\",\"relation\":\"\",\"target_concept\":\"\","
            "\"status\":\"uncertain\",\"confidence\":0.5}],\"unresolved_terms\":[],\"reasoning\":{}}"
        )
        try:
            parsed, raw_content = self._call_structured_json_with_retry(
                request_label="mm_vision_extract",
                messages=evidence_messages,
                schema_hint=evidence_schema_hint,
                base_url=self.settings.mm_vision_base_url,
                api_key=self.settings.mm_vision_api_key,
                model=self.settings.mm_vision_model,
                timeout=self.settings.mm_vision_timeout_seconds,
                max_tokens=self.settings.mm_vision_max_tokens,
                repair_max_tokens=self.settings.mm_json_repair_max_tokens,
                validator=lambda payload: EvidenceExtractSchema.model_validate(
                    self._coerce_reasoning_payload(payload)
                ).model_dump(),
            )
        except Exception as exc:
            self._dump_parse_failure_artifact(
                stage="extract_semantic_evidence",
                model=self.settings.mm_vision_model,
                image_uri=image_uri,
                candidate_concepts=candidate_concepts,
                metadata=metadata,
                error=exc,
                raw_content=raw_content,
                repaired_content=(exc.repaired_text if isinstance(exc, JsonParseAfterRepairError) else None),
                schema_hint=(
                    exc.schema_hint
                    if isinstance(exc, JsonParseAfterRepairError)
                    else evidence_schema_hint
                ),
            )
            logger.warning("extract_semantic_evidence parse/validation failed, fallback to CLIP-only evidence: %s", exc)
            return self._clip_only_evidence_fallback(
                candidate_concepts=candidate_concepts,
                reason=f"mllm_parse_failed:{exc}",
            )
        evidence = self._normalize_semantic_evidence_items(
            parsed.get("semantic_evidence"),
            candidate_concepts=candidate_concepts,
            provenance="mm_vision",
        )
        relations = self._normalize_relation_items(parsed.get("relation_evidence"), provenance="mm_vision")
        unresolved_terms = self._normalize_terms(parsed.get("unresolved_terms"))
        output = EvidenceExtractOutput.model_validate(
            {
                "semantic_evidence": [self._semantic_evidence_to_payload(item) for item in evidence],
                "relation_evidence": [self._relation_to_payload(rel) for rel in relations],
                "unresolved_terms": unresolved_terms,
                "reasoning": parsed.get("reasoning", {}) if isinstance(parsed.get("reasoning"), dict) else {},
            }
        )
        return output.model_dump()

    def extract_open_semantic_terms(
        self,
        image_uri: str,
        metadata: dict[str, Any],
        max_terms: int,
    ) -> dict[str, Any]:
        max_terms = max(1, min(int(max_terms), 50))
        prompt = (
            "You are an open-vocabulary geospatial vision recognizer. "
            "Return JSON only with keys: terms (object[]), reasoning (object). "
            "Freely identify visible semantic labels in the image without using a fixed ontology. "
            "Each term object keys: term, raw_label(optional), mllm_score(0..1), "
            "evidence_text(optional), location_region(optional). "
            f"Return at most {max_terms} concise semantic terms. "
            "Use short snake_case English terms when possible. Do not output relations."
        )
        image_url = self._to_image_data_url_if_local(image_uri)
        metadata_text = json.dumps(metadata, ensure_ascii=False)
        messages = [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"metadata={metadata_text}"},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            },
        ]
        schema_hint = (
            "{\"terms\":[{\"term\":\"building\",\"raw_label\":\"building\",\"mllm_score\":0.8,"
            "\"evidence_text\":\"visible rooftops\",\"location_region\":\"center\"}],\"reasoning\":{}}"
        )
        raw_content = ""
        try:
            parsed, raw_content = self._call_structured_json_with_retry(
                request_label="mm_vision_open_terms",
                messages=messages,
                schema_hint=schema_hint,
                base_url=self.settings.mm_vision_base_url,
                api_key=self.settings.mm_vision_api_key,
                model=self.settings.mm_vision_model,
                timeout=self.settings.mm_vision_timeout_seconds,
                max_tokens=self.settings.mm_vision_max_tokens,
                repair_max_tokens=self.settings.mm_json_repair_max_tokens,
                validator=lambda payload: OpenSemanticTermsSchema.model_validate(
                    self._coerce_reasoning_payload(payload)
                ).model_dump(),
            )
        except Exception as exc:
            self._dump_parse_failure_artifact(
                stage="extract_open_semantic_terms",
                model=self.settings.mm_vision_model,
                image_uri=image_uri,
                candidate_concepts=None,
                metadata=metadata,
                error=exc,
                raw_content=raw_content,
                repaired_content=(exc.repaired_text if isinstance(exc, JsonParseAfterRepairError) else None),
                schema_hint=(exc.schema_hint if isinstance(exc, JsonParseAfterRepairError) else schema_hint),
            )
            raise

        normalized_terms = self._normalize_open_semantic_terms(parsed.get("terms"), max_terms=max_terms)
        output = OpenSemanticTermsSchema.model_validate(
            {
                "terms": normalized_terms,
                "reasoning": parsed.get("reasoning", {}) if isinstance(parsed.get("reasoning"), dict) else {},
            }
        )
        return output.model_dump()

    def embed_text(self, text: str) -> dict[str, Any]:
        if self.settings.clip_backend.lower() == "remoteclip_local":
            embedding = self._embed_text_remoteclip(text)
            self._validate_embedding_dim(embedding)
            return {
                "embedding": embedding,
                "model": self.settings.clip_model_id,
                "processor": self.settings.clip_processor_id,
                "backend": "remoteclip_local",
            }

        url = self._join_url(self.settings.clip_base_url, self.settings.clip_text_endpoint)
        payload = self._post_json(
            url=url,
            api_key=None,
            timeout=self.settings.clip_timeout_seconds,
            body={"text": text},
        )
        embedding = self._extract_embedding(payload)
        self._validate_embedding_dim(embedding)
        return {"embedding": embedding, "model": "clip-text-local"}

    def embed_image(self, image_uri: str) -> dict[str, Any]:
        if self.settings.clip_backend.lower() == "remoteclip_local":
            embedding = self._embed_image_remoteclip(image_uri)
            self._validate_embedding_dim(embedding)
            return {
                "embedding": embedding,
                "model": self.settings.clip_model_id,
                "processor": self.settings.clip_processor_id,
                "backend": "remoteclip_local",
            }

        image_b64: str | None = None
        mime_type: str | None = None
        local_path = Path(image_uri)
        if local_path.exists() and local_path.is_file():
            raw = local_path.read_bytes()
            image_b64 = base64.b64encode(raw).decode("ascii")
            mime_type = mimetypes.guess_type(str(local_path))[0] or "application/octet-stream"

        body: dict[str, Any] = {"image_uri": image_uri}
        if image_b64:
            body["image_base64"] = image_b64
            body["mime_type"] = mime_type

        url = self._join_url(self.settings.clip_base_url, self.settings.clip_image_endpoint)
        payload = self._post_json(
            url=url,
            api_key=None,
            timeout=self.settings.clip_timeout_seconds,
            body=body,
        )
        embedding = self._extract_embedding(payload)
        self._validate_embedding_dim(embedding)
        return {"embedding": embedding, "model": "clip-image-local"}

    def _ensure_remoteclip_runtime(self) -> RemoteClipRuntime:
        if self._clip_runtime is not None:
            return self._clip_runtime

        with self._clip_runtime_lock:
            if self._clip_runtime is not None:
                return self._clip_runtime
            try:
                import torch  # type: ignore
                import open_clip  # type: ignore
                from transformers import CLIPImageProcessor  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "RemoteCLIP local backend requires torch, transformers, and open-clip-torch. "
                    "Install with: pip install -e '.[ml]'"
                ) from exc

            device = self._resolve_clip_device(torch)
            model_name, checkpoint_path = self._resolve_remoteclip_model_spec()
            logger.info(
                "Loading CLIP image processor: processor_id=%s cache_dir=%s",
                self.settings.clip_processor_id,
                self.settings.clip_cache_dir or "<default>",
            )
            processor_kind = "hf"
            try:
                processor = CLIPImageProcessor.from_pretrained(
                    self.settings.clip_processor_id,
                    cache_dir=self.settings.clip_cache_dir,
                )
                model = open_clip.create_model(model_name).to(device)
            except Exception as exc:
                # Some local/offline Hugging Face caches only contain broken or partial
                # OpenAI processor files. Keep RemoteCLIP usable by falling back to
                # OpenCLIP's preprocessing transform for the same architecture.
                logger.warning(
                    "OpenAI CLIP image processor unavailable, falling back to OpenCLIP transform: %s",
                    exc,
                )
                processor_kind = "open_clip"
                model, _preprocess_train, processor = open_clip.create_model_and_transforms(
                    model_name,
                    pretrained=None,
                )
                model = model.to(device)
            logger.info(
                "Loading CLIP model: model_id=%s model_name=%s checkpoint=%s",
                self.settings.clip_model_id,
                model_name,
                checkpoint_path,
            )
            state_dict = self._load_remoteclip_state_dict(torch, checkpoint_path)
            incompatible = model.load_state_dict(state_dict, strict=False)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                missing = ", ".join(incompatible.missing_keys[:5]) or "<none>"
                unexpected = ", ".join(incompatible.unexpected_keys[:5]) or "<none>"
                raise RuntimeError(
                    "RemoteCLIP checkpoint mismatch. "
                    f"missing={missing}; unexpected={unexpected}"
                )
            model.eval()
            tokenizer = open_clip.get_tokenizer(model_name)
            logger.info("CLIP runtime is ready on device=%s", device)
            runtime = RemoteClipRuntime(
                torch_module=torch,
                processor=processor,
                tokenizer=tokenizer,
                model=model,
                device=device,
                processor_kind=processor_kind,
            )
            self._smoke_test_remoteclip_runtime(runtime)
            self._clip_runtime = runtime
            self._clip_ready = True
            self._clip_prewarm_error = None
            return self._clip_runtime

    def prewarm_clip(self) -> None:
        if self.settings.clip_backend.lower() != "remoteclip_local":
            return
        start = time.time()
        logger.info(
            "CLIP prewarm start: model=%s processor=%s",
            self.settings.clip_model_id,
            self.settings.clip_processor_id,
        )
        stop_event = threading.Event()
        progress_thread = threading.Thread(
            target=self._log_clip_cache_progress,
            args=(stop_event,),
            daemon=True,
        )
        progress_thread.start()
        try:
            self._ensure_remoteclip_runtime()
            self._clip_prewarmed = True
            elapsed = round(time.time() - start, 1)
            logger.info("CLIP prewarm completed in %ss", elapsed)
        finally:
            stop_event.set()
            progress_thread.join(timeout=1.0)

    def clip_status(self) -> str:
        if self.settings.clip_backend.lower() != "remoteclip_local":
            return "not_applicable"
        if self._clip_prewarm_error:
            return "failed"
        if self._clip_ready and (self._clip_runtime is not None or self._clip_prewarmed):
            return "ready"
        return "not_ready"

    def clip_error(self) -> str | None:
        return self._clip_prewarm_error

    def set_clip_prewarm_error(self, error: str) -> None:
        self._clip_ready = False
        self._clip_prewarm_error = error

    def _clip_model_blob_dir(self) -> Path | None:
        if not self.settings.clip_cache_dir:
            return None
        repo_dir = f"models--{self.settings.clip_model_id.replace('/', '--')}"
        return Path(self.settings.clip_cache_dir) / repo_dir / "blobs"

    def _clip_cache_bytes(self) -> int:
        blob_dir = self._clip_model_blob_dir()
        if blob_dir is None or not blob_dir.exists():
            return 0
        total = 0
        for item in blob_dir.iterdir():
            if item.is_file():
                total += item.stat().st_size
        return total

    def _log_clip_cache_progress(self, stop_event: threading.Event) -> None:
        interval = max(2, int(self.settings.clip_prewarm_progress_interval_seconds))
        prev = -1
        while not stop_event.wait(interval):
            current = self._clip_cache_bytes()
            if current == prev:
                continue
            delta = current - prev if prev >= 0 else 0
            logger.info(
                "CLIP prewarm cache: %.1f MB (+%.1f MB)",
                current / (1024 * 1024),
                max(delta, 0) / (1024 * 1024),
            )
            prev = current

    def _resolve_clip_device(self, torch_module) -> str:
        configured = self.settings.clip_device.lower().strip()
        if configured == "auto":
            return "cuda" if torch_module.cuda.is_available() else "cpu"
        return configured

    def _load_image(self, image_uri: str):
        try:
            from PIL import Image  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "RemoteCLIP local backend requires pillow. Install with: pip install -e '.[ml]'"
            ) from exc

        if image_uri.startswith("data:"):
            data = image_uri.split(",", maxsplit=1)
            if len(data) != 2:
                raise RuntimeError("Invalid data URL image.")
            raw = base64.b64decode(data[1])
            return Image.open(io.BytesIO(raw)).convert("RGB")

        if image_uri.startswith("http://") or image_uri.startswith("https://"):
            try:
                resp = httpx.get(image_uri, timeout=self.settings.clip_timeout_seconds)
            except httpx.HTTPError as exc:
                raise RuntimeError(f"Failed to download image: {exc}") from exc
            if resp.status_code >= 400:
                raise RuntimeError(f"Failed to download image: {resp.status_code}")
            return Image.open(io.BytesIO(resp.content)).convert("RGB")

        path = Path(image_uri)
        if not path.exists() or not path.is_file():
            raise RuntimeError(f"Image path not found for RemoteCLIP local backend: {image_uri}")
        return Image.open(path).convert("RGB")

    @staticmethod
    def _normalize_features(torch_module, features):
        norm = features.norm(p=2, dim=-1, keepdim=True)
        norm = torch_module.clamp(norm, min=1e-12)
        return features / norm

    def _embed_text_remoteclip(self, text: str) -> list[float]:
        runtime = self._ensure_remoteclip_runtime()
        tokens = runtime.tokenizer([text])
        if hasattr(tokens, "to"):
            tokens = tokens.to(runtime.device)
        with runtime.torch.no_grad():
            features = runtime.model.encode_text(tokens)
        normalized = self._normalize_features(runtime.torch, features)
        return normalized[0].detach().cpu().tolist()

    def _embed_image_remoteclip(self, image_uri: str) -> list[float]:
        runtime = self._ensure_remoteclip_runtime()
        image = self._load_image(image_uri)
        pixel_values = self._remoteclip_pixel_values(runtime, image)
        with runtime.torch.no_grad():
            features = runtime.model.encode_image(pixel_values)
        normalized = self._normalize_features(runtime.torch, features)
        return normalized[0].detach().cpu().tolist()

    @staticmethod
    def _remoteclip_pixel_values(runtime: RemoteClipRuntime, image):
        if runtime.processor_kind == "open_clip":
            pixel_values = runtime.processor(image)
            if hasattr(pixel_values, "dim") and pixel_values.dim() == 3:
                pixel_values = pixel_values.unsqueeze(0)
            return pixel_values.to(runtime.device) if hasattr(pixel_values, "to") else pixel_values
        inputs = runtime.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"]
        return pixel_values.to(runtime.device) if hasattr(pixel_values, "to") else pixel_values

    def _smoke_test_remoteclip_runtime(self, runtime: RemoteClipRuntime) -> None:
        try:
            from PIL import Image  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "RemoteCLIP local backend requires pillow. Install with: pip install -e '.[ml]'"
            ) from exc

        dummy = Image.new("RGB", (224, 224), color="black")
        text_tokens = runtime.tokenizer(["smoke test"])
        if hasattr(text_tokens, "to"):
            text_tokens = text_tokens.to(runtime.device)
        pixel_values = self._remoteclip_pixel_values(runtime, dummy)
        with runtime.torch.no_grad():
            text_features = runtime.model.encode_text(text_tokens)
            image_features = runtime.model.encode_image(pixel_values)
        if tuple(text_features.shape[-1:]) != (self.settings.clip_embedding_dim,):
            raise RuntimeError(
                f"RemoteCLIP text smoke test produced dim={text_features.shape[-1]}, "
                f"expected={self.settings.clip_embedding_dim}"
            )
        if tuple(image_features.shape[-1:]) != (self.settings.clip_embedding_dim,):
            raise RuntimeError(
                f"RemoteCLIP image smoke test produced dim={image_features.shape[-1]}, "
                f"expected={self.settings.clip_embedding_dim}"
            )

    def _resolve_remoteclip_model_spec(self) -> tuple[str, Path]:
        model_ref = self.settings.clip_model_id
        local_path = Path(model_ref)
        if local_path.exists():
            model_dir = local_path if local_path.is_dir() else local_path.parent
            config_path = model_dir / "config.json"
            if not config_path.exists():
                raise RuntimeError(f"RemoteCLIP config.json not found under: {model_dir}")
            config = json.loads(config_path.read_text(encoding="utf-8"))
            model_name = str(config.get("model_name") or "").strip()
            if not model_name:
                raise RuntimeError(f"RemoteCLIP config missing model_name: {config_path}")
            for filename in ("model.safetensors", "pytorch_model.bin", "open_clip_pytorch_model.bin"):
                checkpoint = model_dir / filename
                if checkpoint.exists():
                    return model_name, checkpoint
            raise RuntimeError(f"RemoteCLIP checkpoint not found under: {model_dir}")
        raise RuntimeError(
            "RemoteCLIP local backend currently requires CLIP_MODEL_ID to be a local directory "
            "containing config.json and model weights."
        )

    @staticmethod
    def _load_remoteclip_state_dict(torch_module, checkpoint_path: Path) -> dict[str, Any]:
        suffix = checkpoint_path.suffix.lower()
        if suffix == ".safetensors":
            try:
                from safetensors.torch import load_file  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "RemoteCLIP safetensors weights require safetensors. Install with: pip install -e '.[ml]'"
                ) from exc
            raw_state = load_file(str(checkpoint_path))
        else:
            raw_state = torch_module.load(str(checkpoint_path), map_location="cpu")

        if isinstance(raw_state, dict) and "state_dict" in raw_state and isinstance(raw_state["state_dict"], dict):
            raw_state = raw_state["state_dict"]
        if not isinstance(raw_state, dict):
            raise RuntimeError(f"Unsupported RemoteCLIP checkpoint payload: {checkpoint_path}")

        state_dict: dict[str, Any] = {}
        for key, value in raw_state.items():
            normalized_key = key[6:] if key.startswith("model.") else key
            state_dict[normalized_key] = value
        return state_dict

    def _structured_response_format(self) -> str | None:
        if self.settings.mm_force_json_for_structured_tasks:
            return "json_object"
        preferred = (self.settings.mm_chat_response_format or "text").strip().lower()
        if not preferred or preferred == "none":
            return None
        return preferred

    def _call_structured_json_with_retry(
        self,
        *,
        request_label: str,
        messages: list[dict[str, Any]],
        schema_hint: str,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float,
        max_tokens: int | None,
        repair_max_tokens: int | None,
        validator: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], str]:
        parse_attempts = max(1, int(self.settings.mm_structured_parse_max_attempts))
        raw_content = ""
        last_exc: Exception | None = None
        for parse_attempt in range(1, parse_attempts + 1):
            attempt_messages = self._structured_retry_messages(
                messages=messages,
                schema_hint=schema_hint,
                parse_attempt=parse_attempt,
            )
            payload = self._call_chat_completion(
                base_url=base_url,
                api_key=api_key,
                model=model,
                timeout=timeout,
                max_tokens=max_tokens,
                response_format_override=self._structured_response_format(),
                request_label=f"{request_label}:attempt{parse_attempt}",
                messages=attempt_messages,
            )
            raw_content = self._extract_chat_content(payload)
            try:
                parsed = self._parse_json_with_repair(
                    raw_content,
                    schema_hint=schema_hint,
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    timeout=timeout,
                    max_tokens=repair_max_tokens,
                )
                if validator is not None:
                    parsed = validator(parsed)
                if parse_attempt > 1:
                    logger.info(
                        "%s recovered structured parse on attempt %s/%s",
                        request_label,
                        parse_attempt,
                        parse_attempts,
                    )
                return parsed, raw_content
            except Exception as exc:
                last_exc = exc
                if parse_attempt >= parse_attempts:
                    raise
                backoff = float(self.settings.mm_structured_parse_retry_backoff_seconds) * (2 ** (parse_attempt - 1))
                logger.warning(
                    "%s structured parse failed attempt %s/%s, retrying: %s",
                    request_label,
                    parse_attempt,
                    parse_attempts,
                    exc,
                )
                if backoff > 0:
                    time.sleep(backoff)

        if last_exc is not None:
            raise RuntimeError(f"{request_label} failed structured parse after retries: {last_exc}") from last_exc
        raise RuntimeError(f"{request_label} failed structured parse with unknown error")

    @staticmethod
    def _structured_retry_messages(
        *,
        messages: list[dict[str, Any]],
        schema_hint: str,
        parse_attempt: int,
    ) -> list[dict[str, Any]]:
        if parse_attempt <= 1:
            return list(messages)
        strict_instruction = {
            "role": "system",
            "content": (
                "CRITICAL OUTPUT CONTRACT: return exactly one valid JSON object and nothing else. "
                "No markdown fences, no comments, no prose, no trailing commas. "
                f"Use this schema skeleton: {schema_hint}"
            ),
        }
        return [strict_instruction, *messages]

    def _call_chat_completion(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float,
        max_tokens: int | None,
        messages: list[dict[str, Any]],
        response_format_override: str | None = None,
        request_label: str = "chat_completion",
    ) -> dict[str, Any]:
        url = self._join_url(base_url, "/chat/completions")
        body: dict[str, Any] = {
            "model": model,
            "temperature": 0,
            "messages": messages,
        }
        if isinstance(max_tokens, int) and max_tokens > 0:
            body["max_tokens"] = max_tokens
        preferred_format = (response_format_override or self.settings.mm_chat_response_format or "text").strip().lower()
        if preferred_format and preferred_format != "none":
            body["response_format"] = {"type": preferred_format}
        attempts = max(1, int(self.settings.mm_request_max_attempts))
        current_timeout = float(timeout)
        for attempt in range(1, attempts + 1):
            try:
                return self._call_chat_completion_once(
                    url=url,
                    api_key=api_key,
                    timeout=current_timeout,
                    body=body,
                    request_label=request_label,
                )
            except RuntimeError as exc:
                if attempt >= attempts or not self._is_retryable_chat_error(exc):
                    raise
                backoff = float(self.settings.mm_request_retry_backoff_seconds) * (2 ** (attempt - 1))
                logger.warning(
                    "%s retrying attempt=%s/%s timeout=%.1fs reason=%s",
                    request_label,
                    attempt + 1,
                    attempts,
                    current_timeout,
                    exc,
                )
                time.sleep(max(0.0, backoff))
                current_timeout = max(
                    current_timeout,
                    float(timeout) * float(self.settings.mm_request_retry_timeout_multiplier),
                )
        raise RuntimeError("chat/completions failed after retries")

    @staticmethod
    def _is_retryable_chat_error(exc: RuntimeError) -> bool:
        text = str(exc).lower()
        return (
            "timed out" in text
            or "timeout" in text
            or "request failed" in text
            or "upstream error 5" in text
            or "connection reset" in text
            or "temporarily unavailable" in text
        )

    def _call_chat_completion_once(
        self,
        url: str,
        api_key: str,
        timeout: float,
        body: dict[str, Any],
        request_label: str,
    ) -> dict[str, Any]:
        try:
            return self._post_json(url=url, api_key=api_key, timeout=timeout, body=body)
        except RuntimeError as exc:
            err_text = str(exc).lower()
            if not self._should_try_response_format_fallback(body=body, error_text=err_text):
                raise

            # Fallback 1: try json_schema (required by some local OpenAI-compatible servers, e.g. LM Studio).
            current_type = self._response_format_type(body)
            if current_type != "json_schema":
                retry_body = dict(body)
                retry_body["response_format"] = self._generic_json_schema_response_format()
                try:
                    logger.warning("%s response_format incompatible, fallback to json_schema", request_label)
                    return self._post_json(url=url, api_key=api_key, timeout=timeout, body=retry_body)
                except RuntimeError as second_exc:
                    second_text = str(second_exc).lower()
                    if not self._should_try_response_format_fallback(body=retry_body, error_text=second_text):
                        raise

            # Fallback 2: force text mode (works with many OpenAI-compatible local servers).
            retry_body = dict(body)
            retry_body["response_format"] = {"type": "text"}
            try:
                logger.warning("%s response_format incompatible, fallback to text", request_label)
                return self._post_json(url=url, api_key=api_key, timeout=timeout, body=retry_body)
            except RuntimeError as second_exc:
                second_text = str(second_exc).lower()
                if not self._should_try_response_format_fallback(body=retry_body, error_text=second_text):
                    raise

            # Fallback 3: remove response_format completely.
            retry_body = dict(body)
            retry_body.pop("response_format", None)
            logger.warning("%s response_format still incompatible, fallback to no response_format", request_label)
            return self._post_json(url=url, api_key=api_key, timeout=timeout, body=retry_body)

    @staticmethod
    def _should_try_response_format_fallback(body: dict[str, Any], error_text: str) -> bool:
        if "response_format" not in body:
            return False
        if "response_format" in error_text:
            return True
        return "upstream error 4" in error_text or "upstream error 5" in error_text

    @staticmethod
    def _response_format_type(body: dict[str, Any]) -> str:
        response_format = body.get("response_format")
        if not isinstance(response_format, dict):
            return ""
        response_type = response_format.get("type")
        if not isinstance(response_type, str):
            return ""
        return response_type.strip().lower()

    @staticmethod
    def _generic_json_schema_response_format() -> dict[str, Any]:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "structured_output",
                "schema": {
                    "type": "object",
                    "additionalProperties": True,
                },
            },
        }

    def _post_json(
        self,
        url: str,
        api_key: str | None,
        timeout: float,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            resp = httpx.post(
                url,
                json=body,
                headers=headers,
                timeout=timeout,
                trust_env=self._should_trust_env(url),
            )
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Request failed: {exc}") from exc
        if resp.status_code >= 400:
            raise RuntimeError(f"Upstream error {resp.status_code}: {resp.text}")
        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError("Upstream JSON must be an object.")
        return data

    @staticmethod
    def _join_url(base_url: str, path: str) -> str:
        return f"{base_url.rstrip('/')}/{path.lstrip('/')}"

    @staticmethod
    def _should_trust_env(url: str) -> bool:
        host = (urlparse(url).hostname or "").lower()
        local_hosts = {
            "",
            "localhost",
            "127.0.0.1",
            "0.0.0.0",
            "host.docker.internal",
            "model-gateway",
            "api",
            "worker",
            "neo4j",
        }
        return host not in local_hosts

    @staticmethod
    def _extract_chat_content(payload: dict[str, Any]) -> str:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("Chat completion response missing choices.")

        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise RuntimeError("Chat completion first choice must be object.")

        message = first_choice.get("message")
        if isinstance(message, dict):
            # Standard OpenAI-like path.
            content = RealModelGatewayBackend._extract_text_from_value(message.get("content"))
            if content:
                return content

            # LM Studio may place structured output in reasoning_content with empty content.
            reasoning_content = RealModelGatewayBackend._extract_text_from_value(message.get("reasoning_content"))
            if reasoning_content:
                return reasoning_content

            # Additional compatibility fields used by some local servers.
            alt_reasoning = RealModelGatewayBackend._extract_text_from_value(
                message.get("reasoning") or message.get("output_text")
            )
            if alt_reasoning:
                return alt_reasoning

        # Non-chat completion compatibility.
        choice_text = RealModelGatewayBackend._extract_text_from_value(
            first_choice.get("text") or first_choice.get("content")
        )
        if choice_text:
            return choice_text

        raise RuntimeError(
            "Chat completion content is empty (checked message.content, message.reasoning_content, choice.text)."
        )

    @staticmethod
    def _extract_text_from_value(value: Any) -> str:
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, list):
            parts: list[str] = []
            for item in value:
                if isinstance(item, str):
                    text = item.strip()
                    if text:
                        parts.append(text)
                    continue
                if not isinstance(item, dict):
                    continue
                for key in ("text", "content", "value"):
                    candidate = item.get(key)
                    if isinstance(candidate, str):
                        text = candidate.strip()
                        if text:
                            parts.append(text)
                            break
            return "\n".join(parts).strip()
        if isinstance(value, dict):
            for key in ("text", "content", "value"):
                candidate = value.get(key)
                if isinstance(candidate, str):
                    text = candidate.strip()
                    if text:
                        return text
        return ""

    @staticmethod
    def _parse_json_content(text: str) -> dict[str, Any]:
        text = (text or "").strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 3:
                text = "\n".join(lines[1:-1]).strip()
                if text.lower().startswith("json"):
                    text = text[4:].lstrip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            segment = text[start : end + 1]
            parsed = json.loads(segment)
            if isinstance(parsed, dict):
                return parsed
        raise RuntimeError("Unable to parse JSON object from model response.")

    def _parse_json_with_repair(
        self,
        text: str,
        schema_hint: str,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float,
        max_tokens: int | None,
    ) -> dict[str, Any]:
        try:
            return self._parse_json_content(text)
        except Exception as first_error:
            repaired_text = self._repair_json_text(
                raw_text=text,
                schema_hint=schema_hint,
                base_url=base_url,
                api_key=api_key,
                model=model,
                timeout=timeout,
                max_tokens=max_tokens,
            )
            try:
                return self._parse_json_content(repaired_text)
            except Exception as second_error:
                raise JsonParseAfterRepairError(
                    f"JSON parse failed after repair. first={first_error}; second={second_error}",
                    raw_text=text,
                    repaired_text=repaired_text,
                    schema_hint=schema_hint,
                    first_error=first_error,
                    second_error=second_error,
                ) from second_error

    def _repair_json_text(
        self,
        raw_text: str,
        schema_hint: str,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float,
        max_tokens: int | None,
    ) -> str:
        payload = self._call_chat_completion(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout=timeout,
            max_tokens=max_tokens,
            response_format_override=self._structured_response_format(),
            request_label="json_repair",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a strict JSON repair engine. Return JSON only. "
                        "Do not add markdown fences, comments, or prose."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Repair this malformed JSON according to schema hint.\n"
                        f"schema_hint={schema_hint}\n"
                        f"raw={raw_text}"
                    ),
                },
            ],
        )
        return self._extract_chat_content(payload)

    def _dump_parse_failure_artifact(
        self,
        *,
        stage: str,
        model: str,
        image_uri: str | None,
        candidate_concepts: list[str] | None,
        metadata: dict[str, Any] | None,
        error: Exception,
        raw_content: str | None,
        repaired_content: str | None,
        schema_hint: str | None,
    ) -> None:
        if not self.settings.mm_debug_dump_on_parse_failure:
            return
        try:
            dump_dir = Path(self.settings.mm_debug_dump_dir)
            dump_dir.mkdir(parents=True, exist_ok=True)
            ts = time.strftime("%Y%m%d-%H%M%S")
            artifact_path = dump_dir / f"{stage}-{ts}-{uuid.uuid4().hex[:8]}.json"
            max_chars = max(256, int(self.settings.mm_debug_dump_max_chars))
            payload = {
                "stage": stage,
                "model": model,
                "error": str(error),
                "image_uri": image_uri,
                "candidate_concepts": candidate_concepts or [],
                "metadata": metadata or {},
                "schema_hint": self._truncate_debug_text(schema_hint, max_chars),
                "raw_content": self._truncate_debug_text(raw_content, max_chars),
                "repaired_content": self._truncate_debug_text(repaired_content, max_chars),
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            artifact_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.warning("saved parse failure artifact: %s", artifact_path)
        except Exception as dump_exc:
            logger.warning("failed to write parse failure artifact: %s", dump_exc)

    @staticmethod
    def _coerce_reasoning_payload(payload: Any) -> Any:
        """Keep useful model output when local servers return reasoning as plain text."""
        if not isinstance(payload, dict):
            return payload
        out = dict(payload)
        reasoning = out.get("reasoning")
        if reasoning is None:
            out["reasoning"] = {}
        elif not isinstance(reasoning, dict):
            out["reasoning"] = {"text": str(reasoning)}
        return out

    @staticmethod
    def _truncate_debug_text(text: str | None, limit: int) -> str | None:
        if text is None:
            return None
        if len(text) <= limit:
            return text
        head = text[:limit]
        return f"{head}\n...[truncated {len(text) - limit} chars]"

    def _clip_only_evidence_fallback(
        self,
        candidate_concepts: list[str],
        reason: str,
    ) -> dict[str, Any]:
        ts = time.time_ns()
        semantic_items = [
            {
                "evidence_id": f"clip-fallback-{concept}-{ts}",
                "concept": concept,
                "status": "uncertain",
                "confidence": 0.5,
                "source": "clip_only_fallback",
                "evidence_text": reason,
                "evidence_scope": "patch",
                "geometry_level": "none",
                "spatial_verified": False,
                "patch_bbox": None,
            }
            for concept in candidate_concepts
        ]
        return EvidenceExtractOutput(
            semantic_evidence=semantic_items,
            relation_evidence=[],
            unresolved_terms=[],
            reasoning={"fallback": "clip_only", "reason": reason},
        ).model_dump()

    @staticmethod
    def _relation_to_payload(item: RelationEvidence) -> dict[str, Any]:
        return {
            "source_concept": item.source_concept,
            "relation": item.relation,
            "target_concept": item.target_concept,
            "confidence": item.confidence,
            "provenance": item.provenance,
            "status": item.status,
            "relation_id": item.relation_id,
            "patch_id": item.patch_id,
            "source_evidence_id": item.source_evidence_id,
            "target_evidence_id": item.target_evidence_id,
            "source": item.source,
            "evidence_text": item.evidence_text,
            "run_id": item.run_id,
            "model_version": item.model_version,
            "evidence_level": item.evidence_level,
            "spatial_verified": item.spatial_verified,
            "relation_basis": item.relation_basis,
            "geometry_level": item.geometry_level,
        }

    @staticmethod
    def _semantic_evidence_to_payload(item: SemanticEvidence) -> dict[str, Any]:
        return {
            "evidence_id": item.evidence_id,
            "concept": item.concept,
            "status": item.status,
            "confidence": item.confidence,
            "patch_id": item.patch_id,
            "run_id": item.run_id,
            "prompt_version": item.prompt_version,
            "raw_label": item.raw_label,
            "evidence_text": item.evidence_text,
            "location_region": item.location_region,
            "bbox": item.bbox,
            "geometry_level": item.geometry_level,
            "evidence_scope": item.evidence_scope,
            "spatial_verified": item.spatial_verified,
            "patch_bbox": item.patch_bbox,
            "model_version": item.model_version,
            "source": item.source,
            "clip_score": item.clip_score,
            "mllm_score": item.mllm_score,
            "metadata_score": item.metadata_score,
            "quality_score": item.quality_score,
            "fused_confidence": item.fused_confidence,
            "concept_type": item.concept_type,
            "concept_negative": item.concept_negative,
        }

    @staticmethod
    def _normalize_terms(raw: Any) -> list[str]:
        if not isinstance(raw, list):
            return []
        out: list[str] = []
        seen: set[str] = set()
        for item in raw:
            token = normalize_token(item)
            if not token or token in seen:
                continue
            seen.add(token)
            out.append(token)
        return out

    def _normalize_concepts(self, raw: Any) -> list[str]:
        return self._normalize_terms(raw)

    @staticmethod
    def _normalize_open_semantic_terms(raw: Any, *, max_terms: int) -> list[dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in raw:
            if not isinstance(item, dict):
                continue
            term = normalize_token(item.get("term") or item.get("label") or item.get("name"))
            if not term or term in seen:
                continue
            seen.add(term)
            score_raw = item.get("mllm_score", item.get("confidence", 0.5))
            try:
                mllm_score = float(score_raw)
            except Exception:
                mllm_score = 0.5
            out.append(
                {
                    "term": term,
                    "raw_label": str(item.get("raw_label") or item.get("term") or term),
                    "mllm_score": max(0.0, min(1.0, mllm_score)),
                    "evidence_text": (
                        str(item.get("evidence_text")) if item.get("evidence_text") is not None else None
                    ),
                    "location_region": (
                        str(item.get("location_region")) if item.get("location_region") is not None else None
                    ),
                }
            )
            if len(out) >= max_terms:
                break
        return out

    def _normalize_relation_items(self, raw: Any, provenance: str) -> list[RelationEvidence]:
        if not isinstance(raw, list):
            return []
        out: list[RelationEvidence] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            source = item.get("source_concept") or item.get("source_atom") or item.get("subject") or item.get("head")
            relation = item.get("relation") or item.get("predicate")
            target = item.get("target_concept") or item.get("target_atom") or item.get("object") or item.get("tail")
            confidence_value = item.get("confidence")
            confidence = float(confidence_value) if isinstance(confidence_value, (int, float)) else None
            status = normalize_token(item.get("status")) or "present"
            basis_value = item.get("relation_basis")
            evidence_level_value = item.get("evidence_level")
            geometry_level_value = item.get("geometry_level")
            spatial_verified_value = item.get("spatial_verified")
            normalized = canonicalize_relation(
                source_concept=source,
                relation=relation,
                target_concept=target,
                confidence=confidence,
                provenance=provenance,
                status=status,
            )
            if normalized is not None:
                normalized.relation_id = (
                    str(item.get("relation_id"))
                    if item.get("relation_id") is not None
                    else str(uuid.uuid4())
                )
                normalized.patch_id = str(item.get("patch_id")) if item.get("patch_id") is not None else None
                normalized.source_evidence_id = (
                    str(item.get("source_evidence_id"))
                    if item.get("source_evidence_id") is not None
                    else None
                )
                normalized.target_evidence_id = (
                    str(item.get("target_evidence_id"))
                    if item.get("target_evidence_id") is not None
                    else None
                )
                normalized.source = str(item.get("source")) if item.get("source") is not None else provenance
                normalized.evidence_text = str(item.get("evidence_text")) if item.get("evidence_text") is not None else None
                normalized.run_id = str(item.get("run_id")) if item.get("run_id") is not None else None
                normalized.model_version = (
                    str(item.get("model_version")) if item.get("model_version") is not None else None
                )
                normalized.evidence_level = (
                    str(evidence_level_value) if evidence_level_value is not None else "semantic"
                )
                normalized.spatial_verified = bool(spatial_verified_value) if spatial_verified_value is not None else False
                normalized.relation_basis = (
                    str(basis_value)
                    if basis_value is not None
                    else ("metadata" if provenance == "metadata" else "mllm_text")
                )
                normalized.geometry_level = (
                    str(geometry_level_value) if geometry_level_value is not None else "none"
                )
                out.append(normalized)
        return dedupe_relations(out)

    def _normalize_semantic_evidence_items(
        self,
        raw: Any,
        candidate_concepts: list[str],
        provenance: str,
    ) -> list[SemanticEvidence]:
        if not isinstance(raw, list):
            return []
        candidate_lookup = {normalize_token(item): normalize_token(item) for item in candidate_concepts}
        out: list[SemanticEvidence] = []
        seen: set[str] = set()
        for item in raw:
            if not isinstance(item, dict):
                continue
            concept_raw = normalize_token(item.get("concept") or item.get("label") or item.get("name"))
            concept = candidate_lookup.get(concept_raw)
            if concept is None:
                continue
            if concept in seen:
                continue
            seen.add(concept)
            status = normalize_token(item.get("status")) or "uncertain"
            if status not in {"present", "absent", "uncertain"}:
                status = "uncertain"
            confidence_raw = item.get("confidence")
            confidence = float(confidence_raw) if isinstance(confidence_raw, (int, float)) else 0.5
            evidence_id = str(item.get("evidence_id") or f"{provenance}:{concept}:{time.time_ns()}")
            per_item_patch_bbox = (
                [float(x) for x in item.get("patch_bbox")]
                if isinstance(item.get("patch_bbox"), list)
                else None
            )
            geometry_level = str(item.get("geometry_level")) if item.get("geometry_level") is not None else None
            if not geometry_level:
                geometry_level = "patch" if per_item_patch_bbox is not None else "none"
            out.append(
                SemanticEvidence(
                    evidence_id=evidence_id,
                    concept=concept,
                    status=status,
                    confidence=confidence,
                    patch_id=str(item.get("patch_id")) if item.get("patch_id") is not None else None,
                    run_id=str(item.get("run_id")) if item.get("run_id") is not None else None,
                    prompt_version=str(item.get("prompt_version")) if item.get("prompt_version") is not None else None,
                    raw_label=str(item.get("raw_label")) if item.get("raw_label") is not None else concept_raw,
                    evidence_text=str(item.get("evidence_text")) if item.get("evidence_text") is not None else None,
                    location_region=(
                        str(item.get("location_region")) if item.get("location_region") is not None else None
                    ),
                    bbox=None,
                    geometry_level=geometry_level,
                    evidence_scope=str(item.get("evidence_scope")) if item.get("evidence_scope") is not None else "patch",
                    spatial_verified=bool(item.get("spatial_verified", False)),
                    patch_bbox=per_item_patch_bbox,
                    model_version=self.settings.mm_vision_model,
                    source=provenance,
                    clip_score=float(item["clip_score"]) if isinstance(item.get("clip_score"), (int, float)) else None,
                    mllm_score=float(item["mllm_score"]) if isinstance(item.get("mllm_score"), (int, float)) else None,
                )
            )
        return out

    @staticmethod
    def _extract_embedding(payload: dict[str, Any]) -> list[float]:
        if isinstance(payload.get("embedding"), list):
            return [float(x) for x in payload["embedding"]]

        data = payload.get("data")
        if isinstance(data, list) and data and isinstance(data[0], dict):
            emb = data[0].get("embedding")
            if isinstance(emb, list):
                return [float(x) for x in emb]

        raise RuntimeError("No embedding found in response.")

    def _validate_embedding_dim(self, embedding: list[float]) -> None:
        if self.settings.clip_embedding_dim > 0 and len(embedding) != self.settings.clip_embedding_dim:
            raise RuntimeError(
                f"CLIP embedding dimension mismatch: expected {self.settings.clip_embedding_dim}, got {len(embedding)}"
            )

    def _to_image_data_url_if_local(self, image_uri: str) -> str:
        if image_uri.startswith("http://") or image_uri.startswith("https://") or image_uri.startswith("data:"):
            return image_uri
        path = Path(image_uri)
        if not path.exists() or not path.is_file():
            return image_uri
        try:
            from PIL import Image  # type: ignore
        except ImportError:
            content = path.read_bytes()
            b64 = base64.b64encode(content).decode("ascii")
            mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            return f"data:{mime};base64,{b64}"

        with Image.open(path) as img:
            rgb = img.convert("RGB")
            max_side = max(1, self.settings.mm_vision_max_image_side)
            rgb.thumbnail((max_side, max_side))
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"
