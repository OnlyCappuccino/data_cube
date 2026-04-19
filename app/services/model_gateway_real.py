from __future__ import annotations

import base64
import io
import json
import logging
import mimetypes
import re
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.domain import AtomRelation
from app.services.semantic_graph import (
    canonicalize_atom,
    canonicalize_atoms,
    canonicalize_relation,
    dedupe_relations,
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

    mm_vision_base_url: str = "http://host.docker.internal:11434/v1"
    mm_vision_api_key: str = "EMPTY"
    mm_vision_model: str = "qwen2.5vl:7b"
    mm_vision_timeout_seconds: float = 120.0
    mm_vision_max_image_side: int = 1024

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
    required_atoms: list[str] = Field(default_factory=list)
    excluded_atoms: list[str] = Field(default_factory=list)
    reasoning: dict[str, Any] = Field(default_factory=dict)


class ExtractOutput(BaseModel):
    atoms: list[str] = Field(default_factory=list)
    reasoning: dict[str, Any] = Field(default_factory=dict)


class RelationExtractOutput(BaseModel):
    relations: list[dict[str, Any]] = Field(default_factory=list)
    reasoning: dict[str, Any] = Field(default_factory=dict)


class RemoteClipRuntime:
    def __init__(self, torch_module, processor, tokenizer, model, device: str):
        self.torch = torch_module
        self.processor = processor
        self.tokenizer = tokenizer
        self.model = model
        self.device = device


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
            "required_atoms (string[]), excluded_atoms (string[]), "
            "required_relations (object[]), excluded_relations (object[]), reasoning (object). "
            "Relation object keys: source_atom, relation, target_atom, confidence (optional). "
            "Atoms must be concise snake_case semantic tags."
        )
        payload = self._call_chat_completion(
            base_url=self.settings.mm_text_base_url,
            api_key=self.settings.mm_text_api_key,
            model=self.settings.mm_text_model,
            timeout=self.settings.mm_text_timeout_seconds,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": text},
            ],
        )
        raw_content = self._extract_chat_content(payload)
        parsed = self._parse_json_content(raw_content)
        required_atoms, dropped_required = canonicalize_atoms(
            [self._normalize_atom(x) for x in parsed.get("required_atoms", [])]
        )
        excluded_atoms, dropped_excluded = canonicalize_atoms(
            [self._normalize_atom(x) for x in parsed.get("excluded_atoms", [])]
        )

        required_relations = self._normalize_relation_items(parsed.get("required_relations"), provenance="mm_text")
        excluded_relations = self._normalize_relation_items(parsed.get("excluded_relations"), provenance="mm_text")
        if not required_relations:
            required_relations = parse_relation_constraints_from_query_text(text)

        output = DecomposeOutput.model_validate(
            {
                "required_atoms": required_atoms,
                "excluded_atoms": excluded_atoms,
                "reasoning": {
                    **(parsed.get("reasoning", {}) if isinstance(parsed.get("reasoning"), dict) else {}),
                    "dropped_required_atoms": dropped_required,
                    "dropped_excluded_atoms": dropped_excluded,
                },
            }
        )
        result = output.model_dump()
        result["required_relations"] = [self._relation_to_payload(item) for item in required_relations]
        result["excluded_relations"] = [self._relation_to_payload(item) for item in excluded_relations]
        return result

    def extract_atomic_semantics(
        self,
        image_uri: str,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        prompt = (
            "You are a geospatial vision parser. Return JSON only with keys: "
            "atoms (string[]) and reasoning (object). "
            "Atoms must be concise snake_case semantic tags."
        )
        image_url = self._to_image_data_url_if_local(image_uri)
        metadata_text = json.dumps(metadata, ensure_ascii=False)

        payload = self._call_chat_completion(
            base_url=self.settings.mm_vision_base_url,
            api_key=self.settings.mm_vision_api_key,
            model=self.settings.mm_vision_model,
            timeout=self.settings.mm_vision_timeout_seconds,
            messages=[
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"metadata={metadata_text}",
                        },
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                },
            ],
        )
        raw_content = self._extract_chat_content(payload)
        parsed = self._parse_json_content(raw_content)
        canonical_atoms, dropped = canonicalize_atoms(
            [self._normalize_atom(x) for x in parsed.get("atoms", [])]
        )
        output = ExtractOutput.model_validate(
            {
                "atoms": canonical_atoms,
                "reasoning": {
                    **(parsed.get("reasoning", {}) if isinstance(parsed.get("reasoning"), dict) else {}),
                    "dropped_atoms": dropped,
                },
            }
        )
        return output.model_dump()

    def extract_atom_relations(
        self,
        image_uri: str,
        metadata: dict[str, Any],
        atoms: list[str],
    ) -> dict[str, Any]:
        prompt = (
            "You are a geospatial scene relation parser. Return JSON only with keys: "
            "relations (object[]) and reasoning (object). "
            "Each relation object must have source_atom, relation, target_atom, confidence(optional). "
            "Use concise snake_case relation names like inundates, adjacent_to, overlaps, inside, contains, near."
        )
        image_url = self._to_image_data_url_if_local(image_uri)
        metadata_text = json.dumps(metadata, ensure_ascii=False)
        atoms_text = json.dumps(atoms, ensure_ascii=False)
        payload = self._call_chat_completion(
            base_url=self.settings.mm_vision_base_url,
            api_key=self.settings.mm_vision_api_key,
            model=self.settings.mm_vision_model,
            timeout=self.settings.mm_vision_timeout_seconds,
            messages=[
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"known_atoms={atoms_text}\nmetadata={metadata_text}"},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                },
            ],
        )
        raw_content = self._extract_chat_content(payload)
        parsed = self._parse_json_content(raw_content)
        relations = self._normalize_relation_items(parsed.get("relations"), provenance="mm_vision")
        output = RelationExtractOutput.model_validate(
            {
                "relations": [self._relation_to_payload(rel) for rel in relations],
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
                from transformers import CLIPProcessor  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "RemoteCLIP local backend requires torch, transformers, and open-clip-torch. "
                    "Install with: pip install -e '.[ml]'"
                ) from exc

            device = self._resolve_clip_device(torch)
            model_name, checkpoint_path = self._resolve_remoteclip_model_spec()
            logger.info(
                "Loading CLIP processor: processor_id=%s cache_dir=%s",
                self.settings.clip_processor_id,
                self.settings.clip_cache_dir or "<default>",
            )
            processor = CLIPProcessor.from_pretrained(
                self.settings.clip_processor_id,
                cache_dir=self.settings.clip_cache_dir,
            )
            logger.info(
                "Loading CLIP model: model_id=%s model_name=%s checkpoint=%s",
                self.settings.clip_model_id,
                model_name,
                checkpoint_path,
            )
            model = open_clip.create_model(model_name).to(device)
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
        inputs = runtime.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"]
        if hasattr(pixel_values, "to"):
            pixel_values = pixel_values.to(runtime.device)
        with runtime.torch.no_grad():
            features = runtime.model.encode_image(pixel_values)
        normalized = self._normalize_features(runtime.torch, features)
        return normalized[0].detach().cpu().tolist()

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
        image_inputs = runtime.processor(images=dummy, return_tensors="pt")
        pixel_values = image_inputs["pixel_values"]
        if hasattr(pixel_values, "to"):
            pixel_values = pixel_values.to(runtime.device)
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

    def _call_chat_completion(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float,
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        url = self._join_url(base_url, "/chat/completions")
        body = {
            "model": model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": messages,
        }
        return self._post_json(url=url, api_key=api_key, timeout=timeout, body=body)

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
        message = choices[0].get("message", {})
        content = message.get("content")
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    txt = item.get("text")
                    if isinstance(txt, str):
                        parts.append(txt)
            content = "\n".join(parts)
        if not isinstance(content, str):
            raise RuntimeError("Chat completion content must be string.")
        return content

    @staticmethod
    def _parse_json_content(text: str) -> dict[str, Any]:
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

    @staticmethod
    def _normalize_atom(raw: Any) -> str:
        text = str(raw).strip().lower()
        text = re.sub(r"[^a-z0-9_]+", "_", text)
        text = re.sub(r"_+", "_", text).strip("_")
        return text

    @staticmethod
    def _relation_to_payload(item: AtomRelation) -> dict[str, Any]:
        return {
            "source_atom": item.source_atom,
            "relation": item.relation,
            "target_atom": item.target_atom,
            "confidence": item.confidence,
            "provenance": item.provenance,
        }

    def _normalize_relation_items(self, raw: Any, provenance: str) -> list[AtomRelation]:
        if not isinstance(raw, list):
            return []
        out: list[AtomRelation] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            source = item.get("source_atom") or item.get("subject") or item.get("head")
            relation = item.get("relation") or item.get("predicate")
            target = item.get("target_atom") or item.get("object") or item.get("tail")
            confidence_value = item.get("confidence")
            confidence = float(confidence_value) if isinstance(confidence_value, (int, float)) else None
            normalized = canonicalize_relation(
                source_atom=canonicalize_atom(source) or source,
                relation=relation,
                target_atom=canonicalize_atom(target) or target,
                confidence=confidence,
                provenance=provenance,
            )
            if normalized is not None:
                out.append(normalized)
        return dedupe_relations(out)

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
