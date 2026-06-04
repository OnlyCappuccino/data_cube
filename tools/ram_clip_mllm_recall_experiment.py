from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.semantic_graph import normalize_token
from app.services.vector_math import cosine_similarity


LOGGER = logging.getLogger("ram_clip_mllm_recall")


class GatewayClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 300.0,
        max_attempts: int = 3,
        retry_sleep_seconds: float = 2.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max(1, int(max_attempts))
        self.retry_sleep_seconds = max(0.0, float(retry_sleep_seconds))

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        last_error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = httpx.post(url, json=payload, timeout=self.timeout_seconds)
                response.raise_for_status()
                body = response.json()
                if not isinstance(body, dict):
                    raise RuntimeError(f"Gateway returned non-object JSON from {path}.")
                return body
            except Exception as exc:
                last_error = exc
                if attempt >= self.max_attempts:
                    raise
                LOGGER.warning(
                    "gateway call failed, retrying path=%s attempt=%s/%s error=%s",
                    path,
                    attempt,
                    self.max_attempts,
                    exc,
                )
                time.sleep(self.retry_sleep_seconds * attempt)
        raise RuntimeError(f"Gateway call failed: {last_error}")

    def extract_open_terms(self, image_uri: str, metadata: dict[str, Any], max_terms: int) -> list[dict[str, Any]]:
        payload = self.post(
            "/internal/extract_open_semantic_terms",
            {"image_uri": image_uri, "metadata": metadata, "max_terms": max_terms},
        )
        terms = payload.get("terms", [])
        return [item for item in terms if isinstance(item, dict)] if isinstance(terms, list) else []

    def verify_candidate_terms(
        self,
        image_uri: str,
        metadata: dict[str, Any],
        candidate_terms: list[str],
    ) -> list[dict[str, Any]]:
        if not candidate_terms:
            return []
        payload = self.post(
            "/internal/extract_semantic_evidence",
            {
                "image_uri": image_uri,
                "metadata": metadata,
                "candidate_concepts": candidate_terms,
            },
        )
        evidence = payload.get("semantic_evidence", [])
        return [item for item in evidence if isinstance(item, dict)] if isinstance(evidence, list) else []

    def embed_image(self, image_uri: str) -> list[float]:
        payload = self.post("/internal/embed_image", {"image_uri": image_uri})
        embedding = payload.get("embedding")
        if not isinstance(embedding, list):
            raise RuntimeError("Gateway returned invalid image embedding.")
        return [float(value) for value in embedding]

    def embed_text(self, text: str) -> list[float]:
        payload = self.post("/internal/embed_text", {"text": text})
        embedding = payload.get("embedding")
        if not isinstance(embedding, list):
            raise RuntimeError("Gateway returned invalid text embedding.")
        return [float(value) for value in embedding]


class TextEmbeddingCache:
    def __init__(self, path: Path | None, *, refresh: bool = False) -> None:
        self.path = path
        self.items: dict[str, list[float]] = {}
        if path is None or refresh or not path.exists():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            LOGGER.warning("failed to read text embedding cache path=%s error=%s", path, exc)
            return
        if isinstance(raw, dict):
            raw_items = raw.get("items", raw)
            if isinstance(raw_items, dict):
                for key, value in raw_items.items():
                    if isinstance(key, str) and isinstance(value, list):
                        try:
                            self.items[key] = [float(x) for x in value]
                        except Exception:
                            continue

    def get(self, text: str) -> list[float] | None:
        return self.items.get(text)

    def set(self, text: str, embedding: list[float]) -> None:
        self.items[text] = embedding

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"items": self.items}
        self.path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def normalized_clip_score(image_embedding: list[float], text_embedding: list[float]) -> float:
    return clamp_unit((cosine_similarity(image_embedding, text_embedding) + 1.0) / 2.0)


def read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return data


def resolve_input_path(path_text: str, *, data_root: Path) -> Path:
    normalized = path_text.replace("\\", "/").strip()
    candidates: list[Path] = []
    path = Path(path_text)
    if path.is_absolute():
        candidates.append(path)
    if normalized.startswith("/data/"):
        candidates.append(data_root / normalized.removeprefix("/data/").lstrip("/"))
    candidates.append(ROOT / normalized.lstrip("/"))
    candidates.append(Path(normalized))
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except FileNotFoundError:
            continue
        if resolved.exists():
            return resolved
    raise FileNotFoundError(f"Input path not found: {path_text}")


def resolve_image_uri_for_gateway(image_uri: str, *, data_root: Path, rewrite_data_paths: bool) -> str:
    if not rewrite_data_paths:
        return image_uri
    normalized = image_uri.replace("\\", "/").strip()
    if normalized.startswith("/data/"):
        local_path = data_root / normalized.removeprefix("/data/").lstrip("/")
        return str(local_path.resolve())
    return image_uri


def load_manifest(path: Path) -> list[dict[str, Any]]:
    data = read_json(path)
    samples = data.get("samples")
    if not isinstance(samples, list):
        raise ValueError(f"Manifest must contain samples list: {path}")
    out: list[dict[str, Any]] = []
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            LOGGER.warning("skip non-object sample index=%s", index)
            continue
        if not sample.get("image_uri"):
            LOGGER.warning("skip sample without image_uri index=%s", index)
            continue
        out.append(sample)
    return out


def load_ram_vocab(tag_path: Path, threshold_path: Path) -> list[dict[str, Any]]:
    tags = tag_path.read_text(encoding="utf-8-sig").splitlines()
    thresholds = threshold_path.read_text(encoding="utf-8-sig").splitlines()
    if len(tags) != len(thresholds):
        raise ValueError(
            f"RAM tag/threshold line count mismatch: tags={len(tags)} thresholds={len(thresholds)}"
        )
    vocab: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, (tag_raw, threshold_raw) in enumerate(zip(tags, thresholds)):
        tag = tag_raw.strip()
        if not tag:
            continue
        term = normalize_token(tag)
        if not term or term in seen:
            continue
        try:
            threshold = clamp_unit(float(threshold_raw.strip()))
        except Exception:
            threshold = 0.65
        seen.add(term)
        vocab.append(
            {
                "index": index,
                "tag": tag,
                "term": term,
                "threshold": threshold,
            }
        )
    return vocab


def get_text_embedding(
    gateway: GatewayClient,
    cache: TextEmbeddingCache,
    text: str,
    *,
    save_every: int,
    counter: list[int],
) -> list[float]:
    cached = cache.get(text)
    if cached is not None:
        return cached
    embedding = gateway.embed_text(text)
    cache.set(text, embedding)
    counter[0] += 1
    if save_every > 0 and counter[0] % save_every == 0:
        cache.save()
        LOGGER.info("saved text embedding cache new_embeddings=%s", counter[0])
    return embedding


def precompute_ram_text_embeddings(
    gateway: GatewayClient,
    cache: TextEmbeddingCache,
    vocab: list[dict[str, Any]],
    *,
    save_every: int,
) -> dict[str, list[float]]:
    counter = [0]
    embeddings: dict[str, list[float]] = {}
    for index, item in enumerate(vocab, start=1):
        term = str(item["term"])
        embeddings[term] = get_text_embedding(
            gateway,
            cache,
            term,
            save_every=save_every,
            counter=counter,
        )
        if index % 250 == 0:
            LOGGER.info("RAM text embeddings ready %s/%s", index, len(vocab))
    cache.save()
    return embeddings


def normalize_mllm_terms(raw_terms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    best_by_term: dict[str, dict[str, Any]] = {}
    for raw in raw_terms:
        term = normalize_token(raw.get("term") or raw.get("raw_label"))
        if not term:
            continue
        try:
            mllm_score = clamp_unit(float(raw.get("mllm_score", raw.get("confidence", 0.5))))
        except Exception:
            mllm_score = 0.5
        item = {
            "term": term,
            "raw_label": str(raw.get("raw_label") or raw.get("term") or term),
            "mllm_score": mllm_score,
            "evidence_text": raw.get("evidence_text"),
            "location_region": raw.get("location_region"),
            "source": "mllm_first_pass",
        }
        current = best_by_term.get(term)
        if current is None or mllm_score > float(current.get("mllm_score", 0.0)):
            best_by_term[term] = item
    out.extend(best_by_term.values())
    out.sort(key=lambda item: float(item.get("mllm_score", 0.0)), reverse=True)
    return out


def check_mllm_terms_with_clip(
    *,
    image_embedding: list[float],
    mllm_terms: list[dict[str, Any]],
    text_embeddings: dict[str, list[float]],
    support_threshold: float,
    weak_threshold: float,
) -> list[dict[str, Any]]:
    checked: list[dict[str, Any]] = []
    for item in mllm_terms:
        term = str(item["term"])
        embedding = text_embeddings.get(term)
        if embedding is None:
            continue
        clip_score = normalized_clip_score(image_embedding, embedding)
        if clip_score >= support_threshold:
            check_status = "clip_supported"
        elif clip_score >= weak_threshold:
            check_status = "clip_weak"
        else:
            check_status = "clip_rejected"
        checked.append({**item, "clip_score": round(clip_score, 6), "clip_check_status": check_status})
    return checked


def recall_ram_terms_with_clip(
    *,
    image_embedding: list[float],
    vocab: list[dict[str, Any]],
    ram_embeddings: dict[str, list[float]],
    clip_top_k: int,
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for item in vocab:
        term = str(item["term"])
        embedding = ram_embeddings.get(term)
        if embedding is None:
            continue
        score = normalized_clip_score(image_embedding, embedding)
        threshold = float(item["threshold"])
        scored.append(
            {
                "term": term,
                "raw_label": item["tag"],
                "ram_index": item["index"],
                "clip_score": round(score, 6),
                "ram_threshold": threshold,
                "passed_threshold": score >= threshold,
            }
        )
    scored.sort(key=lambda row: float(row["clip_score"]), reverse=True)
    recalled: list[dict[str, Any]] = []
    for rank, item in enumerate(scored, start=1):
        selected_by_rank = rank <= clip_top_k
        selected_by_threshold = bool(item["passed_threshold"])
        if not selected_by_rank and not selected_by_threshold:
            continue
        recalled.append(
            {
                **item,
                "rank": rank,
                "selected_by": (
                    "threshold_and_top_k"
                    if selected_by_threshold and selected_by_rank
                    else "threshold"
                    if selected_by_threshold
                    else "top_k"
                ),
            }
        )
    return recalled


def parse_verification_evidence(
    evidence: list[dict[str, Any]],
    *,
    present_threshold: float,
    uncertain_threshold: float,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in evidence:
        term = normalize_token(item.get("concept") or item.get("term") or item.get("raw_label"))
        if not term:
            continue
        raw_confidence = item.get("fused_confidence", item.get("confidence", item.get("mllm_score", 0.0)))
        try:
            confidence = clamp_unit(float(raw_confidence))
        except Exception:
            confidence = 0.0
        raw_status = str(item.get("status") or "").lower().strip()
        if raw_status == "present" and confidence >= present_threshold:
            status = "present"
        elif raw_status == "absent" or confidence < uncertain_threshold:
            status = "absent"
        else:
            status = "uncertain"
        out.append(
            {
                "term": term,
                "raw_label": str(item.get("raw_label") or item.get("concept") or term),
                "verify_status": status,
                "verify_confidence": round(confidence, 6),
                "evidence_text": item.get("evidence_text"),
                "location_region": item.get("location_region"),
                "source": "mllm_second_pass_verify",
            }
        )
    out.sort(key=lambda row: float(row.get("verify_confidence", 0.0)), reverse=True)
    return out


def build_csv_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base = {
        "patch_id": record.get("patch_id"),
        "image_uri": record.get("image_uri"),
        "gateway_image_uri": record.get("gateway_image_uri"),
    }
    for item in record.get("clip_checked_mllm_terms", []):
        rows.append(
            {
                **base,
                "stage": "mllm_first_clip_checked",
                "term": item.get("term"),
                "raw_label": item.get("raw_label"),
                "mllm_score": item.get("mllm_score"),
                "clip_score": item.get("clip_score"),
                "ram_threshold": "",
                "status": item.get("clip_check_status"),
                "rank": "",
                "selected_by": "",
                "is_clip_missing_candidate": False,
                "is_final": True,
            }
        )
    for item in record.get("clip_missing_candidates", []):
        rows.append(
            {
                **base,
                "stage": "clip_missing_candidate",
                "term": item.get("term"),
                "raw_label": item.get("raw_label"),
                "mllm_score": "",
                "clip_score": item.get("clip_score"),
                "ram_threshold": item.get("ram_threshold"),
                "status": "candidate",
                "rank": item.get("rank"),
                "selected_by": item.get("selected_by"),
                "is_clip_missing_candidate": True,
                "is_final": False,
            }
        )
    for item in record.get("mllm_verified_missing_terms", []):
        rows.append(
            {
                **base,
                "stage": "mllm_second_pass_verify",
                "term": item.get("term"),
                "raw_label": item.get("raw_label"),
                "mllm_score": item.get("verify_confidence"),
                "clip_score": item.get("clip_score"),
                "ram_threshold": item.get("ram_threshold"),
                "status": item.get("verify_status"),
                "rank": item.get("rank"),
                "selected_by": item.get("selected_by"),
                "is_clip_missing_candidate": True,
                "is_final": item.get("verify_status") == "present",
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> None:
    data_root = resolve_input_path(str(args.data_root), data_root=ROOT / "data")
    manifest_path = resolve_input_path(args.manifest, data_root=data_root)
    tag_path = resolve_input_path(args.ram_tags, data_root=data_root)
    threshold_path = resolve_input_path(args.ram_thresholds, data_root=data_root)
    output_jsonl = Path(args.output_jsonl).resolve()
    output_csv = Path(args.output_csv).resolve() if args.output_csv else None
    cache_path = Path(args.text_embedding_cache).resolve() if args.text_embedding_cache else None

    gateway = GatewayClient(
        args.model_gateway_url,
        timeout_seconds=args.timeout_seconds,
        max_attempts=args.max_attempts,
        retry_sleep_seconds=args.retry_sleep_seconds,
    )
    samples = load_manifest(manifest_path)
    if args.limit and args.limit > 0:
        samples = samples[: args.limit]
    vocab = load_ram_vocab(tag_path, threshold_path)
    LOGGER.info("loaded manifest samples=%s path=%s", len(samples), manifest_path)
    LOGGER.info("loaded RAM vocab size=%s tags=%s thresholds=%s", len(vocab), tag_path, threshold_path)

    cache = TextEmbeddingCache(cache_path, refresh=args.refresh_text_embedding_cache)
    ram_embeddings = precompute_ram_text_embeddings(
        gateway,
        cache,
        vocab,
        save_every=args.cache_save_every,
    )

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    csv_rows: list[dict[str, Any]] = []
    with output_jsonl.open("w", encoding="utf-8") as jsonl_handle:
        for index, sample in enumerate(samples):
            image_uri = str(sample["image_uri"])
            patch_id = str(sample.get("patch_id") or f"sample-{index}")
            metadata = sample.get("metadata") if isinstance(sample.get("metadata"), dict) else {}
            metadata = dict(metadata)
            metadata.setdefault("patch_id", patch_id)
            gateway_image_uri = resolve_image_uri_for_gateway(
                image_uri,
                data_root=data_root,
                rewrite_data_paths=not args.no_rewrite_data_paths,
            )
            LOGGER.info("processing %s/%s patch_id=%s", index + 1, len(samples), patch_id)

            image_embedding = gateway.embed_image(gateway_image_uri)
            mllm_first_terms = normalize_mllm_terms(
                gateway.extract_open_terms(
                    gateway_image_uri,
                    metadata,
                    max_terms=args.max_mllm_terms,
                )
            )
            term_embedding_counter = [0]
            mllm_term_embeddings: dict[str, list[float]] = {}
            for item in mllm_first_terms:
                term = str(item["term"])
                mllm_term_embeddings[term] = get_text_embedding(
                    gateway,
                    cache,
                    term,
                    save_every=args.cache_save_every,
                    counter=term_embedding_counter,
                )
            clip_checked_mllm_terms = check_mllm_terms_with_clip(
                image_embedding=image_embedding,
                mllm_terms=mllm_first_terms,
                text_embeddings=mllm_term_embeddings,
                support_threshold=args.clip_support_threshold,
                weak_threshold=args.clip_weak_threshold,
            )

            clip_recalled_terms = recall_ram_terms_with_clip(
                image_embedding=image_embedding,
                vocab=vocab,
                ram_embeddings=ram_embeddings,
                clip_top_k=args.clip_top_k,
            )
            mllm_term_set = {str(item["term"]) for item in mllm_first_terms}
            missing_candidates = [
                item
                for item in clip_recalled_terms
                if str(item.get("term")) not in mllm_term_set
            ][: args.max_verify_candidates]
            verify_terms = [str(item["term"]) for item in missing_candidates]
            raw_verification = gateway.verify_candidate_terms(
                gateway_image_uri,
                metadata,
                verify_terms,
            )
            verified = parse_verification_evidence(
                raw_verification,
                present_threshold=args.verify_present_threshold,
                uncertain_threshold=args.verify_uncertain_threshold,
            )
            missing_by_term = {str(item["term"]): item for item in missing_candidates}
            verified_with_clip: list[dict[str, Any]] = []
            for item in verified:
                clip_item = missing_by_term.get(str(item["term"]), {})
                verified_with_clip.append({**clip_item, **item})

            verified_present_terms = [
                item for item in verified_with_clip if item.get("verify_status") == "present"
            ]
            final_term_map: dict[str, dict[str, Any]] = {
                str(item["term"]): {**item, "final_source": "mllm_first_pass"}
                for item in mllm_first_terms
            }
            for item in verified_present_terms:
                final_term_map[str(item["term"])] = {**item, "final_source": "clip_recall_mllm_verify"}
            final_terms = list(final_term_map.values())
            final_terms.sort(
                key=lambda item: float(
                    item.get("mllm_score", item.get("verify_confidence", item.get("clip_score", 0.0)))
                ),
                reverse=True,
            )

            record = {
                "patch_id": patch_id,
                "image_uri": image_uri,
                "gateway_image_uri": gateway_image_uri,
                "mllm_first_terms": mllm_first_terms,
                "clip_checked_mllm_terms": clip_checked_mllm_terms,
                "clip_recalled_terms": clip_recalled_terms[: args.clip_top_k],
                "clip_missing_candidates": missing_candidates,
                "mllm_verified_missing_terms": verified_with_clip,
                "final_terms": final_terms,
                "summary": {
                    "mllm_first_count": len(mllm_first_terms),
                    "clip_recalled_count": len(clip_recalled_terms),
                    "clip_missing_candidate_count": len(missing_candidates),
                    "mllm_verified_missing_present_count": len(verified_present_terms),
                    "final_count": len(final_terms),
                },
            }
            jsonl_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            jsonl_handle.flush()
            csv_rows.extend(build_csv_rows(record))

    cache.save()
    if output_csv is not None:
        write_csv(output_csv, csv_rows)
    LOGGER.info("done output_jsonl=%s output_csv=%s", output_jsonl, output_csv)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Offline ablation experiment: MLLM first-pass open recognition, "
            "RAM-CLIP semantic checking and missing-label recall, then MLLM second-pass verification."
        )
    )
    parser.add_argument("--manifest", required=True, help="Path to manifest JSON with samples[].")
    parser.add_argument("--ram-tags", required=True, help="Path to RAM tag list txt.")
    parser.add_argument("--ram-thresholds", required=True, help="Path to RAM per-tag threshold txt.")
    parser.add_argument("--model-gateway-url", default="http://127.0.0.1:8010")
    parser.add_argument("--data-root", default=str(ROOT / "data"))
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--output-csv", default="")
    parser.add_argument("--text-embedding-cache", default=str(ROOT / "runtime" / "ram_clip_text_embedding_cache.json"))
    parser.add_argument("--refresh-text-embedding-cache", action="store_true")
    parser.add_argument("--cache-save-every", type=int, default=100)
    parser.add_argument("--max-mllm-terms", type=int, default=12)
    parser.add_argument("--clip-top-k", type=int, default=50)
    parser.add_argument("--max-verify-candidates", type=int, default=24)
    parser.add_argument("--clip-support-threshold", type=float, default=0.65)
    parser.add_argument("--clip-weak-threshold", type=float, default=0.45)
    parser.add_argument("--verify-present-threshold", type=float, default=0.65)
    parser.add_argument("--verify-uncertain-threshold", type=float, default=0.45)
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--retry-sleep-seconds", type=float, default=2.0)
    parser.add_argument("--limit", type=int, default=0, help="Optional smoke limit. 0 means all samples.")
    parser.add_argument(
        "--no-rewrite-data-paths",
        action="store_true",
        help="Do not rewrite manifest image_uri starting with /data/ to local --data-root paths.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    run(args)


if __name__ == "__main__":
    main()
