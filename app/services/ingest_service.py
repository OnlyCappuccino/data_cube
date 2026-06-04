from __future__ import annotations

import logging
import json
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.db.task_store import TaskStore
from app.domain import PatchRecord, TaskCancelledError
from app.graph.base import GraphRepository
from app.services.data_cube_store import LocalDataCubeStore
from app.services.ingest_pipeline import IngestPipelineOptions, IngestPipelineProcessor
from app.services.model_gateway_client import ModelGateway
from app.services.ontology import Ontology
from app.services.semantic_evidence_builder import SemanticEvidenceBuilder
from app.services.semantic_graph import normalize_token
from app.services.stac_index import StacCatalogIndex

LOGGER = logging.getLogger(__name__)


class IngestService:
    def __init__(
        self,
        graph_repository: GraphRepository,
        model_gateway: ModelGateway,
        ontology: Ontology,
        evidence_builder: SemanticEvidenceBuilder,
        task_store: TaskStore,
        cube_store: LocalDataCubeStore,
        preprocessor: IngestPipelineProcessor | None = None,
        stac_index: StacCatalogIndex | None = None,
        model_concurrency: int = 1,
        use_label_metadata_for_evidence: bool = False,
    ) -> None:
        self.graph_repository = graph_repository
        self.model_gateway = model_gateway
        self.ontology = ontology
        self.evidence_builder = evidence_builder
        self.task_store = task_store
        self.cube_store = cube_store
        self.preprocessor = preprocessor or IngestPipelineProcessor(
            IngestPipelineOptions(cube_crs=cube_store.cube_crs)
        )
        self.stac_index = stac_index
        self.model_concurrency = max(1, int(model_concurrency))
        self.use_label_metadata_for_evidence = bool(use_label_metadata_for_evidence)
        self._blocked_label_metadata_keys = {
            "atoms",
            "concept_presence",
            "concepts",
            "excluded_concepts",
            "negative_concepts",
            "present_concepts",
            "required_concepts",
            "absent_concepts",
            "auto_labels",
            "official_label",
            "official_labels",
            "visual_gold_label",
            "visual_gold_labels",
            "gold_label",
            "gold_labels",
            "hard_negative_type",
            "is_flooded_building",
            "has_building",
            "has_flood_water",
            "has_shadow",
            "has_dark_roof",
            "has_cloud",
            "label_status",
            "visual_label",
            "official_is_flooded_building",
            "official_has_flood_water",
            "official_has_building",
            "hard_negative",
            "benchmark_label",
        }

    @staticmethod
    def _to_ratio(value: Any) -> float | None:
        if not isinstance(value, (int, float)):
            return None
        v = float(value)
        if np.isnan(v) or np.isinf(v):
            return None
        return max(0.0, min(1.0, v))

    @classmethod
    def _infer_invalid_ratio_from_array(cls, arr: np.ndarray) -> float:
        if arr.size == 0:
            return 1.0
        array = np.asarray(arr, dtype=np.float32)
        if array.ndim == 3:
            non_finite = ~np.isfinite(array).all(axis=2)
            all_zero = np.all(np.isclose(array, 0.0), axis=2)
        else:
            non_finite = ~np.isfinite(array)
            all_zero = np.isclose(array, 0.0)
        invalid = non_finite | all_zero
        if invalid.size == 0:
            return 1.0
        return max(0.0, min(1.0, float(np.count_nonzero(invalid) / invalid.size)))

    @staticmethod
    def _infer_geo_validity(metadata: dict[str, Any]) -> float:
        crs = metadata.get("crs")
        bbox = metadata.get("bbox")
        has_crs = isinstance(crs, str) and bool(crs.strip())
        has_bbox = (
            isinstance(bbox, (list, tuple))
            and len(bbox) == 4
            and all(isinstance(item, (int, float)) for item in bbox)
            and float(bbox[0]) < float(bbox[2])
            and float(bbox[1]) < float(bbox[3])
        )
        if has_crs and has_bbox:
            return 1.0
        if has_crs or has_bbox:
            return 0.5
        return 0.0

    @staticmethod
    def _infer_reproject_success_rate(report: dict[str, Any], arr: np.ndarray) -> float:
        gridding = report.get("gridding") if isinstance(report.get("gridding"), dict) else {}
        method = str(gridding.get("method") or "")
        output_shape = gridding.get("output_shape")
        output_shape_ok = (
            isinstance(output_shape, list)
            and len(output_shape) >= 2
            and all(isinstance(dim, (int, float)) and int(dim) > 0 for dim in output_shape[:2])
        )
        if method in {"rasterio-reproject", "fallback-nearest-grid"}:
            return 1.0 if output_shape_ok else 0.0
        if arr.size == 0:
            return 0.0
        finite_ratio = float(np.isfinite(arr).sum() / arr.size)
        return max(0.0, min(1.0, finite_ratio))

    def _backfill_quality_metadata(
        self,
        metadata: dict[str, Any],
        report: dict[str, Any],
        arr: np.ndarray,
    ) -> None:
        cloud_report = report.get("cloud_mask") if isinstance(report.get("cloud_mask"), dict) else {}
        cloud_ratio = self._to_ratio(metadata.get("cloud_ratio"))
        if cloud_ratio is None:
            cloud_ratio = self._to_ratio(cloud_report.get("masked_ratio"))
        metadata["cloud_ratio"] = 0.0 if cloud_ratio is None else cloud_ratio

        invalid_ratio = self._to_ratio(metadata.get("invalid_ratio"))
        if invalid_ratio is None:
            invalid_ratio = self._infer_invalid_ratio_from_array(arr)
        metadata["invalid_ratio"] = invalid_ratio

        geo_validity = self._to_ratio(metadata.get("geo_validity"))
        if geo_validity is None:
            geo_validity = self._infer_geo_validity(metadata)
        metadata["geo_validity"] = geo_validity

        reproject_success_rate = self._to_ratio(metadata.get("reproject_success_rate"))
        if reproject_success_rate is None:
            reproject_success_rate = self._infer_reproject_success_rate(report, arr)
        metadata["reproject_success_rate"] = reproject_success_rate

    def _sanitize_evidence_metadata(self, metadata: dict[str, Any]) -> dict[str, Any]:
        if self.use_label_metadata_for_evidence:
            return dict(metadata)
        sanitized: dict[str, Any] = {}
        for key, value in metadata.items():
            normalized_key = normalize_token(key)
            if normalized_key in self._blocked_label_metadata_keys:
                continue
            sanitized[key] = value
        return sanitized

    def process_manifest(
        self,
        manifest_path: str,
        should_cancel: Callable[[], bool] | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        def _check_cancel() -> None:
            if should_cancel is not None and should_cancel():
                raise TaskCancelledError("Task canceled by user.")

        _check_cancel()
        path = Path(manifest_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Manifest not found: {path}")

        data = json.loads(path.read_text(encoding="utf-8-sig"))
        samples = data.get("samples")
        if not isinstance(samples, list):
            raise ValueError("Manifest format invalid: expected key 'samples' as list.")
        total_count = len(samples)

        success_count = 0
        failure_count = 0
        failures: list[dict[str, str]] = []
        cube_writes: list[dict[str, Any]] = []
        pipeline_reports: list[dict[str, Any]] = []
        stac_items: list[dict[str, Any]] = []
        pending_futures: dict[Future[Any], dict[str, Any]] = {}

        def _emit_progress(
            current_index: int,
            current_patch_id: str | None = None,
            last_error: str | None = None,
            inflight_count: int | None = None,
        ) -> None:
            if progress_callback is None:
                return
            processed_count = success_count + failure_count
            progress_percent = (
                float(processed_count) / float(total_count) * 100.0
                if total_count > 0
                else 0.0
            )
            payload: dict[str, Any] = {
                "manifest_path": str(path),
                "total_count": total_count,
                "processed_count": processed_count,
                "success_count": success_count,
                "failure_count": failure_count,
                "progress_percent": round(progress_percent, 4),
                "current_index": current_index,
                "ingest_model_concurrency": self.model_concurrency,
                "in_flight_model_jobs": (
                    int(inflight_count) if inflight_count is not None else len(pending_futures)
                ),
            }
            if current_patch_id:
                payload["current_patch_id"] = current_patch_id
            if last_error:
                payload["last_error"] = last_error
            progress_callback(payload)

        def _finalize_future(done_future: Future[Any]) -> None:
            nonlocal success_count
            nonlocal failure_count

            context = pending_futures.pop(done_future)
            index = int(context["index"])
            patch_id = str(context["patch_id"])
            image_uri = str(context["image_uri"])
            enriched_metadata = context["metadata"]
            cube_info = context["cube_info"]
            processed_report = context["processed_report"]
            _check_cancel()
            try:
                evidence_result = done_future.result()
                _check_cancel()
                patch = PatchRecord(
                    patch_id=patch_id,
                    image_uri=image_uri,
                    tensor_uri=str(cube_info["cube_uri"]),
                    metadata=enriched_metadata,
                    embedding=evidence_result.image_embedding,
                    semantic_evidence=evidence_result.semantic_evidence,
                    relation_evidence=evidence_result.relation_evidence,
                    concept_embeddings={
                        item.concept: item.concept_embedding
                        for item in evidence_result.semantic_evidence
                        if item.concept_embedding
                    },
                    unresolved_terms=evidence_result.unresolved_terms,
                )
                self.graph_repository.upsert_patch(patch)
                self.task_store.save_patch_mapping(
                    patch_id=patch.patch_id,
                    image_uri=patch.image_uri,
                    tensor_uri=patch.tensor_uri,
                    metadata=patch.metadata,
                )
                cube_writes.append(
                    {
                        "patch_id": patch_id,
                        "cube_uri": cube_info["cube_uri"],
                        "shape": cube_info["shape"],
                        "dtype": cube_info["dtype"],
                        "quality_masks": cube_info.get("quality_masks", {}),
                    }
                )
                pipeline_reports.append(
                    {
                        "patch_id": patch_id,
                        "stages": processed_report,
                        "semantic_report": {
                            "accepted_evidence_count": len(evidence_result.accepted_evidence),
                            "uncertain_evidence_count": len(evidence_result.uncertain_evidence),
                            "relation_evidence_count": len(evidence_result.relation_evidence),
                            "unresolved_atoms": evidence_result.unresolved_terms,
                        },
                    }
                )
                if self.stac_index is not None:
                    stac_info = self.stac_index.upsert_item(
                        patch_id=patch_id,
                        image_uri=image_uri,
                        cube_info=cube_info,
                        metadata=enriched_metadata,
                    )
                    stac_items.append(stac_info)
                success_count += 1
                _emit_progress(
                    current_index=index + 1,
                    current_patch_id=patch_id,
                    inflight_count=len(pending_futures),
                )
            except TaskCancelledError:
                raise
            except Exception as exc:
                failure_count += 1
                failures.append({"index": str(index), "error": str(exc)})
                _emit_progress(
                    current_index=index + 1,
                    current_patch_id=patch_id,
                    last_error=str(exc),
                    inflight_count=len(pending_futures),
                )

        def _submit_model_build(
            *,
            image_uri: str,
            enriched_metadata: dict[str, Any],
            patch_id: str,
            run_id: str,
        ) -> Any:
            return self.evidence_builder.build(
                image_uri=image_uri,
                metadata=enriched_metadata,
                patch_id=patch_id,
                run_id=run_id,
            )

        _emit_progress(current_index=0, inflight_count=0)
        executor = ThreadPoolExecutor(
            max_workers=self.model_concurrency,
            thread_name_prefix="ingest-model",
        )
        cancelled = False
        LOGGER.info(
            "ingest manifest started manifest=%s total=%s model_concurrency=%s",
            path,
            total_count,
            self.model_concurrency,
        )
        try:
            for index, sample in enumerate(samples):
                current_patch_id: str | None = None
                try:
                    _check_cancel()
                    if not isinstance(sample, dict):
                        raise ValueError("Sample must be an object.")
                    image_uri = str(sample["image_uri"])
                    metadata = sample.get("metadata") or {}
                    if not isinstance(metadata, dict):
                        raise ValueError("Sample metadata must be an object.")
                    tensor_uri = sample.get("tensor_uri")
                    patch_id = str(sample.get("patch_id") or uuid.uuid4())
                    current_patch_id = patch_id
                    run_id = str(uuid.uuid4())

                    processed = self.preprocessor.prepare_sample(
                        image_uri=image_uri,
                        tensor_uri=str(tensor_uri) if tensor_uri is not None else None,
                        metadata=metadata,
                        cube_store=self.cube_store,
                    )
                    _check_cancel()
                    enriched_metadata = dict(processed.metadata)
                    enriched_metadata.setdefault("patch_id", patch_id)
                    self._backfill_quality_metadata(
                        metadata=enriched_metadata,
                        report=processed.report,
                        arr=processed.array,
                    )
                    if not isinstance(enriched_metadata.get("quality_score"), (int, float)):
                        cloud_ratio = enriched_metadata.get("cloud_ratio")
                        invalid_ratio = enriched_metadata.get("invalid_ratio")
                        geo_validity = enriched_metadata.get("geo_validity")
                        reproject_success_rate = enriched_metadata.get("reproject_success_rate")
                        cloud_component = 1.0 - float(cloud_ratio) if isinstance(cloud_ratio, (int, float)) else 0.5
                        invalid_component = (
                            1.0 - float(invalid_ratio) if isinstance(invalid_ratio, (int, float)) else 0.5
                        )
                        geo_component = float(geo_validity) if isinstance(geo_validity, (int, float)) else 0.5
                        reproject_component = (
                            float(reproject_success_rate)
                            if isinstance(reproject_success_rate, (int, float))
                            else 0.5
                        )
                        enriched_metadata["quality_score"] = max(
                            0.0,
                            min(
                                1.0,
                                0.25 * cloud_component
                                + 0.25 * invalid_component
                                + 0.25 * geo_component
                                + 0.25 * reproject_component,
                            ),
                        )
                    enriched_metadata = self._sanitize_evidence_metadata(enriched_metadata)
                    enriched_metadata.setdefault("patch_id", patch_id)

                    cube_info = self.cube_store.upsert_patch(
                        patch_id=patch_id,
                        image_uri=image_uri,
                        tensor_uri=str(tensor_uri) if tensor_uri is not None else None,
                        metadata=enriched_metadata,
                        array_override=processed.array,
                        source_uri_override=processed.source_uri,
                        source_kind_override=processed.source_kind,
                        quality_masks=processed.quality_masks,
                    )

                    future = executor.submit(
                        _submit_model_build,
                        image_uri=image_uri,
                        enriched_metadata=enriched_metadata,
                        patch_id=patch_id,
                        run_id=run_id,
                    )
                    pending_futures[future] = {
                        "index": index,
                        "patch_id": patch_id,
                        "image_uri": image_uri,
                        "metadata": enriched_metadata,
                        "cube_info": cube_info,
                        "processed_report": processed.report,
                    }
                    _emit_progress(
                        current_index=index + 1,
                        current_patch_id=current_patch_id,
                        inflight_count=len(pending_futures),
                    )

                    while len(pending_futures) >= self.model_concurrency:
                        _check_cancel()
                        done, _ = wait(tuple(pending_futures.keys()), return_when=FIRST_COMPLETED)
                        for completed_future in done:
                            _finalize_future(completed_future)
                except TaskCancelledError:
                    cancelled = True
                    raise
                except Exception as exc:
                    failure_count += 1
                    failures.append({"index": str(index), "error": str(exc)})
                    if current_patch_id is None and isinstance(sample, dict):
                        sample_patch_id = sample.get("patch_id")
                        if isinstance(sample_patch_id, str):
                            current_patch_id = sample_patch_id
                    _emit_progress(
                        current_index=index + 1,
                        current_patch_id=current_patch_id,
                        last_error=str(exc),
                        inflight_count=len(pending_futures),
                    )

            while pending_futures:
                _check_cancel()
                done, _ = wait(tuple(pending_futures.keys()), return_when=FIRST_COMPLETED)
                for completed_future in done:
                    _finalize_future(completed_future)
        except TaskCancelledError:
            cancelled = True
            raise
        finally:
            executor.shutdown(wait=not cancelled, cancel_futures=cancelled)

        LOGGER.info(
            "ingest manifest finished manifest=%s total=%s success=%s failure=%s",
            path,
            total_count,
            success_count,
            failure_count,
        )

        return {
            "manifest_path": str(path),
            "total_count": total_count,
            "processed_count": success_count + failure_count,
            "success_count": success_count,
            "failure_count": failure_count,
            "failures": failures,
            "cube_writes": cube_writes,
            "pipeline_reports": pipeline_reports,
            "stac_items": stac_items,
            "accepted_evidence_count": sum(
                int(report["semantic_report"]["accepted_evidence_count"]) for report in pipeline_reports
            ),
            "uncertain_evidence_count": sum(
                int(report["semantic_report"]["uncertain_evidence_count"]) for report in pipeline_reports
            ),
            "relation_evidence_count": sum(
                int(report["semantic_report"]["relation_evidence_count"]) for report in pipeline_reports
            ),
            "unresolved_atoms": sorted(
                {
                    term
                    for report in pipeline_reports
                    for term in report["semantic_report"]["unresolved_atoms"]
                }
            ),
        }
