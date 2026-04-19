from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from app.db.task_store import TaskStore
from app.domain import AtomRelation, PatchRecord
from app.graph.base import GraphRepository
from app.services.data_cube_store import LocalDataCubeStore
from app.services.ingest_pipeline import IngestPipelineOptions, IngestPipelineProcessor
from app.services.model_gateway_client import ModelGateway
from app.services.semantic_graph import (
    canonicalize_atoms,
    canonicalize_relation,
    dedupe_relations,
    infer_relations_from_atoms,
    parse_relations_from_metadata,
)
from app.services.stac_index import StacCatalogIndex


class IngestService:
    def __init__(
        self,
        graph_repository: GraphRepository,
        model_gateway: ModelGateway,
        task_store: TaskStore,
        cube_store: LocalDataCubeStore,
        preprocessor: IngestPipelineProcessor | None = None,
        stac_index: StacCatalogIndex | None = None,
    ) -> None:
        self.graph_repository = graph_repository
        self.model_gateway = model_gateway
        self.task_store = task_store
        self.cube_store = cube_store
        self.preprocessor = preprocessor or IngestPipelineProcessor(
            IngestPipelineOptions(cube_crs=cube_store.cube_crs)
        )
        self.stac_index = stac_index

    def process_manifest(self, manifest_path: str) -> dict[str, Any]:
        path = Path(manifest_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Manifest not found: {path}")

        data = json.loads(path.read_text(encoding="utf-8"))
        samples = data.get("samples")
        if not isinstance(samples, list):
            raise ValueError("Manifest format invalid: expected key 'samples' as list.")

        success_count = 0
        failure_count = 0
        failures: list[dict[str, str]] = []
        cube_writes: list[dict[str, Any]] = []
        pipeline_reports: list[dict[str, Any]] = []
        stac_items: list[dict[str, Any]] = []

        for index, sample in enumerate(samples):
            try:
                if not isinstance(sample, dict):
                    raise ValueError("Sample must be an object.")
                image_uri = str(sample["image_uri"])
                metadata = sample.get("metadata") or {}
                if not isinstance(metadata, dict):
                    raise ValueError("Sample metadata must be an object.")
                tensor_uri = sample.get("tensor_uri")
                patch_id = str(sample.get("patch_id") or uuid.uuid4())

                processed = self.preprocessor.prepare_sample(
                    image_uri=image_uri,
                    tensor_uri=str(tensor_uri) if tensor_uri is not None else None,
                    metadata=metadata,
                    cube_store=self.cube_store,
                )

                cube_info = self.cube_store.upsert_patch(
                    patch_id=patch_id,
                    image_uri=image_uri,
                    tensor_uri=str(tensor_uri) if tensor_uri is not None else None,
                    metadata=processed.metadata,
                    array_override=processed.array,
                    source_uri_override=processed.source_uri,
                    source_kind_override=processed.source_kind,
                )
                raw_atoms = self.model_gateway.extract_atomic_semantics(image_uri, processed.metadata)
                atoms, dropped_atoms = canonicalize_atoms(raw_atoms)

                model_relations: list[AtomRelation] = []
                if hasattr(self.model_gateway, "extract_atom_relations"):
                    model_relations = self.model_gateway.extract_atom_relations(
                        image_uri=image_uri,
                        metadata=processed.metadata,
                        atoms=atoms,
                    )
                metadata_relations = parse_relations_from_metadata(processed.metadata)
                inferred_relations = infer_relations_from_atoms(
                    atoms,
                    query_hint=str(processed.metadata.get("relation_hint") or ""),
                )
                merged_relations = dedupe_relations(
                    model_relations + metadata_relations + inferred_relations
                )
                atom_relations: list[AtomRelation] = []
                for relation in merged_relations:
                    normalized = canonicalize_relation(
                        source_atom=relation.source_atom,
                        relation=relation.relation,
                        target_atom=relation.target_atom,
                        confidence=relation.confidence,
                        provenance=relation.provenance or "ingest",
                    )
                    if normalized is not None:
                        atom_relations.append(normalized)
                atom_relations = dedupe_relations(atom_relations)

                atom_embeddings = {
                    atom_name: self.model_gateway.embed_text(atom_name)
                    for atom_name in atoms
                }
                embedding = self.model_gateway.embed_image(image_uri)
                patch = PatchRecord(
                    patch_id=patch_id,
                    image_uri=image_uri,
                    tensor_uri=str(cube_info["cube_uri"]),
                    metadata=processed.metadata,
                    embedding=embedding,
                    atoms=atoms,
                    atom_embeddings=atom_embeddings,
                    atom_relations=atom_relations,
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
                    }
                )
                pipeline_reports.append(
                    {
                        "patch_id": patch_id,
                        "stages": processed.report,
                        "semantic_report": {
                            "atom_count": len(atoms),
                            "dropped_atoms": dropped_atoms,
                            "relation_count": len(atom_relations),
                        },
                    }
                )
                if self.stac_index is not None:
                    stac_info = self.stac_index.upsert_item(
                        patch_id=patch_id,
                        image_uri=image_uri,
                        cube_info=cube_info,
                        metadata=processed.metadata,
                    )
                    stac_items.append(stac_info)
                success_count += 1
            except Exception as exc:
                failure_count += 1
                failures.append({"index": str(index), "error": str(exc)})

        return {
            "manifest_path": str(path),
            "success_count": success_count,
            "failure_count": failure_count,
            "failures": failures,
            "cube_writes": cube_writes,
            "pipeline_reports": pipeline_reports,
            "stac_items": stac_items,
        }
