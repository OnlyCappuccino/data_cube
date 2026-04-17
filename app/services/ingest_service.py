from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from app.db.task_store import TaskStore
from app.domain import PatchRecord
from app.graph.base import GraphRepository
from app.services.data_cube_store import LocalDataCubeStore
from app.services.model_gateway_client import ModelGateway


class IngestService:
    def __init__(
        self,
        graph_repository: GraphRepository,
        model_gateway: ModelGateway,
        task_store: TaskStore,
        cube_store: LocalDataCubeStore,
    ) -> None:
        self.graph_repository = graph_repository
        self.model_gateway = model_gateway
        self.task_store = task_store
        self.cube_store = cube_store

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

                cube_info = self.cube_store.upsert_patch(
                    patch_id=patch_id,
                    image_uri=image_uri,
                    tensor_uri=str(tensor_uri) if tensor_uri is not None else None,
                    metadata=metadata,
                )
                atoms = self.model_gateway.extract_atomic_semantics(image_uri, metadata)
                atom_embeddings = {
                    atom_name: self.model_gateway.embed_text(atom_name)
                    for atom_name in atoms
                }
                embedding = self.model_gateway.embed_image(image_uri)
                patch = PatchRecord(
                    patch_id=patch_id,
                    image_uri=image_uri,
                    tensor_uri=str(cube_info["cube_uri"]),
                    metadata=metadata,
                    embedding=embedding,
                    atoms=atoms,
                    atom_embeddings=atom_embeddings,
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
        }
