from __future__ import annotations

from typing import Any

from app.db.task_store import TaskStore
from app.graph.base import GraphRepository
from app.services.data_cube_store import LocalDataCubeStore
from app.services.stac_index import StacCatalogIndex


class DeleteService:
    def __init__(
        self,
        graph_repository: GraphRepository,
        cube_store: LocalDataCubeStore,
        task_store: TaskStore,
        stac_index: StacCatalogIndex | None = None,
    ) -> None:
        self.graph_repository = graph_repository
        self.cube_store = cube_store
        self.task_store = task_store
        self.stac_index = stac_index

    def delete_patch(
        self,
        patch_id: str,
        delete_orphan_concepts: bool = True,
    ) -> dict[str, Any]:
        graph_result = self.graph_repository.delete_patch(
            patch_id=patch_id,
            delete_orphan_concepts=delete_orphan_concepts,
        )
        cube_result = self.cube_store.delete_patch(patch_id=patch_id)
        task_mapping_result = self.task_store.delete_patch_mapping(patch_id=patch_id)
        stac_result = (
            self.stac_index.delete_item(patch_id=patch_id)
            if self.stac_index is not None
            else {
                "item_id": patch_id,
                "item_deleted": False,
                "remaining_items": None,
                "enabled": False,
            }
        )
        return {
            "patch_id": patch_id,
            "delete_orphan_concepts": bool(delete_orphan_concepts),
            "graph": graph_result,
            "cube": cube_result,
            "task_mapping": task_mapping_result,
            "stac": stac_result,
        }
