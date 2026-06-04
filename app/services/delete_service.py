from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from app.db.task_store import TaskStore
from app.domain import TaskCancelledError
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

    @staticmethod
    def _utc_now_iso() -> str:
        return datetime.now(tz=timezone.utc).isoformat()

    def delete_patch(
        self,
        patch_id: str,
        delete_orphan_concepts: bool = True,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        if should_cancel is not None and should_cancel():
            raise TaskCancelledError("Task canceled by user.")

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

    def graph_summary(self) -> dict[str, Any]:
        return self.graph_repository.graph_summary()

    def purge_all(
        self,
        delete_task_history: bool = True,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        if should_cancel is not None and should_cancel():
            raise TaskCancelledError("Task canceled by user.")

        graph_result = self.graph_repository.purge_all()
        if should_cancel is not None and should_cancel():
            raise TaskCancelledError("Task canceled by user.")

        cube_result = self.cube_store.purge_all_patches()
        if should_cancel is not None and should_cancel():
            raise TaskCancelledError("Task canceled by user.")

        task_result = self.task_store.purge_runtime_state(delete_tasks=delete_task_history)
        stac_result = (
            self.stac_index.purge_all_items()
            if self.stac_index is not None
            else {
                "catalog_path": None,
                "items_deleted": 0,
                "remaining_items": 0,
                "enabled": False,
            }
        )
        return {
            "operation": "purge_all",
            "deleted_at": self._utc_now_iso(),
            "graph": graph_result,
            "cube": cube_result,
            "task_store": task_result,
            "stac": stac_result,
        }
