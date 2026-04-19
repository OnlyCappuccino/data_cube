from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.domain import TaskRecord

TASK_STATUS_PENDING = "pending"
TASK_STATUS_RUNNING = "running"
TASK_STATUS_COMPLETED = "completed"
TASK_STATUS_FAILED = "failed"


def utc_now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


class TaskStore:
    def __init__(self, db_path: str):
        self.db_path = str(Path(db_path).resolve())
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    task_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    result_json TEXT,
                    error TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_tasks_status_created
                ON tasks(status, created_at);

                CREATE TABLE IF NOT EXISTS patch_mapping (
                    patch_id TEXT PRIMARY KEY,
                    image_uri TEXT NOT NULL,
                    tensor_uri TEXT,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def create_task(
        self,
        task_type: str,
        payload: dict[str, Any],
        max_attempts: int,
    ) -> TaskRecord:
        task_id = str(uuid.uuid4())
        now = utc_now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, task_type, status, payload_json, max_attempts, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    task_type,
                    TASK_STATUS_PENDING,
                    json.dumps(payload, ensure_ascii=False),
                    max_attempts,
                    now,
                    now,
                ),
            )
            conn.commit()
        return self.get_task(task_id)  # type: ignore[return-value]

    def get_task(self, task_id: str) -> TaskRecord | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        if not row:
            return None
        return self._row_to_task(row)

    def claim_next_task(self, task_types: list[str] | None = None) -> TaskRecord | None:
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if task_types:
                placeholders = ",".join("?" for _ in task_types)
                row = conn.execute(
                    f"""
                    SELECT * FROM tasks
                    WHERE status = ?
                      AND task_type IN ({placeholders})
                    ORDER BY created_at ASC
                    LIMIT 1
                    """,
                    (TASK_STATUS_PENDING, *task_types),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM tasks
                    WHERE status = ?
                    ORDER BY created_at ASC
                    LIMIT 1
                    """,
                    (TASK_STATUS_PENDING,),
                ).fetchone()

            if row is None:
                conn.commit()
                return None

            now = utc_now_iso()
            conn.execute(
                """
                UPDATE tasks
                SET status = ?, updated_at = ?
                WHERE task_id = ? AND status = ?
                """,
                (TASK_STATUS_RUNNING, now, row["task_id"], TASK_STATUS_PENDING),
            )
            conn.commit()

        return self.get_task(row["task_id"])

    def mark_completed(self, task_id: str, result: dict[str, Any]) -> None:
        now = utc_now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET status = ?, result_json = ?, error = NULL, updated_at = ?
                WHERE task_id = ?
                """,
                (
                    TASK_STATUS_COMPLETED,
                    json.dumps(result, ensure_ascii=False),
                    now,
                    task_id,
                ),
            )
            conn.commit()

    def mark_retry(self, task_id: str, error: str) -> None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT attempts, max_attempts FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if not row:
                return

            attempts = int(row["attempts"]) + 1
            max_attempts = int(row["max_attempts"])
            now = utc_now_iso()
            if attempts >= max_attempts:
                conn.execute(
                    """
                    UPDATE tasks
                    SET status = ?, attempts = ?, error = ?, updated_at = ?
                    WHERE task_id = ?
                    """,
                    (TASK_STATUS_FAILED, attempts, error, now, task_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE tasks
                    SET status = ?, attempts = ?, error = ?, updated_at = ?
                    WHERE task_id = ?
                    """,
                    (TASK_STATUS_PENDING, attempts, error, now, task_id),
                )
            conn.commit()

    def mark_failed(self, task_id: str, error: str) -> None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT attempts FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            attempts = int(row["attempts"]) + 1 if row else 1
            conn.execute(
                """
                UPDATE tasks
                SET status = ?, attempts = ?, error = ?, updated_at = ?
                WHERE task_id = ?
                """,
                (TASK_STATUS_FAILED, attempts, error, utc_now_iso(), task_id),
            )
            conn.commit()

    def save_patch_mapping(
        self,
        patch_id: str,
        image_uri: str,
        tensor_uri: str | None,
        metadata: dict[str, Any],
    ) -> None:
        now = utc_now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO patch_mapping (
                    patch_id, image_uri, tensor_uri, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(patch_id) DO UPDATE SET
                    image_uri = excluded.image_uri,
                    tensor_uri = excluded.tensor_uri,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                (
                    patch_id,
                    image_uri,
                    tensor_uri,
                    json.dumps(metadata, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            conn.commit()

    def delete_patch_mapping(self, patch_id: str) -> dict[str, Any]:
        with self._conn() as conn:
            cursor = conn.execute(
                "DELETE FROM patch_mapping WHERE patch_id = ?",
                (patch_id,),
            )
            conn.commit()
            deleted_rows = int(cursor.rowcount or 0)
        return {
            "patch_id": patch_id,
            "mapping_deleted": deleted_rows > 0,
            "deleted_rows": deleted_rows,
        }

    def _row_to_task(self, row: sqlite3.Row) -> TaskRecord:
        return TaskRecord(
            task_id=row["task_id"],
            task_type=row["task_type"],
            status=row["status"],
            payload=json.loads(row["payload_json"]),
            result=json.loads(row["result_json"]) if row["result_json"] else None,
            error=row["error"],
            attempts=int(row["attempts"]),
            max_attempts=int(row["max_attempts"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )
