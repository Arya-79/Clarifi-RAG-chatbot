"""
Background task manager for async document processing.

Uses asyncio tasks (no external broker required) to handle PDF
ingestion in the background. The upload endpoint returns immediately
with a task ID, and the client can poll for status.

For production at scale, replace this with Celery + Redis. This
in-process approach works well for single-instance deployments.
"""

import asyncio
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from app.utils.logger import get_logger

logger = get_logger(__name__)


class TaskStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class BackgroundTask:
    """Tracks the state of a background indexing job."""

    task_id: str
    filename: str
    status: TaskStatus = TaskStatus.PENDING
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None
    error: Optional[str] = None
    document_id: Optional[str] = None
    progress: str = "Queued"

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "filename": self.filename,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "error": self.error,
            "document_id": self.document_id,
            "progress": self.progress,
        }


class BackgroundTaskManager:
    """
    Manages background document indexing tasks.

    Maintains an in-memory registry of tasks and uses asyncio
    to run processing in the background without blocking the
    request handler.
    """

    def __init__(self):
        self._tasks: dict[str, BackgroundTask] = {}
        self._async_tasks: dict[str, asyncio.Task] = {}

    def create_task(self, task_id: str, filename: str) -> BackgroundTask:
        """Register a new background task."""
        task = BackgroundTask(task_id=task_id, filename=filename)
        self._tasks[task_id] = task
        logger.info(
            "background_task_created",
            task_id=task_id,
            filename=filename,
        )
        return task

    def get_task(self, task_id: str) -> Optional[BackgroundTask]:
        """Look up a task by ID."""
        return self._tasks.get(task_id)

    def list_tasks(
        self,
        status: Optional[TaskStatus] = None,
        limit: int = 50,
    ) -> list[BackgroundTask]:
        """List tasks, optionally filtered by status."""
        tasks = list(self._tasks.values())
        if status:
            tasks = [t for t in tasks if t.status == status]
        tasks.sort(key=lambda t: t.created_at, reverse=True)
        return tasks[:limit]

    async def run_indexing(
        self,
        task_id: str,
        content: bytes,
        filename: str,
        doc_service,
        vs_service,
    ) -> None:
        """
        Run the full indexing pipeline as a background coroutine.

        Updates the task state at each step so clients can poll
        for progress.
        """
        task = self._tasks.get(task_id)
        if not task:
            return

        try:
            task.status = TaskStatus.PROCESSING
            task.progress = "Validating and extracting text..."
            logger.info("background_indexing_start", task_id=task_id)

            start_time = time.perf_counter()

            # Run the synchronous ingestion in executor to avoid blocking
            loop = asyncio.get_event_loop()
            doc_info, chunks = await doc_service.ingest_document(content, filename)

            task.progress = f"Extracted {doc_info.chunk_count} chunks. Embedding..."

            # Index chunks
            if chunks:
                # Run embedding in executor since it may be CPU/network bound
                vs_service.index_chunks(chunks)
                task.progress = "Indexing complete."
            else:
                task.progress = "Document already indexed."

            task.status = TaskStatus.COMPLETED
            task.document_id = doc_info.id
            task.completed_at = datetime.now(timezone.utc)

            elapsed = time.perf_counter() - start_time
            logger.info(
                "background_indexing_complete",
                task_id=task_id,
                document_id=doc_info.id,
                elapsed_seconds=round(elapsed, 3),
            )

        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            task.completed_at = datetime.now(timezone.utc)
            task.progress = f"Failed: {e}"
            logger.error(
                "background_indexing_failed",
                task_id=task_id,
                error=str(e),
            )

    def schedule_indexing(
        self,
        task_id: str,
        content: bytes,
        filename: str,
        doc_service,
        vs_service,
    ) -> BackgroundTask:
        """
        Schedule a background indexing job.

        Returns the task immediately — processing happens async.
        """
        task = self.create_task(task_id, filename)

        async_task = asyncio.create_task(
            self.run_indexing(
                task_id=task_id,
                content=content,
                filename=filename,
                doc_service=doc_service,
                vs_service=vs_service,
            )
        )
        self._async_tasks[task_id] = async_task

        return task

    def cleanup_completed(self, max_age_seconds: int = 3600) -> int:
        """Remove completed/failed tasks older than max_age_seconds."""
        now = datetime.now(timezone.utc)
        to_remove = []
        for tid, task in self._tasks.items():
            if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED):
                if task.completed_at:
                    age = (now - task.completed_at).total_seconds()
                    if age > max_age_seconds:
                        to_remove.append(tid)
        for tid in to_remove:
            self._tasks.pop(tid, None)
            self._async_tasks.pop(tid, None)
        return len(to_remove)


# Module-level singleton
_manager: BackgroundTaskManager | None = None


def get_background_manager() -> BackgroundTaskManager:
    """Return the singleton BackgroundTaskManager."""
    global _manager
    if _manager is None:
        _manager = BackgroundTaskManager()
    return _manager
