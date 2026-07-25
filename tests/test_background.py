"""
Tests for app.services.background.

Verifies task lifecycle (create, query, list), status transitions,
error handling in background jobs, and cleanup of stale tasks.
"""

import asyncio
import os
from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.background import (
    BackgroundTask,
    BackgroundTaskManager,
    TaskStatus,
)


@pytest.fixture(autouse=True)
def _set_env():
    os.environ.setdefault("OPENAI_API_KEY", "sk-test")
    yield
    from app.config import get_settings
    get_settings.cache_clear()


@pytest.fixture
def manager():
    return BackgroundTaskManager()


class TestBackgroundTask:

    def test_to_dict(self):
        task = BackgroundTask(
            task_id="abc-123",
            filename="report.pdf",
        )
        d = task.to_dict()
        assert d["task_id"] == "abc-123"
        assert d["filename"] == "report.pdf"
        assert d["status"] == "pending"
        assert d["error"] is None
        assert d["document_id"] is None

    def test_default_status_pending(self):
        task = BackgroundTask(task_id="x", filename="y.pdf")
        assert task.status == TaskStatus.PENDING


class TestBackgroundTaskManager:

    def test_create_task(self, manager):
        task = manager.create_task("id1", "file.pdf")
        assert task.task_id == "id1"
        assert task.filename == "file.pdf"
        assert task.status == TaskStatus.PENDING

    def test_get_task(self, manager):
        manager.create_task("id1", "file.pdf")
        task = manager.get_task("id1")
        assert task is not None
        assert task.task_id == "id1"

    def test_get_nonexistent_task(self, manager):
        assert manager.get_task("nonexistent") is None

    def test_list_tasks_empty(self, manager):
        assert manager.list_tasks() == []

    def test_list_tasks_returns_all(self, manager):
        manager.create_task("id1", "a.pdf")
        manager.create_task("id2", "b.pdf")
        tasks = manager.list_tasks()
        assert len(tasks) == 2

    def test_list_tasks_filter_by_status(self, manager):
        t1 = manager.create_task("id1", "a.pdf")
        t2 = manager.create_task("id2", "b.pdf")
        t1.status = TaskStatus.COMPLETED
        tasks = manager.list_tasks(status=TaskStatus.COMPLETED)
        assert len(tasks) == 1
        assert tasks[0].task_id == "id1"

    def test_list_tasks_limit(self, manager):
        for i in range(10):
            manager.create_task(f"id{i}", f"file{i}.pdf")
        tasks = manager.list_tasks(limit=3)
        assert len(tasks) == 3

    @pytest.mark.asyncio
    async def test_run_indexing_success(self, manager):
        """Successful indexing should set COMPLETED status."""
        from app.api.schemas import DocumentInfo

        doc_info = DocumentInfo(
            id="hash123",
            filename="test.pdf",
            page_count=5,
            chunk_count=10,
            indexed_at=datetime.now(timezone.utc),
            file_size_bytes=1000,
        )

        mock_doc_svc = MagicMock()
        mock_doc_svc.ingest_document = AsyncMock(
            return_value=(doc_info, [MagicMock()])
        )
        mock_vs_svc = MagicMock()
        mock_vs_svc.index_chunks.return_value = ["v1", "v2"]

        manager.create_task("task1", "test.pdf")

        await manager.run_indexing(
            task_id="task1",
            content=b"fake pdf",
            filename="test.pdf",
            doc_service=mock_doc_svc,
            vs_service=mock_vs_svc,
        )

        task = manager.get_task("task1")
        assert task.status == TaskStatus.COMPLETED
        assert task.document_id == "hash123"
        assert task.error is None
        assert task.completed_at is not None

    @pytest.mark.asyncio
    async def test_run_indexing_failure(self, manager):
        """Failed indexing should set FAILED status with error message."""
        mock_doc_svc = MagicMock()
        mock_doc_svc.ingest_document = AsyncMock(
            side_effect=ValueError("Corrupt PDF")
        )
        mock_vs_svc = MagicMock()

        manager.create_task("task2", "bad.pdf")

        await manager.run_indexing(
            task_id="task2",
            content=b"bad data",
            filename="bad.pdf",
            doc_service=mock_doc_svc,
            vs_service=mock_vs_svc,
        )

        task = manager.get_task("task2")
        assert task.status == TaskStatus.FAILED
        assert "Corrupt PDF" in task.error

    @pytest.mark.asyncio
    async def test_run_indexing_already_indexed(self, manager):
        """If doc already indexed (empty chunks), should still complete."""
        from app.api.schemas import DocumentInfo

        doc_info = DocumentInfo(
            id="hash123",
            filename="test.pdf",
            page_count=5,
            chunk_count=10,
            indexed_at=datetime.now(timezone.utc),
            file_size_bytes=1000,
        )

        mock_doc_svc = MagicMock()
        mock_doc_svc.ingest_document = AsyncMock(
            return_value=(doc_info, [])  # Empty chunks = already indexed
        )
        mock_vs_svc = MagicMock()

        manager.create_task("task3", "test.pdf")

        await manager.run_indexing(
            task_id="task3",
            content=b"pdf bytes",
            filename="test.pdf",
            doc_service=mock_doc_svc,
            vs_service=mock_vs_svc,
        )

        task = manager.get_task("task3")
        assert task.status == TaskStatus.COMPLETED
        mock_vs_svc.index_chunks.assert_not_called()

    def test_cleanup_completed(self, manager):
        """cleanup_completed should remove old completed tasks."""
        t1 = manager.create_task("old", "old.pdf")
        t1.status = TaskStatus.COMPLETED
        t1.completed_at = datetime.now(timezone.utc) - timedelta(hours=2)

        t2 = manager.create_task("new", "new.pdf")
        t2.status = TaskStatus.COMPLETED
        t2.completed_at = datetime.now(timezone.utc)

        removed = manager.cleanup_completed(max_age_seconds=3600)
        assert removed == 1
        assert manager.get_task("old") is None
        assert manager.get_task("new") is not None
