"""
Tests for app.rag.history.

Verifies session management, message recording, pruning behavior,
and thread safety of the ChatHistoryManager.
"""

import os
import threading

import pytest

from langchain_core.messages import AIMessage, HumanMessage


@pytest.fixture(autouse=True)
def _set_env():
    os.environ.setdefault("OPENAI_API_KEY", "sk-test")
    os.environ.setdefault("MAX_HISTORY_TURNS", "3")
    yield
    from app.config import get_settings
    get_settings.cache_clear()


@pytest.fixture
def manager():
    from app.rag.history import ChatHistoryManager
    return ChatHistoryManager()


class TestChatHistoryManager:

    def test_create_session_returns_uuid(self, manager):
        sid = manager.create_session()
        assert isinstance(sid, str)
        assert len(sid) == 36  # UUID format

    def test_get_history_empty_session(self, manager):
        sid = manager.create_session()
        history = manager.get_history(sid)
        assert history == []

    def test_get_history_unknown_session(self, manager):
        history = manager.get_history("nonexistent")
        assert history == []

    def test_add_exchange_records_messages(self, manager):
        sid = manager.create_session()
        manager.add_exchange(sid, "What is AI?", "AI is...")
        history = manager.get_history(sid)
        assert len(history) == 2
        assert isinstance(history[0], HumanMessage)
        assert isinstance(history[1], AIMessage)
        assert history[0].content == "What is AI?"
        assert history[1].content == "AI is..."

    def test_multiple_exchanges(self, manager):
        sid = manager.create_session()
        manager.add_exchange(sid, "Q1", "A1")
        manager.add_exchange(sid, "Q2", "A2")
        history = manager.get_history(sid)
        assert len(history) == 4

    def test_pruning_at_max_turns(self, manager):
        """With MAX_HISTORY_TURNS=3, the 4th exchange should prune the 1st."""
        sid = manager.create_session()
        for i in range(4):
            manager.add_exchange(sid, f"Q{i}", f"A{i}")

        history = manager.get_history(sid)
        # 3 turns * 2 messages = 6 messages
        assert len(history) == 6
        # The oldest exchange (Q0/A0) should be gone
        assert history[0].content == "Q1"

    def test_clear_session(self, manager):
        sid = manager.create_session()
        manager.add_exchange(sid, "Q", "A")
        manager.clear_session(sid)
        assert manager.get_history(sid) == []

    def test_delete_session(self, manager):
        sid = manager.create_session()
        manager.add_exchange(sid, "Q", "A")
        manager.delete_session(sid)
        assert manager.get_history(sid) == []

    def test_get_or_create_existing(self, manager):
        sid = manager.create_session()
        result = manager.get_or_create_session(sid)
        assert result == sid

    def test_get_or_create_none_creates_new(self, manager):
        result = manager.get_or_create_session(None)
        assert isinstance(result, str)
        assert len(result) == 36

    def test_get_or_create_invalid_creates_new(self, manager):
        result = manager.get_or_create_session("bogus-id")
        assert result != "bogus-id"

    def test_get_active_sessions(self, manager):
        sid = manager.create_session()
        manager.add_exchange(sid, "Q", "A")
        active = manager.get_active_sessions()
        assert len(active) == 1
        assert active[0]["session_id"] == sid
        assert active[0]["turn_count"] == 1

    def test_thread_safety(self, manager):
        """Concurrent writes to the same session shouldn't corrupt state."""
        sid = manager.create_session()
        errors = []

        def writer(n):
            try:
                for i in range(20):
                    manager.add_exchange(sid, f"T{n}-Q{i}", f"T{n}-A{i}")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=writer, args=(t,)) for t in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        history = manager.get_history(sid)
        # Should be pruned to max_turns * 2 = 6
        assert len(history) == 6

    def test_history_returns_copy(self, manager):
        """Modifying returned history shouldn't affect stored state."""
        sid = manager.create_session()
        manager.add_exchange(sid, "Q", "A")
        history = manager.get_history(sid)
        history.clear()
        assert len(manager.get_history(sid)) == 2
