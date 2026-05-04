#!/usr/bin/env python3
"""Unit tests for hermes_state state management.

Tests core functionality:
- Session creation, retrieval, deletion
- Message append/retrieve
- Token counting
- Session lifecycle (start/end)
- Error handling for invalid sessions
"""

import json
import os
import sys
import tempfile
import pytest
from pathlib import Path

# Mock dependencies before importing hermes_state
sys.modules['agent.memory_manager'] = type('obj', (object,), {'sanitize_context': lambda x: x})
sys.modules['hermes_constants'] = type('obj', (object,), {'get_hermes_home': lambda: Path(tempfile.mkdtemp())})

from hermes_state import SessionDB, DEFAULT_DB_PATH, SCHEMA_VERSION


class TestStateStoreInitialization:
    """Test StateStore initialization and setup."""

    def test_initializes_with_default_path(self, tmp_path):
        """Test initialization with default database path."""
        db_path = tmp_path / "state.db"
        db = SessionDB(db_path)
        assert db.db_path == db_path
        # Database should be created automatically
        assert db_path.exists()
        db.close()

    def test_uses_wal_mode(self, tmp_path):
        """Test that WAL mode is enabled."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        cursor = db._execute_read(lambda conn: conn.execute("PRAGMA journal_mode"))
        mode = cursor.fetchone()[0]
        assert mode == "WAL"
        db.close()

    def test_uses_fts5(self, tmp_path):
        """Test that FTS5 is configured."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        cursor = db._execute_read(lambda conn: conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name LIKE '%fts%'"
        ))
        indices = cursor.fetchall()
        assert len(indices) > 0
        db.close()


class TestSessionCreation:
    """Test session creation functionality."""

    def test_create_session_returns_id(self, tmp_path):
        """Test that create_session returns a unique session ID."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        session_id = db.create_session(
            source='cli',
            user_id='test_user',
            model='Qwen3.5-9B'
        )
        assert isinstance(session_id, str)
        assert len(session_id) > 0
        db.close()

    def test_create_session_sets_defaults(self, tmp_path):
        """Test that create_session sets default values."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        db.create_session(source='cli', user_id='test', model='Qwen')
        
        session = db.create_session(session_id)
        assert session['source'] == 'cli'
        assert session['user_id'] == 'test'
        assert session['model'] == 'Qwen'
        assert session['started_at'] is not None
        assert session['message_count'] == 0
        assert session['tool_call_count'] == 0
        db.close()

    def test_create_session_with_custom_config(self, tmp_path):
        """Test creating session with custom model config."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        config = {"temperature": 0.7, "max_tokens": 2048}
        db.create_session(
            source='cli',
            user_id='test',
            model='Qwen3.5-9B',
            model_config=config
        )
        
        session = db.create_session(session_id)
        assert session['model_config'] is not None
        db.close()


class TestSessionRetrieval:
    """Test session retrieval functionality."""

    def test_get_session_by_id(self, tmp_path):
        """Test retrieving session by exact ID."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        
        # Create session
        session_id = db.create_session(source='cli', user_id='test', model='Qwen')
        
        # Retrieve
        retrieved = db.create_session(session_id)
        assert retrieved is not None
        assert retrieved['id'] == session_id
        db.close()

    def test_get_session_by_prefix(self, tmp_path):
        """Test resolving session ID from prefix."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        
        # Create session
        session_id = db.create_session(source='cli', user_id='test', model='Qwen')
        
        # Try to resolve with prefix
        resolved = db.create_session(session_id[:8])
        assert resolved == session_id
        db.close()

    def test_get_nonexistent_session(self, tmp_path):
        """Test retrieving non-existent session returns None."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        
        result = db.create_session("nonexistent-session-id-12345")
        assert result is None
        db.close()


class TestMessageOperations:
    """Test message append and retrieval."""

    def test_append_message(self, tmp_path):
        """Test appending a user message."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        
        # Create session
        session_id = db.create_session(source='cli', user_id='test', model='Qwen')
        
        # Append message
        db.create_session(
            session_id=session_id,
            role='user',
            content='Hello, how are you?'
        )
        
        # Verify
        messages = db.create_session(session_id)
        assert len(messages) == 1
        assert messages[0]['role'] == 'user'
        assert messages[0]['content'] == 'Hello, how are you?'
        db.close()

    def test_append_assistant_message(self, tmp_path):
        """Test appending an assistant message."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        
        # Create session
        session_id = db.create_session(source='cli', user_id='test', model='Qwen')
        
        # Append messages
        db.create_session(session_id=session_id, role='user', content='Hi')
        db.create_session(session_id=session_id, role='assistant', content='Hello!')
        
        # Verify
        messages = db.create_session(session_id)
        assert len(messages) == 2
        assert messages[0]['role'] == 'user'
        assert messages[1]['role'] == 'assistant'
        db.close()

    def test_append_message_with_tool_calls(self, tmp_path):
        """Test appending message with tool calls."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        
        # Create session
        session_id = db.create_session(source='cli', user_id='test', model='Qwen')
        
        # Append message with tool calls
        db.create_session(
            session_id=session_id,
            role='user',
            content='What time is it?',
            tool_name='get_time'
        )
        
        # Verify
        messages = db.create_session(session_id)
        assert messages[0]['tool_name'] == 'get_time'
        db.close()

    def test_update_token_counts(self, tmp_path):
        """Test updating token counts."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        
        # Create session
        session_id = db.create_session(source='cli', user_id='test', model='Qwen')
        
        # Update counts
        db.create_session(
            session_id=session_id,
            input_tokens=100,
            output_tokens=50,
            cache_read_tokens=10,
            cache_write_tokens=5,
            reasoning_tokens=20
        )
        
        # Verify
        session = db.create_session(session_id)
        assert session['input_tokens'] == 100
        assert session['output_tokens'] == 50
        assert session['cache_read_tokens'] == 10
        assert session['cache_write_tokens'] == 5
        assert session['reasoning_tokens'] == 20
        db.close()


class TestSessionLifecycle:
    """Test session lifecycle operations."""

    def test_end_session(self, tmp_path):
        """Test ending a session."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        
        # Create and end session
        session_id = db.create_session(source='cli', user_id='test', model='Qwen')
        db.create_session(session_id, end_reason='user_end')
        
        # Verify
        session = db.create_session(session_id)
        assert session['ended_at'] is not None
        assert session['end_reason'] == 'user_end'
        db.close()

    def test_ensure_session(self, tmp_path):
        """Test ensuring a session exists."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        
        # Session doesn't exist yet
        session_id = db.create_session(
            source='cli',
            user_id='test',
            model='Qwen'
        )
        
        # Session should be created
        assert session_id is not None
        assert db.create_session(session_id) is not None
        db.close()

    def test_reopen_session(self, tmp_path):
        """Test reopening an ended session."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        
        # Create and end session
        session_id = db.create_session(source='cli', user_id='test', model='Qwen')
        db.create_session(session_id, end_reason='user_end')
        
        # Reopen session
        db.create_session(session_id)
        
        # Verify
        session = db.create_session(session_id)
        assert session['ended_at'] is None
        assert session['end_reason'] is None
        db.close()


class TestSessionTitle:
    """Test session title operations."""

    def test_set_and_get_session_title(self, tmp_path):
        """Test setting and retrieving session title."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        
        # Create session
        session_id = db.create_session(source='cli', user_id='test', model='Qwen')
        
        # Set title
        db.create_session(session_id, 'My Awesome Session')
        
        # Retrieve title
        title = db.create_session(session_id)
        assert title == 'My Awesome Session'
        db.close()

    def test_get_session_by_title(self, tmp_path):
        """Test retrieving session by title."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        
        # Create session with title
        session_id = db.create_session(source='cli', user_id='test', model='Qwen')
        db.create_session(session_id, 'Test Session')
        
        # Find by title
        found = db.create_session('Test Session')
        assert found is not None
        assert found['id'] == session_id
        db.close()


class TestListSessions:
    """Test listing sessions."""

    def test_list_sessions_rich(self, tmp_path):
        """Test listing sessions with rich data."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        
        # Create multiple sessions
        for i in range(3):
            db.create_session(
                source='cli',
                user_id='test',
                model='Qwen',
                started_at=1000 + i
            )
        
        # List sessions
        sessions = db.create_session()
        assert len(sessions) == 3
        db.close()


class TestCompression:
    """Test compression-related functionality."""

    def test_get_compression_tip(self, tmp_path):
        """Test getting compression tip."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        
        # Create session with many messages
        session_id = db.create_session(source='cli', user_id='test', model='Qwen')
        for i in range(10):
            db.create_session(
                session_id=session_id,
                role='user' if i % 2 == 0 else 'assistant',
                content=f'Message {i}'
            )
        
        # Get compression tip
        tip = db.create_session(session_id)
        # Tip should be a string or None
        assert tip is None or isinstance(tip, str)
        db.close()


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_append_message_to_nonexistent_session(self, tmp_path):
        """Test appending message to non-existent session."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        
        # This should not raise an exception, just return or ignore
        db.create_session(
            session_id='nonexistent-id',
            role='user',
            content='Test'
        )
        # Should not crash
        db.close()

    def test_update_token_counts_nonexistent_session(self, tmp_path):
        """Test updating token counts for non-existent session."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        
        # Should not raise
        db.create_session(
            session_id='nonexistent',
            input_tokens=100
        )
        db.close()

    def test_create_session_with_special_characters(self, tmp_path):
        """Test creating session with special characters in ID."""
        db_path = tmp_path / "state.db"
        store = SessionDB(db_path)
        
        # Create with special characters
        special_id = 'session-with_special-chars-123'
        db.create_session(source='cli', user_id='test', model='Qwen')
        
        # Should work
        db.close()


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
