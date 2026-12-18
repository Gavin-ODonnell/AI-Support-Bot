import sqlite3

import pytest

from supportbot import db
from supportbot.sessions import (
    append_message,
    create_session,
    get_session,
    history,
    user_texts,
)


@pytest.fixture
def conn() -> sqlite3.Connection:
    c = db.connect(":memory:")
    db.init_schema(c)
    return c


def test_create_get_round_trip(conn):
    s = create_session(conn)
    assert s.canary.startswith("CANARY-")
    assert get_session(conn, s.id) == s


def test_sessions_are_unique(conn):
    a, b = create_session(conn), create_session(conn)
    assert a.id != b.id
    assert a.canary != b.canary


def test_unknown_session_is_none(conn):
    assert get_session(conn, "nope") is None


def test_history_order_preserved(conn):
    s = create_session(conn)
    append_message(conn, s.id, "user", "one")
    append_message(conn, s.id, "assistant", "two")
    append_message(conn, s.id, "user", "three")
    assert history(conn, s.id) == [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "two"},
        {"role": "user", "content": "three"},
    ]


def test_history_is_per_session(conn):
    a, b = create_session(conn), create_session(conn)
    append_message(conn, a.id, "user", "mine")
    assert history(conn, b.id) == []


def test_user_texts_only_user_role(conn):
    s = create_session(conn)
    append_message(conn, s.id, "user", "one")
    append_message(conn, s.id, "assistant", "two")
    append_message(conn, s.id, "user", "three")
    assert user_texts(conn, s.id) == ["one", "three"]
