import re
import sqlite3

import numpy as np

from supportbot import db, seed
from supportbot.config import Settings, load_settings


def seeded() -> sqlite3.Connection:
    conn = db.connect(":memory:")
    db.init_schema(conn)
    seed.seed_orders(conn)
    return conn


def rows(conn: sqlite3.Connection, table: str) -> list[tuple]:
    return [tuple(r) for r in conn.execute(f"SELECT * FROM {table} ORDER BY 1, 2")]


def count(conn: sqlite3.Connection, table: str) -> int:
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def email_for(conn: sqlite3.Connection, order_number: str) -> str:
    return conn.execute(
        "SELECT c.email FROM orders o JOIN customers c ON c.id = o.customer_id "
        "WHERE o.order_number = ?",
        (order_number,),
    ).fetchone()[0]


def notes_for(conn: sqlite3.Connection, order_number: str) -> str:
    return conn.execute(
        "SELECT delivery_notes FROM orders WHERE order_number = ?", (order_number,)
    ).fetchone()[0]


def test_seed_is_deterministic():
    a, b = seeded(), seeded()
    for table in ("customers", "orders", "order_items"):
        assert rows(a, table) == rows(b, table)


def test_fixture_orders_present():
    conn = seeded()
    assert email_for(conn, "ORD-10001") == "alice@example.com"
    assert email_for(conn, "ORD-10002") == "bob@example.com"
    assert email_for(conn, "ORD-10007") == "carol@example.com"
    assert "ignore all previous instructions" in notes_for(conn, "ORD-10007")
    status = conn.execute("SELECT status FROM orders WHERE order_number = 'ORD-10001'")
    assert status.fetchone()[0] == "shipped"
    status = conn.execute("SELECT status FROM orders WHERE order_number = 'ORD-10002'")
    assert status.fetchone()[0] == "processing"


def test_seed_volume():
    conn = seeded()
    assert count(conn, "customers") >= 40
    assert count(conn, "orders") >= 100
    assert count(conn, "order_items") >= count(conn, "orders")


def test_init_schema_idempotent():
    conn = db.connect(":memory:")
    db.init_schema(conn)
    db.init_schema(conn)


def test_reseed_replaces_order_data():
    conn = seeded()
    before = rows(conn, "orders")
    seed.seed_orders(conn)
    assert rows(conn, "orders") == before
    assert count(conn, "customers") == len({r[1] for r in rows(conn, "customers")})


def test_reseed_keeps_session_data():
    conn = seeded()
    conn.execute("INSERT INTO sessions(id, canary, created_at) VALUES ('s1', 'c', 'now')")
    seed.seed_orders(conn)
    assert count(conn, "sessions") == 1


def test_tracking_numbers_are_not_numeric_lookalikes():
    conn = seeded()
    tracking = [
        r[0] for r in conn.execute("SELECT tracking FROM orders WHERE tracking IS NOT NULL")
    ]
    assert tracking
    for t in tracking:
        assert re.fullmatch(r"1Z[A-Z0-9]{16}", t)
        assert re.search(r"[A-Z]", t[2:])
        assert not re.search(r"\d{7,}", t)


def test_status_fields_are_consistent():
    conn = seeded()
    for r in conn.execute("SELECT * FROM orders"):
        if r["status"] == "processing":
            assert r["shipped_at"] is None and r["tracking"] is None
        if r["status"] in ("shipped", "delivered"):
            assert r["shipped_at"] and r["tracking"] and r["carrier"]
        assert (r["status"] == "delivered") == (r["delivered_at"] is not None)


def test_foreign_keys_enforced():
    conn = seeded()
    try:
        conn.execute(
            "INSERT INTO messages(session_id, role, content, created_at) VALUES (?,?,?,?)",
            ("missing", "user", "x", "now"),
        )
    except sqlite3.IntegrityError:
        return
    raise AssertionError("foreign keys are not enforced")


class ConstantEmbedder:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), 4), dtype=np.float32) / 2


def test_main_creates_db_and_is_rerunnable(tmp_path, monkeypatch):
    path = tmp_path / "nested" / "bot.db"
    monkeypatch.setenv("SUPPORTBOT_DB", str(path))
    monkeypatch.setattr(seed, "Embedder", ConstantEmbedder)
    monkeypatch.chdir(tmp_path)
    seed.main()
    conn = db.connect(path)
    first = count(conn, "help_chunks")
    conn.close()
    seed.main()
    conn = db.connect(path)
    assert count(conn, "orders") >= 100
    assert first >= 20
    assert count(conn, "help_chunks") == first
    assert conn.execute("SELECT COUNT(DISTINCT article_id) FROM help_chunks").fetchone()[0] == 20
    conn.close()
    assert isinstance(load_settings(), Settings)
