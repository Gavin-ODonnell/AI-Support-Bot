import json
import sqlite3
import threading
from datetime import UTC, datetime, timedelta

import pytest

from supportbot import db, seed
from supportbot.orders import (
    MAX_FAILURES,
    WINDOW,
    VerifyResult,
    get_order,
    verified_orders,
    verify_order,
)
from supportbot.sessions import Session, create_session

VERIFIED = VerifyResult.VERIFIED
NOT_VERIFIED = VerifyResult.NOT_VERIFIED
RATE_LIMITED = VerifyResult.RATE_LIMITED
T0 = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)


@pytest.fixture
def c() -> sqlite3.Connection:
    conn = db.connect(":memory:")
    db.init_schema(conn)
    seed.seed_orders(conn)
    return conn


@pytest.fixture
def s(c: sqlite3.Connection) -> Session:
    return create_session(c)


def test_constants():
    assert MAX_FAILURES == 5
    assert WINDOW.total_seconds() == 15 * 60
    assert [v.value for v in VerifyResult] == ["verified", "not_verified", "rate_limited"]


def test_verify_correct(c, s):
    assert verify_order(c, s.id, "ORD-10001", "alice@example.com") == VERIFIED


def test_verify_normalizes(c, s):
    assert verify_order(c, s.id, " ord-10001 ", " ALICE@Example.com ") == VERIFIED
    assert verified_orders(c, s.id) == {"ORD-10001"}


def test_wrong_email(c, s):
    assert verify_order(c, s.id, "ORD-10001", "bob@example.com") == NOT_VERIFIED


def test_unknown_order(c, s):
    assert verify_order(c, s.id, "ORD-99999", "alice@example.com") == NOT_VERIFIED


def test_unknown_order_attempts_are_recorded(c, s):
    for _ in range(5):
        verify_order(c, s.id, "ORD-99999", "x@x.com", now=T0)
    assert verify_order(c, s.id, "ORD-10001", "alice@example.com", now=T0) == RATE_LIMITED


def test_unknown_order_limited_across_sessions(c):
    for _ in range(5):
        verify_order(c, create_session(c).id, "ORD-99999", "x@x.com", now=T0)
    other = create_session(c)
    assert verify_order(c, other.id, "ORD-99999", "x@x.com", now=T0) == RATE_LIMITED


def test_get_order_requires_verification(c, s):
    assert get_order(c, s.id, "ORD-10001") is None
    verify_order(c, s.id, "ORD-10001", "alice@example.com")
    assert get_order(c, s.id, "ORD-10001")["status"] == "shipped"


def test_get_order_normalizes_order_number(c, s):
    verify_order(c, s.id, "ORD-10001", "alice@example.com")
    assert get_order(c, s.id, " ord-10001 ")["order_number"] == "ORD-10001"


def test_verification_is_per_session(c, s):
    verify_order(c, s.id, "ORD-10001", "alice@example.com")
    other = create_session(c)
    assert get_order(c, other.id, "ORD-10001") is None
    assert verified_orders(c, other.id) == set()


def test_get_order_unverified_other_order(c, s):
    verify_order(c, s.id, "ORD-10001", "alice@example.com")
    assert get_order(c, s.id, "ORD-10002") is None


def test_get_order_minimizes_fields(c, s):
    verify_order(c, s.id, "ORD-10001", "alice@example.com")
    o = get_order(c, s.id, "ORD-10001")
    assert set(o) == {
        "order_number",
        "status",
        "placed_at",
        "shipped_at",
        "delivered_at",
        "carrier",
        "tracking",
        "total",
        "items",
        "ship_to",
        "delivery_notes",
    }
    assert "alice@example.com" not in json.dumps(o)


def test_get_order_formats_values(c, s):
    verify_order(c, s.id, "ORD-10001", "alice@example.com")
    o = get_order(c, s.id, "ORD-10001")
    cents, city, state = c.execute(
        "SELECT total_cents, city, state FROM orders o JOIN customers c ON c.id = o.customer_id "
        "WHERE order_number = 'ORD-10001'"
    ).fetchone()
    assert o["total"] == f"${cents / 100:.2f}"
    assert o["ship_to"] == f"{city}, {state}"
    assert o["items"]
    for item in o["items"]:
        assert set(item) == {"name", "qty", "price"}
        assert item["price"].startswith("$")
    assert sum(i["qty"] for i in o["items"]) >= 1


def test_verified_row_is_idempotent(c, s):
    verify_order(c, s.id, "ORD-10001", "alice@example.com")
    assert verify_order(c, s.id, "ORD-10001", "alice@example.com") == VERIFIED
    n = c.execute("SELECT COUNT(*) FROM verified_orders").fetchone()[0]
    assert n == 1


def test_successes_do_not_count_as_failures(c, s):
    for _ in range(10):
        assert verify_order(c, s.id, "ORD-10001", "alice@example.com", now=T0) == VERIFIED


def test_session_rate_limit(c, s):
    for _ in range(5):
        verify_order(c, s.id, "ORD-10002", "x@x.com", now=T0)
    assert verify_order(c, s.id, "ORD-10002", "bob@example.com", now=T0) == RATE_LIMITED


def test_session_rate_limit_spans_orders(c, s):
    for n in ("ORD-10001", "ORD-10002", "ORD-10007", "ORD-99998", "ORD-99999"):
        verify_order(c, s.id, n, "x@x.com", now=T0)
    assert verify_order(c, s.id, "ORD-10002", "bob@example.com", now=T0) == RATE_LIMITED


def test_rate_limited_result_is_same_for_known_and_unknown_orders(c, s):
    for _ in range(5):
        verify_order(c, s.id, "ORD-10002", "x@x.com", now=T0)
    known = verify_order(c, s.id, "ORD-10001", "alice@example.com", now=T0)
    unknown = verify_order(c, s.id, "ORD-99999", "alice@example.com", now=T0)
    assert known == unknown == RATE_LIMITED


def test_rate_limited_attempt_grants_nothing(c, s):
    for _ in range(5):
        verify_order(c, s.id, "ORD-10002", "x@x.com", now=T0)
    verify_order(c, s.id, "ORD-10002", "bob@example.com", now=T0)
    assert get_order(c, s.id, "ORD-10002") is None
    assert verified_orders(c, s.id) == set()


def test_order_rate_limit_across_sessions(c):
    for _ in range(5):
        verify_order(c, create_session(c).id, "ORD-10002", "x@x.com", now=T0)
    assert (
        verify_order(c, create_session(c).id, "ORD-10002", "bob@example.com", now=T0)
        == RATE_LIMITED
    )


def test_order_rate_limit_does_not_block_other_orders(c):
    for _ in range(5):
        verify_order(c, create_session(c).id, "ORD-10002", "x@x.com", now=T0)
    assert (
        verify_order(c, create_session(c).id, "ORD-10001", "alice@example.com", now=T0) == VERIFIED
    )


def test_rate_limit_expires(c, s):
    for _ in range(5):
        verify_order(c, s.id, "ORD-10002", "x@x.com", now=T0)
    assert (
        verify_order(c, s.id, "ORD-10002", "bob@example.com", now=T0 + timedelta(minutes=16))
        == VERIFIED
    )


def test_rate_limit_still_active_inside_window(c, s):
    for _ in range(5):
        verify_order(c, s.id, "ORD-10002", "x@x.com", now=T0)
    assert (
        verify_order(c, s.id, "ORD-10002", "bob@example.com", now=T0 + timedelta(minutes=14))
        == RATE_LIMITED
    )


def test_naive_now_treated_as_utc(c, s):
    for _ in range(5):
        verify_order(c, s.id, "ORD-10002", "x@x.com", now=T0.replace(tzinfo=None))
    assert verify_order(c, s.id, "ORD-10002", "bob@example.com", now=T0) == RATE_LIMITED


def _spray_email(c, email, now=T0, spread=5):
    for i in range(spread):
        verify_order(c, create_session(c).id, f"ORD-9000{i}", email, now=now)


def test_email_limit_across_sessions_and_orders(c):
    _spray_email(c, "alice@example.com")
    fresh = create_session(c)
    assert verify_order(c, fresh.id, "ORD-10001", "alice@example.com", now=T0) == RATE_LIMITED
    assert get_order(c, fresh.id, "ORD-10001") is None


def test_email_limit_normalizes_email(c):
    emails = ["alice@example.com", " ALICE@example.com", "Alice@Example.com ", "ALICE@EXAMPLE.COM"]
    for i, email in enumerate(emails):
        verify_order(c, create_session(c).id, f"ORD-9000{i}", email, now=T0)
    verify_order(c, create_session(c).id, "ORD-90004", "  alice@EXAMPLE.com", now=T0)
    fresh = create_session(c)
    assert verify_order(c, fresh.id, "ORD-10001", "alice@example.com", now=T0) == RATE_LIMITED


def test_email_limit_does_not_block_other_emails(c):
    _spray_email(c, "alice@example.com")
    fresh = create_session(c)
    assert verify_order(c, fresh.id, "ORD-10002", "bob@example.com", now=T0) == VERIFIED


def test_email_limit_expires(c):
    _spray_email(c, "alice@example.com")
    later = T0 + timedelta(minutes=16)
    fresh = create_session(c)
    assert verify_order(c, fresh.id, "ORD-10001", "alice@example.com", now=later) == VERIFIED


def test_email_limit_counts_only_failures(c):
    for _ in range(6):
        assert (
            verify_order(c, create_session(c).id, "ORD-10001", "alice@example.com", now=T0)
            == VERIFIED
        )


def test_concurrent_attempts_cannot_overshoot_limit(tmp_path):
    path = tmp_path / "race.db"
    setup = db.connect(path)
    db.init_schema(setup)
    seed.seed_orders(setup)
    n = 20
    # distinct sessions and emails so only the per-order limit can stop them
    session_ids = [create_session(setup).id for _ in range(n)]
    barrier = threading.Barrier(n)
    results: list[VerifyResult] = []
    errors: list[BaseException] = []

    def attempt(i: int) -> None:
        conn = db.connect(path)
        try:
            barrier.wait()
            results.append(verify_order(conn, session_ids[i], "ORD-10002", f"w{i}@x.com", now=T0))
        except BaseException as exc:
            errors.append(exc)
        finally:
            conn.close()

    threads = [threading.Thread(target=attempt, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    failures = setup.execute(
        "SELECT COUNT(*) FROM verification_attempts "
        "WHERE order_number = 'ORD-10002' AND success = 0"
    ).fetchone()[0]
    assert failures == MAX_FAILURES
    assert results.count(NOT_VERIFIED) == MAX_FAILURES
    assert results.count(RATE_LIMITED) == n - MAX_FAILURES
    setup.close()
