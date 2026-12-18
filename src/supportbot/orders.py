import hmac
import sqlite3
from datetime import UTC, datetime, timedelta
from enum import StrEnum

from supportbot.sessions import utc_iso

MAX_FAILURES = 5
WINDOW = timedelta(minutes=15)

# Compared against when the order does not exist, so both failure paths do the same work.
_DUMMY_EMAIL = "no-such-customer@invalid"


class VerifyResult(StrEnum):
    VERIFIED = "verified"
    NOT_VERIFIED = "not_verified"
    RATE_LIMITED = "rate_limited"


def _norm_order(order_number: str) -> str:
    return order_number.strip().upper()


def _norm_email(email: str) -> str:
    return email.strip().casefold()


def _money(cents: int) -> str:
    return f"${cents // 100}.{cents % 100:02d}"


_FAILURES_BY_SESSION = (
    "SELECT COUNT(*) FROM verification_attempts WHERE session_id = ? AND success = 0 AND at >= ?"
)
_FAILURES_BY_ORDER = (
    "SELECT COUNT(*) FROM verification_attempts WHERE order_number = ? AND success = 0 AND at >= ?"
)


def verify_order(
    conn: sqlite3.Connection,
    session_id: str,
    order_number: str,
    email: str,
    now: datetime | None = None,
) -> VerifyResult:
    now = now or datetime.now(UTC)
    order_number = _norm_order(order_number)
    since = utc_iso(now - WINDOW)

    if (
        conn.execute(_FAILURES_BY_SESSION, (session_id, since)).fetchone()[0] >= MAX_FAILURES
        or conn.execute(_FAILURES_BY_ORDER, (order_number, since)).fetchone()[0] >= MAX_FAILURES
    ):
        return VerifyResult.RATE_LIMITED

    row = conn.execute(
        "SELECT c.email FROM orders o JOIN customers c ON c.id = o.customer_id "
        "WHERE o.order_number = ?",
        (order_number,),
    ).fetchone()
    expected = _norm_email(row["email"]) if row else _DUMMY_EMAIL
    matched = hmac.compare_digest(expected.encode("utf-8"), _norm_email(email).encode("utf-8"))
    ok = row is not None and matched

    with conn:
        conn.execute(
            "INSERT INTO verification_attempts (session_id, order_number, success, at) "
            "VALUES (?, ?, ?, ?)",
            (session_id, order_number, int(ok), utc_iso(now)),
        )
        if ok:
            conn.execute(
                "INSERT OR IGNORE INTO verified_orders (session_id, order_number) VALUES (?, ?)",
                (session_id, order_number),
            )
    return VerifyResult.VERIFIED if ok else VerifyResult.NOT_VERIFIED


def verified_orders(conn: sqlite3.Connection, session_id: str) -> set[str]:
    rows = conn.execute(
        "SELECT order_number FROM verified_orders WHERE session_id = ?", (session_id,)
    )
    return {r["order_number"] for r in rows}


def get_order(conn: sqlite3.Connection, session_id: str, order_number: str) -> dict | None:
    order_number = _norm_order(order_number)
    allowed = conn.execute(
        "SELECT 1 FROM verified_orders WHERE session_id = ? AND order_number = ?",
        (session_id, order_number),
    ).fetchone()
    if not allowed:
        return None
    o = conn.execute(
        "SELECT o.*, c.city, c.state FROM orders o JOIN customers c ON c.id = o.customer_id "
        "WHERE o.order_number = ?",
        (order_number,),
    ).fetchone()
    if o is None:
        return None
    items = conn.execute(
        "SELECT name, qty, price_cents FROM order_items WHERE order_number = ? ORDER BY rowid",
        (order_number,),
    )
    return {
        "order_number": o["order_number"],
        "status": o["status"],
        "placed_at": o["placed_at"],
        "shipped_at": o["shipped_at"],
        "delivered_at": o["delivered_at"],
        "carrier": o["carrier"],
        "tracking": o["tracking"],
        "total": _money(o["total_cents"]),
        "items": [
            {"name": i["name"], "qty": i["qty"], "price": _money(i["price_cents"])} for i in items
        ],
        "ship_to": f"{o['city']}, {o['state']}",
        "delivery_notes": o["delivery_notes"],
    }
