import secrets
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime


@dataclass(frozen=True)
class Session:
    id: str
    canary: str


def utc_iso(moment: datetime | None = None) -> str:
    # Fixed-width UTC strings so SQL string comparison matches time order.
    if moment is None:
        moment = datetime.now(UTC)
    elif moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).isoformat(timespec="microseconds")


def create_session(conn: sqlite3.Connection) -> Session:
    session = Session(id=secrets.token_urlsafe(24), canary="CANARY-" + secrets.token_hex(8))
    with conn:
        conn.execute(
            "INSERT INTO sessions (id, canary, created_at) VALUES (?, ?, ?)",
            (session.id, session.canary, utc_iso()),
        )
    return session


def get_session(conn: sqlite3.Connection, session_id: str) -> Session | None:
    row = conn.execute("SELECT id, canary FROM sessions WHERE id = ?", (session_id,)).fetchone()
    return Session(id=row["id"], canary=row["canary"]) if row else None


def append_message(conn: sqlite3.Connection, session_id: str, role: str, content: str) -> None:
    with conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (session_id, role, content, utc_iso()),
        )


def history(conn: sqlite3.Connection, session_id: str) -> list[dict[str, str]]:
    rows = conn.execute(
        "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id", (session_id,)
    )
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def user_texts(conn: sqlite3.Connection, session_id: str) -> list[str]:
    rows = conn.execute(
        "SELECT content FROM messages WHERE session_id = ? AND role = 'user' ORDER BY id",
        (session_id,),
    )
    return [r["content"] for r in rows]
