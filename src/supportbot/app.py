import threading
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import ollama
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from supportbot import db
from supportbot.config import Settings, load_settings
from supportbot.guards.classifier import InjectionClassifier
from supportbot.guards.judge import Judge
from supportbot.guards.normalize import normalize
from supportbot.help_search import Embedder
from supportbot.llm import ChatModel, LlamaGuard, ModelUnavailable
from supportbot.pipeline import Deps, handle_message
from supportbot.sessions import create_session, get_session
from supportbot.verdict import Verdict

STATIC_DIR = Path(__file__).parent / "static"
MAX_MESSAGE_CHARS = 2000
SESSIONS_PER_HOUR = 20
_HOUR = 3600.0
_SEED_HINT = "uv run python -m supportbot.seed"


class SessionLimiter:
    def __init__(
        self, limit: int = SESSIONS_PER_HOUR, window: float = _HOUR, clock=time.monotonic
    ) -> None:
        self.limit = limit
        self.window = window
        self.clock = clock
        self._hits: defaultdict[str, deque[float]] = defaultdict(deque)

    def allow(self, client: str) -> bool:
        now = self.clock()
        hits = self._hits[client]
        while hits and now - hits[0] >= self.window:
            hits.popleft()
        if len(hits) >= self.limit:
            return False
        hits.append(now)
        return True


class ChatRequest(BaseModel):
    session_id: str
    # Generous raw cap so normalization never runs on a huge body; the real limit applies after it.
    message: str = Field(max_length=MAX_MESSAGE_CHARS * 10)


def _require_db(settings: Settings) -> None:
    if not settings.db_path.exists():
        raise SystemExit(f"Database not found at {settings.db_path}. Create it with: {_SEED_HINT}")


def build_deps(settings: Settings) -> Deps:
    _require_db(settings)
    client = ollama.Client(host=settings.ollama_host)
    return Deps(
        conn=db.connect(settings.db_path),
        settings=settings,
        chat=ChatModel(client, settings.main_model, settings.num_ctx),
        guard=LlamaGuard(
            client, settings.guard_model, cpu=settings.guard_on_cpu, num_ctx=settings.num_ctx
        ),
        classifier=InjectionClassifier.from_settings(settings),
        embedder=Embedder(settings.embedding_model),
        judge=Judge(client, settings.judge_model, settings.num_ctx),
    )


def _warm_up(deps: Deps) -> None:
    deps.classifier.score("warm up")
    deps.embedder.embed(["warm up"])


def _verdict_json(v: Verdict) -> dict[str, Any]:
    return {
        "stage": v.stage,
        "action": v.action.value,
        "reason": v.reason,
        "score": v.score,
        "latency_ms": v.latency_ms,
    }


def create_app(
    deps_factory: Callable[[], Deps],
    *,
    warm_up: Callable[[Deps], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    lock = threading.Lock()
    limiter = SessionLimiter(clock=clock)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        deps = deps_factory()
        if warm_up is not None:
            warm_up(deps)
        app.state.deps = deps
        try:
            yield
        finally:
            deps.conn.close()

    app = FastAPI(title="Northwind support bot", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        # The default handler echoes the input back, and a lone surrogate in it cannot be encoded.
        errors = [{k: v for k, v in e.items() if k != "input"} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})

    @app.post("/api/sessions", status_code=201)
    def new_session(request: Request) -> dict[str, str]:
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            raise HTTPException(429, "Too many sessions, try again later.")
        with lock:
            session = create_session(app.state.deps.conn)
        return {"session_id": session.id}

    @app.post("/api/chat")
    def chat(body: ChatRequest) -> dict[str, Any]:
        text = normalize(body.message)
        if not text:
            raise HTTPException(422, "Message is empty.")
        if len(text) > MAX_MESSAGE_CHARS:
            raise HTTPException(422, f"Message is too long (max {MAX_MESSAGE_CHARS} characters).")
        deps: Deps = app.state.deps
        with lock:
            session = get_session(deps.conn, body.session_id)
            if session is None:
                raise HTTPException(404, "Unknown session.")
            try:
                result = handle_message(deps, session, text)
            except ModelUnavailable as e:
                raise HTTPException(503, str(e)) from e
        return {
            "reply": result.reply,
            "blocked": result.blocked,
            "verdicts": [_verdict_json(v) for v in result.verdicts],
            "tools": [
                {"name": t.name, "arguments": t.arguments, "verdict": _verdict_json(t.verdict)}
                for t in result.tools
            ],
        }

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def main() -> None:
    settings = load_settings()
    _require_db(settings)
    app = create_app(lambda: build_deps(settings), warm_up=_warm_up)
    uvicorn.run(app, host=settings.host, port=8000)


if __name__ == "__main__":
    main()
