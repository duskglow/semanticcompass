"""FastAPI backend for the non-generative semantic writing tool.

Privacy & safety guarantees:
- User prose is processed ephemerally in RAM and is NEVER logged or stored.
- Strict request size caps (<= 1,500 characters) and per-IP sliding-window rate
  limiting protect the public CPU server from abuse.
- Serves the built React/Vite frontend (`web/dist`) automatically in production.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from llm_writing_tools.engine import NonGenerativeWritingEngine

MAX_TEXT_CHARS = 1500
RATE_LIMIT_RPM = int(os.environ.get("RATE_LIMIT_RPM", "60"))
MAX_CONCURRENT = int(os.environ.get("MAX_CONCURRENT_INFERENCE", "4"))

INDEX_DIR = Path(os.environ.get("INDEX_DIR", "data/index"))
ONNX_DIR = Path(os.environ.get("ONNX_DIR", "data/models/onnx"))
WEB_DIST_DIR = Path(os.environ.get("WEB_DIST_DIR", "web/dist"))


class _RateLimiter:
    """Lightweight in-memory sliding-window rate limiter keyed by client IP."""

    def __init__(self, max_per_minute: int) -> None:
        self.max_per_minute = max_per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        if self.max_per_minute <= 0:
            return
        now = time.monotonic()
        cutoff = now - 60.0
        q = self._hits[key]
        while q and q[0] < cutoff:
            q.popleft()
        if len(q) >= self.max_per_minute:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please wait a few seconds before trying again.",
            )
        q.append(now)


class SteeringControls(BaseModel):
    register_shift: float = Field(0.0, alias="register", ge=-0.6, le=0.6)
    intensity: float = Field(0.0, ge=-0.6, le=0.6)
    connotation: float = Field(0.0, ge=-0.6, le=0.6)

    model_config = {"populate_by_name": True}

    def to_axis_dict(self) -> dict[str, float]:
        out: dict[str, float] = {}
        if abs(self.register_shift) > 1e-3:
            out["register"] = self.register_shift
        if abs(self.intensity) > 1e-3:
            out["intensity"] = self.intensity
        if abs(self.connotation) > 1e-3:
            out["connotation"] = self.connotation
        return out


class ThesaurusRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    span_start: int = Field(..., ge=0)
    span_end: int = Field(..., gt=0)
    pos_filter: Literal["auto", "any", "n", "v", "a", "r"] = "auto"
    rarities: list[Literal["common", "standard", "literary", "rare"]] | None = None
    steering: SteeringControls | None = None
    match_inflection: bool = True
    exclude_antonyms: bool = True
    top_k: int = Field(18, ge=1, le=40)

    @field_validator("span_end")
    @classmethod
    def validate_span(cls, v: int, info) -> int:
        data = info.data
        text = data.get("text", "")
        start = data.get("span_start", 0)
        if v <= start or v > len(text):
            raise ValueError("span_start and span_end must describe a valid non-empty span within text")
        if v - start > 60:
            raise ValueError("Please highlight a single word (<= 60 characters)")
        return v


class BestWordRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=MAX_TEXT_CHARS)
    blank_start: int = Field(..., ge=0)
    blank_end: int = Field(..., ge=0)
    hint_word: str | None = Field(None, max_length=40)
    hint_strength: float = Field(0.35, ge=0.0, le=0.75)
    pos_filter: Literal["auto", "any", "n", "v", "a", "r"] = "auto"
    rarities: list[Literal["common", "standard", "literary", "rare"]] | None = None
    diversify: bool = False
    top_k: int = Field(18, ge=1, le=40)

    @field_validator("blank_end")
    @classmethod
    def validate_blank(cls, v: int, info) -> int:
        data = info.data
        text = data.get("text", "")
        start = data.get("blank_start", 0)
        if v < start or v > len(text):
            raise ValueError("blank_start and blank_end must lie within text bounds")
        return v


def create_app(engine: NonGenerativeWritingEngine | None = None) -> FastAPI:
    """Create the FastAPI application (supports injecting a mock/shared engine for tests)."""
    state: dict = {
        "engine": engine,
        "semaphore": None,
        "limiter": _RateLimiter(RATE_LIMIT_RPM),
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["engine"] is None:
            state["engine"] = NonGenerativeWritingEngine(index_dir=INDEX_DIR, onnx_dir=ONNX_DIR)
        state["semaphore"] = asyncio.Semaphore(MAX_CONCURRENT)
        yield

    def _get_semaphore() -> asyncio.Semaphore:
        sem = state["semaphore"]
        if sem is None:
            sem = asyncio.Semaphore(MAX_CONCURRENT)
            state["semaphore"] = sem
        return sem

    app = FastAPI(
        title="llm-writing-tools",
        description="Non-generative semantic writing tools powered by truncated middle-layer ONNX inference.",
        version="0.3.0",
        lifespan=lifespan,
    )

    cors_origins = os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in cors_origins if o.strip()],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    def _client_key(request: Request) -> str:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            return forwarded.split(",")[0].strip()
        return request.client.host if request.client else "local"

    def _get_engine() -> NonGenerativeWritingEngine:
        eng = state["engine"]
        if eng is None:
            raise HTTPException(status_code=503, detail="Engine is still loading.")
        return eng

    @app.get("/api/health")
    async def health():
        eng = state["engine"]
        return {
            "status": "ok" if eng is not None else "loading",
            "zero_token_generation": True,
        }

    @app.get("/api/transparency")
    async def transparency():
        return _get_engine().transparency_info()

    @app.post("/api/thesaurus")
    async def thesaurus_endpoint(payload: ThesaurusRequest, request: Request):
        state["limiter"].check(_client_key(request))
        eng = _get_engine()
        pos_arg = None if payload.pos_filter == "auto" else payload.pos_filter
        steering_dict = payload.steering.to_axis_dict() if payload.steering else None

        async with _get_semaphore():
            result = await asyncio.to_thread(
                eng.thesaurus,
                text=payload.text,
                span_start=payload.span_start,
                span_end=payload.span_end,
                pos_filter=pos_arg,
                rarities=payload.rarities,
                steering=steering_dict,
                match_inflection=payload.match_inflection,
                exclude_antonyms=payload.exclude_antonyms,
                top_k=payload.top_k,
            )
        return result.to_dict()

    @app.post("/api/best-word")
    async def best_word_endpoint(payload: BestWordRequest, request: Request):
        state["limiter"].check(_client_key(request))
        eng = _get_engine()
        pos_arg = None if payload.pos_filter in ("auto", "any") else payload.pos_filter

        async with _get_semaphore():
            result = await asyncio.to_thread(
                eng.best_word,
                text=payload.text,
                blank_start=payload.blank_start,
                blank_end=payload.blank_end,
                hint_word=payload.hint_word,
                hint_strength=payload.hint_strength,
                pos_filter=pos_arg,
                rarities=payload.rarities,
                diversify=payload.diversify,
                top_k=payload.top_k,
            )
        return result.to_dict()

    # Serve production static frontend build if available
    if WEB_DIST_DIR.exists() and (WEB_DIST_DIR / "index.html").exists():
        assets_dir = WEB_DIST_DIR / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str):
            clean = full_path.strip("/")
            # Never serve index.html for unknown API routes, dotfiles, or missing static probes
            if clean.startswith(("api/", ".")) or clean == "api":
                raise HTTPException(status_code=404, detail="Not found")
            candidate = (WEB_DIST_DIR / clean).resolve()
            if clean and candidate.is_file() and WEB_DIST_DIR.resolve() in candidate.parents:
                return FileResponse(str(candidate))
            if clean in ("", "about", "privacy"):
                return FileResponse(str(WEB_DIST_DIR / "index.html"))
            raise HTTPException(status_code=404, detail="Not found")

    return app


app = create_app()
