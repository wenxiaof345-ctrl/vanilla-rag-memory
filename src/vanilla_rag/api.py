from __future__ import annotations

import hmac
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from .embeddings import build_embedder
from .memory_store import MemoryMessage, RequestConflictError, SQLiteMemoryStore


class MessagePayload(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)
    timestamp: int | None = None


class AddRequest(BaseModel):
    request_id: str = Field(min_length=1)
    messages: list[MessagePayload] = Field(min_length=1, max_length=20)
    user_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)


class AddResponse(BaseModel):
    success: Literal[True] = True
    request_id: str
    user_id: str
    session_id: str


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    options: list[str] | None = None
    user_id: str = Field(min_length=1)
    top_k: int = Field(gt=0, le=100)


class SearchItem(BaseModel):
    id: str
    content: str
    score: float | None = None
    created_at: str | None = None


class SearchResponse(BaseModel):
    data: list[SearchItem]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    requests: int
    memories: int
    users: int


@lru_cache(maxsize=1)
def get_store() -> SQLiteMemoryStore:
    model = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    device = os.environ.get("EMBEDDING_DEVICE") or None
    query_prefix = os.environ.get("EMBEDDING_QUERY_PREFIX")
    database = os.environ.get("MEMORY_DB_PATH", "artifacts/memory.db")
    chunk_tokens = int(os.environ.get("MEMORY_CHUNK_TOKENS", "320"))
    overlap_tokens = int(os.environ.get("MEMORY_CHUNK_OVERLAP", "40"))
    retrieval_mode = os.environ.get("MEMORY_RETRIEVAL_MODE", "enhanced").lower()
    rrf_k = int(os.environ.get("MEMORY_RRF_K", "60"))
    lexical_weight = float(os.environ.get("MEMORY_LEXICAL_WEIGHT", "0.25"))
    context_messages = int(os.environ.get("MEMORY_CONTEXT_MESSAGES", "1"))
    option_view_weight = float(os.environ.get("MEMORY_OPTION_VIEW_WEIGHT", "0.2"))
    return SQLiteMemoryStore(
        database,
        build_embedder(model, device, query_prefix),
        chunk_tokens=chunk_tokens,
        overlap_tokens=overlap_tokens,
        retrieval_mode=retrieval_mode,
        rrf_k=rrf_k,
        lexical_weight=lexical_weight,
        context_messages=context_messages,
        option_view_weight=option_view_weight,
    )


def require_api_key(
    authorization: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header()] = None,
) -> None:
    expected = os.environ.get("MEMORY_API_KEY", "")
    if not expected:
        if os.environ.get("ALLOW_UNAUTHENTICATED", "false").lower() == "true":
            return
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="MEMORY_API_KEY is not configured")
    provided = x_api_key
    if not provided and authorization:
        scheme, separator, credential = authorization.partition(" ")
        if separator and scheme.lower() in {"bearer", "token"}:
            provided = credential
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")


@asynccontextmanager
async def lifespan(_: FastAPI):
    if os.environ.get("SKIP_MODEL_STARTUP", "false").lower() != "true":
        get_store()
    yield


app = FastAPI(title="Vanilla RAG Memory API", version="0.4.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health(store: Annotated[SQLiteMemoryStore, Depends(get_store)]) -> HealthResponse:
    return HealthResponse(**store.stats())


@app.post("/add", response_model=AddResponse, dependencies=[Depends(require_api_key)])
def add_memory(payload: AddRequest, store: Annotated[SQLiteMemoryStore, Depends(get_store)]) -> AddResponse:
    messages = [MemoryMessage(role=item.role, content=item.content, timestamp=item.timestamp) for item in payload.messages]
    try:
        store.add(payload.request_id, payload.user_id, payload.session_id, messages)
    except RequestConflictError as error:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error
    return AddResponse(
        request_id=payload.request_id,
        user_id=payload.user_id,
        session_id=payload.session_id,
    )


@app.post("/search", response_model=SearchResponse, dependencies=[Depends(require_api_key)])
def search_memory(payload: SearchRequest, store: Annotated[SQLiteMemoryStore, Depends(get_store)]) -> SearchResponse:
    hits = store.search(payload.user_id, payload.query, payload.top_k, payload.options)
    return SearchResponse(data=[SearchItem(**hit.__dict__) for hit in hits])
