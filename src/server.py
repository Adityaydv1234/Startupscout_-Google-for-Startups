"""FastAPI server for multi-accelerator startup search."""

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Ensure project root is on sys.path when running as `python src/server.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from src.search import SearchEngine
from src.embeddings import embeddings_filename, get_provider

engine: SearchEngine | None = None


def _embedding_files_to_fetch() -> list[str]:
    """Return filenames that should be pulled from HF Hub (only when configured)."""
    if not os.environ.get("HF_DATASET_REPO"):
        return []
    provider = get_provider()
    return [
        embeddings_filename(provider, multi=True),
        embeddings_filename(provider, multi=False),
    ]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    files = _embedding_files_to_fetch()
    if files:
        from src.storage import ensure_embeddings
        ensure_embeddings(files)
    engine = SearchEngine()
    print(f"Loaded {len(engine.companies)} companies with embeddings of shape {engine.embeddings.shape}")
    print(f"Embedding provider: {engine.embedder.provider}")
    yield


app = FastAPI(title="StartupScout — Startup Discovery Engine", lifespan=lifespan)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@app.get("/api/search")
def api_search(
    q: str = Query(..., min_length=1, description="Search query — describe your problem or idea"),
    min_score: float | None = Query(None, ge=0, le=1),
    source: str | None = Query(None),
    batch: str | None = Query(None),
    industry: str | None = Query(None),
    status: str | None = Query(None),
    tag: str | None = Query(None),
):
    score = min_score if min_score is not None else engine._default_min_score
    results = engine.search(
        q, min_score=score, source=source, batch=batch,
        industry=industry, status=status, tag=tag,
    )
    return {"query": q, "reranker": engine.reranker, "count": len(results), "results": results}


@app.get("/api/filters")
def api_filters():
    return engine.filters


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("src.server:app", host="0.0.0.0", port=port)
