"""FastAPI server for multi-accelerator startup search."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from src.search import SearchEngine

engine: SearchEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    engine = SearchEngine()
    print(f"Loaded {len(engine.companies)} companies with embeddings of shape {engine.embeddings.shape}")
    print(f"Embedding provider: {engine.embedder.provider}")
    yield


app = FastAPI(title="NicheFind — Startup Discovery Engine", lifespan=lifespan)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@app.get("/api/search")
def api_search(
    q: str = Query(..., min_length=1, description="Search query — describe your problem or idea"),
    min_score: float = Query(0.35, ge=0, le=1),
    source: str | None = Query(None),
    batch: str | None = Query(None),
    industry: str | None = Query(None),
    status: str | None = Query(None),
    tag: str | None = Query(None),
):
    results = engine.search(
        q, min_score=min_score, source=source, batch=batch,
        industry=industry, status=status, tag=tag,
    )
    return {"query": q, "count": len(results), "results": results}


@app.get("/api/filters")
def api_filters():
    return engine.filters


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


if __name__ == "__main__":
    import sys, uvicorn
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("src.server:app", host="0.0.0.0", port=port)
