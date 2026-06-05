"""Two-stage hybrid search: cosine+BM25 RRF retrieval → pluggable reranker."""

import json
import os
from pathlib import Path

import httpx
import numpy as np
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

load_dotenv()

from src.embeddings import Embedder, default_min_score, embeddings_filename

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

RRF_K = 60
HYBRID_TOP_N = 100

RERANKER_MODELS = {
    "cohere": "rerank-v3.5",
    "jina": "jina-reranker-v2-base-multilingual",
}


def _build_bm25_text(c: dict) -> str:
    parts = [c.get("name", "")]
    if c.get("one_liner"):
        parts.append(c["one_liner"])
    if c.get("long_description"):
        parts.append(c["long_description"][:400])
    return " ".join(parts).lower()


def _company_text(c: dict) -> str:
    return f"{c.get('name', '')}. {c.get('one_liner', '')}. {(c.get('long_description') or '')[:400]}"


class SearchEngine:
    def __init__(self):
        companies_path = DATA_DIR / "companies.json"
        self.embedder = Embedder()
        self.reranker = os.environ.get("RERANKER", "cohere").lower()

        with open(companies_path) as f:
            self.companies: list[dict] = json.load(f)

        # Load embeddings — prefer multi-field, fall back to single
        multi_path = DATA_DIR / embeddings_filename(self.embedder.provider, multi=True)
        single_path = DATA_DIR / embeddings_filename(self.embedder.provider, multi=False)

        if multi_path.exists():
            raw = np.load(multi_path, allow_pickle=True)
            print(f"Loaded multi-field embeddings: {raw.shape}")
        elif single_path.exists():
            raw = np.load(single_path, allow_pickle=True)
            print(f"Loaded single embeddings: {raw.shape}")
        else:
            raise FileNotFoundError(
                f"Missing embeddings. Run: "
                f"EMBEDDING_PROVIDER={self.embedder.provider} uv run python -m src.ingest --embed-only"
            )

        if raw.ndim == 3:
            norms = np.linalg.norm(raw, axis=2, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            self.embeddings = raw / norms
            self._multi = True
        else:
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
            norms[norms == 0] = 1
            self.embeddings = raw / norms
            self._multi = False

        self._default_min_score = default_min_score(self.embedder.provider)

        # BM25 index
        print("Building BM25 index ...")
        tokenized = [_build_bm25_text(c).split() for c in self.companies]
        self._bm25 = BM25Okapi(tokenized)
        print(f"BM25 index built over {len(tokenized)} documents")

        # API clients (lazy-loaded)
        self._cohere_client = None

        print(f"Reranker: {self.reranker} ({RERANKER_MODELS.get(self.reranker, 'unknown')})")

        self._sources = sorted({c["source"] for c in self.companies if c.get("source")})
        self._batches = sorted({c["batch"] for c in self.companies if c.get("batch")})
        self._industries = sorted({ind for c in self.companies for ind in (c.get("industries") or [])})
        self._statuses = sorted({c["status"] for c in self.companies if c.get("status")})
        self._tags = sorted({t for c in self.companies for t in (c.get("tags") or [])})

    @property
    def filters(self) -> dict:
        return {
            "sources": self._sources,
            "batches": self._batches,
            "industries": self._industries,
            "statuses": self._statuses,
            "tags": self._tags,
        }

    # ── Stage 1: Hybrid retrieval (cosine + BM25 → RRF) ──────────────────

    def _cosine_scores(self, query_vec: np.ndarray) -> np.ndarray:
        if self._multi:
            return np.einsum('nkd,d->nk', self.embeddings, query_vec).max(axis=1)
        return self.embeddings @ query_vec

    def _filter_mask(self, source, batch, industry, status, tag) -> np.ndarray | None:
        if not (source or batch or industry or status or tag):
            return None
        mask = np.ones(len(self.companies), dtype=bool)
        for i, c in enumerate(self.companies):
            if source and c.get("source") != source:
                mask[i] = False
            if batch and c.get("batch") != batch:
                mask[i] = False
            if industry and industry not in (c.get("industries") or []):
                mask[i] = False
            if status and c.get("status") != status:
                mask[i] = False
            if tag and tag not in (c.get("tags") or []):
                mask[i] = False
        return mask

    def _hybrid_candidates(
        self, query_text: str, query_vec: np.ndarray, mask: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (top_indices, cosine_scores) after RRF fusion."""
        cosine = self._cosine_scores(query_vec)
        bm25 = self._bm25.get_scores(query_text.lower().split())
        if mask is not None:
            cosine = cosine * mask
            bm25 = bm25 * mask

        cosine_ranks = np.argsort(np.argsort(-cosine))
        bm25_ranks = np.argsort(np.argsort(-bm25))
        rrf = 1.0 / (RRF_K + cosine_ranks) + 1.0 / (RRF_K + bm25_ranks)

        top_idx = np.argsort(rrf)[::-1][:HYBRID_TOP_N]
        return top_idx, cosine

    # ── Stage 2: Reranking ────────────────────────────────────────────────

    def _rerank_cohere(self, query: str, indices: np.ndarray) -> list[int]:
        if self._cohere_client is None:
            import cohere
            self._cohere_client = cohere.ClientV2(api_key=os.environ["COHERE_API_KEY"])
        docs = [_company_text(self.companies[i]) for i in indices]
        resp = self._cohere_client.rerank(
            model=RERANKER_MODELS["cohere"],
            query=query,
            documents=docs,
        )
        return [int(indices[r.index]) for r in resp.results]

    def _rerank_jina(self, query: str, indices: np.ndarray) -> list[int]:
        docs = [_company_text(self.companies[i]) for i in indices]
        resp = httpx.post(
            "https://api.jina.ai/v1/rerank",
            headers={
                "Authorization": f"Bearer {os.environ['JINA_API_KEY']}",
                "Content-Type": "application/json",
            },
            json={
                "model": RERANKER_MODELS["jina"],
                "query": query,
                "documents": docs,
                "top_n": len(docs),
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        results = resp.json()["results"]
        return [int(indices[r["index"]]) for r in results]

    def _rerank(self, query: str, indices: np.ndarray, reranker: str) -> list[int]:
        if reranker == "cohere":
            return self._rerank_cohere(query, indices)
        elif reranker == "jina":
            return self._rerank_jina(query, indices)
        else:
            raise ValueError(f"Unknown reranker '{reranker}'. Valid options: cohere, jina")

    # ── Public API ────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        min_score: float | None = None,
        source: str | None = None,
        batch: str | None = None,
        industry: str | None = None,
        status: str | None = None,
        tag: str | None = None,
        reranker: str | None = None,
    ) -> list[dict]:
        if min_score is None:
            min_score = self._default_min_score

        query_vec = self.embedder.embed_query(query)
        mask = self._filter_mask(source, batch, industry, status, tag)
        active_reranker = reranker or self.reranker

        # Stage 1: hybrid retrieval
        top_indices, cosine_scores = self._hybrid_candidates(query, query_vec, mask)

        # Stage 2: rerank
        reranked_indices = self._rerank(query, top_indices, active_reranker)

        results = []
        for idx in reranked_indices:
            cs = float(cosine_scores[idx])
            if cs < min_score:
                continue
            company = dict(self.companies[idx])
            company["score"] = round(cs, 4)
            results.append(company)
        results.sort(key=lambda c: c["score"], reverse=True)
        return results
