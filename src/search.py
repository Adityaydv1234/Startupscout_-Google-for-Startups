"""In-memory semantic search over precomputed company embeddings."""

import json
from pathlib import Path

import numpy as np

from src.embeddings import Embedder

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class SearchEngine:
    def __init__(self):
        companies_path = DATA_DIR / "companies.json"
        embeddings_path = DATA_DIR / "embeddings.npy"

        with open(companies_path) as f:
            self.companies: list[dict] = json.load(f)

        self.embeddings: np.ndarray = np.load(embeddings_path)
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1
        self.embeddings = self.embeddings / norms

        self.embedder = Embedder()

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

    def search(
        self,
        query: str,
        min_score: float = 0.35,
        source: str | None = None,
        batch: str | None = None,
        industry: str | None = None,
        status: str | None = None,
        tag: str | None = None,
    ) -> list[dict]:
        query_vec = self.embedder.embed_query(query)

        scores = self.embeddings @ query_vec

        if source or batch or industry or status or tag:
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
            scores = scores * mask

        sorted_indices = np.argsort(scores)[::-1]

        results = []
        for idx in sorted_indices:
            score = float(scores[idx])
            if score < min_score:
                break
            company = dict(self.companies[idx])
            company["score"] = round(score, 4)
            results.append(company)
        return results
