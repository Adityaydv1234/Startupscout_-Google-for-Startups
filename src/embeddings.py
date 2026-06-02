"""Unified embedding interface supporting local (sentence-transformers) and OpenAI backends."""

import os

import numpy as np
from dotenv import load_dotenv

load_dotenv()

LOCAL_MODEL_NAME = "all-MiniLM-L6-v2"
OPENAI_MODEL_NAME = "text-embedding-3-small"
BATCH_SIZE = 128


def get_provider() -> str:
    return os.environ.get("EMBEDDING_PROVIDER", "local").lower()


def embeddings_filename(provider: str | None = None) -> str:
    p = provider or get_provider()
    return f"embeddings.{p}.npy"


def default_min_score(provider: str | None = None) -> float:
    return 0.45 if (provider or get_provider()) == "openai" else 0.35


class Embedder:
    def __init__(self):
        self.provider = get_provider()
        if self.provider == "openai":
            from openai import OpenAI

            self._client = OpenAI()
            self.dim = 1536
        else:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(LOCAL_MODEL_NAME)
            self.dim = self._model.get_embedding_dimension()

    def embed_batch(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        if self.provider == "openai":
            return self._embed_batch_openai(texts)
        return self._embed_batch_local(texts, show_progress)

    def embed_query(self, query: str) -> np.ndarray:
        if self.provider == "openai":
            resp = self._client.embeddings.create(
                model=OPENAI_MODEL_NAME, input=[query]
            )
            vec = np.array(resp.data[0].embedding, dtype=np.float32)
        else:
            vec = self._model.encode(query, convert_to_numpy=True).astype(np.float32)
        return vec / np.linalg.norm(vec)

    def _embed_batch_openai(self, texts: list[str]) -> np.ndarray:
        all_embeddings: list[list[float]] = []
        total = len(texts)
        for i in range(0, total, BATCH_SIZE):
            batch = texts[i : i + BATCH_SIZE]
            n = i // BATCH_SIZE + 1
            total_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE
            print(f"  Embedding batch {n}/{total_batches} ({len(batch)} texts) ...")
            resp = self._client.embeddings.create(
                model=OPENAI_MODEL_NAME, input=batch
            )
            all_embeddings.extend([d.embedding for d in resp.data])
        return np.array(all_embeddings, dtype=np.float32)

    def _embed_batch_local(self, texts: list[str], show_progress: bool) -> np.ndarray:
        return self._model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        ).astype(np.float32)
