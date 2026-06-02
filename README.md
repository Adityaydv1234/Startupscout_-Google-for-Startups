---
title: NicheFind
emoji: 🔍
colorFrom: yellow
colorTo: red
sdk: docker
pinned: false
short_description: Find your niche in the startup world
---

# NicheFind — Startup Discovery Engine

Describe your problem or idea and instantly discover funded startups working in the same space.

Searches across **Y Combinator**, **a16z**, **Sequoia**, and **South Park Commons** portfolios using semantic similarity.

## Setup

```bash
cp .env.example .env
# Edit .env if needed (defaults to free local embeddings)

# One-time: fetch company data and generate embeddings
uv run python -m src.ingest

# Start the server
uv run python -m src.server
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

## Embedding Providers

Set `EMBEDDING_PROVIDER` in `.env` to choose the backend:

| Value | Model | Cost | API Key? |
|-------|-------|------|----------|
| `local` (default) | `all-MiniLM-L6-v2` via sentence-transformers | Free | No |
| `openai` | `text-embedding-3-small` | ~$0.01 per ingest | `OPENAI_API_KEY` required |

You must re-run ingest when switching providers. Both embedding files can be committed so prod can switch via env var without re-ingesting:

```bash
# Generate local embeddings (free)
EMBEDDING_PROVIDER=local uv run python -m src.ingest --embed-only

# Generate OpenAI embeddings (~$0.01 one-time)
EMBEDDING_PROVIDER=openai uv run python -m src.ingest --embed-only
```

Saved as `data/embeddings.local.npy` (384-dim) and `data/embeddings.openai.npy` (1536-dim).

## How It Works

1. **Ingest** — Downloads company data from each accelerator's public portfolio, builds search text, and generates vector embeddings.
2. **Search** — Embeds your query with the same model, computes cosine similarity against all companies, and returns matches above a relevance threshold.
3. **Serve** — FastAPI serves the search API and a static HTML/JS frontend.

## Deployment (Hugging Face Spaces)

This app deploys for free to [Hugging Face Spaces](https://huggingface.co/spaces) via Docker.

1. Create a free Hugging Face account and a new Space (SDK: Docker).
2. Generate an [access token](https://huggingface.co/settings/tokens) with write permissions.
3. In your GitHub repo, add these secrets/variables:
   - **Secret** `HF_TOKEN` — your Hugging Face token
   - **Variable** `HF_SPACE_ID` — e.g. `your-username/suggest-orgs`
4. Push to `main` — GitHub Actions syncs to HF Spaces automatically.

Your app will be live at `https://<username>-suggest-orgs.hf.space`.
