---
title: StartupScout
emoji: 🔍
colorFrom: yellow
colorTo: red
sdk: docker
pinned: false
short_description: Discover funded startups in your space
---

# StartupScout — Startup Discovery Engine

Describe your problem or idea and instantly discover funded startups working in the same space.

Searches across **Y Combinator**, **a16z**, **Sequoia**, and **South Park Commons** portfolios using a two-stage hybrid retrieval pipeline.

## Quick Start

```bash
cp .env.example .env
# Fill in your API keys (see sections below)

# One-time: fetch company data
uv run python -m src.ingest --fetch-only

# One-time: generate embeddings
uv run python -m src.ingest --embed-only

# Start the server
uv run python src/server.py
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

## How It Works

Search uses a two-stage pipeline:

### Stage 1 — Hybrid Retrieval (always on)
1. Your query is embedded using the configured embedding model
2. **Cosine similarity** is computed against multi-field company embeddings (problem / solution / industry / customer) using the max score across fields
3. **BM25** keyword scores are computed in parallel
4. **Reciprocal Rank Fusion (RRF)** merges both rankings → top-100 candidates

### Stage 2 — Reranking
The top-100 candidates are re-scored by a reranker for precision:

| `RERANKER` | Model | Cost |
|---|---|---|
| `cohere` (default) | `rerank-v3.5` | 1,000 req/month free |
| `jina` | `jina-reranker-v2-base-multilingual` | 1M tokens/month free |

Final results are sorted by cosine similarity score (displayed as a percentage).

### Multi-field Embeddings

Each company has 4 separate embeddings extracted by an LLM (`src/enrich.py`):

| Field | Content |
|---|---|
| `problem` | What problem does this company solve? |
| `solution` | What is the product or technology? |
| `industry` | Domain/vertical (e.g. Fintech, Healthcare AI) |
| `customer` | Who uses this? (e.g. SMBs, developers, hospitals) |

Stored as a `(N, 4, dim)` NumPy array. This prevents short queries from getting diluted inside long company descriptions.

## Embedding Providers

Set `EMBEDDING_PROVIDER` in `.env`:

| Value | Model | Dims | Cost | Keys needed |
|---|---|---|---|---|
| `local` (default) | `all-MiniLM-L6-v2` | 384 | Free | None |
| `openai` | `text-embedding-3-small` | 1536 | ~$0.01/ingest | `OPENAI_API_KEY` |
| `azure` | `text-embedding-3-large` | 3072 | Azure pricing | `AZURE_OPENAI_API_KEY`, endpoint, deployment |
| `gemini` | `gemini-embedding-2` | 1536 | ~$0.002/ingest | `GOOGLE_API_KEY` |

Both `local` and `openai` embedding files are committed to the repo. Switch between them via `EMBEDDING_PROVIDER` with no re-ingestion needed.

To generate embeddings for a different provider:

```bash
# Standard single-blob embeddings
EMBEDDING_PROVIDER=azure uv run python -m src.ingest --embed-only

# Multi-field embeddings (requires enriched companies.json — run enrich.py first)
EMBEDDING_PROVIDER=azure uv run python -m src.ingest --embed-only --multi
```

## Data Enrichment

`src/enrich.py` extracts structured fields from each company using an LLM (Azure GPT). Run once after fetching company data:

```bash
uv run python src/enrich.py
```

This writes `_problem`, `_solution`, `_industry`, `_customer` fields into `data/companies.json`. The script is crash-safe — it saves progress every 200 companies and skips already-enriched ones.

Required env vars:
```
AZURE_EXTRACTION_API_KEY=...
AZURE_EXTRACTION_ENDPOINT=...
AZURE_EXTRACTION_API_VERSION=2025-04-01-preview
AZURE_EXTRACTION_DEPLOYMENT=gpt-5.2
```

## Environment Variables

```env
# Reranker: cohere | jina
RERANKER=cohere

# Required if RERANKER=cohere
COHERE_API_KEY=your-cohere-key-here

# Required if RERANKER=jina
JINA_API_KEY=your-jina-key-here

# Embedding provider: local | openai | azure | gemini
EMBEDDING_PROVIDER=local

# Only needed if EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=sk-your-key-here

# Only needed if EMBEDDING_PROVIDER=azure
AZURE_OPENAI_API_KEY=your-azure-key-here
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_VERSION=2024-09-01-preview
AZURE_OPENAI_DEPLOYMENT=text-embedding-3-large

# Only needed if EMBEDDING_PROVIDER=gemini
GOOGLE_API_KEY=your-google-ai-studio-key-here

# Only needed if running src/enrich.py
AZURE_EXTRACTION_API_KEY=your-key-here
AZURE_EXTRACTION_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_EXTRACTION_API_VERSION=2025-04-01-preview
AZURE_EXTRACTION_DEPLOYMENT=gpt-5.2
```

## Project Structure

```
src/
  ingest.py      # Fetch company data + generate embeddings
  enrich.py      # LLM field extraction (problem/solution/industry/customer)
  embeddings.py  # Embedding provider abstraction
  search.py      # Two-stage hybrid search engine
  server.py      # FastAPI app
static/
  index.html     # Frontend UI
  app.js
  style.css
data/
  companies.json           # Company data (with enriched fields)
  embeddings.local.npy     # 384-dim local embeddings
  embeddings.openai.npy    # 1536-dim OpenAI embeddings
```

## API

### `GET /api/search`

| Param | Type | Description |
|---|---|---|
| `q` | string | Search query (required) |
| `min_score` | float | Minimum cosine similarity (default: provider-dependent) |
| `source` | string | Filter by accelerator: `yc`, `a16z`, `spc`, `sequoia` |
| `batch` | string | Filter by batch (e.g. `W23`, `S24`) |
| `industry` | string | Filter by industry tag |
| `status` | string | Filter by company status |

### `GET /api/filters`

Returns available filter options (sources, batches, industries, statuses).

## Deployment (Hugging Face Spaces)

This app deploys for free to [Hugging Face Spaces](https://huggingface.co/spaces) via Docker.

1. Create a free Hugging Face account and a new Space (SDK: Docker)
2. Generate an [access token](https://huggingface.co/settings/tokens) with write permissions
3. In your GitHub repo, add these secrets/variables:
   - **Secret** `HF_TOKEN` — your Hugging Face token
   - **Variable** `HF_SPACE_ID` — e.g. `your-username/startupscout`
4. Add your API keys as HF Space secrets (`RERANKER`, `COHERE_API_KEY` or `JINA_API_KEY`, `EMBEDDING_PROVIDER`, etc.)
5. Push to `main` — GitHub Actions syncs to HF Spaces automatically

Live at: `https://<username>-<space-name>.hf.space`
