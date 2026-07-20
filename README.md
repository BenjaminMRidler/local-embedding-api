# Local Embedding API

Self-hosted HTTP service for generating text embeddings on your own hardware. Useful when document text may contain private or sensitive information and you prefer not to send it to a third-party embedding API.

Originally developed as part of the [Altu](https://github.com/BenjaminMRidler/altu) agent memory project.

## Quick start

```bash
git clone https://github.com/BenjaminMRidler/local-embedding-api.git
cd local-embedding-api
cp .env.example .env
docker compose up --build
```

Verify:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/models
curl -X POST http://localhost:8000/embed \
  -H "Content-Type: application/json" \
  -d '{"text":"hello world"}'
```

Run smoke tests against a running service:

```bash
pip install requests
python test_service.py
```

## Choosing a preset

The service loads **one preset at startup** via `EMBEDDING_PRESET`. Change `.env`, then restart the container to switch models.

Shipped presets:

| Preset | Hugging Face model | Dims | CPU tier | Min RAM | MTEB STS† | Notes |
|--------|-------------------|-----:|----------|--------:|----------:|-------|
| `multilingual-e5-small` | `intfloat/multilingual-e5-small` | 384 | friendly | 2 GB | — | **Default.** Best VPS throughput |
| `multilingual-e5-large-instruct` | `intfloat/multilingual-e5-large-instruct` | 1024 | viable | 4 GB | 76.8 | Stronger STS, slower on CPU |
| `qwen3-embedding-0.6b:1024` | `Qwen/Qwen3-Embedding-0.6B` | 1024 | slow | 4 GB | 76.2 | Full Matryoshka output |
| `qwen3-embedding-0.6b:32` | `Qwen/Qwen3-Embedding-0.6B` | 32 | slow | 4 GB | 76.2‡ | Smaller vectors; similar inference cost |
| `bge-m3` | `BAAI/bge-m3` | 1024 | viable | 4 GB | 74.5 | Popular multilingual baseline |

† STS scores are snapshot values from public multilingual MTEB aggregate tables. See the [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard) for current rankings.

‡ Leaderboard STS is typically reported at full model dimension; quality at 32 dimensions may differ.

Example:

```env
EMBEDDING_PRESET=qwen3-embedding-0.6b:32
```

For Qwen presets, optional per-request role selection:

```json
{
  "text": "what is our refund policy?",
  "input_role": "query"
}
```

Use `input_role: "document"` for passages/chunks. E5 and BGE presets ignore `input_role`.

## CPU ratings

Presets are labeled for **CPU-only VPS deployment**. All shipped presets run without a GPU.

| Rating | Meaning | Typical use |
|--------|---------|-------------|
| **friendly** | Good throughput on modest hardware; suitable for **high volume** | Default when latency and cost matter more than peak benchmark scores |
| **viable** | Reliable on CPU but **slower per request** | Moderate volume, stronger quality |
| **slow** | Quality-focused ~0.6B models; fine for **batch/offline** work | Experiments, nightly indexing, low-traffic private deployments |

### What the ratings do not mean

- **CPU-friendly ≠ best MTEB score.** Smaller models trade some semantic quality for speed and RAM.
- **Smaller vectors ≠ faster inference.** `qwen3-embedding-0.6b:32` reduces storage and index cost, not the cost of running the 0.6B model.
- **GPU optional everywhere.** Any preset runs faster with CUDA if available.

### Suggested hardware

| Rating | Example VPS | RAM |
|--------|-------------|-----|
| friendly | 1–2 vCPU | 2 GB+ |
| viable | 2 vCPU | 4 GB+ |
| slow | 2–4 vCPU | 4–8 GB+ |

The first request after startup is slower while weights download/load into cache.

## Choosing another model

The service can run other sentence-transformers-compatible Hugging Face models by **forking** and adding a catalog entry. Use the [MTEB leaderboard on Hugging Face](https://huggingface.co/spaces/mteb/leaderboard) and the [MTEB project site](https://embeddings-benchmark.github.io/mteb/) to research alternatives.

Focus on the benchmark category that resembles your application:

- **STS** — semantic similarity and paraphrase detection
- **Retrieval** — semantic search and RAG
- **Classification** — predefined labels
- **Clustering** — grouping related content
- **Reranking** — reordering candidate results

Benchmark quality is only one consideration. Also evaluate:

- Embedding dimension and storage/index size
- Inference latency and throughput on your hardware
- Language and domain coverage
- Maximum input length
- Memory requirements
- Model license

Smaller vectors reduce storage, memory bandwidth, and vector-search cost. They do not necessarily make the embedding model itself proportionally faster. Published leaderboard scores may use a model’s default or maximum dimension, so test the exact configuration you intend to deploy.

Large STS leaders (for example Qwen3-Embedding-8B at ~81 STS) are intentionally **not** shipped as presets because they require substantially more RAM and are poor fits for cheap CPU VPS hosting.

## Configuration YAML

All model behavior is declared in [`models/catalog.yaml`](models/catalog.yaml). The runtime loads one preset at startup.

### Schema overview

```yaml
presets:
  preset-id:
    description: Human-readable summary
    hf_id: HuggingFace/model-name
    dimensions: 384
    cpu_tier: friendly | viable | slow
    min_ram_gb: 2
    license: MIT
    mteb:
      sts: 76.8
    load: {}        # Applied when SentenceTransformer loads (requires restart)
    encode: {}      # Default kwargs passed to model.encode()
    input_roles:    # Optional per-request overrides via input_role
      query:
        prompt_name: query
      document: {}
```

### `load` vs `encode`

| Section | When applied | Examples |
|---------|--------------|----------|
| `load` | Startup only | `truncate_dim`, `tokenizer_kwargs`, `trust_remote_code` |
| `encode` | Every request | `normalize_embeddings`, `batch_size` |
| `input_roles` | Per request when `input_role` is set | Qwen `prompt_name: query` |

### Preset naming

Most presets match the Hugging Face model name. Qwen Matryoshka variants use a **colon suffix** for output dimension, for example `qwen3-embedding-0.6b:32`. The suffix is configuration, not part of the upstream model id.

### Adding a preset

1. Copy an existing block in `models/catalog.yaml`
2. Set `hf_id`, `dimensions`, and any required `load` kwargs
3. Start the service with `EMBEDDING_PRESET=your-preset-id`

## API

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness and load status |
| GET | `/models` | Catalog metadata and active preset |
| GET | `/model` | Active preset details |
| POST | `/embed` | Single embedding |
| POST | `/embeddings` | Batch embeddings |

Authentication is disabled by default. For exposed deployments:

```env
EMBEDDING_REQUIRE_AUTH=true
EMBEDDING_API_KEY=your-key
```

Signed HMAC requests are also supported (`EMBEDDING_USE_SIGNED_AUTH=true` and `EMBEDDING_HMAC_SECRET`).

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `EMBEDDING_PRESET` | `multilingual-e5-small` | Active catalog preset |
| `EMBEDDING_DEVICE` | `cpu` | `cpu` or `cuda` |
| `EMBEDDING_MODEL_CACHE_DIR` | `/app/models` | Model download cache |
| `EMBEDDING_REQUIRE_AUTH` | `false` | Require API key or signed requests |
| `EMBEDDING_PORT` | `8000` | HTTP port |

Legacy `EmbeddingService__*` variables from Altu deployments are partially supported for compatibility.

## License

This repository is [MIT licensed](LICENSE). Individual model weights are subject to their own licenses listed in the catalog.
