# Multi-Agent System: Supervisor → (RAG Agent, API Agent) — No LLMs

This project provides a small, production-ready Python setup with:
- A **Supervisor** that routes queries to either:
  - **RAG Agent**: crawls local `.txt` files, chunks + embeds locally using Sentence-Transformers (no LLM),
    and stores vectors in a **ChromaDB** persistent collection. Queries return stitched snippets with **file path citations**.
  - **API Agent**: calls **two public APIs** (Open-Meteo for weather, CoinDesk for BTC price) with **URL citations**.
- Rich **console logging** to debug the crawl process and routing decisions.

## Quick Start

1) Create and activate a virtual environment (recommended).
2) Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3) Prepare a folder with `.txt` files, e.g. `./data_txt`.
4) Build the index and run a query:
   ```bash
   python orchestrator.py --data_dir ./data_txt --persist_dir ./chroma_store --collection mydocs --query "search my docs about refunds" --reindex --verbose
   ```
   Or call APIs:
   ```bash
   python orchestrator.py --query "weather 28.6139,77.2090 and btc price" --verbose
   ```

### CLI Flags
- `--data_dir`: Directory containing `.txt` files to crawl (default: `./data_txt`).
- `--persist_dir`: Folder for persistent ChromaDB (default: `./chroma_store`).
- `--collection`: Chroma collection name (default: `documents`). 
- `--query` **(required)**: Your user query.
- `--reindex`: Force a fresh crawl/re-index before answering.
- `--verbose`: Enable detailed logging.

## How Routing Works
The Supervisor uses simple keyword heuristics:
- If query mentions local docs (e.g., `doc`, `txt`, `file`, `manual`, etc.), it prefers the **RAG Agent**.
- If query mentions API concepts (e.g., `weather`, `temperature`, `btc`, `bitcoin`, `price`, etc.), it prefers the **API Agent**.
- Ties prefer **RAG** if local docs exist.

## Citations
- **RAG Agent** outputs absolute file paths of the top-matching chunks.
- **API Agent** outputs the exact URLs used for API calls.
Both are printed under an **'===== CITATIONS ====='** section for every run.

## File Overview
- `orchestrator.py` – Command-line entrypoint; sets up agents, optionally reindexes, routes queries, prints answer & citations.
- `supervisor.py` – Router logic with transparent logging.
- `rag_agent.py` – Crawl/ingest `.txt` → chunk → embed (Sentence-Transformers) → store to Chroma; query top chunks.
- `api_agent.py` – Calls two public APIs (Open-Meteo, CoinDesk) without any LLM.
- `utils.py` – Logging setup, file hashing, text chunking.
- `requirements.txt` – Python dependencies.
- `CITATIONS.md` – Links to docs of used technologies/APIs.

## Example Commands

Reindex & search your local docs:
```bash
python orchestrator.py --data_dir ./data_txt --persist_dir ./chroma_store --collection mydocs --reindex --query "find payment policy in my txt docs" --verbose
```

Weather + BTC (no reindex needed):
```bash
python orchestrator.py --query "weather 37.7749,-122.4194 and current btc price" --verbose
```

## Notes
- **No LLMs** are used. Embeddings are generated with a **local** sentence-transformer (e.g., `all-MiniLM-L6-v2`).
- Make sure your `.txt` files are readable text (UTF-8 preferred).
- Chroma persistence is enabled; re-running without `--reindex` will reuse the stored vectors.

## Troubleshooting
- If you change or add `.txt` files, run with `--reindex` to ensure new content is embedded.
- Slow embedding? You can swap to a smaller/larger sentence-transformer by editing `RAGConfig.model_name` in `rag_agent.py`.
