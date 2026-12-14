# Grounded Document Assistant API

A small, production-shaped retrieval-augmented generation service. Upload a PDF, retrieve its most relevant passages, and ask questions with page-level source citations.

## What it demonstrates

- FastAPI endpoints with typed Pydantic request and response models
- PDF parsing, chunking, OpenAI embeddings, and cosine search with PostgreSQL and pgvector
- OpenAI Responses API function calling: the model requests a search, the application executes it, and the model receives only retrieved passages
- Grounded-answer instructions and source citations
- Docker Compose, environment-based configuration, upload limits, content deduplication, and document deletion
- A labeled retrieval evaluation runner reporting Recall@k and mean reciprocal rank

## Run locally with Docker

Requirements: Docker Desktop and an OpenAI API key.

    Copy-Item .env.example .env

Add your key to .env, then start the API and database:

    docker compose up --build

Open the interactive API reference at http://localhost:8000/docs. The first startup enables pgvector and creates the tables.

## Try it

Upload a text-based PDF:

    curl.exe -X POST "http://localhost:8000/documents" -F "file=@C:\path\to\handbook.pdf"

List indexed files:

    curl.exe "http://localhost:8000/documents"

Ask a question:

    curl.exe -X POST "http://localhost:8000/chat" -H "Content-Type: application/json" -d '{"question":"What is the reimbursement deadline?","top_k":5}'

The chat response includes the answer plus citation objects with the document ID, filename, page, excerpt, and similarity score. /search?q=... exposes retrieval results without generation.

## API

| Method | Route | Purpose |
| --- | --- | --- |
| GET | /health | Check database connectivity |
| POST | /documents | Upload and index one PDF |
| GET | /documents | List indexed PDFs |
| DELETE | /documents/{document_id} | Delete a PDF and its chunks |
| GET | /search?q=...&top_k=5 | Retrieve ranked passages |
| POST | /chat | Answer from retrieved passages with citations |

## Retrieval evaluation

Upload the documents first, then create a JSONL file with questions and the relevant document IDs returned by GET /documents:

    {"question":"What is the reimbursement deadline?","expected_document_ids":["paste-document-id-here"]}
    {"question":"Who approves travel expenses?","expected_document_ids":["paste-document-id-here"]}

Run the evaluation against the running API:

    python scripts/evaluate.py --dataset evaluation/golden.jsonl --top-k 5

The script reports mean Recall@k and mean reciprocal rank. It measures whether retrieval finds the labeled source documents; it does not score answer correctness. Keep the evaluation set separate from documents used to tune chunking or prompts when you want an unbiased comparison.

## Citation checks

The API returns only cited passages. Missing, malformed, or unknown markers yield an answer of **UNKNOWN** with an empty citation list. For instance, if retrieval produced S1 and S2, a response citing S9 is discarded. This verifies marker membership. A real page can still be cited for the wrong claim.

Run the offline checks with Python 3.12 from the project root:

    python -m pip install -e ".[dev]"
    python -m pytest -q

The route checks simulate model and retrieval responses. A live deployment additionally requires PostgreSQL with pgvector and an OpenAI key.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| OPENAI_API_KEY | empty | Required for embeddings and chat |
| OPENAI_CHAT_MODEL | gpt-5-mini | Responses API model |
| OPENAI_EMBEDDING_MODEL | text-embedding-3-small | 1536-dimensional vectors |
| DATABASE_URL | local PostgreSQL URL | SQLAlchemy connection string |
| MAX_UPLOAD_MB | 20 | Maximum PDF size |
| CHUNK_SIZE | 1800 | Approximate characters per chunk |
| CHUNK_OVERLAP | 250 | Overlap between chunks on a page |
| DEFAULT_TOP_K | 5 | Default number of passages to retrieve |
| MAX_TOP_K | 10 | Maximum passages per request |

The Compose file points the API at its database service. The local PostgreSQL defaults in the example are for development only; use managed secrets and a private database for deployment.

## Project structure

    app/
      config.py      Environment settings
      database.py    SQLAlchemy engine and session dependency
      main.py        FastAPI routes and document ingestion
      models.py      PostgreSQL document and pgvector chunk tables
      rag.py         PDF extraction, embeddings, retrieval, and tool calling
      schemas.py     Validated API contracts
    scripts/
      evaluate.py    Retrieval metrics for a labeled JSONL set

## Current boundaries

- Scanned PDFs need OCR before upload; this service indexes selectable PDF text.
- Each chat request is independent; conversation history and user authentication are not included.
- Embeddings use the configured OpenAI account, so uploads and queries incur provider usage.
- The Compose setup is for local development and does not include production TLS, authentication, or backups.

