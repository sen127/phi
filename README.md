# Phi-WM

Phoenix world model research system with RAG, tools, planning, and evaluation components.

Minimal RAG wrapper for Ollama using DuckDB chunks.

## Setup

1.  **Backfill Embeddings**:
    Run the indexer to compute embeddings for all existing chunks in the database.
    ```bash
    python3 core/src/embed_index.py
    ```

2.  **Chat with RAG**:
    Ask questions to the system. RAG will automatically activate based on keywords.
    ```bash
    python3 core/src/rag_chat.py "What is the design philosophy of the system?"
    ```

## Scripts

- `core/src/embed_index.py`: Scans `chunks` table and inserts missing embeddings into `chunk_embeddings`.
- `core/src/rag_chat.py`: Main chat interface with similarity search.
