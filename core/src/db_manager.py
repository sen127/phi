import duckdb
import os

DATABASE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'db', 'phi.duckdb')

def get_db_connection(read_only=False):
    """Establishes and returns a connection to the DuckDB database."""
    # Ensure the directory exists
    os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)
    return duckdb.connect(database=DATABASE_PATH, read_only=read_only)

def initialize_db():
    """Initializes the database schema if it doesn't already exist."""
    with get_db_connection() as con:
        # Table 1: documents
        con.execute("CREATE SEQUENCE IF NOT EXISTS doc_id_seq;")
        con.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                doc_id INTEGER PRIMARY KEY DEFAULT nextval('doc_id_seq'),
                copilot TEXT,
                path TEXT UNIQUE,
                sha256 TEXT,
                mtime_ns BIGINT,
                size_bytes BIGINT,
                title TEXT,
                file_type TEXT,
                ingested_at TIMESTAMP
            );
        """)
        con.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_path ON documents (path);")
        con.execute("CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents (sha256);")
        con.execute("CREATE INDEX IF NOT EXISTS idx_documents_copilot_ingested_at ON documents (copilot, ingested_at);")

        # Table 2: chunks
        con.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id VARCHAR PRIMARY KEY, -- doc_id:page:chunk_index
                doc_id INTEGER,
                copilot TEXT,
                page INTEGER NULL,
                chunk_index INTEGER,
                text TEXT,
                char_start INTEGER,
                char_end INTEGER,
                created_at TIMESTAMP,
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
            );
        """)
        con.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks (doc_id);")
        con.execute("CREATE INDEX IF NOT EXISTS idx_chunks_copilot ON chunks (copilot);")

        # Table 3: ingest_runs
        con.execute("""
            CREATE TABLE IF NOT EXISTS ingest_runs (
                run_id VARCHAR PRIMARY KEY,
                started_at TIMESTAMP,
                ended_at TIMESTAMP,
                status TEXT,
                notes TEXT
            );
        """)

        # Table 4: ingest_events
        con.execute("""
            CREATE TABLE IF NOT EXISTS ingest_events (
                run_id VARCHAR,
                path TEXT,
                sha256 TEXT,
                action TEXT, -- skipped|ingested|failed
                error TEXT,
                created_at TIMESTAMP,
                FOREIGN KEY (run_id) REFERENCES ingest_runs(run_id)
            );
        """)
        con.execute("CREATE INDEX IF NOT EXISTS idx_ingest_events_run_id ON ingest_events (run_id);")
        con.execute("CREATE INDEX IF NOT EXISTS idx_ingest_events_path ON ingest_events (path);")

        # Table 5: chunk_embeddings
        con.execute("""
            CREATE TABLE IF NOT EXISTS chunk_embeddings (
                chunk_id VARCHAR PRIMARY KEY,
                doc_id INTEGER,
                embedding FLOAT[],
                created_at TIMESTAMP,
                FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id)
            );
        """)
        con.execute("CREATE INDEX IF NOT EXISTS idx_chunk_embeddings_doc_id ON chunk_embeddings (doc_id);")

    print(f"Database schema initialized in {DATABASE_PATH}")

if __name__ == "__main__":
    initialize_db()