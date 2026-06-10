import duckdb
import requests
import os
import sys
import json
import time
from datetime import datetime
from typing import List, Optional

# Add core/src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import db_manager

EMBED_MODEL = "nomic-embed-text"
OLLAMA_URL = "http://localhost:11434/api/embed"
BATCH_SIZE = 100

def get_embeddings_batch(texts: List[str]) -> List[Optional[List[float]]]:
    """Fetch embeddings from Ollama in a single batch request."""
    # Clean texts
    cleaned_texts = [t.replace("\x00", "").strip() for t in texts]
    # Filter out empty strings but keep track of indices to return correctly sized list
    valid_indices = [i for i, t in enumerate(cleaned_texts) if t]
    valid_texts = [cleaned_texts[i] for i in valid_indices]
    
    if not valid_texts:
        return [None] * len(texts)
        
    data = {
        "model": EMBED_MODEL,
        "input": valid_texts
    }
    
    results = [None] * len(texts)
    try:
        response = requests.post(OLLAMA_URL, json=data, timeout=60)
        response.raise_for_status()
        batch_embeddings = response.json()["embeddings"]
        
        for i, idx in enumerate(valid_indices):
            results[idx] = batch_embeddings[i]
            
    except Exception as e:
        print(f"Error getting batch embeddings: {e}")
        
    return results

def embed_index(limit: Optional[int] = None):
    """Generate embeddings for chunks that don't have them yet."""
    # Ensure table exists via db_manager (or just run initialize_db)
    db_manager.initialize_db()
    
    with db_manager.get_db_connection() as con:
        # Count total chunks missing embeddings
        missing_count = con.execute("""
            SELECT count(*) 
            FROM chunks c
            LEFT JOIN chunk_embeddings ce ON c.chunk_id = ce.chunk_id
            WHERE ce.chunk_id IS NULL
        """).fetchone()[0]
        
        if missing_count == 0:
            print("All chunks already have embeddings.")
            return

        print(f"Total chunks missing embeddings: {missing_count}")
        if limit:
            print(f"Limiting to first {limit} chunks.")

        # Fetch chunks to embed
        sql = """
            SELECT c.chunk_id, c.doc_id, c.text
            FROM chunks c
            LEFT JOIN chunk_embeddings ce ON c.chunk_id = ce.chunk_id
            WHERE ce.chunk_id IS NULL
        """
        if limit:
            sql += f" LIMIT {limit}"
            
        chunks_to_embed = con.execute(sql).fetchall()
        
        total_to_process = len(chunks_to_embed)
        print(f"Processing {total_to_process} chunks...")
        
        start_time = time.time()
        success_count = 0
        fail_count = 0
        
        # We process in small batches for database efficiency and Ollama batching
        for i in range(0, total_to_process, BATCH_SIZE):
            batch = chunks_to_embed[i : i + BATCH_SIZE]
            batch_texts = [c[2] for c in batch]
            
            embeddings = get_embeddings_batch(batch_texts)
            
            # Start a transaction for this batch
            con.execute("BEGIN TRANSACTION")
            try:
                for idx, (chunk_id, doc_id, _) in enumerate(batch):
                    embedding = embeddings[idx]
                    if embedding:
                        con.execute("""
                            INSERT INTO chunk_embeddings (chunk_id, doc_id, embedding, created_at)
                            VALUES (?, ?, ?, ?)
                        """, [chunk_id, doc_id, embedding, datetime.now()])
                        success_count += 1
                    else:
                        fail_count += 1
                
                con.execute("COMMIT")
                
                # Log progress
                elapsed = time.time() - start_time
                processed = success_count + fail_count
                avg_time = elapsed / processed if processed > 0 else 0
                remaining = (total_to_process - processed) * avg_time
                
                print(f"Progress: {processed}/{total_to_process} | "
                      f"Success: {success_count} | Fail: {fail_count} | "
                      f"Avg: {avg_time:.2f}s/chunk | Est. remaining: {remaining/60:.1f}m")
                
            except Exception as e:
                con.execute("ROLLBACK")
                print(f"Batch failed, rolled back: {e}")
                break

        total_elapsed = time.time() - start_time
        print(f"\nEmbedding run complete.")
        print(f"Total time: {total_elapsed/60:.2f} minutes")
        print(f"New embeddings created: {success_count}")
        print(f"Failures: {fail_count}")

if __name__ == "__main__":
    # If a limit is provided as an argument, use it
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="Limit number of chunks to embed.")
    args = parser.parse_args()
    
    embed_index(limit=args.limit)
