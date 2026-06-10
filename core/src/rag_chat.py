import sys
import os
import json
import requests
import subprocess
from datetime import datetime

# Add core/src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import db_manager

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "phi"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"
OLLAMA_CHAT_URL = "http://localhost:11434/api/generate"

RAG_KEYWORDS = ["what", "how", "explain", "describe", "detail", "context", "document", "tell me about"]

def get_embedding(text):
    data = {
        "model": EMBED_MODEL,
        "input": text
    }
    try:
        response = requests.post(OLLAMA_EMBED_URL, json=data)
        response.raise_for_status()
        return response.json()["embeddings"][0]
    except Exception as e:
        print(f"Error getting embedding: {e}")
        return None

def find_similar_chunks(query_embedding, k=5):
    with db_manager.get_db_connection() as con:
        # DuckDB cosine similarity: 1 - list_distance(v1, v2) where distance is cosine distance
        # Or if we use list_cosine_similarity(v1, v2)
        sql = """
            SELECT ce.chunk_id, ce.doc_id, c.text, 
                   list_cosine_similarity(ce.embedding, ?::FLOAT[]) as similarity
            FROM chunk_embeddings ce
            JOIN chunks c ON ce.chunk_id = c.chunk_id
            ORDER BY similarity DESC
            LIMIT ?
        """
        results = con.execute(sql, [query_embedding, k]).fetchall()
        return results

def build_prompt(query, chunks):
    context_str = ""
    for chunk_id, doc_id, text, similarity in chunks:
        context_str += f"--- Document ID: {doc_id} | Chunk ID: {chunk_id} ---
{text}

"
    
    prompt = f"""You must answer ONLY using the provided context when context is present.
If the context is not sufficient, say you don't know.

CONTEXT:
{context_str}

QUESTION:
{query}
"""
    return prompt

def chat(query):
    use_rag = any(kw in query.lower() for kw in RAG_KEYWORDS)
    
    if use_rag:
        print("RAG: on")
        query_embedding = get_embedding(query)
        if not query_embedding:
            print("Failed to get embedding, falling back to non-RAG.")
            use_rag = False
        else:
            chunks = find_similar_chunks(query_embedding, k=5)
            if not chunks:
                print("No context found in DB, falling back to non-RAG.")
                use_rag = False
            else:
                top_chunk_ids = [c[0] for c in chunks]
                print(f"Top 5 chunk_ids: {top_chunk_ids}")
                final_prompt = build_prompt(query, chunks)
    
    if not use_rag:
        print("RAG: off")
        final_prompt = query

    data = {
        "model": CHAT_MODEL,
        "prompt": final_prompt,
        "stream": False
    }

    try:
        response = requests.post(OLLAMA_CHAT_URL, json=data)
        response.raise_for_status()
        print(response.json().get('response', ''))
    except Exception as e:
        print(f"Error calling Ollama: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        user_query = " ".join(sys.argv[1:])
    else:
        user_query = sys.stdin.read().strip()
    
    if user_query:
        chat(user_query)
    else:
        print("No query provided.")
