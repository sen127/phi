import argparse
import json
import re
import os
import sys
import requests
from typing import List, Dict, Any, Optional

# Add core/src to path to import db_manager and embed_index
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import db_manager

EMBED_MODEL = "nomic-embed-text"
OLLAMA_URL = "http://localhost:11434/api/embed"
STOPWORDS = {"the", "and", "a", "of", "to", "is", "in", "it", "i", "that", "was", "for", "on", "are", "with", "as", "be", "at", "one", "have", "this", "from", "or", "had", "by", "hot", "but", "some", "what", "there", "we", "can", "out", "other", "were", "all", "your", "when", "up", "use", "word", "how", "said", "an", "each", "she", "which", "do", "their", "time", "if", "will", "way", "about", "many", "then", "them", "write", "would", "like", "so", "these", "her", "long", "make", "thing", "see", "him", "two", "has", "look", "more", "day", "could", "go", "come", "did", "my", "sound", "no", "most", "number", "who", "over", "know", "water", "than", "call", "first", "who", "may", "down", "side", "been", "now", "find", "any", "new", "work", "part", "take", "get", "place", "made", "live", "where", "after", "back", "little", "only", "round", "man", "year", "came", "show", "every", "good", "me", "give", "our", "under", "name", "very", "through", "just", "form", "sentence", "great", "think", "say", "help", "low", "line", "differ", "turn", "cause", "much", "mean", "before", "move", "right", "boy", "old", "too", "same", "tell", "does", "set", "three", "want", "air", "well", "also", "play", "small", "end", "put", "home", "read", "hand", "port", "large", "spell", "add", "even", "land", "here", "must", "big", "high", "such", "follow", "act", "why", "ask", "men", "change", "went", "light", "kind", "off", "need", "house", "picture", "try", "us", "again", "animal", "point", "mother", "world", "near", "build", "self", "earth", "father"}

def tokenize(text: str) -> List[str]:
    """Tokenize query into lowercase keywords."""
    tokens = re.findall(r'\b\w{3,}\b', text.lower())
    return [t for t in tokens if t not in STOPWORDS]

def infer_copilot(query: str) -> str:
    """Infer copilot by simple keyword rules."""
    q = query.lower()
    fin_keywords = {"returns", "alpha", "factor", "options", "volatility", "finance", "stock", "market", "portfolio", "trading"}
    math_keywords = {"lemma", "theorem", "proof", "integral", "derivative", "calculus", "matrix", "equation", "algebra", "probability"}
    
    if any(kw in q for kw in fin_keywords):
        return "fin"
    if any(kw in q for kw in math_keywords):
        return "math"
    return "eng"

def get_query_embedding(text: str) -> Optional[List[float]]:
    """Fetch embedding for the query."""
    data = {"model": EMBED_MODEL, "input": text}
    try:
        response = requests.post(OLLAMA_URL, json=data, timeout=10)
        response.raise_for_status()
        return response.json()["embeddings"][0]
    except Exception as e:
        print(f"Error getting query embedding: {e}")
        return None

def keyword_search(con, query: str, copilot: str, k: int, level: Optional[int] = None, source_group: Optional[str] = None) -> List[Dict[str, Any]]:
    keywords = tokenize(query)
    lower_query = query.lower()
    
    where_clauses = ["c.copilot = ?"]
    params = [copilot]
    
    if level:
        where_clauses.append("d.path ILIKE ?")
        params.append(f"%/cfa/level{level}/%")
        
    if source_group:
        if source_group.lower() == "cfa":
            where_clauses.append("d.path ILIKE '%/cfa/%'")
        elif source_group.lower() == "quant":
            where_clauses.append("d.path ILIKE '%/quant/%'")
    
    where_sql = " AND ".join(where_clauses)
    
    sql = f"""
        SELECT c.chunk_id, c.doc_id, c.copilot, d.title, d.path, c.chunk_index, c.text
        FROM chunks c
        JOIN documents d ON c.doc_id = d.doc_id
        WHERE {where_sql}
    """
    all_chunks = con.execute(sql, params).fetchall()
    
    scored_results = []
    for row in all_chunks:
        chunk_id, doc_id, cp, title, path, chunk_index, text = row
        lower_text = text.lower()
        
        score = sum(1 for kw in keywords if kw in lower_text)
        if lower_query in lower_text:
            score += 2
        
        if score > 0:
            scored_results.append({
                "score": score,
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "title": title,
                "path": path,
                "chunk_index": chunk_index,
                "text": text,
                "text_snippet": text[:600],
                "retrieval_type": "keyword"
            })
    
    scored_results.sort(key=lambda x: (-x["score"], x["chunk_index"]))
    return scored_results[:k]

def vector_search(con, query: str, copilot: str, k: int, level: Optional[int] = None, source_group: Optional[str] = None) -> List[Dict[str, Any]]:
    query_vector = get_query_embedding(query)
    if not query_vector:
        return []
        
    where_clauses = ["c.copilot = ?"]
    params = [query_vector, copilot]
    
    if level:
        where_clauses.append("d.path ILIKE ?")
        params.append(f"%/cfa/level{level}/%")
        
    if source_group:
        if source_group.lower() == "cfa":
            where_clauses.append("d.path ILIKE '%/cfa/%'")
        elif source_group.lower() == "quant":
            where_clauses.append("d.path ILIKE '%/quant/%'")
            
    where_sql = " AND ".join(where_clauses)
    
    # DuckDB vector search using list_cosine_similarity
    sql = f"""
        SELECT c.chunk_id, c.doc_id, c.copilot, d.title, d.path, c.chunk_index, c.text,
               list_cosine_similarity(ce.embedding, ?::FLOAT[]) as similarity
        FROM chunks c
        JOIN chunk_embeddings ce ON c.chunk_id = ce.chunk_id
        JOIN documents d ON c.doc_id = d.doc_id
        WHERE {where_sql}
        ORDER BY similarity DESC
        LIMIT ?
    """
    params.append(k)
    results = con.execute(sql, params).fetchall()
    
    vector_results = []
    for row in results:
        chunk_id, doc_id, cp, title, path, chunk_index, text, similarity = row
        vector_results.append({
            "score": similarity,
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "title": title,
            "path": path,
            "chunk_index": chunk_index,
            "text": text,
            "text_snippet": text[:600],
            "retrieval_type": "vector"
        })
    return vector_results

def retrieve(query: str, copilot: str = "auto", k: int = 8, mode: str = "auto", level: Optional[int] = None, source_group: Optional[str] = None) -> Dict[str, Any]:
    if copilot == "auto":
        copilot = infer_copilot(query)
    
    with db_manager.get_db_connection(read_only=True) as con:
        # Check if embeddings are available
        has_embeddings = con.execute("SELECT count(*) FROM chunk_embeddings").fetchone()[0] > 0
        
        if mode == "auto":
            mode = "hybrid" if has_embeddings else "keyword"
            
        results = []
        if mode == "keyword":
            results = keyword_search(con, query, copilot, k, level, source_group)
        elif mode == "vector":
            results = vector_search(con, query, copilot, k, level, source_group)
        elif mode == "hybrid":
            kw_results = keyword_search(con, query, copilot, k, level, source_group)
            v_results = vector_search(con, query, copilot, k, level, source_group)
            
            # Combine and deduplicate
            seen_ids = set()
            results = []
            # Interleave or just combine and re-rank?
            # Simple approach: v_results then kw_results if not seen
            for r in v_results:
                if r["chunk_id"] not in seen_ids:
                    results.append(r)
                    seen_ids.add(r["chunk_id"])
            for r in kw_results:
                if r["chunk_id"] not in seen_ids:
                    results.append(r)
                    seen_ids.add(r["chunk_id"])
            
            results = results[:k]
            
        return {
            "query": query,
            "copilot": copilot,
            "k": k,
            "mode": mode,
            "results": results
        }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retrieve relevant chunks from DuckDB.")
    parser.add_argument("--query", required=True, help="The search query.")
    parser.add_argument("--copilot", default="auto", choices=["eng", "fin", "math", "research", "auto"], help="Copilot domain.")
    parser.add_argument("--k", type=int, default=8, help="Number of results to return.")
    parser.add_argument("--mode", default="auto", choices=["keyword", "vector", "hybrid", "auto"], help="Retrieval mode.")
    parser.add_argument("--db", help="Path to DuckDB database.")
    
    args = parser.parse_args()
    if args.db:
        db_manager.DATABASE_PATH = args.db
        
    print(json.dumps(retrieve(args.query, args.copilot, args.k, args.mode), indent=2))
