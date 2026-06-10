import duckdb
from core.src.db_manager import get_db_connection
import argparse

def query_chunks(keyword, copilot=None, limit=10):
    """
    Searches for chunks based on a keyword, with optional copilot filtering.
    Returns top N chunks, their source paths, and page numbers.
    """
    results = []
    with get_db_connection() as con:
        query = """
            SELECT
                c.text,
                d.path,
                c.page
            FROM
                chunks c
            JOIN
                documents d ON c.doc_id = d.doc_id
            WHERE
                c.text ILIKE ?
        """
        params = [f"%{keyword}%"]

        if copilot:
            query += " AND c.copilot = ?"
            params.append(copilot)
        
        query += " LIMIT ?"
        params.append(limit)

        raw_results = con.execute(query, params).fetchall()

        for text, path, page in raw_results:
            results.append({
                "chunk_text": text,
                "source_path": path,
                "page": page
            })
    return results

def main():
    parser = argparse.ArgumentParser(description="Query the Phoenix memory (DuckDB chunks).")
    parser.add_argument("keyword", type=str, help="The keyword to search for in the chunks.")
    parser.add_argument("--copilot", type=str, help="Filter by copilot (e.g., eng, fin, math, research).")
    parser.add_argument("--limit", type=int, default=10, help="Maximum number of results to return.")
    args = parser.parse_args()

    results = query_chunks(args.keyword, args.copilot, args.limit)

    if results:
        print(f"Found {len(results)} relevant chunks:")
        for i, res in enumerate(results):
            print(f"--- Result {i+1} ---")
            print(f"Chunk: {res['chunk_text']}")
            print(f"Source: {res['source_path']}")
            if res['page'] is not None:
                print(f"Page: {res['page']}")
            print("-" * 20)
    else:
        print(f"No chunks found for keyword '{args.keyword}'")

if __name__ == "__main__":
    main()