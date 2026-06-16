import os
import sys
import json
import argparse
import duckdb
import re
from typing import List, Dict, Any, Optional

# Setup import paths
current_dir = os.path.dirname(os.path.abspath(__file__))
core_dir = os.path.abspath(os.path.join(current_dir, ".."))
src_dir = os.path.join(core_dir, "src")

if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
if core_dir not in sys.path:
    sys.path.insert(0, core_dir)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

try:
    from compile_metadata_export import classify_record
except ImportError:
    # Fallback classification if compile_metadata_export is not importable
    def classify_record(path: str, title: str, copilot: Optional[str] = None) -> Dict[str, Any]:
        path_lower = path.lower()
        title_lower = title.lower()
        filename_lower = os.path.basename(path).lower()
        
        source_type = "unknown"
        validation_status = "unverified"
        warnings = []
        
        if any(k in filename_lower or k in title_lower for k in ["answer", "key", "solution", "correct"]):
            source_type = "answer_key"
            validation_status = "quarantined"
            warnings.append("quarantined_answer_key")
        elif any(k in filename_lower or k in title_lower for k in ["quicksheet", "quick sheet", "simplesheet", "summary sheet", "formula"]):
            source_type = "formula_sheet"
            validation_status = "verified"
        elif any(k in filename_lower or k in title_lower for k in ["mock", "exam", "question", "practice", "mcq"]):
            source_type = "question_bank"
        elif any(k in filename_lower or k in title_lower for k in ["juice notes", "secret sauce"]):
            source_type = "notes"
        elif "summary" in filename_lower or "summary" in title_lower:
            source_type = "summary"
        elif "curriculum" in path_lower or filename_lower.startswith("cfa-program"):
            source_type = "curriculum"

        level_id = "level_unresolved"
        if any(k in path_lower or k in title_lower for k in ["level1", "level 1", "level_1", "/level1/"]):
            level_id = "cfa_level_1"
        elif any(k in path_lower or k in title_lower for k in ["level2", "level 2", "level_2", "/level2/"]):
            level_id = "cfa_level_2"
        elif any(k in path_lower or k in title_lower for k in ["level3", "level 3", "level_3", "/level3/"]):
            level_id = "cfa_level_3"

        subject_id = "subject_unresolved"
        if any(k in path_lower or k in title_lower for k in ["ethical", "ethics", "standards"]):
            subject_id = "ethical_and_professional_standards"
        elif any(k in path_lower or k in title_lower for k in ["quant", "time value", "hypothesis", "simulation", "probability"]):
            subject_id = "quantitative_methods"
        elif any(k in path_lower or k in title_lower for k in ["eco", "business cycle", "currency", "geopolitical", "economics"]):
            subject_id = "economics"
        elif any(k in path_lower or k in title_lower for k in ["fsa", "fra", "financial statement", "income statement", "cash flow", "inventories", "liabilities"]):
            subject_id = "financial_statement_analysis"
            
        return {
            "source_type": source_type,
            "validation_status": validation_status,
            "level_id": level_id,
            "subject_id": subject_id,
            "classification_warnings": warnings
        }

try:
    from retrieve import get_query_embedding
except ImportError:
    def get_query_embedding(text: str) -> Optional[List[float]]:
        return None

# Tokenizer and stopwords fallback
STOPWORDS = {"the", "and", "a", "of", "to", "is", "in", "it", "i", "that", "was", "for", "on", "are", "with", "as", "be", "at", "one", "have", "this", "from", "or", "had", "by", "hot", "but", "some", "what", "there", "we", "can", "out", "other", "were", "all", "your", "when", "up", "use", "word", "how", "said", "an", "each", "she", "which", "do", "their", "time", "if", "will", "way", "about", "many", "then", "them", "write", "would", "like", "so", "these", "her", "long", "make", "thing", "see", "him", "two", "has", "look", "more", "day", "could", "go", "come", "did", "my", "sound", "no", "most", "number", "who", "over", "know", "water", "than", "call", "first", "who", "may", "down", "side", "been", "now", "find", "any", "new", "work", "part", "take", "get", "place", "made", "live", "where", "after", "back", "little", "only", "round", "man", "year", "came", "show", "every", "good", "me", "give", "our", "under", "name", "very", "through", "just", "form", "sentence", "great", "think", "say", "help", "low", "line", "differ", "turn", "cause", "much", "mean", "before", "move", "right", "boy", "old", "too", "same", "tell", "does", "set", "three", "want", "air", "well", "also", "play", "small", "end", "put", "home", "read", "hand", "port", "large", "spell", "add", "even", "land", "here", "must", "big", "high", "such", "follow", "act", "why", "ask", "men", "change", "went", "light", "kind", "off", "need", "house", "picture", "try", "us", "again", "animal", "point", "mother", "world", "near", "build", "self", "earth", "father"}

def tokenize(text: str) -> List[str]:
    tokens = re.findall(r'\b\w{3,}\b', text.lower())
    return [t for t in tokens if t not in STOPWORDS]

def classify_evidence_strength(chunks: List[Dict[str, Any]]) -> str:
    """
    Deterministic evidence strength rules based on chunk scores and document types.
    Levels: strong, moderate, weak, unsupported.
    """
    if not chunks:
        return "unsupported"
    
    high_chunks = []
    med_chunks = []
    
    for c in chunks:
        is_vec = (c.get("retrieval_type") == "vector")
        high_thresh = 0.65 if is_vec else 3
        med_thresh = 0.50 if is_vec else 1
        
        score = c.get("score", 0.0)
        if score >= high_thresh:
            high_chunks.append(c)
        if score >= med_thresh:
            med_chunks.append(c)
            
    if not med_chunks:
        return "unsupported"
        
    high_quality_types = {"curriculum", "formula_sheet"}
    medium_quality_types = {"notes", "summary"}
    
    has_high_quality = any(c.get("source_type") in high_quality_types for c in med_chunks)
    has_medium_quality = any(c.get("source_type") in medium_quality_types for c in med_chunks)
    
    unique_docs = len(set(c.get("doc_id") for c in med_chunks))
    unique_high_docs = len(set(c.get("doc_id") for c in med_chunks if c.get("source_type") in high_quality_types))
    
    # "Do not claim strong evidence from a single low-quality or quarantined source."
    is_single_low_quality = False
    if unique_docs == 1:
        single_doc_type = med_chunks[0].get("source_type")
        if single_doc_type in {"unknown", "question_bank", "answer_key"}:
            is_single_low_quality = True
            
    if len(high_chunks) >= 2 and not is_single_low_quality and (has_high_quality or has_medium_quality):
        return "strong"
    elif len(high_chunks) >= 1 and unique_high_docs >= 1 and not is_single_low_quality:
        return "strong"
    elif len(med_chunks) >= 2 and not is_single_low_quality and (has_high_quality or unique_docs >= 2):
        return "moderate"
    elif len(med_chunks) >= 1:
        return "weak"
    else:
        return "unsupported"

def run_vector_search(conn: duckdb.DuckDBPyConnection, query_text: str, valid_doc_ids: List[int], top_k: int) -> List[Dict[str, Any]]:
    if not valid_doc_ids:
        return []
    query_vector = get_query_embedding(query_text)
    if not query_vector:
        return []
        
    doc_ids_placeholder = ",".join(str(d) for d in valid_doc_ids)
    sql = f"""
        SELECT c.chunk_id, c.doc_id, c.copilot, d.title, d.path, c.chunk_index, c.text, c.page,
               list_cosine_similarity(ce.embedding, ?::FLOAT[]) as similarity
        FROM chunks c
        JOIN chunk_embeddings ce ON c.chunk_id = ce.chunk_id
        JOIN documents d ON c.doc_id = d.doc_id
        WHERE c.doc_id IN ({doc_ids_placeholder})
        ORDER BY similarity DESC
        LIMIT ?
    """
    try:
        results = conn.execute(sql, [query_vector, top_k]).fetchall()
        vector_results = []
        for row in results:
            chunk_id, doc_id, cp, title, path, chunk_index, text, page, similarity = row
            vector_results.append({
                "score": float(similarity) if similarity is not None else 0.0,
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "title": title,
                "path": path,
                "chunk_index": chunk_index,
                "page": page,
                "text": text,
                "retrieval_type": "vector"
            })
        return vector_results
    except Exception:
        return []

def run_keyword_search(conn: duckdb.DuckDBPyConnection, query_text: str, valid_doc_ids: List[int], top_k: int, statement: Optional[str] = None) -> List[Dict[str, Any]]:
    if not valid_doc_ids:
        return []
    
    keywords = tokenize(query_text)
    lower_query = query_text.lower()
    doc_ids_placeholder = ",".join(str(d) for d in valid_doc_ids)
    
    statement_kws = tokenize(statement) if statement else []
    
    sql = f"""
        SELECT c.chunk_id, c.doc_id, c.copilot, d.title, d.path, c.chunk_index, c.text, c.page
        FROM chunks c
        JOIN documents d ON c.doc_id = d.doc_id
        WHERE c.doc_id IN ({doc_ids_placeholder})
    """
    try:
        all_chunks = conn.execute(sql).fetchall()
        scored_results = []
        for row in all_chunks:
            chunk_id, doc_id, cp, title, path, chunk_index, text, page = row
            lower_text = text.lower()
            
            score = sum(1 for kw in keywords if kw in lower_text)
            if lower_query in lower_text:
                score += 2
            
            has_stmt_match = not statement_kws or any(kw in lower_text for kw in statement_kws)
            
            if score > 0 and has_stmt_match:
                scored_results.append({
                    "score": float(score),
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "title": title,
                    "path": path,
                    "chunk_index": chunk_index,
                    "page": page,
                    "text": text,
                    "retrieval_type": "keyword"
                })
        scored_results.sort(key=lambda x: (-x["score"], x["chunk_index"]))
        return scored_results[:top_k]
    except Exception:
        return []

def map_curriculum_evidence(
    db_path: str,
    outline_path: str,
    subject_id_arg: str,
    los_limit: Optional[int],
    top_k: int,
    dry_run: bool,
    output_dir: str
) -> Dict[str, Any]:
    # 1. Load outline
    if not os.path.exists(outline_path):
        raise FileNotFoundError(f"Outline file not found at: {outline_path}")
        
    with open(outline_path, "r", encoding="utf-8") as f:
        outline = json.load(f)
        
    curriculum_version_id = outline.get("curriculum_version", {}).get("curriculum_version_id", "cfa_level_1_2027")
    level_id = outline.get("level", {}).get("level_id", "cfa_level_1")
    
    # Find subject
    target_subject = None
    for subj in outline.get("subjects", []):
        if subj.get("subject_id") == subject_id_arg or subj.get("title", "").lower() == subject_id_arg.lower():
            target_subject = subj
            break
            
    if not target_subject:
        raise ValueError(f"Subject '{subject_id_arg}' not found in outline.")
        
    # Extract LOS
    los_list = []
    for topic in target_subject.get("topics", []):
        for lm in topic.get("learning_modules", []):
            lm_title = lm.get("title", "")
            lm_id = lm.get("learning_module_id", "")
            for obj in lm.get("learning_objectives", []):
                los_list.append({
                    "learning_module_id": lm_id,
                    "learning_module_title": lm_title,
                    "learning_objective_id": obj.get("learning_objective_id"),
                    "statement": obj.get("statement"),
                })
                
    # Apply limit
    if los_limit is not None and los_limit > 0:
        los_list = los_list[:los_limit]
        
    # Connect to DB
    conn = duckdb.connect(db_path, read_only=True)
    
    # 2. Filter documents based on scope rules
    valid_doc_ids = []
    documents_map = {}
    
    doc_rows = conn.execute("SELECT doc_id, copilot, path, title FROM documents").fetchall()
    for row in doc_rows:
        doc_id, copilot, path, title = row
        cls = classify_record(path, title, copilot)
        
        is_cfa = "/cfa/" in path.lower()
        is_level1 = cls["level_id"] == "cfa_level_1"
        is_not_quarantined = cls["validation_status"] != "quarantined" and cls["source_type"] != "answer_key"
        is_fin = copilot == "fin"
        is_resolved_cfa = cls["subject_id"] != "subject_unresolved"
        
        if is_cfa and is_level1 and is_not_quarantined and is_fin and is_resolved_cfa:
            valid_doc_ids.append(doc_id)
            documents_map[doc_id] = {
                "doc_id": doc_id,
                "path": path,
                "title": title,
                "source_type": cls["source_type"],
                "validation_status": cls["validation_status"],
            }
            
    # 3. Process each LOS
    output_records = []
    
    formula_sheet_support_count = 0
    multiple_sources_count = 0
    total_chunks_retrieved = 0
    
    for los in los_list:
        statement = los["statement"]
        lm_title = los["learning_module_title"]
        
        query_text = f"{statement} {lm_title}" if lm_title else statement
        
        # Search using hybrid strategy
        vec_results = run_vector_search(conn, query_text, valid_doc_ids, top_k)
        kw_results = run_keyword_search(conn, query_text, valid_doc_ids, top_k, statement)
        
        # Combine & deduplicate
        seen_ids = set()
        combined_results = []
        for r in vec_results:
            if r["chunk_id"] not in seen_ids:
                combined_results.append(r)
                seen_ids.add(r["chunk_id"])
        for r in kw_results:
            if r["chunk_id"] not in seen_ids:
                combined_results.append(r)
                seen_ids.add(r["chunk_id"])
                
        results = combined_results[:top_k]
        
        # Attach source types for evidence classification
        for r in results:
            doc_id = r["doc_id"]
            if doc_id in documents_map:
                r["source_type"] = documents_map[doc_id]["source_type"]
            else:
                r["source_type"] = "unknown"
                
        # Classify strength
        strength = classify_evidence_strength(results)
        
        # Validation status
        if not results:
            val_status = "unverified"
        else:
            val_statuses = [documents_map[r["doc_id"]]["validation_status"] for r in results if r["doc_id"] in documents_map]
            if val_statuses and all(v == "verified" for v in val_statuses):
                val_status = "verified"
            else:
                val_status = "unverified"
                
        # Warnings
        warnings = []
        if not results:
            warnings.append("no_chunks_found")
        else:
            uniq_docs = set(r["doc_id"] for r in results)
            if len(uniq_docs) == 1:
                warnings.append("single_source")
                
            # Check for low score
            highest_is_low = True
            for r in results:
                is_vec = (r["retrieval_type"] == "vector")
                med_thresh = 0.50 if is_vec else 1
                if r["score"] >= med_thresh:
                    highest_is_low = False
                    break
            if highest_is_low:
                warnings.append("low_score")
                
            # Check for low quality
            all_low_quality = all(r["source_type"] in {"unknown", "question_bank", "answer_key"} for r in results)
            if all_low_quality:
                warnings.append("low_quality_source")
                
        # Count stats
        if any(r["source_type"] == "formula_sheet" for r in results):
            formula_sheet_support_count += 1
            
        uniq_docs = set(r["doc_id"] for r in results)
        if len(uniq_docs) > 1:
            multiple_sources_count += 1
            
        total_chunks_retrieved += len(results)
        
        # Prepare output record (strictly excluding raw text, filenames, paths, prompts, etc.)
        record = {
            "curriculum_version_id": curriculum_version_id,
            "level_id": level_id,
            "subject_id": target_subject.get("subject_id"),
            "learning_module_id": los["learning_module_id"],
            "learning_objective_id": los["learning_objective_id"],
            "evidence_chunk_ids": [r["chunk_id"] for r in results],
            "evidence_document_ids": [r["doc_id"] for r in results],
            "retrieval_scores": [r["score"] for r in results],
            "evidence_strength": strength,
            "validation_status": val_status,
            "mapping_warnings": warnings
        }
        output_records.append(record)
        
    conn.close()
    
    # Calculate summary
    los_inspected = len(output_records)
    strong_count = sum(1 for r in output_records if r["evidence_strength"] == "strong")
    moderate_count = sum(1 for r in output_records if r["evidence_strength"] == "moderate")
    weak_count = sum(1 for r in output_records if r["evidence_strength"] == "weak")
    unsupported_count = sum(1 for r in output_records if r["evidence_strength"] == "unsupported")
    
    avg_chunks = (total_chunks_retrieved / los_inspected) if los_inspected > 0 else 0.0
    total_warnings = sum(len(r["mapping_warnings"]) for r in output_records)
    
    summary = {
        "los_inspected": los_inspected,
        "strong": strong_count,
        "moderate": moderate_count,
        "weak": weak_count,
        "unsupported": unsupported_count,
        "average_supporting_chunks_per_los": avg_chunks,
        "los_with_multiple_independent_source_documents": multiple_sources_count,
        "los_with_formula_sheet_support": formula_sheet_support_count,
        "warnings_count": total_warnings
    }
    
    # Stable sorting order by learning_module_id then learning_objective_id
    output_records.sort(key=lambda x: (x["learning_module_id"], x["learning_objective_id"]))
    
    # 4. Output
    if not dry_run:
        os.makedirs(output_dir, exist_ok=True)
        
        map_file = os.path.join(output_dir, "cfa_2027_l1_quant_evidence_map.jsonl")
        summary_file = os.path.join(output_dir, "cfa_2027_l1_quant_coverage_summary.json")
        
        # Check safety size limit (never write files larger than 1 MB during the pilot)
        lines = [json.dumps(rec) + "\n" for rec in output_records]
        total_size = sum(len(line.encode("utf-8")) for line in lines)
        
        summary_str = json.dumps(summary, indent=2)
        total_size += len(summary_str.encode("utf-8"))
        
        if total_size > 1024 * 1024:
            raise ValueError(f"Safety constraint violation: Output size {total_size} bytes exceeds 1 MB limit.")
            
        with open(map_file, "w", encoding="utf-8") as f:
            f.writelines(lines)
            
        with open(summary_file, "w", encoding="utf-8") as f:
            f.write(summary_str)
            
    return summary

def main():
    parser = argparse.ArgumentParser(description="Quantitative Methods curriculum-evidence mapper in Phi.")
    parser.add_argument("--subject-id", default="Quantitative Methods", help="Subject title or subject ID from outline")
    parser.add_argument("--los-limit", type=int, default=5, help="Maximum number of learning outcomes to process")
    parser.add_argument("--top-k", type=int, default=5, help="Number of retrieved chunks per learning outcome")
    parser.add_argument("--dry-run", action="store_true", default=True, help="Dry run mode (do not write output files)")
    parser.add_argument("--write", action="store_true", help="Explicitly write output files (disables dry run)")
    parser.add_argument("--output-dir", default="exports", help="Directory where results will be exported")
    parser.add_argument("--db-path", default=os.path.join(core_dir, "db", "phi.duckdb"), help="Path to DuckDB database")
    parser.add_argument("--outline-path", default="/Users/bhimmishra/code_with_bhim/willy/data/cfa_level_1_2027_outline.json", help="Path to Willy outline JSON")
    
    args = parser.parse_args()
    
    dry_run = args.dry_run
    if args.write:
        dry_run = False
        
    try:
        summary = map_curriculum_evidence(
            db_path=args.db_path,
            outline_path=args.outline_path,
            subject_id_arg=args.subject_id,
            los_limit=args.los_limit,
            top_k=args.top_k,
            dry_run=dry_run,
            output_dir=args.output_dir
        )
        print(json.dumps(summary, indent=2))
    except Exception as e:
        print(f"Error mapping curriculum evidence: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
