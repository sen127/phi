import os
import sys
import json
import argparse
import hashlib
import re
from datetime import datetime, timezone
import duckdb

def compute_slug(filename: str) -> str:
    """Creates a clean, lowercase snake_case slug from a filename."""
    # Remove extension
    name, _ = os.path.splitext(filename)
    # Lowercase and replace non-alphanumeric characters with underscores
    slug = re.sub(r'[^a-zA-Z0-9]', '_', name.lower())
    # Clean up multiple consecutive underscores
    slug = re.sub(r'_+', '_', slug)
    # Strip leading/trailing underscores
    return slug.strip('_')

def get_topic_prefix(subject_id: str) -> str:
    """Returns a short topic prefix for chunk IDs based on subject_id."""
    mapping = {
        "ethical_and_professional_standards": "ethics",
        "quantitative_methods": "quant",
        "economics": "eco",
        "financial_statement_analysis": "fsa",
        "corporate_issuers": "corp",
        "equity_investments": "eq",
        "fixed_income": "fi",
        "derivatives": "deriv",
        "alternative_investments": "alt",
        "portfolio_management": "port"
    }
    return mapping.get(subject_id, "unresolved")

def classify_record(path: str, title: str, copilot: str = None) -> dict:
    """
    Applies bounded heuristic rules to classify metadata fields based on
    path, filename, title, and the copilot tag (fin / eng / research).
    Only documents belonging to the 'fin' copilot are expected to carry
    CFA-level or subject metadata; all others are marked unresolved.
    """
    path_lower = path.lower()
    title_lower = title.lower()
    filename = os.path.basename(path)
    filename_lower = filename.lower()
    # Normalise copilot; treat absence as non-fin
    copilot_tag = (copilot or "").strip().lower()
    is_fin = (copilot_tag == "fin")

    warnings = []
    if not is_fin:
        warnings.append("non_fin_copilot")

    # 1. Source Type — apply to all copilots so non-CFA content is categorised
    source_type = "unknown"
    validation_status = "unverified"

    # Check for answer keys first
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

    # 2. Level Detection — only meaningful for fin copilot
    level_id = "level_unresolved"
    if is_fin:
        if any(k in path_lower or k in title_lower for k in ["level1", "level 1", "level_1", "/level1/"]):
            level_id = "cfa_level_1"
        elif any(k in path_lower or k in title_lower for k in ["level2", "level 2", "level_2", "/level2/"]):
            level_id = "cfa_level_2"
        elif any(k in path_lower or k in title_lower for k in ["level3", "level 3", "level_3", "/level3/"]):
            level_id = "cfa_level_3"

    # 3. Subject Detection — only meaningful for fin copilot
    subject_id = "subject_unresolved"
    if is_fin:
        if any(k in path_lower or k in title_lower for k in ["ethical", "ethics", "standards"]):
            subject_id = "ethical_and_professional_standards"
        elif any(k in path_lower or k in title_lower for k in ["quant", "time value", "hypothesis", "simulation", "probability"]):
            subject_id = "quantitative_methods"
        elif any(k in path_lower or k in title_lower for k in ["eco", "business cycle", "currency", "geopolitical", "economics"]):
            subject_id = "economics"
        elif any(k in path_lower or k in title_lower for k in ["fsa", "fra", "financial statement", "income statement", "cash flow", "inventories", "liabilities"]):
            subject_id = "financial_statement_analysis"
        elif any(k in path_lower or k in title_lower for k in ["corporate", "capital structure", "organizational forms", "investors"]):
            subject_id = "corporate_issuers"
        elif any(k in path_lower or k in title_lower for k in ["equity", "security market"]):
            subject_id = "equity_investments"
        elif any(k in path_lower or k in title_lower for k in ["fixed income", "bond", "credit analysis"]):
            subject_id = "fixed_income"
        elif "derivative" in path_lower or "derivative" in title_lower:
            subject_id = "derivatives"
        elif any(k in path_lower or k in title_lower for k in ["alt inv", "alternative"]):
            subject_id = "alternative_investments"
        elif any(k in path_lower or k in title_lower for k in ["portfolio", "risk and return"]):
            subject_id = "portfolio_management"

    # 4. Topic and Learning Module Detection — only for resolved subjects
    topic_id = "topic_unresolved"
    learning_module_id = None
    learning_objective_ids = ["learning_objective_unresolved"]
    concept_ids = ["concept_unresolved"]
    formula_ids = []

    if subject_id == "quantitative_methods":
        if "time value" in path_lower or "tvm" in path_lower or "1.02" in filename_lower:
            topic_id = "time_value_of_money"
            learning_module_id = "lm_time_value_of_money"
            learning_objective_ids = ["los_time_value_of_money"]
            concept_ids = ["concept_discount_rate", "concept_compounding_frequency"]
            if source_type == "formula_sheet":
                formula_ids = ["form_fv_single", "form_pv_single", "form_pv_ordinary_annuity"]
        elif "simulation" in path_lower or "1.06" in filename_lower:
            topic_id = "simulation_methods"
            learning_module_id = "lm_simulation_methods"
            learning_objective_ids = ["los_simulation_methods"]
            concept_ids = ["concept_simulation_steps"]
        elif "hypothesis" in path_lower or "1.08" in filename_lower:
            topic_id = "hypothesis_testing"
            learning_module_id = "lm_hypothesis_testing"
            learning_objective_ids = ["los_hypothesis_testing"]
            concept_ids = ["concept_hypothesis_steps"]

    elif subject_id == "fixed_income":
        if "bond valuation" in path_lower or "7.06" in filename_lower:
            topic_id = "bond_valuation"
            learning_module_id = "lm_bond_valuation"
            learning_objective_ids = ["los_bond_valuation"]
            concept_ids = ["concept_bond_price_yield"]

    elif subject_id == "equity_investments":
        if "security market" in path_lower or "6.02" in filename_lower:
            topic_id = "security_market_indexes"
            learning_module_id = "lm_security_market_indexes"
            learning_objective_ids = ["los_security_market_indexes"]
            concept_ids = ["concept_index_weighting"]

    # 5. Curriculum Version
    curriculum_version = "curriculum_version_unknown"
    year_match = re.search(r'\b(202\d)\b', path + " " + title)
    if year_match:
        curriculum_version = year_match.group(1)

    # 6. Evidence Strength
    strength_map = {
        "formula_sheet": 0.95,
        "curriculum": 0.90,
        "notes": 0.75,
        "summary": 0.75,
        "question_bank": 0.60,
        "answer_key": 0.60,
        "unknown": 0.40
    }
    evidence_strength = strength_map.get(source_type, 0.40)

    # 7. Metadata Quality
    if level_id != "level_unresolved" and subject_id != "subject_unresolved":
        metadata_quality = 1.00
    elif level_id != "level_unresolved":
        metadata_quality = 0.70
    else:
        metadata_quality = 0.50

    return {
        "source_type": source_type,
        "validation_status": validation_status,
        "level_id": level_id,
        "subject_id": subject_id,
        "topic_id": topic_id,
        "learning_module_id": learning_module_id,
        "learning_objective_ids": learning_objective_ids,
        "concept_ids": concept_ids,
        "formula_ids": formula_ids,
        "curriculum_version": curriculum_version,
        "evidence_strength": evidence_strength,
        "metadata_quality": metadata_quality,
        "classification_warnings": warnings
    }

def compile_exporter(db_path: str, output_dir: str, limit: int = None, dry_run: bool = True, summary_only: bool = False, copilot_filter: str = None, path_prefix_filter: str = None):
    """
    Core compile method. Reads DuckDB, computes stable metadata records, writes output,
    and returns a summary dictionary.

    copilot_filter:     when set (e.g. 'fin'), only documents whose copilot field matches
                        (case-insensitive) are included.
    path_prefix_filter: when set (e.g. 'cfa/level'), only documents whose path contains
                        this substring (case-insensitive) are included.
    Both filters are ANDed when both are provided.
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database not found at: {db_path}")

    os.makedirs(output_dir, exist_ok=True)

    db_dir = os.path.dirname(os.path.abspath(db_path))
    local_temp_dir = os.path.join(db_dir, "tmp")
    os.makedirs(local_temp_dir, exist_ok=True)

    conn = duckdb.connect(db_path, read_only=True)
    conn.execute(f"PRAGMA temp_directory='{local_temp_dir}';")

    docs = conn.execute("""
        SELECT doc_id, path, title, file_type, sha256, copilot
        FROM documents;
    """).fetchall()

    # Apply optional filters (ANDed when both provided)
    if copilot_filter:
        copilot_filter_lower = copilot_filter.strip().lower()
        docs = [d for d in docs if (d[5] or "").strip().lower() == copilot_filter_lower]
    if path_prefix_filter:
        path_prefix_lower = path_prefix_filter.strip().lower()
        docs = [d for d in docs if path_prefix_lower in d[1].lower()]
    if copilot_filter or path_prefix_filter:
        applied = []
        if copilot_filter:
            applied.append(f"copilot={copilot_filter!r}")
        if path_prefix_filter:
            applied.append(f"path-prefix={path_prefix_filter!r}")
        print(f"Loaded {len(docs)} documents ({', '.join(applied)} filter applied).")
    else:
        print(f"Loaded {len(docs)} documents from database.")
    
    doc_dict = {}
    duplicate_hash_set = set()
    seen_hashes = {}
    # Maps stable_doc_id -> list of DB doc_ids that produced it (for conflict detection)
    stable_id_to_db_ids: dict = {}

    for doc in docs:
        d_id, path, title, file_type, sha256, copilot = doc
        h_val = sha256 if sha256 else hashlib.sha256(path.encode()).hexdigest()
        hash_part = h_val[:8]
        slug = compute_slug(os.path.basename(path))
        stable_doc_id = f"doc_{hash_part}_{slug}"

        if sha256:
            if sha256 in seen_hashes:
                duplicate_hash_set.add(sha256)
                duplicate_hash_set.add(seen_hashes[sha256])
            seen_hashes[sha256] = stable_doc_id

        # Track which DB doc_ids map to this stable_doc_id
        stable_id_to_db_ids.setdefault(stable_doc_id, []).append(d_id)

        doc_dict[d_id] = {
            "stable_id": stable_doc_id,
            "path": path,
            "title": title,
            "file_type": file_type,
            "sha256": sha256,
            "copilot": copilot or ""
        }

    # Pre-compute which stable_doc_ids have identity conflicts (multiple distinct DB docs)
    conflicted_stable_ids = {
        sid for sid, db_ids in stable_id_to_db_ids.items() if len(db_ids) > 1
    }

    # Build the chunk query scoped to the documents in doc_dict.
    # When a copilot filter is applied, doc_dict is a subset of all docs;
    # without a WHERE clause the LIMIT would consume rows from excluded docs.
    if doc_dict:
        doc_id_list = ", ".join(str(k) for k in doc_dict.keys())
        chunk_query = f"""
            SELECT chunk_id, doc_id, page, chunk_index
            FROM chunks
            WHERE doc_id IN ({doc_id_list})
            ORDER BY doc_id, chunk_index
        """
    else:
        chunk_query = """
            SELECT chunk_id, doc_id, page, chunk_index
            FROM chunks
            ORDER BY doc_id, chunk_index
        """
    if limit is not None:
        chunk_query += f" LIMIT {limit}"

    chunks = conn.execute(chunk_query).fetchall()
    conn.close()
    print(f"Processing {len(chunks)} chunks from {len(docs)} documents.")
    
    records = []
    total_docs_inspected = len(docs)

    by_source_type = {}
    by_level = {}
    resolved_subject = 0
    resolved_topic = 0
    resolved_objective = 0
    quarantined_count = 0
    duplicate_warnings = 0
    quality_sum = 0.0

    seen_chunk_ids = set()

    for chk in chunks:
        chk_id, doc_id, page, chunk_index = chk

        if doc_id not in doc_dict:
            continue

        doc_info = doc_dict[doc_id]
        path = doc_info["path"]
        title = doc_info["title"]
        stable_doc_id = doc_info["stable_id"]
        sha256 = doc_info["sha256"]
        copilot = doc_info["copilot"]

        class_res = classify_record(path, title, copilot=copilot)

        topic_prefix = get_topic_prefix(class_res["subject_id"])
        doc_hash_prefix = stable_doc_id.split("_")[1]
        p_num = page if page is not None else 0
        stable_chunk_id = f"chunk_{topic_prefix}_{doc_hash_prefix}_p{p_num}_i{chunk_index}"

        warnings = list(class_res["classification_warnings"])
        # Duplicate file hash: same content bytes in two distinct files
        if sha256 and sha256 in duplicate_hash_set:
            warnings.append("duplicate_file_hash")
        # Duplicate document identity: two distinct DB rows produced the same stable_doc_id
        if stable_doc_id in conflicted_stable_ids:
            warnings.append("duplicate_document_id")
        # Duplicate chunk identity: the same stable chunk ID appears more than once
        if stable_chunk_id in seen_chunk_ids:
            warnings.append("duplicate_chunk_id")

        seen_chunk_ids.add(stable_chunk_id)

        if len(warnings) > len(class_res["classification_warnings"]):
            duplicate_warnings += 1
            
        src_t = class_res["source_type"]
        by_source_type[src_t] = by_source_type.get(src_t, 0) + 1
        
        lvl = class_res["level_id"]
        by_level[lvl] = by_level.get(lvl, 0) + 1
        
        if class_res["subject_id"] != "subject_unresolved":
            resolved_subject += 1
        if class_res["topic_id"] != "topic_unresolved":
            resolved_topic += 1
        if "learning_objective_unresolved" not in class_res["learning_objective_ids"] and len(class_res["learning_objective_ids"]) > 0:
            resolved_objective += 1
            
        if class_res["validation_status"] == "quarantined":
            quarantined_count += 1
            
        quality_sum += class_res["metadata_quality"]
        
        record = {
            "source_document_id": stable_doc_id,
            "source_chunk_id": stable_chunk_id,
            "source_type": src_t,
            "curriculum_version": class_res["curriculum_version"],
            "level_id": lvl,
            "subject_id": class_res["subject_id"],
            "topic_id": class_res["topic_id"],
            "learning_module_id": class_res["learning_module_id"],
            "learning_objective_ids": class_res["learning_objective_ids"],
            "concept_ids": class_res["concept_ids"],
            "formula_ids": class_res["formula_ids"],
            "evidence_strength": class_res["evidence_strength"],
            "metadata_quality": class_res["metadata_quality"],
            "validation_status": class_res["validation_status"],
            "classification_warnings": warnings
        }
        records.append(record)

    avg_quality = quality_sum / len(records) if records else 0.0
    
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "total_documents_inspected": total_docs_inspected,
        "total_chunks_inspected": len(chunks),
        "exported_records": len(records),
        "records_by_source_type": by_source_type,
        "records_by_cfa_level": by_level,
        "resolved_subject_count": resolved_subject,
        "unresolved_subject_count": len(records) - resolved_subject,
        "resolved_topic_count": resolved_topic,
        "unresolved_topic_count": len(records) - resolved_topic,
        "resolved_objective_count": resolved_objective,
        "unresolved_objective_count": len(records) - resolved_objective,
        "quarantined_answer_key_count": quarantined_count,
        "duplicate_warnings_count": duplicate_warnings,
        "average_metadata_quality": round(avg_quality, 4)
    }
    
    manifest_path = os.path.join(output_dir, "cfa_curriculum_evidence_manifest.jsonl")
    summary_path = os.path.join(output_dir, "cfa_curriculum_evidence_summary.json")
    
    if not dry_run:
        print("Debug: Writing output files...")
        estimated_size = 0
        if not summary_only:
            for rec in records:
                estimated_size += len(json.dumps(rec, ensure_ascii=False)) + 1
            estimated_size += len(json.dumps(summary, indent=2))
            
            size_mb = estimated_size / (1024 * 1024)
            print(f"Estimated output size: {size_mb:.2f} MB")
            
            if estimated_size > 5 * 1024 * 1024:
                print(f"Warning: Estimated file size {size_mb:.2f} MB exceeds the 5 MB threshold limit.", file=sys.stderr)
                raise ValueError(f"Output size would exceed 5 MB quota. Limit size is {size_mb:.2f} MB. Please use --limit to run a bounded compilation.")
                
        with open(summary_path, "w", encoding="utf-8") as sf:
            json.dump(summary, sf, indent=2, ensure_ascii=False)
            
        if not summary_only:
            with open(manifest_path, "w", encoding="utf-8") as mf:
                for rec in records:
                    mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    
        print(f"Write completed successfully. Files saved to: {output_dir}")
    else:
        print("Dry run active. No files written to disk.")
        
    return summary

def main():
    parser = argparse.ArgumentParser(description="Export CFA curriculum metadata from DuckDB as JSONL manifest.")
    parser.add_argument("--db-path", default="core/db/phi.duckdb", help="Path to DuckDB database file.")
    parser.add_argument("--output-dir", default="exports", help="Directory where exported files are written.")
    parser.add_argument("--limit", type=int, help="Limit total number of chunks to process.")
    parser.add_argument("--copilot", default=None, help="Filter documents to a single copilot tag (e.g. fin, eng, research).")
    parser.add_argument("--path-prefix", default=None, dest="path_prefix", help="Filter documents whose path contains this substring (e.g. cfa/level).")
    parser.add_argument("--dry-run", action="store_true", default=True, help="Compute stats without writing files (default behavior).")
    parser.add_argument("--write", action="store_true", help="Write manifest and summary files to disk (disables dry-run).")
    parser.add_argument("--summary-only", action="store_true", help="Only generate the summary JSON, skipping manifest JSONL.")
    
    args = parser.parse_args()
    
    dry_run = True
    if args.write:
        dry_run = False
    elif args.dry_run:
        dry_run = True
        
    print(f"Starting curriculum metadata compiler...")
    print(f"DB Path: {args.db_path} | Output Dir: {args.output_dir}")
    print(f"Mode: {'Dry Run' if dry_run else 'Write Out'} | Limit: {args.limit} | Copilot: {args.copilot or 'all'} | Path-prefix: {args.path_prefix or 'all'}")
    
    try:
        summary = compile_exporter(
            db_path=args.db_path,
            output_dir=args.output_dir,
            limit=args.limit,
            dry_run=dry_run,
            summary_only=args.summary_only,
            copilot_filter=args.copilot,
            path_prefix_filter=args.path_prefix
        )
        print("\n=== COMPILATION SUMMARY ===")
        print(json.dumps(summary, indent=2))
    except Exception as e:
        print(f"Error during compilation: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
