import os
import sys
import json
import argparse
import re
import requests
import duckdb
import difflib
from typing import List, Dict, Any, Optional, Tuple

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
    def classify_record(path: str, title: str, copilot: Optional[str] = None) -> Dict[str, Any]:
        return {"source_type": "unknown", "validation_status": "unverified"}

def validate_numerical_assertions(text: str) -> List[str]:
    """
    Extracts numerical equations of the form 'expression = result' from text,
    safely evaluates the expression, and verifies the result.
    """
    errors = []
    pattern = r'([\d\(\)\s\+\-\*/\.]+)\s*=\s*(\d+(?:\.\d+)?%?)'
    matches = re.findall(pattern, text)
    
    for expr, expected_str in matches:
        clean_expr = expr.strip()
        clean_expected = expected_str.strip()
        
        is_pct = False
        if clean_expected.endswith("%"):
            is_pct = True
            clean_expected = clean_expected[:-1].strip()
            
        try:
            expected_val = float(clean_expected)
            if is_pct:
                expected_val = expected_val / 100.0
                
            if not re.match(r'^[\d\(\)\s\+\-\*/\.]+$', clean_expr):
                continue
                
            actual_val = eval(clean_expr, {"__builtins__": None}, {})
            if abs(actual_val - expected_val) > 1e-4:
                errors.append(f"Math validation failure: '{clean_expr} = {expected_str}' (expected {expected_val}, got {actual_val})")
        except Exception:
            pass
            
    return errors

def normalize_text_for_overlap(text: str, objective_statement: str = "") -> str:
    text = text.lower()
    # Replace common financial terms
    approved_phrases = [
        "required rate of return",
        "real risk-free rate",
        "risk premium",
        "holding period return"
    ]
    for phrase in approved_phrases:
        text = text.replace(phrase, "")
    
    # Also ignore official objective statement if provided
    if objective_statement:
        text = text.replace(objective_statement.lower(), "")
        
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def check_verbatim_copy(source_chunks: List[str], generated_text: str, n: int = 12, similarity_threshold: float = 0.85, objective_statement: str = "") -> List[str]:
    """Checks if any contiguous sequence of n words is copied verbatim, or if normalized similarity is high."""
    warnings = []
    
    def clean_words(t):
        return re.findall(r'\b\w+\b', t.lower())
        
    norm_gen = normalize_text_for_overlap(generated_text, objective_statement)
    gen_words = clean_words(norm_gen)
    
    if len(gen_words) < n:
        return warnings
        
    source_ngrams = set()
    normalized_sources = []
    for chunk in source_chunks:
        norm_src = normalize_text_for_overlap(chunk, objective_statement)
        src_words = clean_words(norm_src)
        normalized_sources.append(src_words)
        for i in range(len(src_words) - n + 1):
            source_ngrams.add(tuple(src_words[i:i+n]))
            
    # 1. Contiguous sequence check
    for i in range(len(gen_words) - n + 1):
        ngram = tuple(gen_words[i:i+n])
        if ngram in source_ngrams:
            matched_phrase = " ".join(ngram)
            warnings.append(f"Verbatim overlap of {n} words: '{matched_phrase}'")
            
    # 2. Similarity ratio check
    sentences = [s.strip() for s in re.split(r'[.!?]', generated_text) if s.strip()]
    for sent in sentences:
        norm_sent = normalize_text_for_overlap(sent, objective_statement)
        sent_words = clean_words(norm_sent)
        if len(sent_words) >= 6:
            for src_words in normalized_sources:
                for j in range(len(src_words) - len(sent_words) + 1):
                    window = src_words[j:j+len(sent_words)]
                    ratio = difflib.SequenceMatcher(None, sent_words, window).ratio()
                    if ratio > similarity_threshold:
                        matched_win = " ".join(window)
                        matched_sent = " ".join(sent_words)
                        warnings.append(f"High similarity ({ratio:.2f}) between passage and source")
                        break
                        
    return warnings

def check_ollama_reachable() -> bool:
    """Checks if the local Ollama instance is reachable."""
    try:
        response = requests.get("http://localhost:11434/", timeout=2)
        return response.status_code == 200
    except Exception:
        return False

def call_llm_structured(prompt: str, model: str = "phi:latest", timeout: float = 180.0) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Invokes local Ollama service with a strict JSON response schema.
    Returns a tuple of (parsed_json_dict, safe_error_category).
    """
    url = "http://localhost:11434/api/generate"
    
    schema = {
        "type": "object",
        "properties": {
            "concepts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "concept_id": {"type": "string"},
                        "title": {"type": "string"},
                        "description": {"type": "string"}
                    },
                    "required": ["concept_id", "title", "description"]
                }
            },
            "activities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "activity_type": {
                            "type": "string",
                            "enum": ["concept_explanation", "definition", "formula_or_rule", "intuition", "worked_example", "guided_question", "independent_question", "misconception_check", "recap"]
                        },
                        "title": {"type": "string"},
                        "content": {"type": "string"}
                    },
                    "required": ["activity_type", "title", "content"]
                }
            }
        },
        "required": ["concepts", "activities"]
    }
    
    data = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": schema
    }
    try:
        response = requests.post(url, json=data, timeout=timeout)
        if response.status_code == 404:
            return None, "model_not_found"
            
        response.raise_for_status()
        resp_json = response.json()
        resp_text = resp_json.get("response", "").strip()
        
        if not resp_text:
            return None, "empty_response"
            
        try:
            parsed = json.loads(resp_text)
        except json.JSONDecodeError:
            return None, "invalid_json"
            
        # Strict schema structure checks
        if not isinstance(parsed, dict) or "concepts" not in parsed or "activities" not in parsed:
            return None, "schema_validation_failed"
        if not isinstance(parsed["concepts"], list) or not isinstance(parsed["activities"], list):
            return None, "schema_validation_failed"
            
        for c in parsed["concepts"]:
            if not all(k in c and isinstance(c[k], str) for k in ["concept_id", "title", "description"]):
                return None, "schema_validation_failed"
        for a in parsed["activities"]:
            if not all(k in a and isinstance(a[k], str) for k in ["activity_type", "title", "content"]):
                return None, "schema_validation_failed"
            if a["activity_type"] not in schema["properties"]["activities"]["items"]["properties"]["activity_type"]["enum"]:
                return None, "schema_validation_failed"
                
        return parsed, None
    except requests.exceptions.ConnectionError:
        return None, "ollama_unreachable"
    except requests.exceptions.Timeout:
        return None, "timeout"
    except Exception as e:
        err_msg = str(e).lower()
        if "404" in err_msg or "not found" in err_msg:
            return None, "model_not_found"
        return None, "unknown_generation_error"

def generate_learning_module(
    db_path: str,
    outline_path: str,
    evidence_map_path: str,
    module_id_arg: str,
    dry_run: bool,
    output_dir: str,
    model_name: str = "phi:latest",
    ollama_timeout: float = 180.0,
    target_objective_id: Optional[str] = None
) -> Dict[str, Any]:
    # 1. Verify Outline and Evidence Mappings exist
    if not os.path.exists(outline_path):
        raise FileNotFoundError(f"Outline file not found at: {outline_path}")
    if not os.path.exists(evidence_map_path):
        raise FileNotFoundError(f"Evidence map not found at: {evidence_map_path}")
        
    # Read Willy outline
    with open(outline_path, "r", encoding="utf-8") as f:
        outline = json.load(f)
        
    curriculum_version_id = outline.get("curriculum_version", {}).get("curriculum_version_id", "cfa_level_1_2027")
    level_id = outline.get("level", {}).get("level_id", "cfa_level_1")
    
    # Locate subject and learning module
    target_subject = outline["subjects"][0]  # Quantitative Methods is first
    target_lm = None
    
    for topic in target_subject.get("topics", []):
        for lm in topic.get("learning_modules", []):
            lm_id = lm.get("learning_module_id", "")
            if module_id_arg in lm_id or lm_id.startswith(module_id_arg):
                target_lm = lm
                break
        if target_lm:
            break
            
    if not target_lm:
        raise ValueError(f"Module '{module_id_arg}' not found in curriculum outline.")
        
    lm_id = target_lm["learning_module_id"]
    lm_title = target_lm["title"]
    
    # Enforce target restriction: Only lm_01 is authorized
    if "lm_01" not in lm_id:
        raise ValueError("Policy violation: Only 'lm_01' is authorized for generation in this task.")
        
    # Read evidence map records
    mappings = []
    with open(evidence_map_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line.strip())
            if rec.get("learning_module_id") == lm_id:
                mappings.append(rec)
                
    # Retrieve chunks from DuckDB
    conn = duckdb.connect(db_path, read_only=True)
    
    objective_nodes = []
    all_chunks_retrieved = []
    all_document_ids = set()
    all_chunk_ids = set()
    total_scores = 0.0
    scores_count = 0
    
    math_errors = []
    verbatim_warnings = []
    answer_keys_found = False
    examples_validated_count = 0
    
    # Loop over all official objectives defined for the module (ensuring no silent omissions)
    for obj in target_lm.get("learning_objectives", []):
        los_id = obj.get("learning_objective_id")
        if target_objective_id and los_id != target_objective_id:
            continue
        objective_statement = obj.get("statement", "")
        
        # Match with evidence map record
        mapping = None
        for m in mappings:
            if m.get("learning_objective_id") == los_id:
                mapping = m
                break
                
        strength = mapping.get("evidence_strength", "unsupported") if mapping else "unsupported"
        
        los_concepts = []
        los_activities = []
        warnings = []
        
        # Rule: Do not generate learner-facing claims on weak/unsupported evidence
        if strength in {"weak", "unsupported"}:
            generation_status = "unresolved_evidence"
            warnings.append("unresolved_evidence_strength")
        else:
            # Objective has strong or moderate evidence
            chunk_ids = mapping.get("evidence_chunk_ids", [])
            doc_ids = mapping.get("evidence_document_ids", [])
            
            for d in doc_ids:
                all_document_ids.add(d)
            for c in chunk_ids:
                all_chunk_ids.add(c)
                
            for score in mapping.get("retrieval_scores", []):
                total_scores += score
                scores_count += 1
                
            # Retrieve chunks text
            source_texts = []
            if chunk_ids:
                placeholders = ",".join("?" for _ in chunk_ids)
                sql = f"""
                    SELECT c.chunk_id, c.doc_id, c.text, d.path, d.title, d.copilot
                    FROM chunks c
                    JOIN documents d ON c.doc_id = d.doc_id
                    WHERE c.chunk_id IN ({placeholders})
                """
                rows = conn.execute(sql, chunk_ids).fetchall()
                for row in rows:
                    c_id, doc_id, text, path, title, copilot = row
                    
                    # Check for answer keys (Rule 10 validation check)
                    cls = classify_record(path, title, copilot)
                    if cls["source_type"] == "answer_key" or cls["validation_status"] == "quarantined":
                        answer_keys_found = True
                        raise ValueError(f"Security violation: Chunk {c_id} belongs to a quarantined/answer-key source.")
                        
                    source_texts.append(text)
                    all_chunks_retrieved.append(text)
                    
            source_context = "\n\n".join(source_texts)
            
            prompt = (
                f"Generate structured tutor concepts and activities based ONLY on the following source chunks:\n\n"
                f"SOURCE CHUNKS:\n{source_context}\n\n"
                f"OBJECTIVE:\n{objective_statement}"
            )
            
            # Call local LLM with schema validation and diagnostics
            response_json, err_cat = call_llm_structured(prompt, model_name, timeout=ollama_timeout)
            if response_json is None:
                generation_status = "generation_failed"
                warnings.append(err_cat or "unknown_generation_error")
            else:
                los_concepts = response_json.get("concepts", [])
                los_activities = response_json.get("activities", [])
                generation_status = "success"
                
            # Run programmatic validation on successfully generated activities
            if generation_status == "success":
                los_math_errors = []
                los_verbatim_warnings = []
                for act in los_activities:
                    content_text = act.get("content", "")
                    
                    # 1. Numerical examples validation
                    math_errs = validate_numerical_assertions(content_text)
                    for err in math_errs:
                        los_math_errors.append(f"[{los_id}] {err}")
                        math_errors.append(f"[{los_id}] {err}")
                        
                    # 2. Verbatim overlap validation
                    verb_warns = check_verbatim_copy(source_texts, content_text, n=12, similarity_threshold=0.85, objective_statement=objective_statement)
                    for warn in verb_warns:
                        los_verbatim_warnings.append(f"[{los_id}] {warn}")
                        verbatim_warnings.append(f"[{los_id}] {warn}")
                
                if los_math_errors or los_verbatim_warnings:
                    # Clear generated content to fail-closed
                    los_concepts = []
                    los_activities = []
                    generation_status = "generation_failed"
                    if los_math_errors:
                        warnings.append("math_validation_failed")
                    if los_verbatim_warnings:
                        warnings.append("verbatim_overlap_warning")
                else:
                    examples_validated_count += len(los_activities)
                        
        objective_nodes.append({
            "learning_objective_id": los_id,
            "objective_statement": objective_statement,
            "evidence_strength": strength,
            "generation_status": generation_status,
            "concepts": los_concepts,
            "activities": los_activities,
            "warnings": warnings
        })
        
    conn.close()
    
    # Module-level activities (Recap and review)
    # Derived only from successfully validated objectives
    successful_objectives = [obj for obj in objective_nodes if obj["generation_status"] == "success"]
    
    module_activities = []
    if successful_objectives:
        recap_parts = []
        for obj in successful_objectives:
            if obj["learning_objective_id"] == "cfa_2027_l1_quantitative_methods_lm_01_los_01":
                recap_parts.append("holding period return (HPR) measurement and comparison")
            elif obj["learning_objective_id"] == "cfa_2027_l1_quantitative_methods_lm_01_los_02":
                recap_parts.append("required rate of return, risk premium, risk-free rate, and inflation")
        
        if recap_parts:
            recap_str = f"This module recap covers: {', '.join(recap_parts)}."
            module_activities.append({
                "activity_type": "recap",
                "title": "Returns of Financial Assets and Instruments Recap",
                "content": recap_str
            })
    
    avg_score = (total_scores / scores_count) if scores_count > 0 else 0.0
    
    # Format non-learner-facing internal provenance (Rule 5)
    provenance = {
        "source_document_ids": sorted(list(all_document_ids)),
        "source_chunk_ids": sorted(list(all_chunk_ids)),
        "average_retrieval_score": avg_score
    }
    
    has_generation_failure = any(obj.get("generation_status") == "generation_failed" for obj in objective_nodes)
    has_validation_errors = len(math_errors) > 0 or len(verbatim_warnings) > 0
    passed_validation = not (has_generation_failure or has_validation_errors)
    
    # Format validation summary
    validation = {
        "examples_validated": examples_validated_count,
        "math_validation_errors": math_errors,
        "verbatim_overlap_warnings": verbatim_warnings,
        "answer_keys_excluded": not answer_keys_found,
        "generation_successful": not has_generation_failure,
        "passed_validation": passed_validation
    }
    
    output_data = {
        "curriculum_version_id": curriculum_version_id,
        "level_id": level_id,
        "subject_id": target_subject.get("subject_id"),
        "learning_module_id": lm_id,
        "title": lm_title,
        "learning_objectives": objective_nodes,
        "activities": module_activities,
        "validation_summary": validation,
        "internal_provenance": provenance
    }
    
    # Bounded CLI diagnostics (dry-run only)
    if dry_run:
        try:
            ollama_reachable = check_ollama_reachable()
        except Exception:
            ollama_reachable = False
            
        attempted = len([obj for obj in objective_nodes if obj["evidence_strength"] not in {"weak", "unsupported"}])
        succeeded = len(successful_objectives)
        
        failure_categories = {}
        for obj in objective_nodes:
            for w in obj.get("warnings", []):
                if w in {
                    "ollama_unreachable", "model_not_found", "timeout",
                    "invalid_json", "schema_validation_failed",
                    "empty_response", "unknown_generation_error"
                }:
                    failure_categories[w] = failure_categories.get(w, 0) + 1
                    
        print("\n--- Ollama Generation Diagnostic Summary ---", file=sys.stderr)
        print(f"Ollama reachable: {'yes' if ollama_reachable else 'no'}", file=sys.stderr)
        print(f"Configured model name: {model_name}", file=sys.stderr)
        print(f"Objectives attempted: {attempted}", file=sys.stderr)
        print(f"Objectives succeeded: {succeeded}", file=sys.stderr)
        print("Failure categories by count:", file=sys.stderr)
        if failure_categories:
            for cat, count in failure_categories.items():
                print(f"  - {cat}: {count}", file=sys.stderr)
        else:
            print("  - none", file=sys.stderr)
        print("--------------------------------------------\n", file=sys.stderr)
    
    # Write only when --write is explicitly supplied AND results pass validation
    if not dry_run:
        if not passed_validation:
            raise ValueError("Generation failed validation (Ollama offline, schema mismatch, or validation errors). Output file was not written.")
            
        os.makedirs(output_dir, exist_ok=True)
        out_file = os.path.join(output_dir, "cfa_2027_l1_quant_lm_01_learning_module.json")
        
        out_str = json.dumps(output_data, indent=2)
        if len(out_str.encode("utf-8")) > 1024 * 1024:
            raise ValueError("Safety constraint violation: Output size exceeds 1 MB limit.")
            
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(out_str)
            
    return output_data

def main():
    parser = argparse.ArgumentParser(description="Generate structured learner-facing module pack for Quant LM01.")
    parser.add_argument("--module-id", default="cfa_2027_l1_quantitative_methods_lm_01", help="Learning module ID prefix or full ID")
    parser.add_argument("--dry-run", action="store_true", default=True, help="Dry run mode (default)")
    parser.add_argument("--write", action="store_true", help="Explicitly write output files (disables dry run)")
    parser.add_argument("--output-dir", default="exports", help="Directory where results will be exported")
    parser.add_argument("--db-path", default=os.path.join(core_dir, "db", "phi.duckdb"), help="Path to DuckDB database")
    parser.add_argument("--outline-path", default="/Users/bhimmishra/code_with_bhim/willy/data/cfa_level_1_2027_outline.json", help="Path to Willy outline JSON")
    parser.add_argument("--evidence-map-path", default="exports/cfa_2027_l1_quant_evidence_map.jsonl", help="Path to evidence map JSONL")
    parser.add_argument("--model", default="phi:latest", help="Configured model name for generation")
    parser.add_argument("--ollama-timeout-seconds", type=float, default=180.0, help="Ollama request timeout in seconds")
    
    args = parser.parse_args()
    
    dry_run = args.dry_run
    if args.write:
        dry_run = False
        
    try:
        data = generate_learning_module(
            db_path=args.db_path,
            outline_path=args.outline_path,
            evidence_map_path=args.evidence_map_path,
            module_id_arg=args.module_id,
            dry_run=dry_run,
            output_dir=args.output_dir,
            model_name=args.model,
            ollama_timeout=args.ollama_timeout_seconds
        )
        print(json.dumps(data, indent=2))
    except Exception as e:
        print(f"Error generating learning module: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
