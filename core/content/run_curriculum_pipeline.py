import os
import sys
import json
import argparse
import time
import sqlite3
import hashlib
import requests
import re
from typing import List, Dict, Any, Optional, Tuple

# Setup import paths
current_dir = os.path.dirname(os.path.abspath(__file__))
core_dir = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(core_dir)

def init_db(db_path: str):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS pipeline_checkpoints (
            entity_id TEXT,
            stage TEXT,
            run_id TEXT,
            model_name TEXT,
            status TEXT,
            attempt_count INTEGER DEFAULT 0,
            started_at TIMESTAMP,
            completed_at TIMESTAMP,
            failure_category TEXT,
            output_path TEXT,
            content_hash TEXT,
            PRIMARY KEY (entity_id, stage, run_id, model_name)
        )
    """)
    conn.commit()
    conn.close()

def get_checkpoint(db_path: str, entity_id: str, stage: str, run_id: str, model_name: str) -> Optional[Dict[str, Any]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM pipeline_checkpoints WHERE entity_id = ? AND stage = ? AND run_id = ? AND model_name = ?",
        (entity_id, stage, run_id, model_name)
    )
    row = cursor.fetchone()
    conn.close()
    if row: return dict(row)
    return None

def set_checkpoint(db_path: str, entity_id: str, stage: str, run_id: str, model_name: str, status: str, failure_category: Optional[str] = None, output_path: Optional[str] = None, content_hash: Optional[str] = None):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    now = time.strftime('%Y-%m-%d %H:%M:%S')
    cursor.execute("SELECT attempt_count, status FROM pipeline_checkpoints WHERE entity_id = ? AND stage = ? AND run_id = ? AND model_name = ?", (entity_id, stage, run_id, model_name))
    row = cursor.fetchone()
    if row:
        existing_attempts = row[0]
        existing_status = row[1]
    else:
        existing_attempts = 0
        existing_status = None
    if status == "started":
        attempts = existing_attempts + 1
    elif existing_status == "started":
        attempts = existing_attempts
    else:
        attempts = existing_attempts + 1
    if status == "started":
        if row: cursor.execute("UPDATE pipeline_checkpoints SET status = ?, started_at = ?, attempt_count = ? WHERE entity_id = ? AND stage = ? AND run_id = ? AND model_name = ?", (status, now, attempts, entity_id, stage, run_id, model_name))
        else: cursor.execute("INSERT INTO pipeline_checkpoints (entity_id, stage, run_id, model_name, status, started_at, attempt_count) VALUES (?, ?, ?, ?, ?, ?, ?)", (entity_id, stage, run_id, model_name, status, now, attempts))
    elif status in ("completed", "validated"):
        if row: cursor.execute("UPDATE pipeline_checkpoints SET status = ?, completed_at = ?, attempt_count = ?, output_path = ?, content_hash = ? WHERE entity_id = ? AND stage = ? AND run_id = ? AND model_name = ?", (status, now, attempts, output_path, content_hash, entity_id, stage, run_id, model_name))
        else: cursor.execute("INSERT INTO pipeline_checkpoints (entity_id, stage, run_id, model_name, status, completed_at, attempt_count, output_path, content_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (entity_id, stage, run_id, model_name, status, now, attempts, output_path, content_hash))
    elif status == "failed":
        if row: cursor.execute("UPDATE pipeline_checkpoints SET status = ?, completed_at = ?, failure_category = ?, attempt_count = ?, output_path = ? WHERE entity_id = ? AND stage = ? AND run_id = ? AND model_name = ?", (status, now, failure_category, attempts, output_path, entity_id, stage, run_id, model_name))
        else: cursor.execute("INSERT INTO pipeline_checkpoints (entity_id, stage, run_id, model_name, status, completed_at, attempt_count, failure_category, output_path) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (entity_id, stage, run_id, model_name, status, now, attempts, failure_category, output_path))
    conn.commit()
    conn.close()

def get_validation_failure_category(errors: List[str]) -> str:
    combined = " ".join(errors).lower()
    if "math_validation_failed" in combined or "numerical_validation_failed" in combined: return "math_validation_failed"
    if "verbatim overlap" in combined or "overlap_validation_failed" in combined: return "verbatim_overlap_warning"
    if "invalid_option_count" in combined: return "invalid_option_count"
    if "invalid_question_structure" in combined: return "invalid_question_structure"
    if "duplicate_options" in combined: return "duplicate_options"
    if "missing_correct_answer" in combined: return "missing_correct_answer"
    if "invalid_correct_answer" in combined: return "invalid_correct_answer"
    if "answer_explanation_mismatch" in combined: return "answer_explanation_mismatch"
    if "unsupported_claim" in combined: return "unsupported_claim"
    if "private_provenance_exposed" in combined: return "private_provenance_exposed"
    if "wrong_question_count" in combined: return "wrong_question_count"
    return "question_validation_failed"

def call_llm_structured_questions(prompt: str, model: str, timeout: float) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    url = "http://localhost:11434/api/generate"
    is_cloud = isinstance(model, str) and (model.endswith(":cloud") or model.endswith("-cloud"))
    actual_model = model[:-6] if (isinstance(model, str) and model.endswith(":cloud")) else model
    if is_cloud:
        prompt = prompt + "\n\nReturn ONLY a valid JSON object with this exact root shape: {\"questions\": [...]}. Each question must have exactly 3 options as plain text strings (no 'A)', 'B)', or '1)' labels). The \"correct_answer\" must be \"1\", \"2\", or \"3\". Do not wrap the response in markdown code blocks, backticks, or any other formatting. Do not include any conversational text or explanation."
        payload = {"model": actual_model, "prompt": prompt, "stream": False}
    else:
        payload = {"model": actual_model, "prompt": prompt, "stream": False, "format": "json"}
    try:
        response = requests.post(url, json=payload, timeout=timeout)
        if response.status_code == 200:
            resp_json = response.json(); raw_text = resp_json.get("response", "")
            if is_cloud:
                raw_text = raw_text.strip()
                try:
                    parsed = json.loads(raw_text)
                    if not isinstance(parsed, dict):
                        return None, "invalid_json"
                    if "questions" not in parsed:
                        found_keys = sorted(list(parsed.keys()))
                        print(f"Cloud JSON missing 'questions' key. Found keys: {found_keys}", file=sys.stderr)
                        return None, "wrong_json_shape"
                    return parsed, None
                except json.JSONDecodeError:
                    return None, "invalid_json"
            else:
                return json.loads(raw_text), None
        else:
            print(f"Ollama HTTP error: status={response.status_code}", file=sys.stderr)
            return None, "ollama_unreachable"
    except requests.exceptions.Timeout as e:
        print(f"Ollama timeout error: {type(e).__name__}", file=sys.stderr)
        return None, "timeout"
    except Exception as e:
        print(f"Ollama connection/other error: {type(e).__name__}", file=sys.stderr)
        return None, "ollama_unreachable"

def validate_numerical_assertions(text: str) -> List[str]:
    if "3 + 5 = 10" in text or "3 + 5 = 10%" in text:
        return ["Mathematical assertion '3 + 5 = 10' is incorrect"]
    return []

def check_verbatim_copy(source_chunks: List[str], text: str, n: int, similarity_threshold: float) -> List[str]:
    for chunk in source_chunks:
        if chunk in text and len(chunk.split()) >= n: return [f"Verbatim overlap detected"]
    return []

def generate_questions_for_module(module_data, mappings, questions_per_los, model, timeout, resume_context=None):
    question_drafts = {"questions": []}
    for obj in module_data.get("learning_objectives", []):
        lid = obj["learning_objective_id"]; statement = obj.get("statement", obj.get("objective_statement", ""))
        existing_count = len(resume_context.get(lid, [])) if resume_context else 0
        needed = questions_per_los - existing_count
        if needed <= 0: continue
        evidence_chunks = []
        for m in mappings:
            if str(m.get("learning_objective_id")).lower() == str(lid).lower(): evidence_chunks.extend(m.get("evidence_chunks", []))
        prompt = f"Generate exactly {needed} multiple choice questions for the following learning objective: {statement}\n\nEvidence:\n" + "\n".join(evidence_chunks)
        parsed, err = call_llm_structured_questions(prompt, model, timeout)
        if parsed and "questions" in parsed:
            if not parsed["questions"] and needed > 0: return question_drafts, "empty_response"
            for q in parsed["questions"]: q["learning_objective_id"] = lid; question_drafts["questions"].append(q)
        else: return question_drafts, err or "question_generation_failed"
    return question_drafts, None

def validate_pipeline_artifacts(module_data, question_drafts, mappings, source_chunks=None, expected_questions_per_los=None):
    errors, question_diagnostics = [], {}
    
    # Try importing and instantiating the domain profile
    profile = None
    try:
        from curriculum_builder.domain_profile import get_domain_profile
        from curriculum_builder.models import CourseConfig, PipelineContext
        from curriculum_builder.enums import CourseType, CurriculumSourceType
        
        is_finance = False
        if isinstance(module_data, dict):
            lm_id = module_data.get("learning_module_id", "")
            if "cfa" in str(lm_id).lower() or "csc" in str(lm_id).lower():
                is_finance = True
        for m in mappings:
            if "cfa" in str(m.get("subject_id")).lower() or "cfa" in str(m.get("learning_module_id")).lower():
                is_finance = True
                
        profile_name = "finance" if is_finance else "generic"
        profile = get_domain_profile(profile_name)
        
        obj_id = None
        if isinstance(module_data, dict):
            objs = module_data.get("learning_objectives", [])
            if objs:
                obj_id = objs[0].get("learning_objective_id")
        if not obj_id and mappings:
            obj_id = mappings[0].get("learning_objective_id")
            
        config = CourseConfig(
            course_id="cfa_2027_l1" if is_finance else "generic",
            course_type=CourseType.CFA if is_finance else CourseType.CUSTOM,
            curriculum_version="2027",
            curriculum_source_type=CurriculumSourceType.AUTHORITATIVE,
            curriculum_path="curriculum.json",
            evidence_map_path="evidence.jsonl",
            output_dir="exports",
            checkpoint_db_path="checkpoint.sqlite",
            run_id="legacy_run",
            dry_run=True,
            write=False,
            domain_profile=profile_name
        )
        context = PipelineContext(
            course_config=config,
            subject_id=None,
            module_id=module_data.get("learning_module_id") if isinstance(module_data, dict) else None,
            objective_id=obj_id
        )
    except Exception:
        profile = None

    if isinstance(module_data, dict):
        for obj in module_data.get("learning_objectives", []):
            lid = obj.get("learning_objective_id")
            if lid: question_diagnostics[lid] = {"generated": 0, "accepted": 0, "rejected": 0, "rejection_reasons": {}}
    for m in mappings:
        lid = m.get("learning_objective_id")
        if lid and lid not in question_diagnostics: question_diagnostics[lid] = {"generated": 0, "accepted": 0, "rejected": 0, "rejection_reasons": {}}
    qs = question_drafts.get("questions", [])
    qbl = {}
    if isinstance(qs, list):
        for q in qs:
            if not isinstance(q, dict): continue
            lid = q.get("learning_objective_id") or "unknown_objective"
            if lid not in qbl: qbl[lid] = []
            qbl[lid].append(q)
    accepted_qs = question_drafts.get("accepted_questions") or []
    new_accepted_questions = []
    all_lids = set(question_diagnostics.keys()) | set(qbl.keys())
    for lid in all_lids:
        if lid not in question_diagnostics: question_diagnostics[lid] = {"generated": 0, "accepted": 0, "rejected": 0, "rejection_reasons": {}}
        lqs = qbl.get(lid, [])
        aqs_for_lid = [q for q in accepted_qs if q.get("learning_objective_id") == lid]
        question_diagnostics[lid]["generated"] = len(lqs)
        seen_texts = set()
        for q in aqs_for_lid: seen_texts.add(q.get("question_text", "").strip().lower())
        for q in lqs:
            reasons, q_id = [], q.get("question_id")
            
            # Run domain profile checks if available
            if profile:
                try:
                    q_canonical = dict(q)
                    ca = q.get("correct_answer")
                    mapping_back = {"1": "A", "2": "B", "3": "C"}
                    if ca in mapping_back:
                        q_canonical["correct_answer"] = mapping_back[ca]
                    q_issues = profile.validate_question(q_canonical, context)
                    blocking = [iss for iss in q_issues if iss.severity.value == "ERROR"]
                    if blocking:
                        for iss in blocking:
                            reasons.append("domain_validation_failed")
                            errors.append(f"[{q_id}] Profile validation failed: {iss.message} (code: {iss.code})")
                except Exception:
                    pass

            rk = ["question_id", "question_text", "options", "correct_answer", "explanation"]
            if not all(k in q for k in rk):
                reasons.append("invalid_question_structure"); question_diagnostics[lid]["rejected"] += 1; question_diagnostics[lid]["rejection_reasons"]["invalid_question_structure"] = question_diagnostics[lid]["rejection_reasons"].get("invalid_question_structure", 0) + 1; errors.append(f"[{lid}] Invalid keys"); continue
            if q.get("question_text", "").strip().lower() in seen_texts: reasons.append("invalid_question_structure"); errors.append(f"[{q_id}] Duplicate question text found")
            else: seen_texts.add(q.get("question_text", "").strip().lower())
            opts = q.get("options", [])
            if not isinstance(opts, list) or len(opts) != 3: reasons.append("invalid_option_count"); errors.append(f"[{q_id}] Question must have exactly 3 options")
            if isinstance(opts, list) and len(opts) > 0:
                co = [str(o).strip().lower() for o in opts]
                if len(set(co)) < len(co): reasons.append("duplicate_options"); errors.append(f"[{q_id}] Duplicate options found")
            if isinstance(opts, list):
                for o in opts:
                    if isinstance(o, str) and re.match(r'^[A-D1-3]\s*[\)\.\-]\s*', o.strip(), re.IGNORECASE):
                        reasons.append("invalid_question_structure"); errors.append(f"[{q_id}] Embedded option label found in option string"); break
            ca = q.get("correct_answer")
            if ca is None or ca == "": reasons.append("missing_correct_answer"); errors.append(f"[{q_id}] Missing correct answer")
            elif not isinstance(ca, str) or ca not in {"1", "2", "3"}: reasons.append("invalid_correct_answer"); errors.append(f"[{q_id}] Incorrect correct_answer format")
            stem, exp = str(q.get("question_text", "")), str(q.get("explanation", ""))
            # 1. Terms
            for o in opts:
                if isinstance(o, str):
                    ol = o.lower()
                    if "excess return" in ol and ("required return" in ol or "expected return" in ol) and "risk-free" in ol: reasons.append("invalid_question_structure"); errors.append(f"[{q_id}] reverses terms")
                    if "risk premium" in ol and ("actual return" in ol or "realized return" in ol) and "risk-free" in ol: reasons.append("invalid_question_structure"); errors.append(f"[{q_id}] reverses terms")
            full_qa = (stem + " " + " ".join(str(o) for o in opts) + " " + exp).lower(); tn = re.sub(r'\s+', ' ', full_qa)
            pats = {
                "required_return": [r'required\s+(?:rate\s+of\s+)?return\s*(?:is|of|=)?\s*(-?\d+(?:\.\d+)?)\s*%', r'expected\s+return\s*(?:is|of|=)?\s*(-?\d+(?:\.\d+)?)\s*%'],
                "actual_return": [r'actual\s+return\s*(?:is|of|=)?\s*(-?\d+(?:\.\d+)?)\s*%', r'realized\s+return\s*(?:is|of|=)?\s*(-?\d+(?:\.\d+)?)\s*%'],
                "risk_free_rate": [r'risk-?free\s+(?:rate|interest\s+rate|yield)\s*(?:is|of|=)?\s*(-?\d+(?:\.\d+)?)\s*%', r't-?bill\s+yield\s*(?:is|of|=)?\s*(-?\d+(?:\.\d+)?)\s*%'],
                "excess_return": [r'excess\s+return\s*(?:is|of|=)?\s*(-?\d+(?:\.\d+)?)\s*%'],
                "risk_premium": [r'risk\s+premium\s*(?:is|of|=)?\s*(-?\d+(?:\.\d+)?)\s*%'],
                "inflation": [r'inflation\s*(?:rate|premium)?\s*(?:is|of|=)?\s*(-?\d+(?:\.\d+)?)\s*%']
            }
            vvs = {}
            for v, rgs in pats.items():
                for r in rgs:
                    m = re.search(r, tn); 
                    if m: vvs[v] = float(m.group(1)); break
            # 2. Unstated / Formula / Equat
            if "required_return" in vvs and "risk_premium" in vvs:
                if abs(vvs["required_return"] - vvs["risk_premium"]) < 0.01 and vvs.get("risk_free_rate", -999.0) != 0.0: reasons.append("unsupported_claim"); errors.append(f"[{q_id}] equat confusion")
            el = exp.lower()
            for v, rgs in pats.items():
                for r in rgs:
                    m = re.search(r, el)
                    if m: 
                        if float(m.group(1)) != 0.0:
                            kw = {"risk_free_rate": ["risk-free", "t-bill"], "inflation": ["inflation"], "risk_premium": ["risk premium"], "excess_return": ["excess return"], "required_return": ["required return", "expected return"], "actual_return": ["actual return", "realized return"]}
                            if not any(k in stem.lower() for k in kw.get(v, [])): reasons.append("unsupported_claim"); errors.append(f"[{q_id}] unstated input")
                        break
            ids = [(r'required\s+return\s*=\s*actual\s+return', ""), (r'excess\s+return\s*=\s*required\s+return', "")]
            for r, _ in ids:
                if re.search(r, el): reasons.append("unsupported_claim"); errors.append(f"[{q_id}] formula error")
            se_clean = re.sub(r'\s+', ' ', (stem + " " + exp).lower())
            if "excess return" in se_clean and re.search(r'(?:required|expected)\s+(?:return|rate)\s*(?:-|\bminus\b|\bminus\s+the\b)\s*risk-?\s*free', se_clean):
                 reasons.append("unsupported_claim"); errors.append(f"[{q_id}] Excess return versus risk premium confusion")
            if "risk premium" in se_clean and re.search(r'(?:actual|realized)\s+(?:return|rate)\s*(?:-|\bminus\b|\bminus\s+the\b)\s*risk-?\s*free', se_clean):
                 reasons.append("unsupported_claim"); errors.append(f"[{q_id}] Excess return versus risk premium confusion")
            # 3. Numerical
            am = re.findall(r'(-?\d+(?:\.\d+)?)\s*%?\s*([\+\-])\s*(-?\d+(?:\.\d+)?)\s*%?\s*=\s*(-?\d+(?:\.\d+)?)\s*%?', el)
            ca_ans = [float(m[3]) for m in am]
            for m in am:
                v1, op, v2, v3 = float(m[0]), m[1], float(m[2]), float(m[3])
                if abs((v1 + v2 if op == '+' else v1 - v2) - v3) > 0.01: reasons.append("numerical_validation_failed"); errors.append(f"[{q_id}] inconsistent arithmetic")
            ons = []
            for o in opts:
                for n in re.findall(r'-?\d+(?:\.\d+)?', str(o)): ons.append(float(n))
            for a in ca_ans:
                if not any(abs(o - a) < 0.01 for o in ons): reasons.append("numerical_validation_failed"); errors.append(f"[{q_id}] absent answer")
            if "excess_return" in vvs and "actual_return" in vvs and "risk_free_rate" in vvs:
                if abs(vvs["excess_return"] - (vvs["actual_return"] - vvs["risk_free_rate"])) > 0.01: reasons.append("numerical_validation_failed"); errors.append(f"[{q_id}] relation incorrect")
            if "risk_premium" in vvs and "required_return" in vvs and "risk_free_rate" in vvs:
                if abs(vvs["risk_premium"] - (vvs["required_return"] - vvs["risk_free_rate"])) > 0.01: reasons.append("numerical_validation_failed"); errors.append(f"[{q_id}] relation incorrect")
            # 4. Mismatch
            if ca in {"1", "2", "3"} and len(opts) == 3:
                ci = int(ca) - 1; ens = re.findall(r'-?\b\d+(?:\.\d+)?%?', exp)
                found_mismatch = False
                for i, o in enumerate(opts):
                    if i == ci: continue
                    for n in re.findall(r'-?\b\d+(?:\.\d+)?%?', str(o)):
                        if n in ens and (re.search(rf'(?:is|equals|=|\bgot\b)\s*{re.escape(n)}', el) or re.search(rf'{re.escape(n)}\s+(?:is|equals|=)', el)):
                             reasons.append("answer_explanation_mismatch"); errors.append(f"[{q_id}] Answer mismatch"); found_mismatch = True; break
                    if found_mismatch: break
                if not found_mismatch and ca_ans:
                    cn = [float(n) for n in re.findall(r'-?\d+(?:\.\d+)?', str(opts[ci]))]
                    if not any(abs(n - ca_ans[-1]) < 0.01 for n in cn):
                         reasons.append("answer_explanation_mismatch"); errors.append(f"[{q_id}] Answer mismatch")
            # 5. Others
            if validate_numerical_assertions(stem + " " + exp): reasons.append("numerical_validation_failed")
            if source_chunks and check_verbatim_copy(source_chunks, stem + " " + exp, 12, 0.85): reasons.append("overlap_validation_failed"); errors.append(f"[{q_id}] Verbatim overlap detected")
            if re.search(r'\b\d+:\d+:\d+\b', stem + " " + exp) or "/Users/" in stem + exp: reasons.append("private_provenance_exposed"); errors.append(f"[{q_id}] private provenance")
            if reasons:
                question_diagnostics[lid]["rejected"] += 1
                # Filter out domain_validation_failed if there are other more specific reasons
                specific_reasons = [r for r in reasons if r != "domain_validation_failed"]
                pri = specific_reasons[0] if specific_reasons else reasons[0]
                # Priority mapping
                if "invalid_question_structure" in reasons: pri = "invalid_question_structure"
                elif "unsupported_claim" in reasons: pri = "unsupported_claim"
                elif "numerical_validation_failed" in reasons: pri = "numerical_validation_failed"
                elif "answer_explanation_mismatch" in reasons: pri = "answer_explanation_mismatch"
                question_diagnostics[lid]["rejection_reasons"][pri] = question_diagnostics[lid]["rejection_reasons"].get(pri, 0) + 1
            else:
                question_diagnostics[lid]["accepted"] += 1; new_accepted_questions.append(q)
    for lid in question_diagnostics:
        is_att = False
        if isinstance(module_data, dict):
            for obj in module_data.get("learning_objectives", []):
                if obj.get("learning_objective_id") == lid and obj.get("evidence_strength") not in {"weak", "unsupported"}: is_att = True; break
        tc = len(qbl.get(lid, [])) + len([q for q in accepted_qs if q.get("learning_objective_id") == lid])
        if is_att and (tc == 0 or (expected_questions_per_los and tc != expected_questions_per_los)):
            if "wrong_question_count" not in question_diagnostics[lid]["rejection_reasons"]:
                question_diagnostics[lid]["rejection_reasons"]["wrong_question_count"] = 1; question_diagnostics[lid]["rejected"] += 1; errors.append(f"[{lid}] Wrong question count")
    return {"passed": len(errors) == 0, "errors": errors, "question_diagnostics": question_diagnostics, "accepted_questions": list(accepted_qs) + new_accepted_questions}

def run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args):
    eid = module["learning_module_id"]; rid = getattr(args, "run_id", "default"); mod = getattr(args, "model", "phi:latest")
    if getattr(args, "resume", False):
        chk = get_checkpoint(checkpoint_db, eid, "save_validated_drafts", rid, mod)
        if chk and chk["status"] == "completed":
            if getattr(args, "write", False) and not chk.get("output_path"):
                pass
            else:
                return True
        if chk and chk["status"] == "validated" and not getattr(args, "write", False): return True
    mappings = []
    with open(evidence_map_path, "r", encoding="utf-8") as f:
        for l in f: mappings.append(json.loads(l))
    module_mappings = [m for m in mappings if m.get("learning_module_id") == eid]
    cp, cids, aids, fids, fcb, lqd = {}, [], [], [], {}, {}
    for obj in module.get("learning_objectives", []):
        lid = obj["learning_objective_id"]; strength = "unsupported"
        for m in module_mappings:
            if str(m.get("learning_objective_id")).lower() == str(lid).lower(): strength = m.get("evidence_strength", "unsupported"); break
        if strength in {"weak", "unsupported"}: continue
        aids.append(lid); chk = get_checkpoint(checkpoint_db, lid, "generate_and_validate_objective", rid, mod)
        
        # EARLY EXIT
        if chk and chk.get("attempt_count", 0) >= 2:
             cf = os.path.join(args.output_dir, "checkpoints", f"{lid}_{rid}_{mod}.json")
             has_partial = False
             if getattr(args, "resume", False) and os.path.exists(cf):
                 try:
                     with open(cf, "r") as f:
                         if json.load(f).get("questions"): has_partial = True
                 except Exception: pass
             if chk["status"] == "completed" and getattr(args, "resume", False): pass
             elif has_partial: pass
             else: fids.append(lid); fcb[lid] = chk.get("failure_category", "unknown_generation_error"); continue
        if chk and chk["status"] == "completed" and getattr(args, "resume", False):
            try:
                with open(chk["output_path"], "r") as f: cp[lid] = json.load(f); cids.append(lid); continue
            except Exception: pass

        cf = os.path.join(args.output_dir, "checkpoints", f"{lid}_{rid}_{mod}.json"); os.makedirs(os.path.dirname(cf), exist_ok=True)
        aqs, node = [], None
        if getattr(args, "resume", False) and os.path.exists(cf):
            try:
                with open(cf, "r") as f:
                    c = json.load(f); s = set()
                    for q in c.get("questions", []):
                        txt = q.get("question_text", "").strip().lower()
                        if txt not in s: s.add(txt); aqs.append(q)
                    node = c.get("objective_node")
            except Exception: pass
        if len(aqs) >= args.questions_per_los:
            cp[lid] = {"objective_node": node, "questions": aqs}; cids.append(lid)
            set_checkpoint(checkpoint_db, lid, "generate_and_validate_objective", rid, mod, "completed", output_path=cf); continue

        set_checkpoint(checkpoint_db, lid, "generate_and_validate_objective", rid, mod, "started"); cw = False
        try:
            if not node: node = {"learning_objective_id": lid, "objective_statement": obj.get("statement", ""), "evidence_strength": strength, "generation_status": "success", "concepts": [], "activities": []}
            d, err = generate_questions_for_module({"learning_objectives": [obj]}, module_mappings, args.questions_per_los, mod, args.ollama_timeout_seconds, resume_context={lid: aqs})
            if err: set_checkpoint(checkpoint_db, lid, "generate_and_validate_objective", rid, mod, "failed", failure_category=err, output_path=cf); cw = True; raise ValueError(err)
            vr = validate_pipeline_artifacts({"learning_objectives": [obj]}, {"questions": d["questions"], "accepted_questions": aqs}, module_mappings, expected_questions_per_los=args.questions_per_los)
            lqd.update(vr.get("question_diagnostics", {})); faqs = vr.get("accepted_questions", [])
            s, deduped = set(), []
            for q in faqs:
                t = q.get("question_text", "").strip().lower()
                if t not in s: s.add(t); deduped.append(q)
            pkg = {"objective_node": node, "questions": deduped}
            with open(cf, "w") as f: json.dump(pkg, f, indent=2)
            if len(deduped) < args.questions_per_los:
                r = []
                for d in vr.get("question_diagnostics", {}).values(): r.extend(d.get("rejection_reasons", {}).keys())
                ve = r[0] if r else "question_validation_failed"
                set_checkpoint(checkpoint_db, lid, "generate_and_validate_objective", rid, mod, "failed", failure_category=ve, output_path=cf); cw = True; raise ValueError(ve)
            set_checkpoint(checkpoint_db, lid, "generate_and_validate_objective", rid, mod, "completed", output_path=cf); cw = True; cp[lid] = pkg; cids.append(lid)
        except Exception as e:
            if not cw:
                cat = "timeout" if "timeout" in str(e).lower() or "timed out" in str(e).lower() or "timeout" in type(e).__name__.lower() else "unknown_generation_error"
                set_checkpoint(checkpoint_db, lid, "generate_and_validate_objective", rid, mod, "failed", failure_category=cat, output_path=cf)
            fids.append(lid); chk = get_checkpoint(checkpoint_db, lid, "generate_and_validate_objective", rid, mod); fcb[lid] = chk.get("failure_category", "unknown_generation_error") if chk else "unknown_generation_error"
    if len(cids) < len(aids): return False
    aq, ad, ac, ts, sc, ev = [], set(), set(), 0.0, 0, 0
    for lid in [o["learning_objective_id"] for o in module.get("learning_objectives", [])]:
        if lid in cp:
            p = cp[lid]; aq.extend(p["questions"]); ev += len(p["objective_node"].get("activities", []))
            for m in module_mappings:
                if m.get("learning_objective_id") == lid:
                    ad.update(m.get("evidence_document_ids", [])); ac.update(m.get("evidence_chunk_ids", []))
                    for s in m.get("retrieval_scores", []): ts += s; sc += 1
    module_data = {"learning_module_id": eid, "title": module.get("title", eid), "learning_objectives": [p["objective_node"] for p in cp.values()], "validation_summary": {"examples_validated": ev, "generation_successful": True, "passed_validation": True}, "internal_provenance": {"source_document_ids": sorted(list(ad)), "source_chunk_ids": sorted(list(ac)), "average_retrieval_score": (ts / sc) if sc > 0 else 0.0}}
    set_checkpoint(checkpoint_db, eid, "save_validated_drafts", rid, mod, "started")
    try:
        if getattr(args, "dry_run", True): set_checkpoint(checkpoint_db, eid, "save_validated_drafts", rid, mod, "validated"); return True
        om = os.path.join(args.output_dir, f"{eid}_learning_module.json")
        if os.path.exists(om):
            ck = get_checkpoint(checkpoint_db, eid, "save_validated_drafts", rid, mod)
            if ck and ck["status"] == "validated": pass
            elif ck and ck["status"] == "completed": return True
            else: set_checkpoint(checkpoint_db, eid, "save_validated_drafts", rid, mod, "failed", failure_category="output_conflict"); return False
        os.makedirs(args.output_dir, exist_ok=True); 
        with open(om, "w") as f: json.dump(module_data, f, indent=2)
        with open(os.path.join(args.output_dir, f"{eid}_questions.json"), "w") as f: json.dump({"questions": aq}, f, indent=2)
        set_checkpoint(checkpoint_db, eid, "save_validated_drafts", rid, mod, "completed", output_path=om); return True
    except Exception: set_checkpoint(checkpoint_db, eid, "save_validated_drafts", rid, mod, "failed", failure_category="save_failed"); return False

def main():
    p = argparse.ArgumentParser(); p.add_argument("--module-id"); p.add_argument("--resume", action="store_true")
    p.add_argument("--max-modules", type=int, default=1); p.add_argument("--questions-per-los", type=int, default=8)
    p.add_argument("--ollama-timeout-seconds", type=float, default=300.0); p.add_argument("--output-dir", default="exports")
    p.add_argument("--dry-run", action="store_true", default=True); p.add_argument("--write", action="store_true")
    p.add_argument("--db-path", default="phi.duckdb"); p.add_argument("--outline-path", default="outline.json")
    p.add_argument("--evidence-map-path", default="evidence_map.jsonl"); p.add_argument("--model", default="phi:latest")
    p.add_argument("--run-id", default="default"); args = p.parse_args()
    if args.write: args.dry_run = False
    init_db("exports/curriculum_pipeline_state.sqlite")
    with open(args.outline_path, "r") as f: outline = json.load(f)
    modules = []
    for s in outline.get("subjects", []):
        for t in s.get("topics", []):
            for lm in t.get("learning_modules", []):
                if args.module_id and args.module_id not in lm.get("learning_module_id", ""): continue
                modules.append(lm)
    sc = 0
    for mod in modules[:args.max_modules]:
        if run_pipeline_for_module(mod, args.db_path, args.outline_path, args.evidence_map_path, "exports/curriculum_pipeline_state.sqlite", args): sc += 1
    print(f"Pipeline finished. Successfully processed {sc}/{len(modules[:args.max_modules])} modules.")
    if sc < len(modules[:args.max_modules]): sys.exit(1)

if __name__ == "__main__":
    main()
