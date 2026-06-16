import os
import json
import duckdb
import re
from typing import Tuple, Optional, Dict, Any, List
from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage

def safe_parse_and_normalize_json(raw_text: Optional[str], objective_id: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    # Handle None inputs
    if raw_text is None:
        return None, "Raw text is None (LLM provider returned no content)"
        
    # Remove markdown JSON fences
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
    
    # Try parsing
    parsed = None
    try:
        parsed = json.loads(text)
    except Exception:
        # Search for first { or [ and last } or ]
        match = re.search(r'(\{.*\}|\[.*\])', text, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(1))
            except Exception as e:
                import sys
                print(f"DEBUG: JSON extraction failed. Raw text: {text}", file=sys.stderr)
                return None, f"JSON block extraction failed: {str(e)}"
        else:
            import sys
            print(f"DEBUG: No JSON found. Raw text: {text}", file=sys.stderr)
            return None, "No JSON object or array found in LLM output"

    if isinstance(parsed, list):
        parsed = {"questions": parsed}
    elif isinstance(parsed, dict) and "questions" not in parsed:
        # Check if this dict itself looks like a question
        is_q = any(k in parsed for k in ["question_text", "stem", "question", "text"])
        if is_q:
            parsed = {"questions": [parsed]}
        else:
            # Fallback: look for a list value, but only if it's the ONLY list or named reasonably
            list_keys = [k for k, v in parsed.items() if isinstance(v, list) and len(v) > 0]
            if len(list_keys) == 1:
                parsed = {"questions": parsed[list_keys[0]]}
            elif "data" in list_keys:
                parsed = {"questions": parsed["data"]}
            elif "items" in list_keys:
                parsed = {"questions": parsed["items"]}

    if not isinstance(parsed, dict):
        return None, "Root is not a JSON object"

    # Normalize keys and alias mapping
    raw_qs = parsed.get("questions")
    if not isinstance(raw_qs, list):
        return None, "Missing 'questions' list key"

    normalized_qs = []
    for q in raw_qs:
        if not isinstance(q, dict):
            continue
        # Extract keys with aliases
        q_id = q.get("question_id") or q.get("id") or "q_unknown"
        lo_id = q.get("learning_objective_id") or q.get("objective_id") or objective_id
        stem = q.get("question_text") or q.get("stem") or q.get("question") or q.get("text") or ""
        options = q.get("options") or q.get("choices") or []
        ca = q.get("correct_answer") or q.get("answer")
        explanation = q.get("explanation") or q.get("rationale") or q.get("reasoning") or q.get("feedback") or q.get("justification") or q.get("reason") or ""
        q_type = q.get("question_type") or q.get("type") or "conceptual"
        
        if not explanation:
            import sys
            print(f"DEBUG: Question field normalization failure. Missing explanation. Available keys: {list(q.keys())}", file=sys.stderr)
        
        evidence_traceability = q.get("evidence_traceability") or {
            "evidence_chunk_ids": q.get("evidence_chunk_ids") or [],
            "evidence_source_ids": q.get("evidence_source_ids") or [],
            "claim_to_evidence_mappings": q.get("claim_to_evidence_mappings") or {}
        }
        generation_metadata = q.get("generation_metadata") or {}

        # Normalize options to strings
        options = [str(o) for o in options]

        # Normalize correct_answer to option keys 1, 2, 3
        normalized_ca = ""
        if ca is not None:
            ca_str = str(ca).strip().upper()
            mapping = {
                "0": "1", "1": "1", "2": "2", "3": "3", "4": "4",
                "A": "1", "B": "2", "C": "3", "D": "4",
                "a": "1", "b": "2", "c": "3", "d": "4"
            }
            if ca_str in mapping:
                normalized_ca = mapping[ca_str]
            else:
                normalized_ca = ca_str

        normalized_qs.append({
            "question_id": str(q_id),
            "learning_objective_id": str(lo_id),
            "question_text": str(stem),
            "options": options,
            "correct_answer": normalized_ca,
            "explanation": str(explanation),
            "question_type": str(q_type),
            "evidence_traceability": evidence_traceability,
            "generation_metadata": generation_metadata
        })

    return {"objective_id": objective_id, "questions": normalized_qs}, None


def validate_question_draft_schema(data: Dict[str, Any], objective_id: str) -> List[str]:
    errors = []
    if not isinstance(data, dict):
        return ["Root is not a JSON object"]
    
    if "objective_id" not in data:
        errors.append("Missing top-level 'objective_id'")
    elif data["objective_id"] != objective_id:
        errors.append(f"Top-level 'objective_id' mismatch: expected {objective_id}, found {data.get('objective_id')}")

    questions = data.get("questions")
    if not isinstance(questions, list):
        return ["Missing 'questions' list key"]
    
    for idx, q in enumerate(questions):
        if not isinstance(q, dict):
            errors.append(f"Question at index {idx} is not a JSON object")
            continue
        
        # Check required fields
        for field in ["question_id", "learning_objective_id", "question_text", "options", "correct_answer", "explanation", "question_type", "evidence_traceability", "generation_metadata"]:
            if field not in q:
                errors.append(f"Question at index {idx} is missing required field '{field}'")
        
        # Check stem/question_text
        stem = q.get("question_text")
        if stem is None or not isinstance(stem, str) or not stem.strip():
            errors.append(f"Question at index {idx} is missing stem")
            
        # Check learning_objective_id alignment
        lo_id = q.get("learning_objective_id")
        if lo_id is not None and lo_id != objective_id:
            errors.append(f"Question at index {idx} learning_objective_id mismatch: expected {objective_id}, found {lo_id}")
            
        # Check options
        options = q.get("options")
        if not isinstance(options, list):
            errors.append(f"Question at index {idx} is missing options list or options is not a list")
        else:
            if len(options) != 3:
                errors.append(f"Question at index {idx} option count mismatch: expected 3, found {len(options)}")
            seen_opts = set()
            for o_idx, opt in enumerate(options):
                if not isinstance(opt, str) or not opt.strip():
                    errors.append(f"Question at index {idx} option {o_idx} is empty or not a string")
                else:
                    opt_norm = opt.strip().lower()
                    if opt_norm in seen_opts:
                        errors.append(f"Question at index {idx} has duplicate option: '{opt}'")
                    seen_opts.add(opt_norm)
                    
        # Check correct answer
        ca = q.get("correct_answer")
        if ca is None or not str(ca).strip():
            errors.append(f"Question at index {idx} is missing correct_answer")
        else:
            ca_str = str(ca).strip().upper()
            if ca_str not in {"1", "2", "3"}:
                errors.append(f"Question at index {idx} has invalid correct_answer '{ca_str}' (expected '1', '2', or '3')")
                
        # Check explanation
        explanation = q.get("explanation")
        if explanation is None or not isinstance(explanation, str) or not explanation.strip():
            errors.append(f"Question at index {idx} is missing explanation")
            
    return errors


@register_stage(StageName.GENERATE_QUESTIONS)
class GenerateQuestionsStage:
    name = StageName.GENERATE_QUESTIONS

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        if not context.curriculum_node:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INVALID_INPUT,
                safe_message="No curriculum node loaded in context."
            )

        objective_statement = context.curriculum_node.get("statement", "")
        
        # Calculate how many questions are needed
        # Check if we already have some validated questions to prevent losing progress
        existing_accepted = []
        if context.validation_results and "accepted_questions" in context.validation_results:
            existing_accepted = context.validation_results["accepted_questions"]
            
        needed = context.course_config.questions_per_objective - len(existing_accepted)
        if needed <= 0:
            # We already have enough validated questions!
            # We can write an empty draft and skip
            try:
                artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                    run_id=context.course_config.run_id,
                    course_id=context.course_config.course_id,
                    module_id=context.module_id,
                    objective_id=context.objective_id,
                    filename="question_draft.json",
                    content={"questions": []},
                    approved_output_protection=context.course_config.approved_output_protection
                )
                context.artifact_paths[self.name.value] = artifact_path
                context.input_hashes[self.name.value] = artifact_hash
            except Exception:
                pass
                
            return StageResult(
                stage=self.name,
                status=StageStatus.SKIPPED,
                success=True,
                safe_message="Target question count already met."
            )

        # Retrieve source chunk texts
        mappings = context.evidence_metadata or []
        chunk_ids = []
        for m in mappings:
            chunk_ids.extend(m.get("evidence_chunk_ids", []))
            
        source_texts = []
        from .generate_lesson import resolve_db_path
        db_path = resolve_db_path(context)
        if chunk_ids and os.path.exists(db_path):
            try:
                conn = duckdb.connect(db_path, read_only=True)
                placeholders = ",".join("?" for _ in chunk_ids)
                sql = f"SELECT text FROM chunks WHERE chunk_id IN ({placeholders})"
                rows = conn.execute(sql, chunk_ids).fetchall()
                conn.close()
                source_texts = [r[0] for r in rows]
            except Exception as e:
                return StageResult(
                    stage=self.name,
                    status=StageStatus.FAILED,
                    success=False,
                    failure_category=FailureCategory.INTERNAL_ERROR,
                    safe_message=f"DuckDB query failed during question gen: {str(e)}"
                )

        source_context = "\n\n".join(source_texts) if source_texts else "Mock pass: source chunks text placeholder."

        # Dry-run handling
        if context.course_config.dry_run:
            questions = []
            for idx in range(needed):
                questions.append({
                    "question_id": f"q_dryrun_{idx}",
                    "question_text": f"Dry-run sample question {idx} for objective: {objective_statement}?",
                    "options": ["Option 1", "Option 2", "Option 3"],
                    "correct_answer": "1",
                    "explanation": f"Dry-run explanation for question {idx}.",
                    "learning_objective_id": context.objective_id,
                    "question_type": "conceptual",
                    "evidence_traceability": {"evidence_chunk_ids": [], "evidence_source_ids": [], "claim_to_evidence_mappings": {}},
                    "generation_metadata": {}
                })
            question_data = {"questions": questions}
            context.question_artifact = question_data
            
            try:
                artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                    run_id=context.course_config.run_id,
                    course_id=context.course_config.course_id,
                    module_id=context.module_id,
                    objective_id=context.objective_id,
                    filename="question_draft.json",
                    content=question_data,
                    approved_output_protection=context.course_config.approved_output_protection
                )
                context.artifact_paths[self.name.value] = artifact_path
                context.input_hashes[self.name.value] = artifact_hash
            except Exception as e:
                return StageResult(
                    stage=self.name,
                    status=StageStatus.FAILED,
                    success=False,
                    failure_category=FailureCategory.INTERNAL_ERROR,
                    safe_message=f"Failed to write question_draft artifact in dry-run: {str(e)}"
                )
                
            return StageResult(
                stage=self.name,
                status=StageStatus.GENERATED,
                success=True,
                artifact_type="question_draft",
                artifact_path=artifact_path,
                artifact_hash=artifact_hash,
                metrics={"dry_run": True}
            )

        prompt = (
            f"Generate exactly {needed} multiple choice questions for the following learning objective: {objective_statement}\n\n"
            f"Each question must include these exact JSON fields:\n"
            f"- \"question_text\": the question stem\n"
            f"- \"options\": a list of exactly 3 plain text options\n"
            f"- \"correct_answer\": \"1\", \"2\", or \"3\"\n"
            f"- \"explanation\": a detailed explanation of why the correct answer is right and others are wrong\n\n"
            f"Return the questions in a JSON object with a single root key 'questions' containing the list of question objects.\n\n"
            f"Evidence:\n{source_context}"
        )

        try:
            from ..provider import resolve_role_provider_and_model
            role_provider, role_model = resolve_role_provider_and_model(context, dependencies, "question_writer")
            
            from ..instruction_profile_loader import load_profile
            q_profile = load_profile(context.course_config.question_profile_id, context.course_config.question_profile_version)
            profile_reqs = "\n".join(f"- {req}" for req in q_profile.requirements)
            
            prompt_with_profile = (
                f"You MUST generate the questions adhering strictly to these instruction profile requirements:\n"
                f"{profile_reqs}\n\n"
                f"{prompt}"
            )
            
            response = role_provider.generate(
                model=role_model,
                prompt=prompt_with_profile,
                timeout_seconds=300,
                response_mode="json",
                metadata={"objective_id": context.objective_id}
            )
        except Exception as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.PROVIDER_UNAVAILABLE,
                safe_message=f"Provider call failed: {str(e)}",
                retryable=True
            )


        if not response.success:
            err_cat = FailureCategory.GENERATION_FAILED
            if response.error_category == "timeout":
                err_cat = FailureCategory.TIMEOUT
            elif response.error_category == "ollama_unreachable":
                err_cat = FailureCategory.PROVIDER_UNAVAILABLE
                
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=err_cat,
                safe_message=f"Question generation LLM call failed: {response.error_category}",
                retryable=True
            )

        # 1. Parse JSON safely and normalize structural variations
        question_data, parse_err = safe_parse_and_normalize_json(response.raw_text, context.objective_id)
        if parse_err:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INVALID_JSON,
                safe_message=f"Question draft JSON parsing failed: {parse_err}"
            )

        # 2. Validate against the canonical draft schema
        validation_errors = validate_question_draft_schema(question_data, context.objective_id)
        if validation_errors:
            # Check if all errors are repairable (e.g. option count mismatch or answer=4)
            is_repairable = True
            for err in validation_errors:
                is_opt_mismatch = "option count mismatch" in err
                is_answer_4 = "invalid correct_answer '4'" in err
                if not (is_opt_mismatch or is_answer_4):
                    is_repairable = False
                    break
            
            status = StageStatus.REPAIR_REQUIRED if is_repairable else StageStatus.FAILED
            failure_cat = FailureCategory.INVALID_STRUCTURE if is_repairable else FailureCategory.INVALID_JSON
            safe_msg = f"Question draft schema validation failed: {validation_errors[0]}"
            
            # Write malformed artifact anyway so repair stage can inspect/fix it
            try:
                artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                    run_id=context.course_config.run_id,
                    course_id=context.course_config.course_id,
                    module_id=context.module_id,
                    objective_id=context.objective_id,
                    filename="question_draft.json",
                    content=question_data,
                    approved_output_protection=context.course_config.approved_output_protection
                )
                context.artifact_paths[self.name.value] = artifact_path
                context.input_hashes[self.name.value] = artifact_hash
                context.question_artifact = question_data
            except Exception:
                pass
                
            return StageResult(
                stage=self.name,
                status=status,
                success=False,
                failure_category=failure_cat,
                safe_message=safe_msg,
                requires_repair=is_repairable,
                artifact_type="question_draft",
                artifact_path=context.artifact_paths.get(self.name.value),
                artifact_hash=context.input_hashes.get(self.name.value)
            )

        # 3. Store valid draft in context and artifact store
        context.question_artifact = question_data

        try:
            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="question_draft.json",
                content=question_data,
                approved_output_protection=context.course_config.approved_output_protection
            )
        except Exception as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INTERNAL_ERROR,
                safe_message=f"Failed to write question_draft artifact: {str(e)}"
            )

        context.artifact_paths[self.name.value] = artifact_path
        context.input_hashes[self.name.value] = artifact_hash

        return StageResult(
            stage=self.name,
            status=StageStatus.GENERATED,
            success=True,
            artifact_type="question_draft",
            artifact_path=artifact_path,
            artifact_hash=artifact_hash,
            metrics={"latency_ms": response.latency_ms}
        )
