import os
import json
import copy
from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage

@register_stage(StageName.REPAIR_QUESTIONS)
class RepairQuestionsStage:
    name = StageName.REPAIR_QUESTIONS

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        # 1. Retrieve current questions
        questions_data = context.normalized_question_artifact or context.question_artifact
        if not questions_data or "questions" not in questions_data:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INVALID_INPUT,
                safe_message="No questions found in context to repair."
            )
            
        original_questions = copy.deepcopy(questions_data)
        input_qs = original_questions.get("questions", [])
        input_ids = set(q.get("question_id") for q in input_qs if q.get("question_id"))
        
        # 2. Extract issues
        validation_results = context.validation_results or {}
        errors = validation_results.get("errors", [])
        question_issues = validation_results.get("question_issues", [])
        
        # 3. Dry-run handling: do not call provider, return REPAIR_REQUIRED
        if context.course_config.dry_run:
            return StageResult(
                stage=self.name,
                status=StageStatus.REPAIR_REQUIRED,
                success=False,
                requires_repair=True,
                safe_message="Dry-run: Question repair requested but not executed."
            )
            
        # 4. Gather context
        blueprint = context.blueprint
        objective_statement = blueprint.objective_text if blueprint else (context.curriculum_node.get("statement", "") if context.curriculum_node else "")
        
        # Authoritative approved evidence set comes from context metadata
        approved_chunk_ids = set()
        approved_source_ids = set()
        for m in (context.evidence_metadata or []):
            approved_chunk_ids.update(m.get("evidence_chunk_ids", []))
            sids = m.get("evidence_source_ids") or m.get("evidence_document_ids") or []
            approved_source_ids.update(str(sid) for sid in sids)
        
        # Gather evidence context for the prompt
        from .generate_lesson import resolve_db_path
        import duckdb
        db_path = resolve_db_path(context)
        source_texts = []
        if approved_chunk_ids and os.path.exists(db_path):
            try:
                conn = duckdb.connect(db_path, read_only=True)
                placeholders = ",".join("?" for _ in approved_chunk_ids)
                sql = f"SELECT text FROM chunks WHERE chunk_id IN ({placeholders})"
                rows = conn.execute(sql, list(approved_chunk_ids)).fetchall()
                conn.close()
                source_texts = [r[0] for r in rows]
            except Exception:
                pass
        source_context = "\n\n".join(source_texts) if source_texts else "No source chunks available."
        
        # 5. Formulate repair prompt
        prompt = (
            f"You are an expert curriculum designer. Your task is to repair the following multiple-choice questions to resolve validation issues.\n\n"
            f"=== INPUT CONTRACT ===\n"
            f"OBJECTIVE TEXT:\n{objective_statement}\n\n"
            f"APPROVED EVIDENCE CHUNK IDS:\n{json.dumps(list(approved_chunk_ids))}\n\n"
            f"APPROVED EVIDENCE SOURCE IDS:\n{json.dumps(list(approved_source_ids))}\n\n"
            f"=== VALIDATION ERRORS ===\n"
        )
        for err in errors:
            prompt += f"- {err}\n"
        for issue in question_issues:
            prompt += f"- [{issue.get('code')}] {issue.get('message')}\n"
            
        prompt += (
            f"\n=== ORIGINAL QUESTIONS DRAFT ===\n"
            f"{json.dumps(original_questions, indent=2)}\n\n"
            f"=== SOURCE EVIDENCE CONTEXT ===\n"
            f"{source_context}\n\n"
            f"=== REPAIR INSTRUCTIONS ===\n"
            f"Modify the original questions to resolve all validation errors. Specifically:\n"
            f"1. PRESERVE each question_id exactly. Do not invent new IDs, change existing ones, or delete questions.\n"
            f"2. Fix any duplicate options, trick wording, or answer-explanation mismatches.\n"
            f"3. Ensure option counts are exactly 3.\n"
            f"4. Do not invent details not supported by the SOURCE EVIDENCE CONTEXT.\n"
            f"5. Ensure correct answer mapping matches explanation step-by-step.\n"
            f"6. Maintain granular evidence traceability (evidence_traceability) for every question. Only use approved evidence IDs.\n\n"
            f"Return the repaired questions matching the original JSON schema structure."
        )
        
        # 6. Schema
        schema = {
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question_id": {"type": "string"},
                            "question_text": {"type": "string"},
                            "options": {
                                "type": "array",
                                "items": {"type": "string"}
                            },
                            "correct_answer": {"type": "string"},
                            "explanation": {"type": "string"},
                            "learning_objective_id": {"type": "string"},
                            "evidence_traceability": {
                                "type": "object",
                                "properties": {
                                    "evidence_chunk_ids": {"type": "array", "items": {"type": "string"}},
                                    "evidence_source_ids": {"type": "array", "items": {"type": "string"}},
                                    "claim_to_evidence_mappings": {"type": "object"}
                                },
                                "required": ["evidence_chunk_ids", "evidence_source_ids", "claim_to_evidence_mappings"]
                            }
                        },
                        "required": ["question_id", "question_text", "options", "correct_answer", "explanation", "learning_objective_id", "evidence_traceability"]
                    }
                }
            },
            "required": ["questions"]
        }
        
        # 7. Invoke Provider
        try:
            from ..provider import resolve_role_provider_and_model
            role_provider, role_model = resolve_role_provider_and_model(context, dependencies, "question_repair")
            
            from ..instruction_profile_loader import load_profile
            q_profile = load_profile(context.course_config.question_profile_id, context.course_config.question_profile_version)
            profile_reqs = "\n".join(f"- {req}" for req in q_profile.requirements)
            
            prompt_with_profile = (
                f"You MUST repair the questions adhering strictly to these instruction profile requirements:\n"
                f"{profile_reqs}\n\n"
                f"{prompt}"
            )
            
            response = role_provider.generate(
                model=role_model,
                prompt=prompt_with_profile,
                timeout_seconds=300,
                response_mode=schema,
                metadata={"objective_id": context.objective_id, "stage": self.name.value}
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
                safe_message=f"Question repair LLM call failed: {response.error_category}",
                retryable=True
            )
            
        repaired_qs_data = response.parsed_json or {}
        repaired_qs = repaired_qs_data.get("questions", [])
        
        # 8. IDENTITY AND CARDINALITY VALIDATION
        repaired_ids = [q.get("question_id") for q in repaired_qs]
        repaired_id_set = set(repaired_ids)
        
        identity_errors = []
        if len(repaired_ids) != len(repaired_id_set):
            identity_errors.append("Duplicate question IDs returned.")
        if repaired_id_set != input_ids:
            missing = input_ids - repaired_id_set
            extra = repaired_id_set - input_ids
            if missing:
                identity_errors.append(f"Missing question IDs: {list(missing)}")
            if extra:
                identity_errors.append(f"Unexpected new question IDs: {list(extra)}")
                
        # 9. EVIDENCE VALIDATION
        evidence_errors = []
        for q in repaired_qs:
            q_id = q.get("question_id")
            traceability = q.get("evidence_traceability") or {}
            
            chunk_ids = set(traceability.get("evidence_chunk_ids") or [])
            source_ids = set(str(sid) for sid in (traceability.get("evidence_source_ids") or []))
            mappings = traceability.get("claim_to_evidence_mappings") or {}
            
            # Reject invented IDs
            invented_chunks = chunk_ids - approved_chunk_ids
            invented_sources = source_ids - approved_source_ids
            
            if invented_chunks:
                evidence_errors.append(f"Question {q_id} contains unapproved chunk IDs: {list(invented_chunks)}")
            if invented_sources:
                evidence_errors.append(f"Question {q_id} contains unapproved source IDs: {list(invented_sources)}")
            
            # Reject empty or generic mappings
            if not chunk_ids or not source_ids:
                evidence_errors.append(f"Question {q_id} missing required evidence traceability.")
            if not isinstance(mappings, dict) or not mappings:
                evidence_errors.append(f"Question {q_id} missing granular claim-to-evidence mappings.")

        if identity_errors or evidence_errors:
            # Record failed attempt details in context.repair_history
            attempt_num = context.attempt_counts.get(self.name.value, 1)
            attempt_record = {
                "attempt": attempt_num,
                "repaired_questions": repaired_qs_data,
                "identity_errors": identity_errors,
                "evidence_errors": evidence_errors,
                "stale_validation": copy.deepcopy(context.validation_results)
            }
            context.repair_history.append(attempt_record)

            # Write failed attempt to a rejected artifact
            try:
                dependencies.artifact_store.write_artifact(
                    run_id=context.course_config.run_id,
                    course_id=context.course_config.course_id,
                    module_id=context.module_id,
                    objective_id=context.objective_id,
                    filename=f"rejected/question_repair_attempt_{attempt_num}.json",
                    content=repaired_qs_data,
                    approved_output_protection=context.course_config.approved_output_protection
                )
            except Exception:
                pass

            return StageResult(
                stage=self.name,
                status=StageStatus.REPAIR_REQUIRED,
                success=False,
                requires_repair=True,
                failure_category=FailureCategory.INVALID_STRUCTURE if identity_errors else FailureCategory.PROVENANCE_FAILURE,
                safe_message=f"Repair validation failed: {'; '.join(identity_errors + evidence_errors)}"
            )

        # 10. CLEAR STALE VALIDATION STATE SURGICALLY
        if context.validation_results:
            # Preserve history in repair_history if not already done
            context.validation_results["passed"] = False
            context.validation_results["errors"] = []
            context.validation_results["question_issues"] = []
            context.validation_results["repaired_at"] = os.getpid()
        
        # 11. SAVE AND RETURN GENERATED
        for q in repaired_qs:
            q_id = q.get("question_id")
            original_q = next((oq for oq in input_qs if oq.get("question_id") == q_id), {})
            q["generation_metadata"] = original_q.get("generation_metadata", {})

        context.question_artifact = repaired_qs_data
        
        try:
            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="question_draft.json",
                content=repaired_qs_data,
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
                safe_message=f"Failed to write repaired question artifact: {str(e)}"
            )
            
        return StageResult(
            stage=self.name,
            status=StageStatus.GENERATED,
            success=True,
            artifact_type="question_draft",
            artifact_path=artifact_path,
            artifact_hash=artifact_hash,
            metrics={"latency_ms": response.latency_ms}
        )
