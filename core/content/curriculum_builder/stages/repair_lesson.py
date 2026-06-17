import os
import json
import copy
import duckdb
from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage
from .generate_lesson import resolve_db_path

@register_stage(StageName.REPAIR_LESSON)
class RepairLessonStage:
    name = StageName.REPAIR_LESSON

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        # 1. Check if lesson artifact is present
        lesson_data = context.lesson_artifact
        if not lesson_data:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INVALID_INPUT,
                safe_message="No lesson artifact available to repair."
            )

        # Preserve the original lesson in case we need to fail closed
        # Capture original lesson ONLY on first attempt
        attempt_num = context.attempt_counts.get(self.name.value, 1)

        original_lesson = None
        for entry in context.repair_history:
            if "original_lesson" in entry:
                original_lesson = entry["original_lesson"]
                break
        
        if original_lesson is None and attempt_num == 1:
            original_lesson = copy.deepcopy(lesson_data)

        # 2. Extract validation issues/issues codes
        validation_results = context.validation_results or {}
        lesson_issues = validation_results.get("lesson_issues", [])
        
        # 3. Dry-run handling: do not call provider, return REPAIR_REQUIRED
        if context.course_config.dry_run:
            return StageResult(
                stage=self.name,
                status=StageStatus.REPAIR_REQUIRED,
                success=False,
                requires_repair=True,
                safe_message="Dry-run: Lesson repair requested but not executed."
            )

        # 4. Gather context
        blueprint = context.blueprint
        objective_statement = blueprint.objective_text if blueprint else (context.curriculum_node.get("statement", "") if context.curriculum_node else "")
        core_concepts = blueprint.core_concepts if blueprint else []
        supporting_concepts = blueprint.supporting_concepts if blueprint else []
        must_include = blueprint.must_include if blueprint else []
        must_not_claim = blueprint.must_not_claim if blueprint else []
        claim_boundaries = blueprint.claim_boundaries if blueprint else {}
        
        # Authoritative approved evidence set comes from context metadata
        approved_chunk_ids = set()
        approved_source_ids = set()
        for m in (context.evidence_metadata or []):
            approved_chunk_ids.update(m.get("evidence_chunk_ids", []))
            sids = m.get("evidence_source_ids") or m.get("evidence_document_ids") or []
            approved_source_ids.update(str(sid) for sid in sids)

        # 5. Gather source evidence texts from DuckDB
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

        # 6. Formulate Highly Structured Prompt
        prompt = (
            f"You are an expert curriculum designer. You are tasked with repairing a lesson draft to resolve validation failures.\n\n"
            f"=== INPUT CONTRACT ===\n"
            f"OBJECTIVE TEXT:\n{objective_statement}\n\n"
            f"BLUEPRINT CORE CONCEPTS:\n{json.dumps(core_concepts)}\n\n"
            f"BLUEPRINT SUPPORTING CONCEPTS:\n{json.dumps(supporting_concepts)}\n\n"
            f"MUST-INCLUDE CONSTRAINTS:\n{json.dumps(must_include)}\n\n"
            f"MUST-NOT-CLAIM CONSTRAINTS:\n{json.dumps(must_not_claim)}\n\n"
            f"APPROVED EVIDENCE CHUNK IDS:\n{json.dumps(list(approved_chunk_ids))}\n\n"
            f"APPROVED EVIDENCE SOURCE IDS:\n{json.dumps(list(approved_source_ids))}\n\n"
            f"CLAIM BOUNDARIES (Concept -> Chunk mappings):\n{json.dumps(claim_boundaries, indent=2)}\n\n"
            f"=== VALIDATION REVIEW ISSUES ===\n"
        )
        for issue in lesson_issues:
            code = issue.get("code", "UNKNOWN_ERROR")
            msg = issue.get("message", "")
            prompt += f"- [{code}] {msg}\n"
            
        prompt += (
            f"\n=== CURRENT LESSON DRAFT ===\n"
            f"{json.dumps(lesson_data, indent=2)}\n\n"
            f"=== SOURCE EVIDENCE CONTEXT ===\n"
            f"{source_context}\n\n"
            f"=== REPAIR INSTRUCTIONS ===\n"
            f"You MUST modify the current lesson draft to satisfy all validation rules. Specifically:\n"
            f"1. Remove all off-objective material.\n"
            f"2. Restore every missing required concept listed under BLUEPRINT CORE CONCEPTS.\n"
            f"3. Preserve all correct existing content that did not trigger validation errors.\n"
            f"4. Use ONLY the approved evidence chunk IDs listed under APPROVED EVIDENCE CHUNK IDS.\n"
            f"5. Rebuild claim-to-evidence mappings matching the lesson concepts to approved evidence chunks.\n"
            f"6. Retain valid traceability: do not leave metadata empty or invent any new source/chunk IDs.\n"
            f"7. Avoid inventing details not supported by the SOURCE EVIDENCE CONTEXT.\n\n"
            f"Return the repaired lesson matching the original JSON schema structure."
        )

        # 7. Schema for the lesson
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
                },
                "metadata": {
                    "type": "object",
                    "properties": {
                        "evidence_chunk_ids": {"type": "array", "items": {"type": "string"}},
                        "evidence_source_ids": {"type": "array", "items": {"type": "string"}},
                        "claim_to_evidence_mappings": {"type": "object"}
                    },
                    "required": ["evidence_chunk_ids", "evidence_source_ids", "claim_to_evidence_mappings"]
                }
            },
            "required": ["concepts", "activities", "metadata"]
        }

        # 8. Invoke Provider
        try:
            from ..provider import resolve_role_provider_and_model
            role_provider, role_model = resolve_role_provider_and_model(context, dependencies, "lesson_repair")
            
            from ..instruction_profile_loader import load_profile
            lesson_profile = load_profile(context.course_config.lesson_profile_id, context.course_config.lesson_profile_version)
            profile_reqs = "\n".join(f"- {req}" for req in lesson_profile.requirements)
            
            prompt_with_profile = (
                f"You MUST repair the lesson adhering strictly to these instruction profile requirements:\n"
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
                safe_message=f"Lesson repair LLM call failed: {response.error_category}",
                retryable=True
            )

        repaired_lesson = response.parsed_json or {}
        
        # --- EVIDENCE INTEGRITY CHECK ---
        traceability = repaired_lesson.get("metadata", {})
        chunk_ids = set(traceability.get("evidence_chunk_ids") or [])
        source_ids = set(str(sid) for sid in (traceability.get("evidence_source_ids") or []))
        mappings = traceability.get("claim_to_evidence_mappings") or {}
        
        invented_chunks = chunk_ids - approved_chunk_ids
        invented_sources = source_ids - approved_source_ids
        
        identity_errors = []
        if invented_chunks:
            identity_errors.append(f"Invented chunk IDs: {list(invented_chunks)}")
        if invented_sources:
            identity_errors.append(f"Invented source IDs: {list(invented_sources)}")
        if not chunk_ids or not source_ids:
            identity_errors.append("Required evidence traceability is empty.")
        if not mappings or not isinstance(mappings, dict):
            identity_errors.append("Required granular claim-to-evidence mappings are missing or malformed.")

        if identity_errors:
             return StageResult(
                stage=self.name,
                status=StageStatus.REPAIR_REQUIRED,
                success=False,
                requires_repair=True,
                failure_category=FailureCategory.PROVENANCE_FAILURE,
                safe_message=f"Repair evidence integrity failed: {'; '.join(identity_errors)}"
            )

        # 9. Rerun Complete Validation Sequence
        from .review_lesson import perform_lesson_review
        success, all_issues, review_report = perform_lesson_review(repaired_lesson, context, dependencies)
        
        attempt_num = context.attempt_counts.get(self.name.value, 1)

        # 10. Bounded Repair behavior
        if not success:
            # Record failed attempt details
            attempt_record = {
                "attempt": attempt_num,
                "repaired_lesson": repaired_lesson,
                "issues": [issue.to_dict() for issue in all_issues],
                "review_report": review_report
            }
            if attempt_num == 1:
                attempt_record["original_lesson"] = original_lesson
            context.repair_history.append(attempt_record)

            # Check if another attempt is possible
            max_stage_attempts = context.course_config.max_attempts_per_stage
            max_total_repairs = context.course_config.max_total_repairs_per_objective
            repair_question_attempts = context.attempt_counts.get(StageName.REPAIR_QUESTIONS.value, 0)
            
            # Note: attempt_num is current attempt (already incremented)
            another_attempt_remains = (
                attempt_num < max_stage_attempts and 
                (attempt_num + repair_question_attempts) < max_total_repairs
            )

            # Write failed attempt to a rejected artifact
            try:
                dependencies.artifact_store.write_artifact(
                    run_id=context.course_config.run_id,
                    course_id=context.course_config.course_id,
                    module_id=context.module_id,
                    objective_id=context.objective_id,
                    filename=f"rejected/lesson_repair_attempt_{attempt_num}.json",
                    content=repaired_lesson,
                    approved_output_protection=context.course_config.approved_output_protection
                )
            except Exception:
                pass

            if not context.validation_results:
                context.validation_results = {}
            context.validation_results["lesson_issues"] = [issue.to_dict() for issue in all_issues]
            context.validation_results["lesson_review_passed"] = False

            if another_attempt_remains:
                # Retain the repaired candidate for the next attempt
                context.lesson_artifact = repaired_lesson
                return StageResult(
                    stage=self.name,
                    status=StageStatus.REPAIR_REQUIRED,
                    success=False,
                    requires_repair=True,
                    failure_category=FailureCategory.VALIDATION_FAILED,
                    safe_message=f"Lesson repair attempt {attempt_num} failed re-validation. Retrying with candidate."
                )
            else:
                # Fail closed: restore original lesson in context when budget exhausted
                context.lesson_artifact = original_lesson
                return StageResult(
                    stage=self.name,
                    status=StageStatus.FAILED,
                    success=False,
                    requires_repair=False,
                    failure_category=FailureCategory.VALIDATION_FAILED,
                    safe_message=f"Lesson repair attempts exhausted ({attempt_num}). Restored original lesson."
                )
        else:
            # Success! Update context with repaired lesson and save issues
            context.lesson_artifact = repaired_lesson
            if not context.validation_results:
                context.validation_results = {}
            context.validation_results["lesson_issues"] = [issue.to_dict() for issue in all_issues]
            context.validation_results["lesson_review_passed"] = True

            try:
                artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                    run_id=context.course_config.run_id,
                    course_id=context.course_config.course_id,
                    module_id=context.module_id,
                    objective_id=context.objective_id,
                    filename="lesson_draft.json",
                    content=repaired_lesson,
                    approved_output_protection=context.course_config.approved_output_protection
                )
            except Exception as e:
                return StageResult(
                    stage=self.name,
                    status=StageStatus.FAILED,
                    success=False,
                    failure_category=FailureCategory.INTERNAL_ERROR,
                    safe_message=f"Failed to write repaired lesson artifact: {str(e)}"
                )

            context.artifact_paths[self.name.value] = artifact_path
            context.input_hashes[self.name.value] = artifact_hash

            return StageResult(
                stage=self.name,
                status=StageStatus.GENERATED,
                success=True,
                artifact_type="lesson_draft",
                artifact_path=artifact_path,
                artifact_hash=artifact_hash,
                metrics={"latency_ms": response.latency_ms}
            )
