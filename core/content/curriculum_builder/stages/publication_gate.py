import os
import json
from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage

@register_stage(StageName.PUBLICATION_GATE)
class PublicationGateStage:
    name = StageName.PUBLICATION_GATE

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        # Define required stages for approval
        required_stages = [
            StageName.LOAD_CURRICULUM,
            StageName.VALIDATE_CURRICULUM,
            StageName.LOAD_EVIDENCE,
            StageName.ASSESS_EVIDENCE,
            StageName.BUILD_BLUEPRINT,
            StageName.GENERATE_LESSON,
            StageName.REVIEW_LESSON,
            StageName.GENERATE_QUESTIONS,
            StageName.NORMALIZE_QUESTIONS,
            StageName.VALIDATE_QUESTIONS,
            StageName.ASSEMBLE_MODULE,
            StageName.VALIDATE_MODULE
        ]

        SUCCESS_STATUS_VALUES = {
            StageStatus.VALIDATED,
            StageStatus.APPROVED,
            StageStatus.PUBLISHED,
            StageStatus.GENERATED,
            StageStatus.NORMALIZED,
            StageStatus.SKIPPED
        }

        # 1. Audit all previous critical stages
        for stage_name in required_stages:
            if stage_name == self.name:
                continue
                
            name_val = stage_name.value
            
            # Check state store for terminal failures or non-implemented status
            if dependencies.state_store:
                state = None
                # Try to find state under any compatible model (lesson or question)
                for model in [context.course_config.lesson_model, context.course_config.question_model]:
                    state = dependencies.state_store.get_state(
                        run_id=context.course_config.run_id,
                        provider=context.course_config.provider_config.get("provider", "ollama_local"),
                        model=model,
                        course_id=context.course_config.course_id,
                        module_id=context.module_id,
                        objective_id=context.objective_id,
                        stage=stage_name
                    )
                    if state:
                        break
                
                if state:
                    if state.status == StageStatus.NOT_IMPLEMENTED:
                        return StageResult(
                            stage=self.name,
                            status=StageStatus.NOT_IMPLEMENTED,
                            success=False,
                            failure_category=FailureCategory.NOT_IMPLEMENTED,
                            safe_message=f"Critical check '{name_val}' is NOT_IMPLEMENTED. Publication blocked."
                        )
                    
                    if state.status in (StageStatus.FAILED, StageStatus.UNRESOLVED):
                        return StageResult(
                            stage=self.name,
                            status=state.status,
                            success=False,
                            failure_category=state.failure_category or FailureCategory.VALIDATION_FAILED,
                            safe_message=f"Critical check '{name_val}' has unsuccessful status: {state.status.value}. Publication blocked."
                        )

            # Check if artifact path exists in context
            if name_val not in context.artifact_paths:
                # Fallback to state store lookup
                if dependencies.state_store and state and state.status in SUCCESS_STATUS_VALUES:
                    context.artifact_paths[name_val] = state.artifact_path
                            
                if name_val not in context.artifact_paths:
                    # Known non-implemented stages in Phase 1
                    if stage_name in (StageName.REPAIR_LESSON, StageName.REPAIR_QUESTIONS):
                         return StageResult(
                            stage=self.name,
                            status=StageStatus.NOT_IMPLEMENTED,
                            success=False,
                            failure_category=FailureCategory.NOT_IMPLEMENTED,
                            safe_message=f"Critical check '{name_val}' is not yet implemented. Publication blocked."
                        )
                    
                    return StageResult(
                        stage=self.name,
                        status=StageStatus.FAILED,
                        success=False,
                        failure_category=FailureCategory.VALIDATION_FAILED,
                        safe_message=f"Critical artifact '{name_val}' is missing. Publication blocked."
                    )
            
            # Verify physical existence
            art_path = context.artifact_paths.get(name_val)
            if art_path and not os.path.exists(art_path):
                return StageResult(
                    stage=self.name,
                    status=StageStatus.FAILED,
                    success=False,
                    failure_category=FailureCategory.VALIDATION_FAILED,
                    safe_message=f"Critical artifact for '{name_val}' is missing from disk. Publication blocked."
                )

        # 2. Check blocking issues in validation results
        val_results = context.validation_results or {}
        
        # Verify module validation status
        module_path = context.artifact_paths.get(StageName.VALIDATE_MODULE.value)
        if not module_path or not os.path.exists(module_path):
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.VALIDATION_FAILED,
                safe_message="Module validation result is missing. Publication blocked."
            )
            
        try:
            with open(module_path, "r", encoding="utf-8") as f:
                module_val_report = json.load(f)
            if not module_val_report.get("valid", False):
                return StageResult(
                    stage=self.name,
                    status=StageStatus.FAILED,
                    success=False,
                    failure_category=FailureCategory.VALIDATION_FAILED,
                    safe_message=f"Module validation failed: {module_val_report.get('reason_summary', 'Unknown reason')}. Publication blocked."
                )
        except Exception as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.VALIDATION_FAILED,
                safe_message=f"Failed to read module validation artifact: {str(e)}. Publication blocked."
            )

        # Run domain profile checks on current artifacts
        lesson_issues = []
        if context.lesson_artifact and dependencies.domain_profile:
            lesson_issues = dependencies.domain_profile.validate_lesson(context.lesson_artifact, context)
            
        question_issues = []
        accepted_qs = val_results.get("accepted_questions", [])
        rejected_qs = val_results.get("rejected_questions", [])
        for q in accepted_qs:
            if dependencies.domain_profile:
                q_issues = dependencies.domain_profile.validate_question(q, context)
                question_issues.extend(q_issues)

        blocking_issues = []
        for issue in lesson_issues + question_issues:
            if issue.severity.value == "ERROR":
                blocking_issues.append(issue.to_dict())

        # Check lesson review success
        lesson_review_passed = val_results.get("lesson_review_passed", False)
        if not lesson_review_passed:
            is_mock = context.course_config.provider_config.get("provider") == "mock"
            if not (is_mock or context.course_config.dry_run):
                blocking_issues.append({
                    "code": "LESSON_REVIEW_FAILED",
                    "message": "Lesson review did not pass successfully.",
                    "severity": "ERROR"
                })
            
        expected_count = context.course_config.questions_per_objective
        if len(accepted_qs) < expected_count:
            blocking_issues.append({
                "code": "INSUFFICIENT_QUESTIONS",
                "message": f"Only {len(accepted_qs)} accepted questions out of expected {expected_count}.",
                "severity": "ERROR"
            })

        if blocking_issues:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.VALIDATION_FAILED,
                safe_message=f"Publication blocked due to blocking validation issues: {', '.join(issue.get('code', 'UNKNOWN') for issue in blocking_issues)}"
            )

        # 3. Generate Approval Data
        approval_data = {
            "approved": True,
            "status": "APPROVED",
            "course_id": context.course_config.course_id,
            "module_id": context.module_id,
            "objective_id": context.objective_id
        }

        # 4. Generate Quality Report
        obj_node = context.curriculum_node or {}
        obj_statement = obj_node.get("statement", "")

        lesson_metadata = context.lesson_artifact.get("metadata") or context.lesson_artifact.get("evidence_traceability") or {} if context.lesson_artifact else {}
        has_lesson_trace = bool(lesson_metadata.get("evidence_chunk_ids") and lesson_metadata.get("evidence_source_ids"))
        has_q_trace = all(bool(q.get("evidence_traceability", {}).get("evidence_chunk_ids") and q.get("evidence_traceability", {}).get("evidence_source_ids")) for q in accepted_qs)
        evidence_traceability_status = "passed" if (has_lesson_trace and has_q_trace) else "failed"

        quality_report = {
            "objective_text": obj_statement,
            "blueprint_core_concepts": context.blueprint.core_concepts if context.blueprint else [],
            "lesson_required_concepts_found": [c.get("title") for c in context.lesson_artifact.get("concepts", [])] if context.lesson_artifact else [],
            "question_acceptance_count": len(accepted_qs),
            "question_rejection_count": len(rejected_qs),
            "evidence_traceability_status": evidence_traceability_status,
            "final_publication_eligibility": True
        }

        # 5. Write artifacts to 'approved' category
        try:
            dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="quality_report.json",
                content=quality_report,
                category="approved",
                approved_output_protection=context.course_config.approved_output_protection
            )
        except Exception:
            pass

        try:
            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="publication_gate.json",
                content=approval_data,
                category="approved",
                approved_output_protection=context.course_config.approved_output_protection
            )
        except FileExistsError as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.OUTPUT_CONFLICT,
                safe_message=str(e)
            )
        except Exception as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INTERNAL_ERROR,
                safe_message=f"Failed to write publication_gate approved artifact: {str(e)}"
            )

        context.artifact_paths[self.name.value] = artifact_path
        context.input_hashes[self.name.value] = artifact_hash

        return StageResult(
            stage=self.name,
            status=StageStatus.APPROVED,
            success=True,
            artifact_type="publication_gate",
            artifact_path=artifact_path,
            artifact_hash=artifact_hash
        )
