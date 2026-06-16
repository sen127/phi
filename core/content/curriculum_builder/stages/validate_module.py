import os
import json
import re
from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage

@register_stage(StageName.VALIDATE_MODULE)
class ValidateModuleStage:
    name = StageName.VALIDATE_MODULE

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        assembled_path = context.artifact_paths.get(StageName.ASSEMBLE_MODULE.value)
        if not assembled_path:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INVALID_INPUT,
                safe_message="Assembled module artifact path not found in context."
            )

        try:
            with open(assembled_path, "r", encoding="utf-8") as f:
                module = json.load(f)
        except Exception as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INVALID_JSON,
                safe_message=f"Failed to read assembled module JSON: {str(e)}"
            )

        errors = []

        # 1. Verify all objectives represented
        expected_obj = context.objective_id
        found_objectives = [obj.get("learning_objective_id") for obj in module.get("learning_objectives", [])]
        if expected_obj and expected_obj not in found_objectives:
            errors.append(f"Expected learning objective {expected_obj} is missing from assembled module.")

        # 2. Verify target question count met
        expected_count = context.course_config.questions_per_objective
        questions = module.get("questions", [])
        if len(questions) != expected_count:
            errors.append(f"Assembled module question count ({len(questions)}) does not match target ({expected_count}).")

        # 3. Retrieve raw evidence texts for leakage check
        source_texts = []
        mappings = context.evidence_metadata or []
        chunk_ids = []
        for m in mappings:
            chunk_ids.extend(m.get("evidence_chunk_ids", []))
            
        from .generate_lesson import resolve_db_path
        db_path = resolve_db_path(context)
        if chunk_ids and os.path.exists(db_path):
            try:
                import duckdb
                conn = duckdb.connect(db_path, read_only=True)
                placeholders = ",".join("?" for _ in chunk_ids)
                sql = f"SELECT text FROM chunks WHERE chunk_id IN ({placeholders})"
                rows = conn.execute(sql, chunk_ids).fetchall()
                conn.close()
                source_texts = [r[0] for r in rows]
            except Exception:
                pass

        # 4. Leakage scans
        forbidden_patterns = [
            r'/Users/',
            r'phi:latest',
            r'ollama',
            r'http://localhost',
            r'Generate structured tutor',
            r'Return ONLY a valid JSON'
        ]
        compiled_patterns = [re.compile(p, re.IGNORECASE) for p in forbidden_patterns]

        def scan_val(val: any, path_str: str = ""):
            if isinstance(val, str):
                for p in compiled_patterns:
                    if p.search(val):
                        errors.append(f"Forbidden content leaked in '{path_str}': matches pattern '{p.pattern}'")
                for st in source_texts:
                    if len(st) > 50 and st in val:
                        errors.append(f"Raw evidence leaked in '{path_str}': contains verbatim source chunk.")
            elif isinstance(val, dict):
                for k, v in val.items():
                    scan_val(v, f"{path_str}.{k}" if path_str else k)
            elif isinstance(val, list):
                for idx, item in enumerate(val):
                    scan_val(item, f"{path_str}[{idx}]")

        scan_val(module)

        # 5. Core QC validation checks (Part 5)
        
        # Check lesson review/repair status
        lesson_issues = []
        is_mock = context.course_config.provider_config.get("provider") == "mock"
        
        if context.lesson_artifact and dependencies.domain_profile:
            lesson_issues = dependencies.domain_profile.validate_lesson(context.lesson_artifact, context)
            
        blocking_lesson_issues = [iss for iss in lesson_issues if iss.severity.value == "ERROR"]
        if blocking_lesson_issues:
            errors.append(f"Lesson has unresolved blocking issues: {[iss.code for iss in blocking_lesson_issues]}")

        lesson_review_passed = context.validation_results.get("lesson_review_passed", False) if context.validation_results else False
        if (not lesson_review_passed or blocking_lesson_issues) and not (is_mock or context.course_config.dry_run):
            errors.append("Lesson review is unresolved or failed validation/repair.")

        # Check all accepted questions for blocking issues
        for q in questions:
            if dependencies.domain_profile:
                q_issues = dependencies.domain_profile.validate_question(q, context)
                blocking_q = [iss for iss in q_issues if iss.severity.value == "ERROR"]
                if blocking_q:
                    errors.append(f"Question '{q.get('question_id')}' has unresolved blocking issues: {[iss.code for iss in blocking_q]}")

        # Check evidence traceability (Part 5 continued)
        if not (is_mock or context.course_config.dry_run):
            lesson_metadata = context.lesson_artifact.get("metadata") or context.lesson_artifact.get("evidence_traceability") or {} if context.lesson_artifact else {}
            if not lesson_metadata.get("evidence_chunk_ids") or not lesson_metadata.get("evidence_source_ids"):
                errors.append("Lesson is missing evidence traceability chunk/source IDs.")

            # Check evidence traceability in Questions
            for idx, q in enumerate(questions):
                q_trace = q.get("evidence_traceability", {})
                if not q_trace.get("evidence_chunk_ids") or not q_trace.get("evidence_source_ids"):
                    errors.append(f"Question '{q.get('question_id')}' is missing evidence traceability chunk/source IDs.")
                if not q_trace.get("claim_to_evidence_mappings"):
                    errors.append(f"Question '{q.get('question_id')}' is missing claim-to-evidence mappings.")

        # Check question IDs are valid and deterministic (Always active)
        for idx, q in enumerate(questions):
            q_id = q.get("question_id", "")
            if not q_id or q_id == "q_unknown":
                errors.append(f"Question index {idx} has invalid question_id: '{q_id}'")
            elif context.objective_id and context.objective_id not in q_id:
                errors.append(f"Question index {idx} has question_id '{q_id}' that does not map to objective '{context.objective_id}'")

        # Check answer mappings are consistent and correct (Always active)
        for idx, q in enumerate(questions):
            ca = q.get("correct_answer")
            opts = q.get("options", [])
            ca_str = str(ca).strip().upper()
            mapping = {"A": 1, "B": 2, "C": 3, "1": 1, "2": 2, "3": 3}
            if ca_str not in mapping:
                errors.append(f"Question '{q.get('question_id')}' has invalid correct_answer: '{ca}'")
            else:
                ca_val = mapping[ca_str]
                if ca_val < 1 or ca_val > len(opts):
                    errors.append(f"Question '{q.get('question_id')}' correct_answer {ca} is out of options range.")

        # 6. Check if all validations passed
        success = len(errors) == 0
        status = StageStatus.VALIDATED if success else StageStatus.FAILED
        failure_category = None
        safe_message = "Module successfully validated."

        if not success:
            status = StageStatus.FAILED
            failure_category = FailureCategory.VALIDATION_FAILED
            safe_message = f"Module validation failed with {len(errors)} errors: {', '.join(errors[:3])}"

        validation_report = {
            "valid": success,
            "errors": errors,
            "reason_summary": "; ".join(errors) if errors else "Module is valid.",
            "checked_objective_count": len(found_objectives),
            "checked_question_count": len(questions)
        }

        try:
            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="validate_module.json",
                content=validation_report,
                approved_output_protection=context.course_config.approved_output_protection
            )
        except Exception as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INTERNAL_ERROR,
                safe_message=f"Failed to write validate_module artifact: {str(e)}"
            )

        context.artifact_paths[self.name.value] = artifact_path
        context.input_hashes[self.name.value] = artifact_hash

        return StageResult(
            stage=self.name,
            status=status,
            success=success,
            failure_category=failure_category,
            safe_message=safe_message,
            artifact_type="module_validation",
            artifact_path=artifact_path,
            artifact_hash=artifact_hash
        )
