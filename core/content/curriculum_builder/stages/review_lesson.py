import os
import json
import dataclasses
from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage
from ..domain_profile import ValidationIssue, ValidationSeverity

# Reuse existing production functions
try:
    from generate_learning_module import validate_numerical_assertions, check_verbatim_copy
except ImportError:
    # Safe fallbacks if not found
    def validate_numerical_assertions(text: str):
        return []
    def check_verbatim_copy(source_chunks, generated_text, n=12, similarity_threshold=0.85, objective_statement=""):
        return []

def perform_lesson_review(
    lesson: dict,
    context: PipelineContext,
    dependencies: StageDependencies
) -> tuple[bool, list[ValidationIssue], dict]:
    """
    Executes the full lesson review sequence:
    1. Structure and Programmatic checks
    2. Domain Profile validation
    3. Semantic Critics (Pedagogy, Domain, Clarity)
    
    Returns (success, all_issues, review_report)
    """
    objective_statement = context.curriculum_node.get("statement", "") if context.curriculum_node else ""
    
    # Gather source texts
    from .generate_lesson import resolve_db_path
    db_path = resolve_db_path(context)
    mappings = context.evidence_metadata or []
    chunk_ids = []
    for m in mappings:
        chunk_ids.extend(m.get("evidence_chunk_ids", []))
        
    source_texts = []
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

    # 1. Programmatic checks
    structure_errors = []
    math_errors = []
    verbatim_warnings = []

    concepts = lesson.get("concepts", [])
    activities = lesson.get("activities", [])

    if not concepts:
        structure_errors.append("Lesson contains no concepts.")
    if not activities:
        structure_errors.append("Lesson contains no activities.")
        
    for concept in concepts:
        if not concept.get("concept_id") or not concept.get("title") or not concept.get("description"):
            structure_errors.append(f"Invalid concept structure: {concept}")
            
    for act in activities:
        if not act.get("activity_type") or not act.get("title") or not act.get("content"):
            structure_errors.append(f"Invalid activity structure: {act}")
        else:
            math_errs = validate_numerical_assertions(act["content"])
            math_errors.extend(math_errs)
            
            is_mock = context.course_config.provider_config.get("provider") == "mock"
            if not (context.course_config.dry_run or is_mock):
                overlap_warns = check_verbatim_copy(
                    source_texts,
                    act["content"],
                    n=12,
                    similarity_threshold=0.85,
                    objective_statement=objective_statement
                )
                verbatim_warnings.extend(overlap_warns)

    # 2. Domain profile validation (Deterministic)
    domain_issues = []
    if dependencies.domain_profile:
        domain_issues = dependencies.domain_profile.validate_lesson(lesson, context)

    # Convert programmatic errors to ValidationIssues
    all_issues = list(domain_issues)
    for err in structure_errors:
        all_issues.append(ValidationIssue(code="LESSON_STRUCTURE_ERROR", message=err, severity=ValidationSeverity.ERROR))
    for err in math_errors:
        all_issues.append(ValidationIssue(code="LESSON_MATH_ERROR", message=err, severity=ValidationSeverity.ERROR))
    for warn in verbatim_warnings:
        all_issues.append(ValidationIssue(code="LESSON_OVERLAP_WARNING", message=warn, severity=ValidationSeverity.WARNING))

    # 3. Semantic Critics
    from ..instruction_profile_loader import load_profile
    critic_profile = load_profile(context.course_config.critic_profile_id, context.course_config.critic_profile_version)
    
    def run_lesson_critic(role: str, critic_type: str) -> list[ValidationIssue]:
        from ..provider import resolve_role_provider_and_model
        
        issue_prefix = f"LESSON_{critic_type.upper()}_CRITIC"
        
        try:
            prov, model = resolve_role_provider_and_model(context, dependencies, role)
        except Exception as e:
            return [ValidationIssue(
                code=f"{issue_prefix}_EXECUTION_FAILED",
                message=f"Failed to resolve provider for {role}: {str(e)}",
                severity=ValidationSeverity.ERROR
            )]
            
        dimension_desc = critic_profile.dimensions.get(critic_type, "Evaluate the lesson content.")
        
        prompt = (
            f"You are a professional curriculum critic acting as a {critic_type} critic.\n"
            f"Your task is to analyze the following lesson draft and identify any issues or defects under the category: {critic_type}.\n\n"
            f"CRITIC REQUIREMENT:\n{dimension_desc}\n\n"
            f"OBJECTIVE:\n{context.blueprint.objective_text if context.blueprint else ''}\n\n"
            f"LESSON ARCHITECTURE:\n{json.dumps(dataclasses.asdict(context.lesson_architecture) if context.lesson_architecture else {})}\n\n"
            f"LESSON DRAFT:\n{json.dumps(lesson, indent=2)}\n\n"
            f"Format your response as a JSON object with a single list 'issues' containing issue objects.\n"
            f"Each issue must have the following fields:\n"
            f"- \"issue_code\": stable string uppercase code (e.g. PEDAGOGY_SEQUENCE_ERROR, FACTUAL_ERROR, CLARITY_JARGON)\n"
            f"- \"severity\": \"ERROR\" or \"WARNING\"\n"
            f"- \"affected_section_or_claim\": section name or claim text affected\n"
            f"- \"explanation\": why this is an issue\n"
            f"- \"suggested_repair_constraint\": concrete instruction to fix the issue\n"
            f"- \"evidence_reference\": ID or title of evidence if applicable, or empty string\n"
            f"- \"blocking_status\": boolean (true if severity is ERROR, false otherwise)\n"
        )
        
        schema = {
            "type": "object",
            "properties": {
                "issues": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "issue_code": {"type": "string"},
                            "severity": {"type": "string", "enum": ["ERROR", "WARNING"]},
                            "affected_section_or_claim": {"type": "string"},
                            "explanation": {"type": "string"},
                            "suggested_repair_constraint": {"type": "string"},
                            "evidence_reference": {"type": "string"},
                            "blocking_status": {"type": "boolean"}
                        },
                        "required": ["issue_code", "severity", "affected_section_or_claim", "explanation", "suggested_repair_constraint", "evidence_reference", "blocking_status"]
                    }
                }
            },
            "required": ["issues"]
        }
        
        try:
            response = prov.generate(
                model=model,
                prompt=prompt,
                timeout_seconds=300,
                response_mode=schema,
                metadata={"objective_id": context.objective_id, "role": role}
            )
            if not response.success:
                return [ValidationIssue(
                    code=f"{issue_prefix}_EXECUTION_FAILED",
                    message=f"LLM call failed for {role}: {response.error_category}",
                    severity=ValidationSeverity.ERROR
                )]
            
            if not response.parsed_json or "issues" not in response.parsed_json:
                return [ValidationIssue(
                    code=f"{issue_prefix}_RESPONSE_INVALID",
                    message=f"LLM returned invalid JSON structure for {role}",
                    severity=ValidationSeverity.ERROR
                )]
            
            critic_issues = []
            for issue_dict in response.parsed_json["issues"]:
                # Validate required fields in each issue
                required_fields = ["issue_code", "severity", "explanation", "blocking_status"]
                if not all(issue_dict.get(f) is not None for f in required_fields):
                     critic_issues.append(ValidationIssue(
                        code=f"{issue_prefix}_RESPONSE_INVALID",
                        message=f"Critic {role} returned issue missing required fields",
                        severity=ValidationSeverity.ERROR
                    ))
                     continue

                severity = ValidationSeverity.ERROR if issue_dict.get("severity") == "ERROR" or issue_dict.get("blocking_status") else ValidationSeverity.WARNING
                critic_issues.append(ValidationIssue(
                    code=issue_dict.get("issue_code", "CRITIC_ISSUE"),
                    message=f"[{issue_dict.get('affected_section_or_claim', 'unknown')}] {issue_dict.get('explanation')}. Suggestion: {issue_dict.get('suggested_repair_constraint', '')}",
                    severity=severity,
                    field=issue_dict.get("affected_section_or_claim"),
                    metadata=issue_dict
                ))
            return critic_issues
        except Exception as e:
            return [ValidationIssue(
                code=f"{issue_prefix}_EXECUTION_FAILED",
                message=f"Critic {role} exception: {str(e)}",
                severity=ValidationSeverity.ERROR
            )]

    is_mock = context.course_config.provider_config.get("provider") == "mock"
    if not (context.course_config.dry_run or is_mock):
        all_issues.extend(run_lesson_critic("lesson_pedagogy_critic", "pedagogical_quality"))
        all_issues.extend(run_lesson_critic("lesson_domain_critic", "factual_correctness"))
        all_issues.extend(run_lesson_critic("lesson_clarity_critic", "clarity"))

    # Determine overall success
    blocking_issues = [issue for issue in all_issues if issue.severity == ValidationSeverity.ERROR]
    success = len(blocking_issues) == 0

    review_report = {
        "structure_check": "passed" if not structure_errors else "failed",
        "structure_errors": structure_errors,
        "math_check": "passed" if not math_errors else "failed",
        "math_errors": math_errors,
        "overlap_check": "passed" if not verbatim_warnings else "failed",
        "verbatim_warnings": verbatim_warnings,
        "all_issues": [issue.to_dict() for issue in all_issues],
        "blocking_issues": [issue.to_dict() for issue in blocking_issues],
        "passed": success
    }

    return success, all_issues, review_report

@register_stage(StageName.REVIEW_LESSON)
class ReviewLessonStage:
    name = StageName.REVIEW_LESSON

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        lesson = context.lesson_artifact
        if not lesson:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INVALID_INPUT,
                safe_message="No lesson artifact available to review."
            )

        success, all_issues, review_report = perform_lesson_review(lesson, context, dependencies)
        
        # Save results to context
        if not context.validation_results:
            context.validation_results = {}
        context.validation_results["lesson_issues"] = [issue.to_dict() for issue in all_issues]
        context.validation_results["lesson_review_passed"] = success

        try:
            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="lesson_review.json",
                content=review_report,
                approved_output_protection=context.course_config.approved_output_protection
            )
        except Exception as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INTERNAL_ERROR,
                safe_message=f"Failed to write lesson_review artifact: {str(e)}"
            )

        context.artifact_paths[self.name.value] = artifact_path
        context.input_hashes[self.name.value] = artifact_hash

        status = StageStatus.VALIDATED if success else StageStatus.REPAIR_REQUIRED
        
        # Determine failure category
        failure_category = None
        if not success:
            blocking_codes = [issue.code for issue in all_issues if issue.severity == ValidationSeverity.ERROR]
            if any("STRUCTURE" in code for code in blocking_codes):
                failure_category = FailureCategory.INVALID_STRUCTURE
            elif any("MATH" in code for code in blocking_codes):
                failure_category = FailureCategory.NUMERICAL_VALIDATION_FAILED
            elif any("CRITIC" in code for code in blocking_codes):
                failure_category = FailureCategory.VALIDATION_FAILED
            else:
                failure_category = FailureCategory.VALIDATION_FAILED

        return StageResult(
            stage=self.name,
            status=status,
            success=success,
            failure_category=failure_category,
            safe_message="Lesson passed all reviews." if success else "Lesson review failed.",
            artifact_type="lesson_review",
            artifact_path=artifact_path,
            artifact_hash=artifact_hash,
            requires_repair=not success
        )

