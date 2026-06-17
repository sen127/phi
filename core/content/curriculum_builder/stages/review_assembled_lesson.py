import json
from typing import Dict, List, Any, Optional
from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage

@register_stage(StageName.REVIEW_ASSEMBLED_LESSON)
class ReviewAssembledLessonStage:
    name = StageName.REVIEW_ASSEMBLED_LESSON

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        assembled_lesson = context.assembled_lesson
        if not assembled_lesson:
             return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.INVALID_INPUT, "Missing assembled lesson.")

        blueprint = context.blueprint
        demands = context.objective_demands_artifact

        prompt = (
            f"You are a master curriculum reviewer. Review the following ASSEMBLED lesson for global consistency and objective coverage.\n\n"
            f"=== ASSEMBLED LESSON ===\n{assembled_lesson['full_content'][:20000]}\n\n"
            f"=== OBJECTIVE DEMANDS ===\n{json.dumps(demands, indent=2)}\n\n"
            f"=== INSTRUCTIONS ===\n"
            f"Check for:\n"
            f"1. Cross-section consistency and terminology usage.\n"
            f"2. Logical ordering and missing transitions.\n"
            f"3. Full coverage of all objective demands.\n"
            f"4. Duplication or overall pedagogy issues.\n"
            f"Return a list of issue objects with 'code' and 'message'."
        )

        schema = {
            "type": "object",
            "properties": {
                "issues": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "code": {"type": "string"},
                            "message": {"type": "string"},
                            "is_global": {"type": "boolean"},
                            "target_section_id": {"type": "string", "description": "Optional section ID for surgical repair"}
                        },
                        "required": ["code", "message", "is_global"]
                    }
                }
            },
            "required": ["issues"]
        }

        if context.course_config.dry_run:
            context.validation_results = {"lesson_issues": []}
            return StageResult(
                stage=self.name,
                status=StageStatus.APPROVED,
                success=True,
                artifact_type="final_lesson",
                metrics={"dry_run": True}
            )

        try:
            from ..provider import resolve_role_provider_and_model
            role_provider, role_model = resolve_role_provider_and_model(context, dependencies, "lesson_critic")
            
            response = role_provider.generate(
                model=role_model,
                prompt=prompt,
                timeout_seconds=300,
                response_mode=schema,
                metadata={"objective_id": context.objective_id}
            )
            
            if not response.success:
                 return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.GENERATION_FAILED, f"LLM failed: {response.error_category}")

            issues = response.parsed_json.get("issues", [])
            context.validation_results = {"lesson_issues": issues}
            
            status = StageStatus.APPROVED if not issues else StageStatus.REPAIR_REQUIRED
            
            # Deduplicate issue codes in provenance while preserving order
            seen_codes = set()
            deduped_issue_codes = []
            for i in issues:
                code = i.get("code")
                if code and code not in seen_codes:
                    deduped_issue_codes.append(code)
                    seen_codes.add(code)

            artifact_content = {
                "provenance": {
                    "objective_id": context.objective_id,
                    "role": "lesson_critic",
                    "provider": role_provider.__class__.__name__,
                    "model": role_model,
                    "attempt": context.attempt_counts.get(self.name.value, 1),
                    "status": status.value,
                    "input_hash": context.input_hashes.get(self.name.value, ""),
                    "issue_codes": deduped_issue_codes
                },
                "data": {"issues": issues}
            }

            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="assembled_lesson_review.json",
                content=artifact_content,
                approved_output_protection=context.course_config.approved_output_protection
            )

            if not issues:
                return StageResult(self.name, StageStatus.APPROVED, True, artifact_type="final_lesson", artifact_path=artifact_path, artifact_hash=artifact_hash)
            else:
                return StageResult(self.name, StageStatus.REPAIR_REQUIRED, False, requires_repair=True, failure_category=FailureCategory.VALIDATION_FAILED, safe_message=f"Assembled lesson failed review with {len(issues)} issues.", artifact_path=artifact_path, artifact_hash=artifact_hash)

        except Exception as e:
            return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.INTERNAL_ERROR, str(e))
