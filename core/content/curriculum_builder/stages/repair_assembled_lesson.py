import json
from typing import Dict, List, Any, Optional
from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage

@register_stage(StageName.REPAIR_ASSEMBLED_LESSON)
class RepairAssembledLessonStage:
    name = StageName.REPAIR_ASSEMBLED_LESSON

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        issues = context.validation_results.get("lesson_issues", [])
        if not issues:
             return StageResult(self.name, StageStatus.SKIPPED, True, safe_message="No issues to repair.")

        # Analyze issues: can we do surgical section repair?
        # Requirement: "Prefer surgical section-level repair."
        
        sections_needing_repair = set()
        global_issues = []
        for issue in issues:
            if issue.get("target_section_id"):
                sections_needing_repair.add(issue["target_section_id"])
            else:
                global_issues.append(issue)

        if sections_needing_repair and not global_issues:
            # We can just remove the sections from accepted_sections and the router will
            # naturally go back to GENERATE_SECTION -> REVIEW_SECTION -> REPAIR_SECTION
            # Wait, the router logic I wrote earlier:
            # if planned_sections - completed_sections: return StageName.GENERATE_SECTION
            
            for sid in sections_needing_repair:
                if sid in context.accepted_sections:
                    # Move issues to section_review_results so REPAIR_SECTION can use them
                    context.section_review_results[sid] = [i for i in issues if i.get("target_section_id") == sid]
                    del context.accepted_sections[sid]
            
            return StageResult(
                stage=self.name,
                status=StageStatus.REPAIR_REQUIRED,
                success=True,
                safe_message=f"Surgical repair triggered for sections: {list(sections_needing_repair)}"
            )

        # If there are global issues, we might need a global repair
        # Requirement: "Do not rewrite the full lesson unless the issue is genuinely global."
        
        prompt = (
            f"You are a master curriculum editor. Repair the following ASSEMBLED lesson to resolve GLOBAL issues.\n\n"
            f"=== ASSEMBLED LESSON ===\n{context.assembled_lesson['full_content'][:20000]}\n\n"
            f"=== GLOBAL ISSUES ===\n{json.dumps(global_issues, indent=2)}\n\n"
            f"=== INSTRUCTIONS ===\n"
            f"Resolve the global issues. Try to minimize changes to accepted sections.\n"
            f"Return the full repaired content."
        )

        schema = {
            "type": "object",
            "properties": {
                "full_content": {"type": "string"}
            },
            "required": ["full_content"]
        }

        if context.course_config.dry_run:
            context.assembled_lesson["full_content"] += " (Dry-run globally repaired)"
            return StageResult(
                stage=self.name,
                status=StageStatus.GENERATED,
                success=True,
                artifact_type="repaired_assembled_lesson",
                metrics={"dry_run": True}
            )

        try:
            from ..provider import resolve_role_provider_and_model
            role_provider, role_model = resolve_role_provider_and_model(context, dependencies, "lesson_repair")
            
            response = role_provider.generate(
                model=role_model,
                prompt=prompt,
                timeout_seconds=300,
                response_mode=schema,
                metadata={"objective_id": context.objective_id}
            )
            
            if not response.success:
                 return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.GENERATION_FAILED, f"LLM failed: {response.error_category}")

            repaired_content = response.parsed_json.get("full_content")
            context.assembled_lesson["full_content"] = repaired_content
            context.lesson_artifact["full_content"] = repaired_content

            # Deduplicate issue codes
            seen_codes = set()
            deduped_issue_codes = []
            for i in global_issues:
                code = i.get("code")
                if code and code not in seen_codes:
                    deduped_issue_codes.append(code)
                    seen_codes.add(code)

            artifact_content = {
                "provenance": {
                    "objective_id": context.objective_id,
                    "role": "lesson_repair",
                    "provider": role_provider.__class__.__name__,
                    "model": role_model,
                    "attempt": context.attempt_counts.get(self.name.value, 1),
                    "status": StageStatus.GENERATED.value,
                    "input_hash": context.input_hashes.get(self.name.value, ""),
                    "issue_codes": deduped_issue_codes
                },
                "data": {"full_content": repaired_content}
            }

            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="repaired_assembled_lesson.json",
                content=artifact_content,
                approved_output_protection=context.course_config.approved_output_protection
            )
            
            context.artifact_paths[self.name.value] = artifact_path
            context.input_hashes[self.name.value] = artifact_hash
            
            return StageResult(
                stage=self.name,
                status=StageStatus.GENERATED,
                success=True,
                artifact_type="repaired_assembled_lesson",
                artifact_path=artifact_path,
                artifact_hash=artifact_hash
            )

        except Exception as e:
            return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.INTERNAL_ERROR, str(e))
