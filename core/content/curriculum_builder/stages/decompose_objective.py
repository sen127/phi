import json
from typing import Dict, List, Any, Optional
from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage

@register_stage(StageName.DECOMPOSE_OBJECTIVE)
class DecomposeObjectiveStage:
    name = StageName.DECOMPOSE_OBJECTIVE

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        blueprint = context.blueprint
        if not blueprint:
            return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.INVALID_INPUT, "Missing blueprint.")

        objective_text = blueprint.objective_text

        prompt = (
            f"You are a pedagogical analyst. Decompose the following learning objective into explicit, typed instructional demands.\n\n"
            f"OBJECTIVE: {objective_text}\n\n"
            f"=== INSTRUCTIONS ===\n"
            f"Identify only what is explicitly required by the objective statement. Do NOT infer unsupported demands.\n"
            f"Categorize demands into: describe, compare, interpret, calculate, apply.\n"
            f"Also specify required output behaviors (e.g., 'must provide a definition', 'must show a formula')."
        )

        schema = {
            "type": "object",
            "properties": {
                "describe_demands": {"type": "array", "items": {"type": "string"}},
                "compare_demands": {"type": "array", "items": {"type": "string"}},
                "interpret_demands": {"type": "array", "items": {"type": "string"}},
                "calculate_demands": {"type": "array", "items": {"type": "string"}},
                "apply_demands": {"type": "array", "items": {"type": "string"}},
                "required_output_behaviors": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["required_output_behaviors"]
        }

        if context.course_config.dry_run:
            demands = {
                "describe_demands": ["Dry-run placeholder demand"],
                "required_output_behaviors": ["Dry-run behavior"]
            }
            context.objective_demands_artifact = demands
            return StageResult(
                stage=self.name,
                status=StageStatus.GENERATED,
                success=True,
                artifact_type="objective_demands",
                metrics={"dry_run": True}
            )

        try:
            from ..provider import resolve_role_provider_and_model
            role_provider, role_model = resolve_role_provider_and_model(context, dependencies, "objective_decomposer")
            
            response = role_provider.generate(
                model=role_model,
                prompt=prompt,
                timeout_seconds=300,
                response_mode=schema,
                metadata={"objective_id": context.objective_id}
            )
            
            if not response.success:
                 return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.GENERATION_FAILED, f"LLM failed: {response.error_category}")

            demands = response.parsed_json or {}
            context.objective_demands_artifact = demands
            
            artifact_content = {
                "provenance": {
                    "objective_id": context.objective_id,
                    "role": "objective_decomposer",
                    "provider": role_provider.__class__.__name__,
                    "model": role_model,
                    "attempt": context.attempt_counts.get(self.name.value, 1),
                    "status": StageStatus.GENERATED.value,
                    "input_hash": context.input_hashes.get(self.name.value, ""),
                },
                "data": demands
            }

            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="objective_demands.json",
                content=artifact_content,
                approved_output_protection=context.course_config.approved_output_protection
            )
            
            context.artifact_paths[self.name.value] = artifact_path
            context.input_hashes[self.name.value] = artifact_hash
            
            return StageResult(
                stage=self.name,
                status=StageStatus.GENERATED,
                success=True,
                artifact_type="objective_demands",
                artifact_path=artifact_path,
                artifact_hash=artifact_hash
            )

        except Exception as e:
            return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.INTERNAL_ERROR, str(e))
