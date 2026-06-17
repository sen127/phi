import json
from typing import Dict, List, Any, Optional
from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult, SectionPlan
from ..stage import StageDependencies
from ..registry import register_stage

@register_stage(StageName.BUILD_SECTION_PLAN)
class BuildSectionPlanStage:
    name = StageName.BUILD_SECTION_PLAN

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        blueprint = context.blueprint
        concept_packets = context.concept_packets
        demands = context.objective_demands_artifact
        
        if not blueprint or not concept_packets:
            return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.INVALID_INPUT, "Missing blueprint or concept packets.")

        prompt = (
            f"You are a curriculum architect. Design an ordered sequence of lesson sections based on the objective demands and concept packets.\n\n"
            f"OBJECTIVE DEMANDS:\n{json.dumps(demands, indent=2)}\n\n"
            f"AVAILABLE CONCEPTS:\n{json.dumps(list(concept_packets.keys()), indent=2)}\n\n"
            f"=== INSTRUCTIONS ===\n"
            f"1. Produce an ordered list of 3 to 7 sections. Do NOT exceed 7 sections.\n"
            f"2. Use sequential IDs: 'sec_01', 'sec_02', 'sec_03', etc.\n"
            f"3. Each section must have a clear purpose and assign specific concepts.\n"
            f"4. Do NOT include concepts absent from the AVAILABLE CONCEPTS list.\n"
            f"5. Ensure FULL coverage of all OBJECTIVE DEMANDS.\n"
            f"6. Do NOT create duplicate summary or review sections. One summary/recap section at most.\n"
            f"7. Ensure logical instructional flow."
        )

        schema = {
            "type": "object",
            "properties": {
                "sections": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "section_id": {"type": "string"},
                            "purpose": {"type": "string"},
                            "required_concepts": {"type": "array", "items": {"type": "string"}},
                            "evidence_packet_ids": {"type": "array", "items": {"type": "string"}},
                            "definitions_required": {"type": "array", "items": {"type": "string"}},
                            "intuition_goal": {"type": "string"},
                            "example_requirements": {"type": "array", "items": {"type": "string"}},
                            "comparison_requirements": {"type": "array", "items": {"type": "string"}},
                            "interpretation_requirements": {"type": "array", "items": {"type": "string"}},
                            "misconception_requirements": {"type": "array", "items": {"type": "string"}},
                            "expected_learner_outcome": {"type": "string"}
                        },
                        "required": ["section_id", "purpose", "required_concepts"]
                    }
                }
            },
            "required": ["sections"]
        }

        if context.course_config.dry_run:
            sections_data = [
                {
                    "section_id": "dry_run_sec_1",
                    "purpose": "Dry-run purpose",
                    "required_concepts": list(concept_packets.keys())
                }
            ]
            context.section_plan = [SectionPlan(**s) for s in sections_data]
            return StageResult(
                stage=self.name,
                status=StageStatus.GENERATED,
                success=True,
                artifact_type="section_plan",
                metrics={"dry_run": True}
            )

        try:
            from ..provider import resolve_role_provider_and_model
            role_provider, role_model = resolve_role_provider_and_model(context, dependencies, "lesson_planner")
            
            response = role_provider.generate(
                model=role_model,
                prompt=prompt,
                timeout_seconds=300,
                response_mode=schema,
                metadata={"objective_id": context.objective_id}
            )
            
            if not response.success:
                 return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.GENERATION_FAILED, f"LLM failed: {response.error_category}")

            sections_data = response.parsed_json.get("sections", [])
            section_plan = [SectionPlan(**s) for s in sections_data]
            context.section_plan = section_plan
            
            artifact_content = {
                "provenance": {
                    "objective_id": context.objective_id,
                    "role": "lesson_planner",
                    "provider": role_provider.__class__.__name__,
                    "model": role_model,
                    "attempt": context.attempt_counts.get(self.name.value, 1),
                    "status": StageStatus.GENERATED.value,
                    "input_hash": context.input_hashes.get(self.name.value, ""),
                },
                "data": sections_data
            }

            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="section_plan.json",
                content=artifact_content,
                approved_output_protection=context.course_config.approved_output_protection
            )
            
            context.artifact_paths[self.name.value] = artifact_path
            context.input_hashes[self.name.value] = artifact_hash
            
            return StageResult(
                stage=self.name,
                status=StageStatus.GENERATED,
                success=True,
                artifact_type="section_plan",
                artifact_path=artifact_path,
                artifact_hash=artifact_hash
            )

        except Exception as e:
            return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.INTERNAL_ERROR, str(e))
