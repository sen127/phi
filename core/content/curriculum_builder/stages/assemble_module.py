from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage

@register_stage(StageName.ASSEMBLE_MODULE)
class AssembleModuleStage:
    name = StageName.ASSEMBLE_MODULE

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        lesson = context.lesson_artifact
        val_results = context.validation_results
        
        if not lesson:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INVALID_INPUT,
                safe_message="Lesson artifact missing from context during assembly."
            )
            
        if not val_results or "accepted_questions" not in val_results:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INVALID_INPUT,
                safe_message="Validation results or accepted questions missing during assembly."
            )

        accepted_qs = val_results["accepted_questions"]
        expected_count = context.course_config.questions_per_objective

        if len(accepted_qs) != expected_count:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.VALIDATION_FAILED,
                safe_message=f"Assembly failed: accepted question count ({len(accepted_qs)}) does not match target count ({expected_count})."
            )

        # Assemble the learner-facing package (no internal provenance)
        objective_id = context.objective_id or "unknown_objective"
        objective_statement = context.curriculum_node.get("statement", "") if context.curriculum_node else ""
        
        assembled_module = {
            "learning_module_id": context.module_id,
            "title": context.curriculum_node.get("learning_module_title", context.module_id) if context.curriculum_node else context.module_id,
            "learning_objectives": [
                {
                    "learning_objective_id": objective_id,
                    "statement": objective_statement,
                    "concepts": lesson.get("concepts", []),
                    "activities": lesson.get("activities", [])
                }
            ],
            "questions": [
                {
                    "question_id": q.get("question_id"),
                    "question_text": q.get("question_text"),
                    "options": q.get("options"),
                    "correct_answer": q.get("correct_answer"),
                    "explanation": q.get("explanation"),
                    "learning_objective_id": objective_id,
                    "question_type": q.get("question_type", "conceptual"),
                    "evidence_traceability": q.get("evidence_traceability", {}),
                    "generation_metadata": q.get("generation_metadata", {})
                }
                for q in accepted_qs
            ]
        }

        # Keep internal provenance separate
        provenance_data = {
            "learning_module_id": context.module_id,
            "objective_id": objective_id,
            "run_id": context.course_config.run_id,
            "lesson_model": context.course_config.lesson_model,
            "question_model": context.course_config.question_model,
            "provider": context.course_config.provider_config.get("provider", "ollama_local"),
            "evidence_metadata": context.evidence_metadata,
            "validation_errors": val_results.get("errors", []),
            "questions": assembled_module["questions"]
        }

        context.provenance_metadata = provenance_data

        # Write artifacts
        try:
            # Main draft
            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="assemble_module.json",
                content=assembled_module,
                approved_output_protection=context.course_config.approved_output_protection
            )
            # Provenance metadata
            prov_path, prov_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="provenance_metadata.json",
                content=provenance_data,
                approved_output_protection=context.course_config.approved_output_protection
            )
        except Exception as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INTERNAL_ERROR,
                safe_message=f"Failed to write assembled artifacts: {str(e)}"
            )

        context.artifact_paths[self.name.value] = artifact_path
        context.input_hashes[self.name.value] = artifact_hash
        context.artifact_paths["provenance_metadata"] = prov_path

        return StageResult(
            stage=self.name,
            status=StageStatus.GENERATED,
            success=True,
            artifact_type="assembled_module",
            artifact_path=artifact_path,
            artifact_hash=artifact_hash
        )
