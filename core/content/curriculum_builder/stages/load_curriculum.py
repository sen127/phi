import os
import json
from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage

@register_stage(StageName.LOAD_CURRICULUM)
class LoadCurriculumStage:
    name = StageName.LOAD_CURRICULUM

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        curriculum_path = context.course_config.curriculum_path
        
        if not os.path.exists(curriculum_path):
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.MISSING_CURRICULUM,
                safe_message=f"Curriculum outline file not found at: {curriculum_path}"
            )

        if curriculum_path in dependencies.curriculum_cache:
            outline = dependencies.curriculum_cache[curriculum_path]
        else:
            try:
                with open(curriculum_path, "r", encoding="utf-8") as f:
                    outline = json.load(f)
                dependencies.curriculum_cache[curriculum_path] = outline
            except Exception as e:
                return StageResult(
                    stage=self.name,
                    status=StageStatus.FAILED,
                    success=False,
                    failure_category=FailureCategory.INVALID_CURRICULUM,
                    safe_message=f"Error reading curriculum file: {str(e)}"
                )

        # Locate requested subject, module, and objective
        target_subject = None
        target_lm = None
        target_obj = None

        # Helper to find items
        for subject in outline.get("subjects", []):
            if context.subject_id and subject.get("subject_id") != context.subject_id:
                continue
            for topic in subject.get("topics", []):
                for lm in topic.get("learning_modules", []):
                    if context.module_id and lm.get("learning_module_id") != context.module_id:
                        continue
                    # Match objectives
                    for obj in lm.get("learning_objectives", []):
                        if context.objective_id and obj.get("learning_objective_id") != context.objective_id:
                            continue
                        # Found matching objective node
                        target_subject = subject
                        target_lm = lm
                        target_obj = obj
                        break
                    if target_obj:
                        break
                if target_obj:
                    break
            if target_obj:
                break

        # Check if found
        if not target_obj:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INVALID_INPUT,
                safe_message=f"Could not locate matching subject_id={context.subject_id}, module_id={context.module_id}, objective_id={context.objective_id} in outline."
            )

        # Prepare node data
        node_data = {
            "subject_id": target_subject.get("subject_id"),
            "subject_title": target_subject.get("title"),
            "learning_module_id": target_lm.get("learning_module_id"),
            "learning_module_title": target_lm.get("title"),
            "learning_objective_id": target_obj.get("learning_objective_id"),
            "statement": target_obj.get("statement")
        }

        # Save to context
        context.curriculum_node = node_data

        # Write stage artifact
        try:
            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="load_curriculum.json",
                content=node_data,
                approved_output_protection=context.course_config.approved_output_protection
            )
        except Exception as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INTERNAL_ERROR,
                safe_message=f"Failed to write load_curriculum artifact: {str(e)}"
            )

        context.artifact_paths[self.name.value] = artifact_path
        context.input_hashes[self.name.value] = artifact_hash

        return StageResult(
            stage=self.name,
            status=StageStatus.GENERATED,
            success=True,
            artifact_type="curriculum",
            artifact_path=artifact_path,
            artifact_hash=artifact_hash
        )
