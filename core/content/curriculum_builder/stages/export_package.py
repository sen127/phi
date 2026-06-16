import os
import json
from typing import Dict, Any

from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage

def sanitize_learner_package(data: Dict[str, Any]) -> Dict[str, Any]:
    sanitized_objectives = []
    for lo in data.get("learning_objectives", []):
        sanitized_concepts = []
        for c in lo.get("concepts", []):
            sanitized_concepts.append({
                "concept_id": c.get("concept_id"),
                "title": c.get("title"),
                "description": c.get("description")
            })
            
        sanitized_activities = []
        for act in lo.get("activities", []):
            sanitized_activities.append({
                "activity_type": act.get("activity_type"),
                "title": act.get("title"),
                "content": act.get("content")
            })
            
        sanitized_objectives.append({
            "learning_objective_id": lo.get("learning_objective_id"),
            "statement": lo.get("statement"),
            "concepts": sanitized_concepts,
            "activities": sanitized_activities
        })
        
    sanitized_questions = []
    for q in data.get("questions", []):
        sanitized_questions.append({
            "question_id": q.get("question_id"),
            "question_text": q.get("question_text"),
            "options": q.get("options"),
            "correct_answer": q.get("correct_answer"),
            "explanation": q.get("explanation"),
            "learning_objective_id": q.get("learning_objective_id")
        })
        
    return {
        "learning_module_id": data.get("learning_module_id"),
        "title": data.get("title"),
        "learning_objectives": sanitized_objectives,
        "questions": sanitized_questions
    }

@register_stage(StageName.EXPORT_PACKAGE)
class ExportPackageStage:
    name = StageName.EXPORT_PACKAGE

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        if not context.course_config.write and not context.course_config.dry_run:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INVALID_INPUT,
                safe_message="Export package stage can only run when --write or --dry-run is enabled."
            )

        assemble_path = context.artifact_paths.get(StageName.ASSEMBLE_MODULE.value)
        prov_path = context.artifact_paths.get("provenance_metadata")

        if not assemble_path or not prov_path:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INVALID_INPUT,
                safe_message="Assembled module or provenance metadata missing from context."
            )

        try:
            # Read compiled data
            assembled_content, assemble_hash = dependencies.artifact_store.read_artifact(assemble_path)
            provenance_content, prov_hash = dependencies.artifact_store.read_artifact(prov_path)
        except Exception as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INTERNAL_ERROR,
                safe_message=f"Failed to read assembled artifacts: {str(e)}"
            )

        # Pre-calculate paths and check overwrite protection
        learner_path = dependencies.artifact_store.get_artifact_path(
            run_id=context.course_config.run_id,
            course_id=context.course_config.course_id,
            module_id=context.module_id,
            objective_id=context.objective_id,
            filename="learner_package.json",
            category="published"
        )
        internal_path = dependencies.artifact_store.get_artifact_path(
            run_id=context.course_config.run_id,
            course_id=context.course_config.course_id,
            module_id=context.module_id,
            objective_id=context.objective_id,
            filename="internal_provenance.json",
            category="published"
        )

        if context.course_config.approved_output_protection:
            import hashlib
            for path, content in [(learner_path, assembled_content), (internal_path, provenance_content)]:
                if os.path.exists(path):
                    # Compute expected hash
                    new_bytes = json.dumps(content, indent=2, sort_keys=True).encode('utf-8')
                    new_hash = hashlib.sha256(new_bytes).hexdigest()
                    try:
                        with open(path, "rb") as f:
                            existing_bytes = f.read()
                        existing_hash = hashlib.sha256(existing_bytes).hexdigest()
                        if existing_hash != new_hash:
                            return StageResult(
                                stage=self.name,
                                status=StageStatus.FAILED,
                                success=False,
                                failure_category=FailureCategory.OUTPUT_CONFLICT,
                                safe_message=f"Overwrite protected: Stated output already exists with different content at {path}"
                            )
                    except Exception as e:
                        return StageResult(
                            stage=self.name,
                            status=StageStatus.FAILED,
                            success=False,
                            failure_category=FailureCategory.OUTPUT_CONFLICT,
                            safe_message=f"Overwrite protected: Stated output already exists at {path} and read failed: {str(e)}"
                        )

        # If it is a dry-run, we perform validation and write a dummy receipt
        if context.course_config.dry_run:
            # Generate deterministic dry-run hashes for metrics/traceability
            import hashlib
            dummy_content = {"dry_run": True, "status": "APPROVED_VAL_ONLY"}
            dummy_hash = hashlib.sha256(json.dumps(dummy_content, sort_keys=True).encode('utf-8')).hexdigest()
            
            try:
                # Write a dry-run receipt to disk so it can be resumed
                artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                    run_id=context.course_config.run_id,
                    course_id=context.course_config.course_id,
                    module_id=context.module_id,
                    objective_id=context.objective_id,
                    filename="dry_run_receipt.json",
                    content=dummy_content,
                    category="dry_run"
                )
                context.artifact_paths[self.name.value] = artifact_path
                context.input_hashes[self.name.value] = artifact_hash
            except Exception as e:
                return StageResult(
                    stage=self.name,
                    status=StageStatus.FAILED,
                    success=False,
                    failure_category=FailureCategory.INTERNAL_ERROR,
                    safe_message=f"Failed to write dry-run receipt: {str(e)}"
                )
                
            return StageResult(
                stage=self.name,
                status=StageStatus.PUBLISHED,
                success=True,
                artifact_type="published_package",
                artifact_path=artifact_path,
                artifact_hash=artifact_hash,
                metrics={"dry_run": True}
            )

        # Write final outputs to published category
        try:
            sanitized_learner_content = sanitize_learner_package(assembled_content)
            learner_path, learner_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="learner_package.json",
                content=sanitized_learner_content,
                category="published",
                approved_output_protection=context.course_config.approved_output_protection
            )

            internal_path, internal_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="internal_provenance.json",
                content=provenance_content,
                category="published",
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
                safe_message=f"Failed to write published package files: {str(e)}"
            )

        # Verify files exist and hashes match
        try:
            _, verified_learner_hash = dependencies.artifact_store.read_artifact(learner_path)
            _, verified_internal_hash = dependencies.artifact_store.read_artifact(internal_path)
            
            if verified_learner_hash != learner_hash or verified_internal_hash != internal_hash:
                return StageResult(
                    stage=self.name,
                    status=StageStatus.FAILED,
                    success=False,
                    failure_category=FailureCategory.INTERNAL_ERROR,
                    safe_message="Post-write hash verification failed."
                )
        except Exception as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INTERNAL_ERROR,
                safe_message=f"Post-write verification read failed: {str(e)}"
            )

        context.artifact_paths[self.name.value] = learner_path
        context.input_hashes[self.name.value] = learner_hash

        return StageResult(
            stage=self.name,
            status=StageStatus.PUBLISHED,
            success=True,
            artifact_type="published_package",
            artifact_path=learner_path,
            artifact_hash=learner_hash
        )
