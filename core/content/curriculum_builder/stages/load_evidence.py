import os
import json
from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage

@register_stage(StageName.LOAD_EVIDENCE)
class LoadEvidenceStage:
    name = StageName.LOAD_EVIDENCE

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        evidence_map_path = context.course_config.evidence_map_path
        
        if not os.path.exists(evidence_map_path):
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.MISSING_EVIDENCE,
                safe_message=f"Evidence map file not found at: {evidence_map_path}"
            )

        if evidence_map_path in dependencies.evidence_cache:
            all_mappings = dependencies.evidence_cache[evidence_map_path]
        else:
            all_mappings = []
            try:
                with open(evidence_map_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        rec = json.loads(line)
                        all_mappings.append(rec)
                dependencies.evidence_cache[evidence_map_path] = all_mappings
            except Exception as e:
                return StageResult(
                    stage=self.name,
                    status=StageStatus.FAILED,
                    success=False,
                    failure_category=FailureCategory.INTERNAL_ERROR,
                    safe_message=f"Error reading evidence map: {str(e)}"
                )

        mappings = []
        for rec in all_mappings:
            # Match target objective
            if rec.get("learning_objective_id") == context.objective_id:
                doc_ids = rec.get("evidence_document_ids") or rec.get("evidence_source_ids") or []
                clean_rec = {
                    "curriculum_version_id": rec.get("curriculum_version_id"),
                    "level_id": rec.get("level_id"),
                    "subject_id": rec.get("subject_id"),
                    "learning_module_id": rec.get("learning_module_id"),
                    "learning_objective_id": rec.get("learning_objective_id"),
                    "evidence_chunk_ids": rec.get("evidence_chunk_ids", []),
                    "evidence_document_ids": doc_ids,
                    "evidence_source_ids": doc_ids,
                    "retrieval_scores": rec.get("retrieval_scores", []),
                    "evidence_strength": rec.get("evidence_strength"),
                    "mapping_warnings": rec.get("mapping_warnings", [])
                }
                mappings.append(clean_rec)

        if not mappings:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.MISSING_EVIDENCE,
                safe_message=f"No evidence mapping found for objective: {context.objective_id}"
            )

        # Save to context
        context.evidence_metadata = mappings

        # Write artifact (without raw chunks)
        try:
            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="evidence_metadata.json",
                content={"mappings": mappings},
                approved_output_protection=context.course_config.approved_output_protection
            )
        except Exception as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INTERNAL_ERROR,
                safe_message=f"Failed to write evidence_metadata artifact: {str(e)}"
            )

        context.artifact_paths[self.name.value] = artifact_path
        context.input_hashes[self.name.value] = artifact_hash

        return StageResult(
            stage=self.name,
            status=StageStatus.VALIDATED,
            success=True,
            artifact_type="evidence_metadata",
            artifact_path=artifact_path,
            artifact_hash=artifact_hash
        )
