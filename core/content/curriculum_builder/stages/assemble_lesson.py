import json
from typing import Dict, List, Any, Optional
from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage

@register_stage(StageName.ASSEMBLE_LESSON)
class AssembleLessonStage:
    name = StageName.ASSEMBLE_LESSON

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        planned_sections = context.section_plan
        accepted_sections = context.accepted_sections
        
        # Check if all planned sections are accepted
        # If some are missing (e.g., quarantined), we might still assemble if allowed,
        # but the requirements say "Assemble only accepted sections" and 
        # "If still unresolved, quarantine the section and block lesson assembly."
        
        missing = [s.section_id for s in planned_sections if s.section_id not in accepted_sections]
        if missing:
             return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.VALIDATION_FAILED, f"Cannot assemble lesson. Missing sections: {missing}")

        assembled_content = []
        full_metadata = {
            "evidence_chunk_ids": [],
            "evidence_source_ids": [],
            "claim_to_evidence_mappings": {},
            "sections": []
        }
        
        for plan in planned_sections:
            section = accepted_sections[plan.section_id]
            assembled_content.append(f"## {section['title']}\n\n{section['content']}")
            
            # Aggregate metadata
            sec_meta = section.get("metadata", {})
            full_metadata["evidence_chunk_ids"].extend(sec_meta.get("evidence_chunk_ids", []))
            full_metadata["evidence_source_ids"].extend(sec_meta.get("evidence_source_ids", []))
            full_metadata["claim_to_evidence_mappings"].update(sec_meta.get("claim_to_evidence_mappings", {}))
            full_metadata["sections"].append(sec_meta)

        # Remove duplicates
        full_metadata["evidence_chunk_ids"] = list(set(full_metadata["evidence_chunk_ids"]))
        full_metadata["evidence_source_ids"] = list(set(full_metadata["evidence_source_ids"]))

        lesson_artifact = {
            "title": context.blueprint.objective_text,
            "full_content": "\n\n".join(assembled_content),
            "metadata": full_metadata
        }
        
        context.assembled_lesson = lesson_artifact
        context.lesson_artifact = lesson_artifact # Backward compatibility
        
        artifact_content = {
            "provenance": {
                "objective_id": context.objective_id,
                "role": "lesson_assembler",
                "provider": "Internal",
                "model": "deterministic",
                "attempt": context.attempt_counts.get(self.name.value, 1),
                "status": StageStatus.GENERATED.value,
                "input_hash": context.input_hashes.get(self.name.value, ""),
            },
            "data": lesson_artifact
        }

        artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
            run_id=context.course_config.run_id,
            course_id=context.course_config.course_id,
            module_id=context.module_id,
            objective_id=context.objective_id,
            filename="assembled_lesson.json",
            content=artifact_content,
            approved_output_protection=context.course_config.approved_output_protection
        )
        
        context.artifact_paths[self.name.value] = artifact_path
        context.input_hashes[self.name.value] = artifact_hash
        
        return StageResult(
            stage=self.name,
            status=StageStatus.GENERATED,
            success=True,
            artifact_type="assembled_lesson",
            artifact_path=artifact_path,
            artifact_hash=artifact_hash
        )
