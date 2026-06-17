import json
import dataclasses
from typing import Dict, Any
from .models import (
    PipelineContext,
    CourseConfig,
    InstructionalBlueprint
)
from .enums import StageName, CourseType, CurriculumSourceType

def serialize_context(context: PipelineContext) -> Dict[str, Any]:
    """Serialize PipelineContext to a dictionary for persistence or debugging."""
    # Convert configuration dataclass
    config_dict = dataclasses.asdict(context.course_config)
    config_dict["course_type"] = context.course_config.course_type.value
    config_dict["curriculum_source_type"] = context.course_config.curriculum_source_type.value
    
    # Convert blueprint dataclass if present
    blueprint_dict = None
    if context.blueprint:
        blueprint_dict = dataclasses.asdict(context.blueprint)
        
    return {
        "course_config": config_dict,
        "subject_id": context.subject_id,
        "module_id": context.module_id,
        "objective_id": context.objective_id,
        "current_stage": context.current_stage.value,
        "curriculum_node": context.curriculum_node,
        "evidence_metadata": context.evidence_metadata,
        "evidence_strength": context.evidence_strength,
        "blueprint": blueprint_dict,
        "lesson_artifact": context.lesson_artifact,
        "question_artifact": context.question_artifact,
        "normalized_question_artifact": context.normalized_question_artifact,
        "validation_results": context.validation_results,
        "repair_history": context.repair_history,
        "provenance_metadata": context.provenance_metadata,
        "input_hashes": context.input_hashes,
        "artifact_paths": context.artifact_paths,
        "attempt_counts": context.attempt_counts,
        "timestamps": context.timestamps,
        # --- Section Graph Artifacts ---
        "concept_packets": context.concept_packets,
        "objective_demands_artifact": context.objective_demands_artifact,
        "section_plan": [dataclasses.asdict(s) for s in context.section_plan],
        "section_candidates": context.section_candidates,
        "accepted_sections": context.accepted_sections,
        "section_review_results": context.section_review_results,
        "section_repair_history": context.section_repair_history,
        "assembled_lesson": context.assembled_lesson
    }

def deserialize_context(data: Dict[str, Any]) -> PipelineContext:
    """Deserialize a dictionary back into a PipelineContext object."""
    config_data = data["course_config"]
    from .models import SectionPlan
    config = CourseConfig(
        course_id=config_data["course_id"],
        course_type=CourseType(config_data["course_type"]),
        curriculum_version=config_data["curriculum_version"],
        curriculum_source_type=CurriculumSourceType(config_data["curriculum_source_type"]),
        curriculum_path=config_data["curriculum_path"],
        evidence_map_path=config_data["evidence_map_path"],
        output_dir=config_data["output_dir"],
        checkpoint_db_path=config_data["checkpoint_db_path"],
        run_id=config_data["run_id"],
        dry_run=config_data.get("dry_run", True),
        write=config_data.get("write", False),
        resume=config_data.get("resume", False),
        use_section_graph=config_data.get("use_section_graph", False),
        questions_per_objective=config_data.get("questions_per_objective", 8),
        lesson_model=config_data.get("lesson_model", "phi:latest"),
        question_model=config_data.get("question_model", "phi:latest"),
        repair_model=config_data.get("repair_model", "phi:latest"),
        critic_model=config_data.get("critic_model", "phi:latest"),
        provider_config=config_data.get("provider_config", {}),
        max_attempts_per_stage=config_data.get("max_attempts_per_stage", 2),
        max_total_repairs_per_objective=config_data.get("max_total_repairs_per_objective", 3),
        concurrency=config_data.get("concurrency", 1),
        allowed_evidence_strengths=config_data.get("allowed_evidence_strengths", []),
        weak_evidence_allowed=config_data.get("weak_evidence_allowed", False),
        approved_output_protection=config_data.get("approved_output_protection", True),
        domain_profile=config_data.get("domain_profile", "generic")
    )
    
    blueprint = None
    bp_data = data.get("blueprint")
    if bp_data:
        blueprint = InstructionalBlueprint(
            course_id=bp_data["course_id"],
            curriculum_version=bp_data["curriculum_version"],
            subject_id=bp_data["subject_id"],
            module_id=bp_data["module_id"],
            objective_id=bp_data["objective_id"],
            objective_text=bp_data["objective_text"],
            learning_goal=bp_data["learning_goal"],
            objective_action_verb=bp_data["objective_action_verb"],
            objective_skill_type=bp_data["objective_skill_type"],
            recommended_instruction_sequence=bp_data["recommended_instruction_sequence"],
            prerequisite_concepts=bp_data["prerequisite_concepts"],
            core_concepts=bp_data["core_concepts"],
            supporting_concepts=bp_data["supporting_concepts"],
            common_misconceptions=bp_data["common_misconceptions"],
            formula_requirements=bp_data["formula_requirements"],
            worked_example_requirements=bp_data["worked_example_requirements"],
            conceptual_example_requirements=bp_data["conceptual_example_requirements"],
            assessment_requirements=bp_data["assessment_requirements"],
            evidence_strength=bp_data["evidence_strength"],
            evidence_chunk_ids=bp_data["evidence_chunk_ids"],
            evidence_source_ids=bp_data["evidence_source_ids"],
            claim_boundaries=bp_data["claim_boundaries"],
            unsupported_or_unresolved_items=bp_data["unsupported_or_unresolved_items"],
            evidence_notes=bp_data["evidence_notes"],
            must_include=bp_data["must_include"],
            must_not_claim=bp_data["must_not_claim"],
            terminology_constraints=bp_data["terminology_constraints"],
            notation_constraints=bp_data["notation_constraints"],
            scope_constraints=bp_data["scope_constraints"],
            question_blueprint=bp_data["question_blueprint"],
            lesson_blueprint=bp_data["lesson_blueprint"],
            input_hash=bp_data["input_hash"],
            blueprint_version=bp_data["blueprint_version"],
            created_by_stage=bp_data["created_by_stage"],
            deterministic_builder_version=bp_data["deterministic_builder_version"]
        )
        
    return PipelineContext(
        course_config=config,
        subject_id=data.get("subject_id"),
        module_id=data.get("module_id"),
        objective_id=data.get("objective_id"),
        current_stage=StageName(data["current_stage"]),
        curriculum_node=data.get("curriculum_node"),
        evidence_metadata=data.get("evidence_metadata"),
        evidence_strength=data.get("evidence_strength"),
        blueprint=blueprint,
        lesson_artifact=data.get("lesson_artifact"),
        question_artifact=data.get("question_artifact"),
        normalized_question_artifact=data.get("normalized_question_artifact"),
        validation_results=data.get("validation_results"),
        repair_history=data.get("repair_history", []),
        provenance_metadata=data.get("provenance_metadata"),
        input_hashes=data.get("input_hashes", {}),
        artifact_paths=data.get("artifact_paths", {}),
        attempt_counts=data.get("attempt_counts", {}),
        timestamps=data.get("timestamps", {}),
        # --- Section Graph Artifacts ---
        concept_packets=data.get("concept_packets", {}),
        objective_demands_artifact=data.get("objective_demands_artifact"),
        section_plan=[SectionPlan(**s) for s in data.get("section_plan", [])],
        section_candidates=data.get("section_candidates", {}),
        accepted_sections=data.get("accepted_sections", {}),
        section_review_results=data.get("section_review_results", {}),
        section_repair_history=data.get("section_repair_history", {}),
        assembled_lesson=data.get("assembled_lesson")
    )
