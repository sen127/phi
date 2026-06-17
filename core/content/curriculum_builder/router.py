from typing import Optional
from .enums import StageName, StageStatus
from .models import PipelineContext, StageResult

def determine_next_stage(
    context: PipelineContext,
    latest_result: Optional[StageResult],
) -> Optional[StageName]:
    """
    Deterministic Python state machine that decides the next stage to run.
    Returns None when the pipeline has completed, failed, or cannot proceed.
    """
    if latest_result is None:
        # Starting point
        return StageName.LOAD_CURRICULUM
        
    # If the latest stage was not successful and is not repairable/retryable/skipped, we stop.
    # Note: NOT_IMPLEMENTED status counts as unsuccessful and stops the pipeline.
    if latest_result.status == StageStatus.NOT_IMPLEMENTED:
        return None
        
    stage = latest_result.stage
    success = latest_result.success
    
    # Extract config parameters
    max_stage_attempts = context.course_config.max_attempts_per_stage
    max_escalation_attempts = context.course_config.max_escalation_attempts if context.course_config.escalation_enabled else 0
    total_allowed_section_repairs = max_stage_attempts + max_escalation_attempts
    max_total_repairs = context.course_config.max_total_repairs_per_objective
    
    # Count attempts
    repair_lesson_attempts = context.attempt_counts.get(StageName.REPAIR_LESSON.value, 0)
    repair_question_attempts = context.attempt_counts.get(StageName.REPAIR_QUESTIONS.value, 0)
    repair_section_attempts = context.attempt_counts.get(StageName.REPAIR_SECTION.value, 0)
    
    if stage == StageName.LOAD_CURRICULUM:
        if success:
            return StageName.VALIDATE_CURRICULUM
        return None
        
    elif stage == StageName.VALIDATE_CURRICULUM:
        if success:
            return StageName.LOAD_EVIDENCE
        return None
        
    elif stage == StageName.LOAD_EVIDENCE:
        if success:
            return StageName.ASSESS_EVIDENCE
        return None
        
    elif stage == StageName.ASSESS_EVIDENCE:
        # If evidence was weak and not allowed, or unsupported, status becomes UNRESOLVED and success is False
        if success and latest_result.status != StageStatus.UNRESOLVED:
            return StageName.BUILD_BLUEPRINT
        return None
        
    elif stage == StageName.BUILD_BLUEPRINT:
        if success:
            if context.course_config.use_section_graph:
                return StageName.BUILD_CONCEPT_PACKETS
            return StageName.BUILD_LESSON_ARCHITECTURE
        return None
        
    elif stage == StageName.BUILD_CONCEPT_PACKETS:
        if success:
            return StageName.DECOMPOSE_OBJECTIVE
        return None
        
    elif stage == StageName.DECOMPOSE_OBJECTIVE:
        if success:
            return StageName.BUILD_SECTION_PLAN
        return None
        
    elif stage == StageName.BUILD_SECTION_PLAN:
        if success:
            return StageName.GENERATE_SECTION
        return None
        
    elif stage == StageName.GENERATE_SECTION:
        if success:
            return StageName.REVIEW_SECTION
        return None
        
    elif stage == StageName.REVIEW_SECTION:
        if success:
            # Check if more sections need generation
            completed_sections = set(context.accepted_sections.keys())
            planned_sections = set(s.section_id for s in context.section_plan)
            if planned_sections - completed_sections:
                return StageName.GENERATE_SECTION
            return StageName.ASSEMBLE_LESSON
        elif latest_result.requires_repair or latest_result.status == StageStatus.REPAIR_REQUIRED:
            # Check if we can start ANOTHER repair attempt (local or escalation)
            if repair_section_attempts < total_allowed_section_repairs and (repair_lesson_attempts + repair_question_attempts + repair_section_attempts) < max_total_repairs:
                return StageName.REPAIR_SECTION
            return None # Exhausted repair attempts
        return None
        
    elif stage == StageName.REPAIR_SECTION:
        if success:
            # Always review a repair result
            return StageName.REVIEW_SECTION
        elif latest_result.requires_repair or latest_result.status == StageStatus.REPAIR_REQUIRED:
            # Check if we can RETRY this repair attempt
            if repair_section_attempts < total_allowed_section_repairs and (repair_lesson_attempts + repair_question_attempts + repair_section_attempts) < max_total_repairs:
                return StageName.REPAIR_SECTION
        return None
        
    elif stage == StageName.ASSEMBLE_LESSON:
        if success:
            return StageName.REVIEW_ASSEMBLED_LESSON
        return None
        
    elif stage == StageName.REVIEW_ASSEMBLED_LESSON:
        if success:
            return StageName.GENERATE_QUESTIONS
        elif latest_result.requires_repair or latest_result.status == StageStatus.REPAIR_REQUIRED:
            return StageName.REPAIR_ASSEMBLED_LESSON
        return None
        
    elif stage == StageName.REPAIR_ASSEMBLED_LESSON:
        if success:
            return StageName.REVIEW_ASSEMBLED_LESSON
        return None
        
    elif stage == StageName.BUILD_LESSON_ARCHITECTURE:
        if success:
            return StageName.GENERATE_LESSON
        return None
        
    elif stage == StageName.GENERATE_LESSON:
        if success:
            return StageName.REVIEW_LESSON
        return None
        
    elif stage == StageName.REVIEW_LESSON:
        if success:
            return StageName.GENERATE_QUESTIONS
        elif latest_result.requires_repair or latest_result.status == StageStatus.REPAIR_REQUIRED:
            if repair_lesson_attempts < max_stage_attempts and (repair_lesson_attempts + repair_question_attempts) < max_total_repairs:
                return StageName.REPAIR_LESSON
            return None # Exhausted repair attempts
        return None
        
    elif stage == StageName.REPAIR_LESSON:
        if success:
            # Re-review repaired lesson
            return StageName.REVIEW_LESSON
        elif latest_result.requires_repair or latest_result.status == StageStatus.REPAIR_REQUIRED:
            if repair_lesson_attempts < max_stage_attempts and (repair_lesson_attempts + repair_question_attempts) < max_total_repairs:
                return StageName.REPAIR_LESSON
        return None
        
    elif stage == StageName.GENERATE_QUESTIONS:
        if success:
            return StageName.NORMALIZE_QUESTIONS
        elif latest_result.requires_repair or latest_result.status == StageStatus.REPAIR_REQUIRED:
            if repair_question_attempts < max_stage_attempts and (repair_lesson_attempts + repair_question_attempts) < max_total_repairs:
                return StageName.REPAIR_QUESTIONS
        return None
        
    elif stage == StageName.NORMALIZE_QUESTIONS:
        if success:
            return StageName.VALIDATE_QUESTIONS
        elif latest_result.requires_repair or latest_result.status == StageStatus.REPAIR_REQUIRED:
            if repair_question_attempts < max_stage_attempts and (repair_lesson_attempts + repair_question_attempts) < max_total_repairs:
                return StageName.REPAIR_QUESTIONS
        return None
        
    elif stage == StageName.VALIDATE_QUESTIONS:
        if success:
            return StageName.ASSEMBLE_MODULE
        elif latest_result.requires_repair or latest_result.status == StageStatus.REPAIR_REQUIRED:
            if repair_question_attempts < max_stage_attempts and (repair_lesson_attempts + repair_question_attempts) < max_total_repairs:
                return StageName.REPAIR_QUESTIONS
            return None # Exhausted repair attempts
        return None
        
    elif stage == StageName.REPAIR_QUESTIONS:
        if success:
            # Normalize again before validation
            return StageName.NORMALIZE_QUESTIONS
        elif latest_result.requires_repair or latest_result.status == StageStatus.REPAIR_REQUIRED:
            if repair_question_attempts < max_stage_attempts and (repair_lesson_attempts + repair_question_attempts) < max_total_repairs:
                return StageName.REPAIR_QUESTIONS
        return None
        
    elif stage == StageName.ASSEMBLE_MODULE:
        if success:
            return StageName.VALIDATE_MODULE
        return None
        
    elif stage == StageName.VALIDATE_MODULE:
        if success:
            return StageName.PUBLICATION_GATE
        return None
        
    elif stage == StageName.PUBLICATION_GATE:
        if latest_result.status == StageStatus.APPROVED:
            # Check if write is enabled or in dry_run validation mode
            if context.course_config.write or context.course_config.dry_run:
                return StageName.EXPORT_PACKAGE
            return None # Finished, approved but not writing (write=False and not dry_run)
        return None
        
    elif stage == StageName.EXPORT_PACKAGE:
        # Terminal stage
        return None
        
    return None
