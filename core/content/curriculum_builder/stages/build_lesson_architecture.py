import os
import json
import hashlib
from typing import Dict, List, Any, Optional
import dataclasses

from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult, LessonArchitecture
from ..stage import StageDependencies
from ..registry import register_stage

def compute_input_hash(context: PipelineContext) -> str:
    from .build_blueprint import compute_input_hash as bp_hash
    return bp_hash(context)

@register_stage(StageName.BUILD_LESSON_ARCHITECTURE)
class BuildLessonArchitectureStage:
    name = StageName.BUILD_LESSON_ARCHITECTURE

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        blueprint = context.blueprint
        if not blueprint:
            return StageResult(
                stage=self.name,
                status=StageStatus.UNRESOLVED,
                success=False,
                failure_category=FailureCategory.INVALID_INPUT,
                safe_message="Missing blueprint in pipeline context."
            )
            
        from .build_blueprint import fetch_evidence_chunk_details
        chunk_details = fetch_evidence_chunk_details(context)
        
        total_text_length = sum(len(d.get("text", "")) for d in chunk_details)
        if chunk_details and total_text_length < 150:
            return StageResult(
                stage=self.name,
                status=StageStatus.UNRESOLVED,
                success=False,
                failure_category=FailureCategory.LESSON_ARCHITECTURE_INSUFFICIENT_EVIDENCE,
                unresolved_reason="INSUFFICIENT_EVIDENCE_SPECIFICITY",
                safe_message="Approved evidence does not contain enough specificity to construct a lesson architecture."
            )

        objective_text = blueprint.objective_text
        skill_type = blueprint.objective_skill_type
        
        # Extract names from EvidencedConcept objects or legacy strings
        def get_name(c):
            if isinstance(c, str):
                return c
            if isinstance(c, dict):
                return c.get("concept_name", str(c))
            return getattr(c, "concept_name", str(c))

        required_concepts = sorted([get_name(c) for c in blueprint.core_concepts])
        supporting_concepts = sorted([get_name(c) for c in blueprint.supporting_concepts])
        
        # prerequisite_concepts are now typed PrerequisiteConcept objects
        def get_prereq_name(p):
            if isinstance(p, str):
                return p
            if isinstance(p, dict):
                return p.get("concept_name", str(p))
            return getattr(p, "concept_name", str(p))
            
        prerequisite_names = sorted([get_prereq_name(p) for p in blueprint.prerequisite_concepts])
        
        concept_dependency_order = prerequisite_names + required_concepts
        
        definitions_to_teach = []
        for concept in required_concepts:
            definitions_to_teach.append(f"Define the concept of {concept} precisely using standard terminology.")
            
        comparisons_to_make = []
        if len(required_concepts) > 1:
            comparisons_to_make.append(f"Compare and contrast the return measures: {', '.join(required_concepts)}.")
            
        formulas_to_explain = []
        for formula in blueprint.formula_requirements:
            # formula is now typed FormulaRequirement
            f_name = getattr(formula, "formula_name", str(formula)) if not isinstance(formula, dict) else formula.get("formula_name", str(formula))
            formulas_to_explain.append(f"State, explain variables, and show substitution for the {f_name} formula.")
            
        assumptions_to_state = [
            "Assume a single-period transaction fee-free market unless specified.",
            "State compounding frequency and holding period assumptions explicitly."
        ]
        
        worked_examples_required = [
            f"Provide a worked example demonstrating step-by-step calculations for {c}."
            for c in required_concepts if any(f in c.lower() for f in [fn.lower() for fn in [getattr(f, 'formula_name', str(f)) if not isinstance(f, dict) else f.get('formula_name', str(f)) for f in blueprint.formula_requirements]]) or "return" in c.lower()
        ]
        if not worked_examples_required:
            worked_examples_required = ["Provide a concrete calculation walkthrough."]
            
        conceptual_examples_required = [
            f"Provide a professional scenario demonstrating application of {c}."
            for c in required_concepts
        ]
        
        interpretations_required = [
            f"Interpret the resulting values for {c} in terms of investor decision-making."
            for c in required_concepts
        ]
        
        # common_misconceptions are now typed Misconception objects
        def get_misconception_name(m):
            if isinstance(m, str):
                return m
            if isinstance(m, dict):
                return m.get("name", str(m))
            return getattr(m, "name", str(m))

        realistic_misconceptions = sorted([get_misconception_name(m) for m in blueprint.common_misconceptions])
        prohibited_neighboring_concepts = list(blueprint.must_not_claim)
        
        required_summary_points = [
            f"Synthesize the differences and key decision rules for {', '.join(required_concepts)}."
        ]
        
        visual_aid_specifications = [
            "Provide a summary comparison table for returns measures.",
            "Outline key mathematical variables in a clean typography box."
        ]
        
        assessment_bridge = [
            "Ensure the practice questions test both the calculation and interpretation aspects taught."
        ]
        
        section_evidence_mappings = {}
        if blueprint.evidence_chunk_ids:
            section_evidence_mappings["Introduction"] = [blueprint.evidence_chunk_ids[0]]
            section_evidence_mappings["Core Concepts"] = list(blueprint.evidence_chunk_ids)
            section_evidence_mappings["Examples"] = list(blueprint.evidence_chunk_ids)
            section_evidence_mappings["Summary"] = [blueprint.evidence_chunk_ids[-1]]
        else:
            section_evidence_mappings["Introduction"] = []
            section_evidence_mappings["Core Concepts"] = []
            section_evidence_mappings["Examples"] = []
            section_evidence_mappings["Summary"] = []
            
        stage_input_hash = compute_input_hash(context)
        
        architecture = LessonArchitecture(
            course_id=context.course_config.course_id,
            curriculum_version=context.course_config.curriculum_version,
            subject_id=context.subject_id,
            module_id=context.module_id,
            objective_id=context.objective_id,
            objective_text=objective_text,
            objective_skill_type=skill_type,
            required_concepts=required_concepts,
            supporting_concepts=supporting_concepts,
            concept_dependency_order=concept_dependency_order,
            definitions_to_teach=definitions_to_teach,
            comparisons_to_make=comparisons_to_make,
            formulas_to_explain=formulas_to_explain,
            assumptions_to_state=assumptions_to_state,
            worked_examples_required=worked_examples_required,
            conceptual_examples_required=conceptual_examples_required,
            interpretations_required=interpretations_required,
            realistic_misconceptions=realistic_misconceptions,
            prohibited_neighboring_concepts=prohibited_neighboring_concepts,
            required_summary_points=required_summary_points,
            visual_aid_specifications=visual_aid_specifications,
            assessment_bridge=assessment_bridge,
            section_evidence_mappings=section_evidence_mappings,
            input_hash=stage_input_hash
        )
        
        try:
            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="build_lesson_architecture.json",
                content=dataclasses.asdict(architecture),
                approved_output_protection=context.course_config.approved_output_protection
            )
        except Exception as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INTERNAL_ERROR,
                safe_message=f"Failed to write build_lesson_architecture artifact: {str(e)}"
            )
            
        context.lesson_architecture = architecture
        context.artifact_paths[self.name.value] = artifact_path
        context.input_hashes[self.name.value] = artifact_hash
        
        return StageResult(
            stage=self.name,
            status=StageStatus.VALIDATED,
            success=True,
            artifact_type="lesson_architecture",
            artifact_path=artifact_path,
            artifact_hash=artifact_hash,
            metrics={
                "objective_id": context.objective_id,
                "concepts_count": len(required_concepts),
                "architecture_hash": artifact_hash
            }
        )
