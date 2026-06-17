import os
import sys
import json
import argparse
import hashlib
import time
from typing import Optional, Dict, Any, List

# Ensure import paths are set
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from curriculum_builder.enums import (
    StageName,
    StageStatus,
    FailureCategory,
    CourseType,
    CurriculumSourceType
)
from curriculum_builder.models import (
    CourseConfig,
    PipelineContext,
    StageResult,
    StageState
)
from curriculum_builder.stage import StageDependencies
from curriculum_builder.registry import get_stage_class
from curriculum_builder.state_store import StateStore
from curriculum_builder.artifact_store import ArtifactStore
from curriculum_builder.provider import (
    OllamaLocalProvider,
    OllamaCloudProvider,
    MockProvider
)
from curriculum_builder.router import determine_next_stage

# Import all stages to trigger their registry decorator
import curriculum_builder.stages.load_curriculum
import curriculum_builder.stages.validate_curriculum
import curriculum_builder.stages.load_evidence
import curriculum_builder.stages.assess_evidence
import curriculum_builder.stages.build_blueprint
import curriculum_builder.stages.build_lesson_architecture
import curriculum_builder.stages.generate_lesson
import curriculum_builder.stages.review_lesson
import curriculum_builder.stages.repair_lesson
import curriculum_builder.stages.generate_questions
import curriculum_builder.stages.normalize_questions
import curriculum_builder.stages.validate_questions
import curriculum_builder.stages.repair_questions
import curriculum_builder.stages.assemble_module
import curriculum_builder.stages.validate_module
import curriculum_builder.stages.publication_gate
import curriculum_builder.stages.export_package

# --- Section Graph Stages ---
import curriculum_builder.stages.build_concept_packets
import curriculum_builder.stages.decompose_objective
import curriculum_builder.stages.build_section_plan
import curriculum_builder.stages.generate_section
import curriculum_builder.stages.review_section
import curriculum_builder.stages.repair_section
import curriculum_builder.stages.assemble_lesson
import curriculum_builder.stages.review_assembled_lesson
import curriculum_builder.stages.repair_assembled_lesson

def compute_stage_input_hash(context: PipelineContext, stage_name: StageName) -> str:
    """
    Compute a unique hash based on active course configuration, curriculum version,
    and all previously computed stage input hashes/artifacts.
    """
    state_desc = {
        "course_id": context.course_config.course_id,
        "curriculum_version": context.course_config.curriculum_version,
        "curriculum_path": context.course_config.curriculum_path,
        "evidence_map_path": context.course_config.evidence_map_path,
        "lesson_model": context.course_config.lesson_model,
        "question_model": context.course_config.question_model,
        "provider": context.course_config.provider_config.get("provider", "ollama_local"),
        "profile_hashes": getattr(context.course_config, "profile_hashes", {}),
        "previous_hashes": {k: v for k, v in context.input_hashes.items()}
    }
    s = json.dumps(state_desc, sort_keys=True)
    return hashlib.sha256(s.encode('utf-8')).hexdigest()

class CourseOrchestrator:
    def __init__(self, config: CourseConfig):
        self.config = config
        self.state_store = StateStore(config.checkpoint_db_path)
        self.artifact_store = ArtifactStore(config.output_dir)
        
        # Instantiate provider
        prov_name = config.provider_config.get("provider", "ollama_local")
        if prov_name == "ollama_local":
            self.provider = OllamaLocalProvider(config.provider_config.get("base_url", "http://localhost:11434"))
        elif prov_name == "ollama_cloud":
            self.provider = OllamaCloudProvider(config.provider_config.get("base_url", "http://localhost:11434"))
        elif prov_name == "mock":
            self.provider = MockProvider()
        else:
            raise ValueError(f"Unknown provider: {prov_name}")
            
        # Resolve domain profile once
        from curriculum_builder.domain_profile import get_domain_profile
        profile_name = config.domain_profile if hasattr(config, "domain_profile") else "generic"
        self.domain_profile = get_domain_profile(profile_name)
            
        self.dependencies = StageDependencies(
            provider=self.provider,
            state_store=self.state_store,
            artifact_store=self.artifact_store,
            domain_profile=self.domain_profile
        )

    def run(self, subject_id: str, module_id: str, objective_id: str) -> PipelineContext:
        from curriculum_builder.instruction_profile_loader import clear_profile_cache
        clear_profile_cache()
        
        context = PipelineContext(
            course_config=self.config,
            subject_id=subject_id,
            module_id=module_id,
            objective_id=objective_id,
            timestamps={"started_at": time.strftime('%Y-%m-%d %H:%M:%S')}
        )

        latest_result: Optional[StageResult] = None

        while True:
            # Determine the next stage using the router
            next_stage_name = determine_next_stage(context, latest_result)
            if next_stage_name is None:
                break

            context.current_stage = next_stage_name
            stage_key = next_stage_name.value
            
            # Compute input hash for the upcoming stage
            input_hash = compute_stage_input_hash(context, next_stage_name)

            # Check if we can resume/skip this stage
            skipped_via_resume = False
            if self.config.resume:
                db_state = self.state_store.get_state(
                    run_id=self.config.run_id,
                    provider=self.config.provider_config.get("provider", "ollama_local"),
                    model=self.config.lesson_model if "lesson" in stage_key or "blueprint" in stage_key else self.config.question_model,
                    course_id=self.config.course_id,
                    module_id=module_id,
                    objective_id=objective_id,
                    stage=next_stage_name
                )
                
                if db_state and db_state.status in (StageStatus.VALIDATED, StageStatus.APPROVED, StageStatus.PUBLISHED, StageStatus.GENERATED, StageStatus.NORMALIZED):
                    # Check artifact path and hash
                    art_path = db_state.artifact_path
                    if art_path and os.path.exists(art_path):
                        try:
                            # Read artifact to verify hash
                            content, actual_hash = self.artifact_store.read_artifact(art_path)
                            
                            # Verify details match
                            if (actual_hash == db_state.artifact_hash and 
                                    db_state.input_hash == input_hash and 
                                    db_state.course_id == self.config.course_id and 
                                    db_state.provider == self.config.provider_config.get("provider", "ollama_local")):
                                
                                # Skip! Populate context with skipped stage artifacts
                                context.artifact_paths[stage_key] = art_path
                                context.input_hashes[stage_key] = actual_hash
                                
                                # Update specific artifact dicts in context
                                if next_stage_name == StageName.LOAD_CURRICULUM:
                                    context.curriculum_node = content
                                elif next_stage_name == StageName.LOAD_EVIDENCE:
                                    context.evidence_metadata = content.get("mappings", [])
                                elif next_stage_name == StageName.ASSESS_EVIDENCE:
                                    context.evidence_strength = content.get("overall_strength")
                                elif next_stage_name == StageName.BUILD_BLUEPRINT:
                                    from curriculum_builder.models import InstructionalBlueprint
                                    context.blueprint = InstructionalBlueprint(
                                        course_id=content["course_id"],
                                        curriculum_version=content["curriculum_version"],
                                        subject_id=content["subject_id"],
                                        module_id=content["module_id"],
                                        objective_id=content["objective_id"],
                                        objective_text=content["objective_text"],
                                        learning_goal=content["learning_goal"],
                                        objective_action_verb=content["objective_action_verb"],
                                        objective_skill_type=content["objective_skill_type"],
                                        recommended_instruction_sequence=content["recommended_instruction_sequence"],
                                        prerequisite_concepts=content["prerequisite_concepts"],
                                        core_concepts=content["core_concepts"],
                                        supporting_concepts=content["supporting_concepts"],
                                        common_misconceptions=content["common_misconceptions"],
                                        formula_requirements=content["formula_requirements"],
                                        worked_example_requirements=content["worked_example_requirements"],
                                        conceptual_example_requirements=content["conceptual_example_requirements"],
                                        assessment_requirements=content["assessment_requirements"],
                                        evidence_strength=content["evidence_strength"],
                                        evidence_chunk_ids=content["evidence_chunk_ids"],
                                        evidence_source_ids=content["evidence_source_ids"],
                                        claim_boundaries=content["claim_boundaries"],
                                        unsupported_or_unresolved_items=content["unsupported_or_unresolved_items"],
                                        evidence_notes=content["evidence_notes"],
                                        must_include=content["must_include"],
                                        must_not_claim=content["must_not_claim"],
                                        terminology_constraints=content["terminology_constraints"],
                                        notation_constraints=content["notation_constraints"],
                                        scope_constraints=content["scope_constraints"],
                                        question_blueprint=content["question_blueprint"],
                                        lesson_blueprint=content["lesson_blueprint"],
                                        input_hash=content["input_hash"],
                                        blueprint_version=content["blueprint_version"],
                                        created_by_stage=content["created_by_stage"],
                                        deterministic_builder_version=content["deterministic_builder_version"]
                                    )
                                elif next_stage_name == StageName.BUILD_LESSON_ARCHITECTURE:
                                    from curriculum_builder.models import LessonArchitecture
                                    context.lesson_architecture = LessonArchitecture(**content)
                                elif next_stage_name == StageName.GENERATE_LESSON:
                                    context.lesson_artifact = content
                                elif next_stage_name == StageName.GENERATE_QUESTIONS:
                                    context.question_artifact = content
                                elif next_stage_name == StageName.NORMALIZE_QUESTIONS:
                                    context.normalized_question_artifact = content
                                elif next_stage_name == StageName.VALIDATE_QUESTIONS:
                                    context.validation_results = content
                                elif next_stage_name == StageName.ASSEMBLE_MODULE:
                                    # Load provenance metadata separately
                                    prov_path = self.artifact_store.get_artifact_path(
                                        run_id=self.config.run_id,
                                        course_id=self.config.course_id,
                                        module_id=module_id,
                                        objective_id=objective_id,
                                        filename="provenance_metadata.json"
                                    )
                                    if os.path.exists(prov_path):
                                        prov_content, _ = self.artifact_store.read_artifact(prov_path)
                                        context.provenance_metadata = prov_content
                                        context.artifact_paths["provenance_metadata"] = prov_path
                                    
                                latest_result = StageResult(
                                    stage=next_stage_name,
                                    status=db_state.status,
                                    success=True,
                                    artifact_path=art_path,
                                    artifact_hash=actual_hash
                                )
                                context.latest_result = latest_result
                                skipped_via_resume = True
                                print(f"Resume: Skipping completed stage '{stage_key}' (hash matched).")
                        except Exception as e:
                            print(f"Resume warning: failed to load existing artifact at {art_path}: {e}")

            if skipped_via_resume:
                continue

            # Run the stage
            stage_class = get_stage_class(next_stage_name)
            stage_inst = stage_class()

            # Increment attempt count
            context.attempt_counts[stage_key] = context.attempt_counts.get(stage_key, 0) + 1
            
            # Save RUNNING state
            current_model = self.config.lesson_model if "lesson" in stage_key or "blueprint" in stage_key else self.config.question_model
            state_record = StageState(
                run_id=self.config.run_id,
                provider=self.config.provider_config.get("provider", "ollama_local"),
                model=current_model,
                course_id=self.config.course_id,
                subject_id=subject_id,
                module_id=module_id,
                objective_id=objective_id,
                stage=next_stage_name,
                status=StageStatus.RUNNING,
                attempt_count=context.attempt_counts[stage_key],
                input_hash=input_hash
            )
            self.state_store.set_state(state_record)

            print(f"Executing stage: {stage_key} (attempt {state_record.attempt_count})...")
            
            # Execute
            try:
                latest_result = stage_inst.execute(context, self.dependencies)
            except Exception as e:
                latest_result = StageResult(
                    stage=next_stage_name,
                    status=StageStatus.FAILED,
                    success=False,
                    failure_category=FailureCategory.INTERNAL_ERROR,
                    safe_message=f"Unhandeld exception in stage execution: {str(e)}"
                )

            # Update state store with result
            context.latest_result = latest_result
            state_record.status = latest_result.status
            state_record.failure_category = latest_result.failure_category
            state_record.artifact_path = latest_result.artifact_path
            state_record.artifact_hash = latest_result.artifact_hash
            self.state_store.set_state(state_record)

            if not latest_result.success:
                if not latest_result.requires_repair and latest_result.status != StageStatus.REPAIR_REQUIRED:
                    print(f"Stage '{stage_key}' failed: {latest_result.safe_message or 'No message'}")
                    if latest_result.status == StageStatus.NOT_IMPLEMENTED:
                        print(f"Pipeline stopped on not_implemented stage '{stage_key}'")
                    break
            else:
                print(f"Stage '{stage_key}' completed successfully.")

        # Compute and write quality scorecard at the end (Part 9)
        try:
            from curriculum_builder.quality_scorecard import compute_quality_scorecard
            scorecard = compute_quality_scorecard(context)
            self.artifact_store.write_artifact(
                run_id=self.config.run_id,
                course_id=self.config.course_id,
                module_id=module_id,
                objective_id=objective_id,
                filename="quality_scorecard.json",
                content=scorecard,
                approved_output_protection=self.config.approved_output_protection
            )
        except Exception as e:
            print(f"Warning: failed to compute quality scorecard: {e}")

        context.timestamps["completed_at"] = time.strftime('%Y-%m-%d %H:%M:%S')
        return context

class BenchmarkRunner:
    def __init__(self, base_config: CourseConfig, objective_ids: List[str], model_routing_configs: List[Dict[str, Any]]):
        self.base_config = base_config
        self.objective_ids = objective_ids
        self.model_routing_configs = model_routing_configs

    def run_benchmark(self) -> Dict[str, Any]:
        results = {}
        for i, config_patch in enumerate(self.model_routing_configs):
            config_id = f"routing_config_{i}"
            import copy
            config = copy.deepcopy(self.base_config)
            config.run_id = f"benchmark_{config_id}"
            
            # Benchmark must not publish learner content
            config.write = False
            config.approved_output_protection = False
            
            for role, settings in config_patch.get("roles", {}).items():
                config.model_roles[role] = settings

            orchestrator = CourseOrchestrator(config)
            
            config_results = []
            for obj_id in self.objective_ids:
                try:
                    context = orchestrator.run(
                        subject_id="quant_methods",
                        module_id="lm_01",
                        objective_id=obj_id
                    )
                    
                    attempt_count = sum(context.attempt_counts.values())
                    repair_success = False
                    if context.repair_history:
                        repair_success = context.latest_result.success if context.latest_result else False
                    
                    config_results.append({
                        "objective_id": obj_id,
                        "attempts": attempt_count,
                        "repair_success": repair_success,
                        "eligible": context.latest_result.status == StageStatus.APPROVED if context.latest_result else False,
                        "schema_failure_rate": 0,
                        "critic_disagreement": 0
                    })
                except Exception as e:
                    config_results.append({
                        "objective_id": obj_id,
                        "error": str(e),
                        "eligible": False
                    })
                    
            results[config_id] = config_results
            
        return {
            "benchmark_results": results,
            "summary_report": "Benchmark comparison complete."
        }

def main():
    parser = argparse.ArgumentParser(description="Curriculum Builder Orchestrator CLI")
    
    # Configuration inputs
    parser.add_argument("--config", help="Path to JSON configuration file")
    parser.add_argument("--course-id")
    parser.add_argument("--course-type", choices=[t.value for t in CourseType])
    parser.add_argument("--curriculum-version")
    parser.add_argument("--curriculum-source-type", choices=[s.value for s in CurriculumSourceType])
    parser.add_argument("--curriculum-path")
    parser.add_argument("--evidence-map-path")
    parser.add_argument("--subject-id")
    parser.add_argument("--module-id")
    parser.add_argument("--objective-id")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--checkpoint-db-path", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--lesson-model", default=None)
    parser.add_argument("--question-model", default=None)
    parser.add_argument("--repair-model", default=None)
    parser.add_argument("--critic-model", default=None)
    parser.add_argument("--provider", default=None)
    parser.add_argument("--questions-per-objective", type=int, default=None)
    parser.add_argument("--max-attempts-per-stage", type=int, default=None)
    parser.add_argument("--max-total-repairs-per-objective", type=int, default=None)
    parser.add_argument("--resume", action="store_true", default=None)
    parser.add_argument("--dry-run", action="store_true", default=None)
    parser.add_argument("--write", action="store_true", default=None)
    parser.add_argument("--max-modules", type=int, default=None)
    parser.add_argument("--max-hours", type=float, default=None)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--allow-weak-evidence", action="store_true", default=None)

    args = parser.parse_args()

    # Load defaults from config if provided
    config_data = {}
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            config_data = json.load(f)

    # Build CourseConfig object (prioritizing CLI arguments over JSON config)
    def get_val(key, default):
        cli_val = getattr(args, key, None)
        if cli_val is not None:
            return cli_val
        return config_data.get(key, default)

    # Map enums
    course_type_str = get_val("course_type", "CFA")
    course_type = CourseType(course_type_str)
    
    src_type_str = get_val("curriculum_source_type", "AUTHORITATIVE")
    src_type = CurriculumSourceType(src_type_str)

    provider_name = get_val("provider", "ollama_local")
    provider_config = config_data.get("provider_config", {})
    provider_config["provider"] = provider_name

    write_flag = get_val("write", False)
    dry_run_flag = get_val("dry_run", True)
    if write_flag:
        dry_run_flag = False

    domain_profile_val = get_val("domain_profile", "finance" if course_type_str in ("CFA", "CSC") else "generic")

    config = CourseConfig(
        course_id=get_val("course_id", "cfa_2027_l1"),
        course_type=course_type,
        curriculum_version=get_val("curriculum_version", "2027"),
        curriculum_source_type=src_type,
        curriculum_path=get_val("curriculum_path", "outline.json"),
        evidence_map_path=get_val("evidence_map_path", "evidence_map.jsonl"),
        output_dir=get_val("output_dir", "exports"),
        checkpoint_db_path=get_val("checkpoint_db_path", "exports/curriculum_builder_state.sqlite"),
        run_id=get_val("run_id", "default"),
        dry_run=dry_run_flag,
        write=write_flag,
        resume=get_val("resume", False),
        questions_per_objective=get_val("questions_per_objective", 8),
        lesson_model=get_val("lesson_model", "phi:latest"),
        question_model=get_val("question_model", "phi:latest"),
        repair_model=get_val("repair_model", "phi:latest"),
        critic_model=get_val("critic_model", "phi:latest"),
        provider_config=provider_config,
        max_attempts_per_stage=get_val("max_attempts_per_stage", 2),
        max_total_repairs_per_objective=get_val("max_total_repairs_per_objective", 3),
        concurrency=get_val("concurrency", 1),
        allowed_evidence_strengths=config_data.get("allowed_evidence_strengths", ["strong", "moderate"]),
        weak_evidence_allowed=get_val("allow_weak_evidence", False),
        approved_output_protection=config_data.get("approved_output_protection", True),
        domain_profile=domain_profile_val
    )

    # Initialize StateStore database folder
    db_dir = os.path.dirname(config.checkpoint_db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)

    orchestrator = CourseOrchestrator(config)
    
    subject_id = get_val("subject_id", None)
    module_id = get_val("module_id", None)
    objective_id = get_val("objective_id", None)

    if not subject_id or not module_id or not objective_id:
        print("Error: --subject-id, --module-id, and --objective-id are required.", file=sys.stderr)
        sys.exit(1)

    print(f"Starting pipeline run '{config.run_id}' for objective {objective_id}...")
    context = orchestrator.run(subject_id, module_id, objective_id)
    
    # Check if the final result was successful
    final_stage = context.current_stage
    print(f"Pipeline finished at stage '{final_stage.value}'.")

if __name__ == "__main__":
    main()
