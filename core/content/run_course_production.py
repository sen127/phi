import os
import sys
import json
import argparse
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
    StageState,
    BatchRunState
)
from curriculum_builder.state_store import StateStore
from course_orchestrator import CourseOrchestrator

def parse_curriculum_objectives(curriculum_path: str) -> List[Dict[str, Any]]:
    """
    Parse outline JSON deterministically.
    Returns a list of dicts with keys: subject_id, module_id, objective_id, statement.
    """
    if not os.path.exists(curriculum_path):
        raise FileNotFoundError(f"Curriculum outline not found at: {curriculum_path}")

    with open(curriculum_path, "r", encoding="utf-8") as f:
        outline = json.load(f)

    objectives = []
    # Deterministic walking of subjects, topics, modules, objectives
    for subject in outline.get("subjects", []):
        subject_id = subject.get("subject_id")
        for topic in subject.get("topics", []):
            for lm in topic.get("learning_modules", []):
                module_id = lm.get("learning_module_id")
                for obj in lm.get("learning_objectives", []):
                    objective_id = obj.get("learning_objective_id")
                    objectives.append({
                        "subject_id": subject_id,
                        "module_id": module_id,
                        "objective_id": objective_id,
                        "statement": obj.get("statement")
                    })
    return objectives

def main():
    parser = argparse.ArgumentParser(description="Curriculum Builder Autonomous Course Runner")
    
    # Scope and flow configuration
    parser.add_argument("--config", help="Path to JSON configuration file")
    parser.add_argument("--course-id")
    parser.add_argument("--course-type", choices=[t.value for t in CourseType])
    parser.add_argument("--curriculum-version")
    parser.add_argument("--curriculum-source-type", choices=[s.value for s in CurriculumSourceType])
    parser.add_argument("--curriculum-path")
    parser.add_argument("--evidence-map-path")
    
    # Filtering / Scope flags
    parser.add_argument("--subject-id", help="Scope run to single subject")
    parser.add_argument("--module-id", help="Scope run to single module")
    parser.add_argument("--objective-id", help="Scope run to single objective")
    
    # Runner behaviors
    parser.add_argument("--continue-on-failure", action="store_true", default=None, help="Continue processing remaining objectives if one fails")
    parser.add_argument("--fail-fast", action="store_true", default=None, help="Stop execution immediately on first objective failure")
    parser.add_argument("--max-retries", type=int, default=1, help="Max execution attempts per objective")
    
    # Common orchestrator settings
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
    
    # Execution mode flags
    parser.add_argument("--resume", action="store_true", default=None)
    parser.add_argument("--dry-run", action="store_true", default=None)
    parser.add_argument("--write", action="store_true", default=None)
    parser.add_argument("--domain-profile", default=None)
    parser.add_argument("--allow-weak-evidence", action="store_true", default=None)
    parser.add_argument("--use-section-graph", action="store_true", default=None, help="Enable section-based autonomous lesson production")
    
    # Escalation configuration flags
    parser.add_argument("--escalation-enabled", action="store_true", default=None, help="Enable optional cloud escalation for failed repairs")
    parser.add_argument("--escalation-provider", default=None, help="Cloud provider name for escalation")
    parser.add_argument("--escalation-model", default=None, help="Cloud model name for escalation")
    parser.add_argument("--max-escalation-attempts", type=int, default=None, help="Max repair attempts during escalation phase")
    parser.add_argument("--escalation-timeout", type=int, default=None, help="Timeout in seconds for escalation calls")
    parser.add_argument("--escalation-cost-limit", type=float, default=None, help="Optional cost/token limit for escalation")

    args = parser.parse_args()

    # Load defaults from config if provided
    config_data = {}
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            config_data = json.load(f)

    # Build local helper to merge CLI and JSON config
    def get_local_val(key, default):
        cli_val = getattr(args, key, None)
        if cli_val is not None:
            return cli_val
        return config_data.get(key, default)

    # Map enums
    course_type_str = get_local_val("course_type", "CFA")
    course_type = CourseType(course_type_str)
    
    src_type_str = get_local_val("curriculum_source_type", "AUTHORITATIVE")
    src_type = CurriculumSourceType(src_type_str)

    provider_name = get_local_val("provider", "ollama_local")
    provider_config = config_data.get("provider_config", {})
    provider_config["provider"] = provider_name

    write_flag = get_local_val("write", False)
    dry_run_flag = get_local_val("dry_run", True)
    if write_flag:
        dry_run_flag = False

    config = CourseConfig(
        course_id=get_local_val("course_id", "cfa_2027_l1"),
        course_type=course_type,
        curriculum_version=get_local_val("curriculum_version", "2027"),
        curriculum_source_type=src_type,
        curriculum_path=get_local_val("curriculum_path", "outline.json"),
        evidence_map_path=get_local_val("evidence_map_path", "evidence_map.jsonl"),
        output_dir=get_local_val("output_dir", "exports"),
        checkpoint_db_path=get_local_val("checkpoint_db_path", "exports/curriculum_builder_state.sqlite"),
        run_id=get_local_val("run_id", "default"),
        dry_run=dry_run_flag,
        write=write_flag,
        resume=get_local_val("resume", False),
        use_section_graph=get_local_val("use_section_graph", False),
        questions_per_objective=get_local_val("questions_per_objective", 8),
        lesson_model=get_local_val("lesson_model", "phi:latest"),
        question_model=get_local_val("question_model", "phi:latest"),
        repair_model=get_local_val("repair_model", "phi:latest"),
        critic_model=get_local_val("critic_model", "phi:latest"),
        provider_config=provider_config,
        max_attempts_per_stage=get_local_val("max_attempts_per_stage", 2),
        max_total_repairs_per_objective=get_local_val("max_total_repairs_per_objective", 3),
        concurrency=get_local_val("concurrency", 1),
        allowed_evidence_strengths=config_data.get("allowed_evidence_strengths", ["strong", "moderate"]),
        weak_evidence_allowed=get_local_val("allow_weak_evidence", False),
        approved_output_protection=config_data.get("approved_output_protection", True),
        domain_profile=get_local_val("domain_profile", "finance" if course_type_str in ("CFA", "CSC") else "generic"),
        escalation_enabled=get_local_val("escalation_enabled", False),
        escalation_provider=get_local_val("escalation_provider", None),
        escalation_model=get_local_val("escalation_model", None),
        max_escalation_attempts=get_local_val("max_escalation_attempts", 1),
        escalation_timeout=get_local_val("escalation_timeout", 300),
        escalation_cost_limit=get_local_val("escalation_cost_limit", None)
    )

    # Runner control flags
    # If fail_fast is enabled, continue_on_failure defaults to False unless explicitly overridden.
    fail_fast = get_local_val("fail_fast", False)
    continue_on_failure = get_local_val("continue_on_failure", not fail_fast)
    if fail_fast:
        continue_on_failure = False

    max_retries = get_local_val("max_retries", 1)
    if max_retries < 1:
        max_retries = 1

    # Ensure output folders exist
    db_dir = os.path.dirname(config.checkpoint_db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)

    state_store = StateStore(config.checkpoint_db_path)

    # Parse and filter outline objectives
    try:
        all_objectives = parse_curriculum_objectives(config.curriculum_path)
    except Exception as e:
        print(f"Error parsing curriculum file: {e}", file=sys.stderr)
        sys.exit(1)

    # Filter deterministically
    filter_subject = get_local_val("subject_id", None)
    filter_module = get_local_val("module_id", None)
    filter_objective = get_local_val("objective_id", None)

    objectives_to_run = []
    for obj in all_objectives:
        if filter_subject and obj["subject_id"] != filter_subject:
            continue
        if filter_module and obj["module_id"] != filter_module:
            continue
        if filter_objective and obj["objective_id"] != filter_objective:
            continue
        objectives_to_run.append(obj)

    print(f"Autonomous Runner: Found {len(all_objectives)} total objectives. Filtered to {len(objectives_to_run)} target objectives.")

    summary = {
        "run_id": config.run_id,
        "course_id": config.course_id,
        "curriculum_path": config.curriculum_path,
        "started_at": time.strftime('%Y-%m-%d %H:%M:%S'),
        "dry_run": config.dry_run,
        "write": config.write,
        "resume": config.resume,
        "total_targets": len(objectives_to_run),
        "succeeded_count": 0,
        "failed_count": 0,
        "blocked_count": 0,
        "resumed_count": 0,
        "skipped_count": 0,
        "details": [],
        "course_aggregates": {
            "total_objectives": len(objectives_to_run),
            "completed": 0,
            "blocked": 0,
            "failed": 0,
            "retried": 0,
            "published": 0,
            "question_totals": 0,
            "rejection_reasons": {},
            "evidence_strength_distribution": {}
        }
    }

    orchestrator = CourseOrchestrator(config)

    for idx, obj in enumerate(objectives_to_run):
        subject_id = obj["subject_id"]
        module_id = obj["module_id"]
        objective_id = obj["objective_id"]

        print(f"\n[{idx+1}/{len(objectives_to_run)}] Processing Objective: {objective_id} (Module: {module_id}, Subject: {subject_id})")

        # 1. Resume check: check if the objective is already fully completed (PUBLISHED)
        if config.resume:
            existing_batch = state_store.get_batch_state(
                run_id=config.run_id,
                course_id=config.course_id,
                subject_id=subject_id,
                module_id=module_id,
                objective_id=objective_id
            )
            if existing_batch and existing_batch.final_status == StageStatus.PUBLISHED.value:
                print(f"Objective {objective_id} already fully completed/published in a previous run. Skipping.")
                summary["skipped_count"] += 1
                summary["resumed_count"] += 1
                summary["details"].append({
                    "subject_id": subject_id,
                    "module_id": module_id,
                    "objective_id": objective_id,
                    "status": "RESUMED",
                    "attempts": existing_batch.attempt_count,
                    "final_stage": existing_batch.final_stage,
                    "reason_code": existing_batch.reason_code,
                    "artifact_hash": existing_batch.artifact_hash,
                    "publication_eligibility": existing_batch.publication_eligibility,
                    "export_status": existing_batch.export_status
                })
                
                # Update course level aggregates for skipped objective
                summary["course_aggregates"]["completed"] += 1
                if existing_batch.export_status == "PUBLISHED":
                    summary["course_aggregates"]["published"] += 1
                if existing_batch.attempt_count > 1:
                    summary["course_aggregates"]["retried"] += 1
                
                # Retrieve evidence strength and question count from stored artifacts
                try:
                    assess_state = state_store.get_state(
                        run_id=config.run_id,
                        provider=config.provider_config.get("provider", "ollama_local"),
                        model=config.lesson_model,
                        course_id=config.course_id,
                        module_id=module_id,
                        objective_id=objective_id,
                        stage=StageName.ASSESS_EVIDENCE
                    )
                    if assess_state and assess_state.artifact_path and os.path.exists(assess_state.artifact_path):
                        assess_content, _ = orchestrator.artifact_store.read_artifact(assess_state.artifact_path)
                        ev_strength = assess_content.get("overall_strength", "unknown")
                        summary["course_aggregates"]["evidence_strength_distribution"][ev_strength] = \
                            summary["course_aggregates"]["evidence_strength_distribution"].get(ev_strength, 0) + 1
                    
                    val_state = state_store.get_state(
                        run_id=config.run_id,
                        provider=config.provider_config.get("provider", "ollama_local"),
                        model=config.question_model,
                        course_id=config.course_id,
                        module_id=module_id,
                        objective_id=objective_id,
                        stage=StageName.VALIDATE_QUESTIONS
                    )
                    if val_state and val_state.artifact_path and os.path.exists(val_state.artifact_path):
                        val_content, _ = orchestrator.artifact_store.read_artifact(val_state.artifact_path)
                        accepted_qs = val_content.get("accepted_questions", [])
                        summary["course_aggregates"]["question_totals"] += len(accepted_qs)
                except Exception:
                    pass
                continue

        # 2. Run the orchestrator with retries
        success = False
        attempt = 0
        context = None
        
        while attempt < max_retries and not success:
            attempt += 1
            print(f"Attempt {attempt}/{max_retries} for objective {objective_id}...")
            try:
                context = orchestrator.run(subject_id, module_id, objective_id)
                
                if context and context.latest_result:
                    if context.latest_result.success:
                        success = True
            except Exception as e:
                print(f"Execution error on attempt {attempt}: {e}", file=sys.stderr)

        # 3. Retrieve final details of run
        final_stage_val = StageName.LOAD_CURRICULUM.value
        final_status_val = StageStatus.FAILED.value
        reason_code_val = "UNKNOWN_FAILURE"
        art_hash_val = None
        pub_eligibility = False
        export_status_val = "FAILED"

        if context and context.latest_result:
            final_stage_val = context.latest_result.stage.value
            final_status_val = context.latest_result.status.value
            reason_code_val = context.latest_result.failure_category.value if context.latest_result.failure_category else None
            art_hash_val = context.latest_result.artifact_hash
            
            # Check publication eligibility from context artifact paths
            pub_gate_path = context.artifact_paths.get(StageName.PUBLICATION_GATE.value)
            if pub_gate_path and os.path.exists(pub_gate_path):
                pub_eligibility = True
            
            # Export status
            export_path = context.artifact_paths.get(StageName.EXPORT_PACKAGE.value)
            if export_path and os.path.exists(export_path) and not config.dry_run:
                export_status_val = "PUBLISHED"
            elif context.latest_result.stage == StageName.EXPORT_PACKAGE:
                export_status_val = context.latest_result.status.value
            else:
                export_status_val = "FAILED" if not success else "PENDING"

        outcome = "FAILED"
        if success:
            outcome = "SUCCESS"
            summary["succeeded_count"] += 1
            print(f"Objective {objective_id} succeeded.")
        else:
            is_blocked = False
            if context and context.latest_result:
                lr = context.latest_result
                if lr.status in (StageStatus.UNRESOLVED, StageStatus.NOT_IMPLEMENTED, StageStatus.REPAIR_REQUIRED):
                    is_blocked = True
                elif lr.failure_category in (
                    FailureCategory.INSUFFICIENT_EVIDENCE,
                    FailureCategory.NOT_IMPLEMENTED
                ):
                    is_blocked = True
            
            if is_blocked:
                outcome = "BLOCKED"
                summary["blocked_count"] += 1
                print(f"Objective {objective_id} blocked.")
            else:
                outcome = "FAILED"
                summary["failed_count"] += 1
                print(f"Objective {objective_id} failed.")

        # 4. Save Batch Run State to DB
        batch_state = BatchRunState(
            run_id=config.run_id,
            course_id=config.course_id,
            subject_id=subject_id,
            module_id=module_id,
            objective_id=objective_id,
            attempt_count=attempt,
            final_stage=final_stage_val,
            final_status=final_status_val,
            reason_code=reason_code_val,
            artifact_hash=art_hash_val,
            publication_eligibility=pub_eligibility,
            export_status=export_status_val
        )
        state_store.set_batch_state(batch_state)

        # Extract detailed metrics
        gen_attempts = 0
        rep_attempts = 0
        schema_fails = 0
        det_val_fails = 0
        sem_rev_fails = 0
        q_count_req = config.questions_per_objective
        q_count_val = 0
        q_count_rej = 0
        evidence_strength_val = "unknown"

        if context:
            gen_attempts = context.attempt_counts.get(StageName.GENERATE_QUESTIONS.value, 0)
            rep_attempts = context.attempt_counts.get(StageName.REPAIR_QUESTIONS.value, 0)
            if rep_attempts > 0:
                schema_fails = rep_attempts
            
            if context.validation_results:
                det_val_fails = len(context.validation_results.get("errors", []))
                q_count_val = len(context.validation_results.get("accepted_questions", []))
                q_count_rej = len(context.validation_results.get("rejected_questions", []))
                
            evidence_strength_val = context.evidence_strength or "unknown"
            sem_rev_fails = context.attempt_counts.get(StageName.REPAIR_LESSON.value, 0)

        # Record objective summary
        obj_summary = {
            "subject_id": subject_id,
            "module_id": module_id,
            "objective_id": objective_id,
            "status": outcome,
            "attempts": attempt,
            "final_stage": final_stage_val,
            "reason_code": reason_code_val,
            "artifact_hash": art_hash_val,
            "publication_eligibility": pub_eligibility,
            "export_status": export_status_val,
            "metrics": {
                "generation_attempts": gen_attempts,
                "repair_attempts": rep_attempts,
                "schema_failures": schema_fails,
                "deterministic_validation_failures": det_val_fails,
                "semantic_review_failures": sem_rev_fails,
                "question_count_requested": q_count_req,
                "question_count_validated": q_count_val,
                "question_count_rejected": q_count_rej,
                "final_publication_eligibility": pub_eligibility,
                "evidence_strength": evidence_strength_val
            }
        }
        summary["details"].append(obj_summary)

        # Update course level aggregates
        if outcome == "SUCCESS":
            summary["course_aggregates"]["completed"] += 1
        elif outcome == "BLOCKED":
            summary["course_aggregates"]["blocked"] += 1
        else:
            summary["course_aggregates"]["failed"] += 1

        if attempt > 1 or rep_attempts > 0 or sem_rev_fails > 0:
            summary["course_aggregates"]["retried"] += 1

        if export_status_val == "PUBLISHED" and not config.dry_run:
            summary["course_aggregates"]["published"] += 1

        summary["course_aggregates"]["question_totals"] += q_count_val

        summary["course_aggregates"]["evidence_strength_distribution"][evidence_strength_val] = \
            summary["course_aggregates"]["evidence_strength_distribution"].get(evidence_strength_val, 0) + 1

        if context and context.validation_results:
            diagnostics = context.validation_results.get("question_diagnostics", {})
            for lid, diag in diagnostics.items():
                reasons = diag.get("rejection_reasons", {})
                for reason, count in reasons.items():
                    summary["course_aggregates"]["rejection_reasons"][reason] = \
                        summary["course_aggregates"]["rejection_reasons"].get(reason, 0) + count

        if not success and fail_fast:
            print("Fail-fast enabled: terminating batch run due to objective failure.")
            break

    summary["completed_at"] = time.strftime('%Y-%m-%d %H:%M:%S')

    # Save summary report
    os.makedirs(os.path.join(config.output_dir, "runs", config.run_id), exist_ok=True)
    summary_path = os.path.join(config.output_dir, "runs", config.run_id, "course_run_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Print summary output
    print("\n" + "="*50)
    print("BATCH RUN SUMMARY REPORT")
    print(f"Run ID: {summary['run_id']}")
    print(f"Course ID: {summary['course_id']}")
    print(f"Targets Run/Total: {summary['succeeded_count'] + summary['failed_count'] + summary['blocked_count']}/{summary['total_targets']}")
    print(f"Succeeded: {summary['succeeded_count']}")
    print(f"Failed: {summary['failed_count']}")
    print(f"Blocked: {summary['blocked_count']}")
    print(f"Resumed (Skipped): {summary['resumed_count']}")
    print(f"Report JSON written to: {summary_path}")
    print("="*50)

    # Exit with code 1 if there was any failure and fail-fast or no continue-on-failure was set
    if summary["failed_count"] > 0 or summary["blocked_count"] > 0:
        sys.exit(1)
    else:
        sys.exit(0)

if __name__ == "__main__":
    main()
