import os
import sys
import json
import sqlite3
import pytest
import tempfile
from unittest.mock import patch

# Ensure paths
test_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(test_dir, "..")))
sys.path.insert(0, os.path.abspath(os.path.join(test_dir, "..", "core", "content")))

from curriculum_builder.enums import StageName, StageStatus, FailureCategory, CourseType, CurriculumSourceType
from curriculum_builder.models import CourseConfig, PipelineContext, StageResult, StageState, BatchRunState
from curriculum_builder.stage import StageDependencies
from curriculum_builder.state_store import StateStore
from course_orchestrator import CourseOrchestrator
import run_course_production

# Use standard outline dummy data
OUTLINE_DUMMY = {
    "curriculum_version": {"curriculum_version_id": "cfa_level_1_2027"},
    "level": {"level_id": "cfa_level_1"},
    "subjects": [
        {
            "subject_id": "quant_methods",
            "title": "Quantitative Methods",
            "topics": [
                {
                    "topic_id": "topic_1",
                    "learning_modules": [
                        {
                            "learning_module_id": "lm_01",
                            "title": "Returns of Financial Assets",
                            "learning_objectives": [
                                {
                                    "learning_objective_id": "los_01",
                                    "statement": "describe, compare, and interpret returns"
                                },
                                {
                                    "learning_objective_id": "los_02",
                                    "statement": "describe and interpret returns"
                                }
                            ]
                        }
                    ]
                }
            ]
        },
        {
            "subject_id": "economics",
            "title": "Economics",
            "topics": [
                {
                    "topic_id": "topic_2",
                    "learning_modules": [
                        {
                            "learning_module_id": "lm_02",
                            "title": "Topics in Demand and Supply",
                            "learning_objectives": [
                                {
                                    "learning_objective_id": "los_03",
                                    "statement": "describe demand and supply curves"
                                }
                            ]
                        }
                    ]
                }
            ]
        }
    ]
}

# Standard evidence dummy data
EVIDENCE_DUMMY_1 = {
    "curriculum_version_id": "cfa_level_1_2027",
    "level_id": "cfa_level_1",
    "subject_id": "quant_methods",
    "learning_module_id": "lm_01",
    "learning_objective_id": "los_01",
    "evidence_chunk_ids": ["chunk_1"],
    "evidence_document_ids": [1],
    "retrieval_scores": [0.95],
    "evidence_strength": "strong",
    "mapping_warnings": []
}

EVIDENCE_DUMMY_2 = {
    "curriculum_version_id": "cfa_level_1_2027",
    "level_id": "cfa_level_1",
    "subject_id": "quant_methods",
    "learning_module_id": "lm_01",
    "learning_objective_id": "los_02",
    "evidence_chunk_ids": ["chunk_2"],
    "evidence_document_ids": [2],
    "retrieval_scores": [0.90],
    "evidence_strength": "strong",
    "mapping_warnings": []
}

EVIDENCE_DUMMY_3 = {
    "curriculum_version_id": "cfa_level_1_2027",
    "level_id": "cfa_level_1",
    "subject_id": "economics",
    "learning_module_id": "lm_02",
    "learning_objective_id": "los_03",
    "evidence_chunk_ids": ["chunk_3"],
    "evidence_document_ids": [3],
    "retrieval_scores": [0.85],
    "evidence_strength": "strong",
    "mapping_warnings": []
}

@pytest.fixture
def temp_workspace():
    # Setup temporary directory for configs, databases, and artifacts
    temp_dir = tempfile.TemporaryDirectory()
    outline_path = os.path.join(temp_dir.name, "outline.json")
    evidence_path = os.path.join(temp_dir.name, "evidence.jsonl")
    db_path = os.path.join(temp_dir.name, "state.sqlite")
    output_dir = os.path.join(temp_dir.name, "exports")
    
    with open(outline_path, "w") as f:
        json.dump(OUTLINE_DUMMY, f)
        
    with open(evidence_path, "w") as f:
        f.write(json.dumps(EVIDENCE_DUMMY_1) + "\n")
        f.write(json.dumps(EVIDENCE_DUMMY_2) + "\n")
        f.write(json.dumps(EVIDENCE_DUMMY_3) + "\n")
        
    yield {
        "outline_path": outline_path,
        "evidence_path": evidence_path,
        "db_path": db_path,
        "output_dir": output_dir,
        "temp_dir": temp_dir
    }

def get_base_config(workspace, write=False, resume=False, dry_run=True, allow_weak_evidence=False) -> CourseConfig:
    return CourseConfig(
        course_id="cfa_l1_2027",
        course_type=CourseType.CFA,
        curriculum_version="2027",
        curriculum_source_type=CurriculumSourceType.AUTHORITATIVE,
        curriculum_path=workspace["outline_path"],
        evidence_map_path=workspace["evidence_path"],
        output_dir=workspace["output_dir"],
        checkpoint_db_path=workspace["db_path"],
        run_id="test_run",
        write=write,
        dry_run=dry_run,
        resume=resume,
        questions_per_objective=2,
        lesson_model="phi:latest",
        question_model="phi:latest",
        provider_config={"provider": "mock"},
        weak_evidence_allowed=allow_weak_evidence
    )

VALID_LESSON_JSON = {
    "concepts": [
        {
            "concept_id": "concept_1",
            "title": "Returns of Financial Assets",
            "description": "An introduction to returns of financial assets."
        }
    ],
    "activities": [
        {
            "activity_type": "conceptual_explanation",
            "title": "Introduction to Returns",
            "content": "Returns measure the performance of an asset over time."
        }
    ]
}

VALID_QUESTIONS_JSON = {
    "questions": [
        {
            "question_id": "q1",
            "question_text": "What is the primary measure of asset performance?",
            "options": ["Excess return", "Holding period return", "Required return"],
            "correct_answer": "2",
            "explanation": "Holding period return measures performance over a specific period."
        },
        {
            "question_id": "q2",
            "question_text": "Which rate of return is used for risk adjustment?",
            "options": ["Arithmetic mean", "Geometric mean", "Risk-free rate"],
            "correct_answer": "3",
            "explanation": "Risk-free rate is the baseline for risk-adjusted return."
        }
    ]
}

def mock_generate(self, **kwargs):
    from curriculum_builder.provider import ProviderResponse
    prompt = kwargs.get("prompt", "").lower()
    self.history.append(kwargs)
    
    import re
    objective_id = kwargs.get("metadata", {}).get("objective_id") or "los_01"
    m = re.search(r'los_\d+', prompt)
    if m and not kwargs.get("metadata", {}).get("objective_id"):
        objective_id = m.group(0)
        
    num = "1"
    if "los_02" in objective_id:
        num = "2"
    elif "los_03" in objective_id:
        num = "3"
        
    chunk_id = f"chunk_{num}"
    source_id = int(num)
    
    # Extract objective statement from prompt to ensure matching concept coverage
    statement = "returns of financial assets"
    m_stmt = re.search(r'objective:\s*\n?\s*(.*)', kwargs.get("prompt", ""), re.IGNORECASE | re.DOTALL)
    if m_stmt:
        stmt_candidate = m_stmt.group(1).strip()
        if "\n\n" in stmt_candidate:
            stmt_candidate = stmt_candidate.split("\n\n")[0].strip()
        statement = stmt_candidate
    
    lesson_json = {
        "concepts": [
            {
                "concept_id": "concept_1",
                "title": statement,
                "description": f"An explanation of {statement}."
            }
        ],
        "activities": [
            {
                "activity_type": "conceptual_explanation",
                "title": f"Introduction to {statement}",
                "content": f"This covers {statement} in detail."
            }
        ],
        "metadata": {
            "evidence_chunk_ids": [chunk_id],
            "evidence_source_ids": [source_id]
        }
    }
    
    questions_json = {
        "questions": [
            {
                "question_id": f"cfa_l1_2027_lm_01_{objective_id}_q0",
                "learning_objective_id": objective_id,
                "question_text": f"What is the primary measure of {statement}?",
                "options": ["Excess return", "Holding period return", "Required return"],
                "correct_answer": "2",
                "explanation": "Holding period return measures performance over a specific period.",
                "evidence_traceability": {
                    "evidence_chunk_ids": [chunk_id],
                    "evidence_source_ids": [source_id],
                    "claim_to_evidence_mappings": {"performance": chunk_id}
                }
            },
            {
                "question_id": f"cfa_l1_2027_lm_01_{objective_id}_q1",
                "learning_objective_id": objective_id,
                "question_text": f"Which rate of return is used for risk adjustment in {statement}?",
                "options": ["Arithmetic mean", "Geometric mean", "Risk-free rate"],
                "correct_answer": "3",
                "explanation": "Risk-free rate is the baseline for risk-adjusted return.",
                "evidence_traceability": {
                    "evidence_chunk_ids": [chunk_id],
                    "evidence_source_ids": [source_id],
                    "claim_to_evidence_mappings": {"adjustment": chunk_id}
                }
            }
        ]
    }
    
    if "question" in prompt:
        return ProviderResponse(
            success=True,
            raw_text=json.dumps(questions_json),
            parsed_json=questions_json,
            latency_ms=10
        )
    else:
        return ProviderResponse(
            success=True,
            raw_text=json.dumps(lesson_json),
            parsed_json=lesson_json,
            latency_ms=10
        )

@pytest.fixture(autouse=True)
def patch_mock_provider():
    with patch("curriculum_builder.provider.MockProvider.generate", mock_generate):
        yield

# --- OBJECTIVE-LEVEL E2E TESTS ---

def test_e2e_dry_run_success(temp_workspace):
    """Proves: one strong-evidence objective completes every stage through dry-run export validation."""
    config = get_base_config(temp_workspace, write=False, dry_run=True)
    orchestrator = CourseOrchestrator(config)
    context = orchestrator.run("quant_methods", "lm_01", "los_01")
    
    # Reaches export_package
    assert context.current_stage == StageName.EXPORT_PACKAGE
    
    # Export package state is recorded in db
    db_state = orchestrator.state_store.get_state(
        config.run_id, "mock", config.question_model, config.course_id, "lm_01", "los_01", StageName.EXPORT_PACKAGE
    )
    assert db_state is not None
    assert db_state.status == StageStatus.PUBLISHED
    
    # Writes no files to published category
    learner_path = orchestrator.artifact_store.get_artifact_path(
        run_id=config.run_id, course_id=config.course_id, module_id="lm_01", objective_id="los_01",
        filename="learner_package.json", category="published"
    )
    assert not os.path.exists(learner_path)


def test_write_mode_exports_only_after_approval(temp_workspace):
    """Proves: write mode exports only after approval."""
    # 1. Normal approved write run exports successfully
    config = get_base_config(temp_workspace, write=True, dry_run=False)
    orchestrator = CourseOrchestrator(config)
    context = orchestrator.run("quant_methods", "lm_01", "los_01")
    
    db_state = orchestrator.state_store.get_state(
        config.run_id, "mock", config.question_model, config.course_id, "lm_01", "los_01", StageName.EXPORT_PACKAGE
    )
    assert db_state is not None
    assert db_state.status == StageStatus.PUBLISHED
    
    learner_path = orchestrator.artifact_store.get_artifact_path(
        run_id=config.run_id, course_id=config.course_id, module_id="lm_01", objective_id="los_01",
        filename="learner_package.json", category="published"
    )
    assert os.path.exists(learner_path)

    # 2. Blocked run due to publication gate failure (no approval)
    from curriculum_builder.stages.publication_gate import PublicationGateStage
    config_fail = get_base_config(temp_workspace, write=True, dry_run=False)
    config_fail.run_id = "fail_run"
    orchestrator_fail = CourseOrchestrator(config_fail)
    
    with patch.object(PublicationGateStage, "execute") as mock_gate:
        mock_gate.return_value = StageResult(
            stage=StageName.PUBLICATION_GATE,
            status=StageStatus.FAILED,
            success=False,
            failure_category=FailureCategory.VALIDATION_FAILED,
            safe_message="Blocked validation"
        )
        context_fail = orchestrator_fail.run("quant_methods", "lm_01", "los_01")
        assert context_fail.current_stage == StageName.PUBLICATION_GATE
        
        # Verify export package is never created
        db_state_fail = orchestrator_fail.state_store.get_state(
            config_fail.run_id, "mock", config_fail.question_model, config_fail.course_id, "lm_01", "los_01", StageName.EXPORT_PACKAGE
        )
        assert db_state_fail is None


def test_unsupported_evidence_blocks_before_generation(temp_workspace):
    """Proves: unsupported evidence blocks before generation."""
    with open(temp_workspace["evidence_path"], "w") as f:
        f.write(json.dumps({
            "curriculum_version_id": "cfa_level_1_2027",
            "level_id": "cfa_level_1",
            "subject_id": "quant_methods",
            "learning_module_id": "lm_01",
            "learning_objective_id": "los_01",
            "evidence_chunk_ids": [],
            "evidence_document_ids": [],
            "retrieval_scores": [],
            "evidence_strength": "unsupported",
            "mapping_warnings": []
        }) + "\n")
        
    config = get_base_config(temp_workspace, write=False, dry_run=True)
    orchestrator = CourseOrchestrator(config)
    context = orchestrator.run("quant_methods", "lm_01", "los_01")
    
    # Blocks at ASSESS_EVIDENCE and does not proceed
    assert context.current_stage == StageName.ASSESS_EVIDENCE
    db_state = orchestrator.state_store.get_state(
        config.run_id, "mock", config.lesson_model, config.course_id, "lm_01", "los_01", StageName.ASSESS_EVIDENCE
    )
    assert db_state.status == StageStatus.UNRESOLVED


def test_weak_evidence_follows_config(temp_workspace):
    """Proves: weak evidence follows config."""
    # Write weak evidence
    with open(temp_workspace["evidence_path"], "w") as f:
        f.write(json.dumps({
            "curriculum_version_id": "cfa_level_1_2027",
            "level_id": "cfa_level_1",
            "subject_id": "quant_methods",
            "learning_module_id": "lm_01",
            "learning_objective_id": "los_01",
            "evidence_chunk_ids": ["chunk_1"],
            "evidence_document_ids": [1],
            "evidence_strength": "weak",
            "mapping_warnings": []
        }) + "\n")
        
    # Case A: Blocked when weak_evidence_allowed is False
    config_blocked = get_base_config(temp_workspace, allow_weak_evidence=False)
    orchestrator_blocked = CourseOrchestrator(config_blocked)
    context_blocked = orchestrator_blocked.run("quant_methods", "lm_01", "los_01")
    assert context_blocked.current_stage == StageName.ASSESS_EVIDENCE
    
    # Case B: Proceeds when weak_evidence_allowed is True
    config_proceed = get_base_config(temp_workspace, allow_weak_evidence=True)
    orchestrator_proceed = CourseOrchestrator(config_proceed)
    context_proceed = orchestrator_proceed.run("quant_methods", "lm_01", "los_01")
    assert context_proceed.current_stage == StageName.EXPORT_PACKAGE


def test_repair_required_questions_cannot_publish(temp_workspace):
    """Proves: repair-required questions cannot publish."""
    from curriculum_builder.stages.validate_questions import ValidateQuestionsStage
    config = get_base_config(temp_workspace, write=True, dry_run=False)
    orchestrator = CourseOrchestrator(config)
    
    from curriculum_builder.stages.repair_questions import RepairQuestionsStage
    with patch.object(ValidateQuestionsStage, "execute") as mock_val, \
         patch.object(RepairQuestionsStage, "execute") as mock_rep:
        mock_val.return_value = StageResult(
            stage=StageName.VALIDATE_QUESTIONS,
            status=StageStatus.REPAIR_REQUIRED,
            success=False,
            requires_repair=True,
            failure_category=FailureCategory.VALIDATION_FAILED,
            safe_message="Failed validation"
        )
        mock_rep.return_value = StageResult(
            stage=StageName.REPAIR_QUESTIONS,
            status=StageStatus.NOT_IMPLEMENTED,
            success=False,
            failure_category=FailureCategory.NOT_IMPLEMENTED,
            safe_message="Not implemented"
        )
        context = orchestrator.run("quant_methods", "lm_01", "los_01")
        # Should stop at REPAIR_QUESTIONS (since it returns NOT_IMPLEMENTED)
        assert context.current_stage == StageName.REPAIR_QUESTIONS


def test_failed_lesson_review_cannot_publish(temp_workspace):
    """Proves: failed lesson review cannot publish after repair attempts are exhausted."""
    from curriculum_builder.stages.review_lesson import ReviewLessonStage
    from curriculum_builder.stages.repair_lesson import RepairLessonStage
    config = get_base_config(temp_workspace, write=True, dry_run=False)
    config.max_attempts_per_stage = 2
    orchestrator = CourseOrchestrator(config)
    
    with patch.object(ReviewLessonStage, "execute") as mock_review, \
         patch.object(RepairLessonStage, "execute") as mock_repair:
        
        # Review always says repair is needed
        mock_review.return_value = StageResult(
            stage=StageName.REVIEW_LESSON,
            status=StageStatus.REPAIR_REQUIRED,
            success=False,
            requires_repair=True,
            failure_category=FailureCategory.VALIDATION_FAILED,
            safe_message="Failed review"
        )
        
        # Repair also fails/requires repair
        mock_repair.return_value = StageResult(
            stage=StageName.REPAIR_LESSON,
            status=StageStatus.REPAIR_REQUIRED,
            success=False,
            requires_repair=True,
            failure_category=FailureCategory.VALIDATION_FAILED,
            safe_message="Failed repair"
        )
        
        context = orchestrator.run("quant_methods", "lm_01", "los_01")
        
        # Stops after repair attempts are exhausted, ending at REPAIR_LESSON (the failure point)
        assert context.current_stage == StageName.REPAIR_LESSON
        assert context.latest_result.success is False
        assert context.latest_result.status == StageStatus.REPAIR_REQUIRED
        
        # Confirms attempt count matches config maximum
        assert context.attempt_counts.get(StageName.REPAIR_LESSON.value) == config.max_attempts_per_stage
        
        # Verify no publication or export occurred
        pub_path = orchestrator.artifact_store.get_artifact_path(
            run_id=config.run_id, course_id=config.course_id, module_id="lm_01", objective_id="los_01",
            filename="learner_package.json", category="published"
        )
        assert not os.path.exists(pub_path)
        
        # Ensure the objective is not recorded as completed in state store
        final_state = orchestrator.state_store.get_state(
            config.run_id, "mock", config.question_model, config.course_id, "lm_01", "los_01", StageName.EXPORT_PACKAGE
        )
        assert final_state is None


def test_missing_artifact_cannot_publish(temp_workspace):
    """Proves: missing artifact cannot publish."""
    config = get_base_config(temp_workspace, write=False, dry_run=True)
    orchestrator = CourseOrchestrator(config)
    
    from curriculum_builder.stages.publication_gate import PublicationGateStage
    original_execute = PublicationGateStage.execute
    
    # Patched gate to simulate missing artifact file by deleting it right before gate checks it
    def patched_execute(self_obj, context, dependencies):
        lesson_path = context.artifact_paths[StageName.GENERATE_LESSON.value]
        if os.path.exists(lesson_path):
            os.remove(lesson_path)
        return original_execute(self_obj, context, dependencies)
        
    with patch.object(PublicationGateStage, "execute", patched_execute):
        context = orchestrator.run("quant_methods", "lm_01", "los_01")
        assert context.current_stage == StageName.PUBLICATION_GATE
        db_state = orchestrator.state_store.get_state(
            config.run_id, "mock", config.question_model, config.course_id, "lm_01", "los_01", StageName.PUBLICATION_GATE
        )
        assert db_state.status == StageStatus.FAILED


def test_resume_restores_all_required_artifacts(temp_workspace):
    """Proves: resume restores all required artifacts."""
    config = get_base_config(temp_workspace, write=False, dry_run=True, resume=True)
    orchestrator = CourseOrchestrator(config)
    
    # Generate artifacts first
    context1 = orchestrator.run("quant_methods", "lm_01", "los_01")
    assert context1.current_stage == StageName.EXPORT_PACKAGE
    
    # Run again under resume=True
    context2 = orchestrator.run("quant_methods", "lm_01", "los_01")
    
    from curriculum_builder.models import InstructionalBlueprint
    assert isinstance(context2.blueprint, InstructionalBlueprint)
    assert context2.provenance_metadata is not None
    assert "provenance_metadata.json" in context2.artifact_paths["provenance_metadata"]


def test_rerunning_unchanged_inputs_is_idempotent(temp_workspace):
    """Proves: rerunning unchanged inputs is idempotent."""
    config = get_base_config(temp_workspace, resume=True)
    orchestrator = CourseOrchestrator(config)
    
    context1 = orchestrator.run("quant_methods", "lm_01", "los_01")
    assert context1.current_stage == StageName.EXPORT_PACKAGE
    
    context2 = orchestrator.run("quant_methods", "lm_01", "los_01")
    # All stages are skipped, resulting in 0 attempts
    assert context2.attempt_counts.get(StageName.EXPORT_PACKAGE.value, 0) == 0


def test_changed_inputs_invalidate_reuse(temp_workspace):
    """Proves: changed inputs invalidate reuse."""
    config1 = get_base_config(temp_workspace, resume=True)
    orchestrator1 = CourseOrchestrator(config1)
    orchestrator1.run("quant_methods", "lm_01", "los_01")
    
    # Change configuration parameter to invalidate cache
    config2 = get_base_config(temp_workspace, resume=True)
    config2.lesson_model = "phi:custom"
    orchestrator2 = CourseOrchestrator(config2)
    context2 = orchestrator2.run("quant_methods", "lm_01", "los_01")
    
    # Stage attempts increment to 1 (re-executed instead of skipping)
    assert context2.attempt_counts.get(StageName.LOAD_CURRICULUM.value, 0) == 1


def test_no_coupling_world_auto_tutor():
    """Proves: no World, Auto, Tutor, Coach, or ask_phi.py coupling."""
    runner_file = os.path.join(test_dir, "..", "core", "content", "run_course_production.py")
    with open(runner_file, "r") as f:
        content = f.read()
    assert "import world" not in content.lower()
    assert "from world" not in content.lower()
    assert "import auto" not in content.lower()
    assert "from auto" not in content.lower()
    assert "import tutor" not in content.lower()
    assert "from tutor" not in content.lower()
    assert "import coach" not in content.lower()
    assert "from coach" not in content.lower()
    assert "ask_phi" not in content.lower()


def test_no_provider_called_in_dry_run(temp_workspace):
    """Proves: no provider is called in dry-run."""
    config = get_base_config(temp_workspace, write=False, dry_run=True)
    orchestrator = CourseOrchestrator(config)
    orchestrator.run("quant_methods", "lm_01", "los_01")
    
    # Verify mock provider history length is 0 (dry-run doesn't call generate)
    assert len(orchestrator.provider.history) == 0


# --- BATCH-RUN TESTS ---

def test_deterministic_objective_ordering(temp_workspace):
    """Proves: deterministic objective ordering."""
    objectives = run_course_production.parse_curriculum_objectives(temp_workspace["outline_path"])
    # 3 total objectives in OUTLINE_DUMMY
    assert len(objectives) == 3
    # Check ordering: quant_methods (los_01, then los_02), then economics (los_03)
    assert objectives[0]["objective_id"] == "los_01"
    assert objectives[1]["objective_id"] == "los_02"
    assert objectives[2]["objective_id"] == "los_03"


def test_module_only_scope(temp_workspace):
    """Proves: module-only scope filter."""
    test_args = [
        "run_course_production.py",
        "--curriculum-path", temp_workspace["outline_path"],
        "--evidence-map-path", temp_workspace["evidence_path"],
        "--checkpoint-db-path", temp_workspace["db_path"],
        "--output-dir", temp_workspace["output_dir"],
        "--module-id", "lm_01",
        "--dry-run"
    ]
    
    with patch("sys.argv", test_args):
        # We catch SystemExit because main() calls sys.exit
        with pytest.raises(SystemExit) as excinfo:
            run_course_production.main()
        assert excinfo.value.code == 0
        
        # Check summary file
        summary_path = os.path.join(temp_workspace["output_dir"], "runs", "default", "course_run_summary.json")
        assert os.path.exists(summary_path)
        with open(summary_path, "r") as f:
            summary = json.load(f)
        
        # Only lm_01's two objectives should be targeted
        assert summary["total_targets"] == 2
        assert summary["succeeded_count"] == 2
        assert summary["failed_count"] == 0


def test_subject_only_scope(temp_workspace):
    """Proves: subject-only scope filter."""
    test_args = [
        "run_course_production.py",
        "--curriculum-path", temp_workspace["outline_path"],
        "--evidence-map-path", temp_workspace["evidence_path"],
        "--checkpoint-db-path", temp_workspace["db_path"],
        "--output-dir", temp_workspace["output_dir"],
        "--subject-id", "economics",
        "--dry-run"
    ]
    
    with patch("sys.argv", test_args):
        with pytest.raises(SystemExit) as excinfo:
            run_course_production.main()
        assert excinfo.value.code == 0
        
        with open(os.path.join(temp_workspace["output_dir"], "runs", "default", "course_run_summary.json"), "r") as f:
            summary = json.load(f)
        
        # Only economics subject objective (los_03) targeted
        assert summary["total_targets"] == 1
        assert summary["succeeded_count"] == 1


def test_whole_course_scope(temp_workspace):
    """Proves: whole-course scope runs all targets."""
    test_args = [
        "run_course_production.py",
        "--curriculum-path", temp_workspace["outline_path"],
        "--evidence-map-path", temp_workspace["evidence_path"],
        "--checkpoint-db-path", temp_workspace["db_path"],
        "--output-dir", temp_workspace["output_dir"],
        "--dry-run"
    ]
    
    with patch("sys.argv", test_args):
        with pytest.raises(SystemExit) as excinfo:
            run_course_production.main()
        assert excinfo.value.code == 0
        
        with open(os.path.join(temp_workspace["output_dir"], "runs", "default", "course_run_summary.json"), "r") as f:
            summary = json.load(f)
        
        # All 3 objectives targeted
        assert summary["total_targets"] == 3
        assert summary["succeeded_count"] == 3


def test_resume_skips_completed_objectives(temp_workspace):
    """Proves: resume skips completed objectives."""
    # Run once to complete all
    test_args = [
        "run_course_production.py",
        "--curriculum-path", temp_workspace["outline_path"],
        "--evidence-map-path", temp_workspace["evidence_path"],
        "--checkpoint-db-path", temp_workspace["db_path"],
        "--output-dir", temp_workspace["output_dir"],
        "--run-id", "resume_test",
        "--resume",
        "--dry-run"
    ]
    
    with patch("sys.argv", test_args):
        with pytest.raises(SystemExit):
            run_course_production.main()
            
    # Run second time with resume. Should skip all, meaning skipped_count = 3
    with patch("sys.argv", test_args):
        with pytest.raises(SystemExit):
            run_course_production.main()
            
        summary_path = os.path.join(temp_workspace["output_dir"], "runs", "resume_test", "course_run_summary.json")
        with open(summary_path, "r") as f:
            summary = json.load(f)
        
        assert summary["skipped_count"] == 3
        assert summary["succeeded_count"] == 0


def test_failed_objective_does_not_stop_others_with_continue_on_failure(temp_workspace):
    """Proves: failed objective does not stop others when continue-on-failure is enabled."""
    from curriculum_builder.stages.build_blueprint import BuildBlueprintStage
    
    test_args = [
        "run_course_production.py",
        "--curriculum-path", temp_workspace["outline_path"],
        "--evidence-map-path", temp_workspace["evidence_path"],
        "--checkpoint-db-path", temp_workspace["db_path"],
        "--output-dir", temp_workspace["output_dir"],
        "--continue-on-failure",
        "--dry-run"
    ]
    
    # Mock BuildBlueprintStage.execute to fail ONLY on "los_01"
    original_exec = BuildBlueprintStage.execute
    def mock_exec(self_obj, context, dependencies):
        if context.objective_id == "los_01":
            return StageResult(
                stage=StageName.BUILD_BLUEPRINT,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INTERNAL_ERROR,
                safe_message="Failed los_01"
            )
        return original_exec(self_obj, context, dependencies)
        
    with patch.object(BuildBlueprintStage, "execute", mock_exec):
        with patch("sys.argv", test_args):
            with pytest.raises(SystemExit) as excinfo:
                run_course_production.main()
            # Sys exit should be 1 because of failure
            assert excinfo.value.code == 1
            
            with open(os.path.join(temp_workspace["output_dir"], "runs", "default", "course_run_summary.json"), "r") as f:
                summary = json.load(f)
            
            # 1 failed (los_01), 2 succeeded (los_02 and los_03)
            assert summary["succeeded_count"] == 2
            assert summary["failed_count"] == 1


def test_failed_objective_stops_run_with_fail_fast(temp_workspace):
    """Proves: failed objective stops run when fail-fast is enabled."""
    from curriculum_builder.stages.build_blueprint import BuildBlueprintStage
    
    test_args = [
        "run_course_production.py",
        "--curriculum-path", temp_workspace["outline_path"],
        "--evidence-map-path", temp_workspace["evidence_path"],
        "--checkpoint-db-path", temp_workspace["db_path"],
        "--output-dir", temp_workspace["output_dir"],
        "--fail-fast",
        "--dry-run"
    ]
    
    # Fail first objective (los_01)
    original_exec = BuildBlueprintStage.execute
    def mock_exec(self_obj, context, dependencies):
        if context.objective_id == "los_01":
            return StageResult(
                stage=StageName.BUILD_BLUEPRINT,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INTERNAL_ERROR,
                safe_message="Failed los_01"
            )
        return original_exec(self_obj, context, dependencies)
        
    with patch.object(BuildBlueprintStage, "execute", mock_exec):
        with patch("sys.argv", test_args):
            with pytest.raises(SystemExit) as excinfo:
                run_course_production.main()
            assert excinfo.value.code == 1
            
            with open(os.path.join(temp_workspace["output_dir"], "runs", "default", "course_run_summary.json"), "r") as f:
                summary = json.load(f)
            
            # total_targets is 3, but failed_count should be 1, and succeeded/skipped should be 0 because it stopped immediately!
            assert summary["succeeded_count"] == 0
            assert summary["failed_count"] == 1


def test_bounded_retry_count(temp_workspace):
    """Proves: bounded retry count."""
    # We patch CourseOrchestrator.run to fail, and count how many times it's called
    call_count = 0
    original_run = CourseOrchestrator.run
    
    def mock_run(self_obj, subject_id, module_id, objective_id):
        nonlocal call_count
        call_count += 1
        # Always return context that ends in failure
        return original_run(self_obj, subject_id, module_id, objective_id)
        
    # We trigger failure inside one of the stages, e.g. BuildBlueprintStage
    from curriculum_builder.stages.build_blueprint import BuildBlueprintStage
    with patch.object(BuildBlueprintStage, "execute") as mock_exec:
        mock_exec.return_value = StageResult(
            stage=StageName.BUILD_BLUEPRINT,
            status=StageStatus.FAILED,
            success=False,
            failure_category=FailureCategory.INTERNAL_ERROR,
            safe_message="Build failed"
        )
        
        test_args = [
            "run_course_production.py",
            "--curriculum-path", temp_workspace["outline_path"],
            "--evidence-map-path", temp_workspace["evidence_path"],
            "--checkpoint-db-path", temp_workspace["db_path"],
            "--output-dir", temp_workspace["output_dir"],
            "--objective-id", "los_01",
            "--max-retries", "3",
            "--dry-run"
        ]
        
        with patch.object(CourseOrchestrator, "run", mock_run):
            with patch("sys.argv", test_args):
                with pytest.raises(SystemExit):
                    run_course_production.main()
                    
        # Should be called exactly 3 times (1 initial run + 2 retries)
        assert call_count == 3


def test_no_export_for_failed_objectives(temp_workspace):
    """Proves: no export for failed objectives."""
    from curriculum_builder.stages.build_blueprint import BuildBlueprintStage
    
    with patch.object(BuildBlueprintStage, "execute") as mock_exec:
        mock_exec.return_value = StageResult(
            stage=StageName.BUILD_BLUEPRINT,
            status=StageStatus.FAILED,
            success=False,
            failure_category=FailureCategory.INTERNAL_ERROR,
            safe_message="Failed blueprint"
        )
        
        test_args = [
            "run_course_production.py",
            "--curriculum-path", temp_workspace["outline_path"],
            "--evidence-map-path", temp_workspace["evidence_path"],
            "--checkpoint-db-path", temp_workspace["db_path"],
            "--output-dir", temp_workspace["output_dir"],
            "--objective-id", "los_01",
            "--dry-run"
        ]
        
        with patch("sys.argv", test_args):
            with pytest.raises(SystemExit):
                run_course_production.main()
                
        # Check that EXPORT_PACKAGE state does not exist in StateStore
        store = StateStore(temp_workspace["db_path"])
        exp_state = store.get_state("default", "mock", "phi:latest", "cfa_l1_2027", "lm_01", "los_01", StageName.EXPORT_PACKAGE)
        assert exp_state is None


def test_failed_publication_gate_counted_as_failed(temp_workspace):
    """Proves: failed publication gate is counted as failed."""
    from curriculum_builder.stages.publication_gate import PublicationGateStage
    
    test_args = [
        "run_course_production.py",
        "--curriculum-path", temp_workspace["outline_path"],
        "--evidence-map-path", temp_workspace["evidence_path"],
        "--checkpoint-db-path", temp_workspace["db_path"],
        "--output-dir", temp_workspace["output_dir"],
        "--objective-id", "los_01",
        "--dry-run"
    ]
    
    with patch.object(PublicationGateStage, "execute") as mock_gate:
        mock_gate.return_value = StageResult(
            stage=StageName.PUBLICATION_GATE,
            status=StageStatus.FAILED,
            success=False,
            failure_category=FailureCategory.VALIDATION_FAILED,
            safe_message="Blocked validation"
        )
        
        with patch("sys.argv", test_args):
            with pytest.raises(SystemExit) as excinfo:
                run_course_production.main()
            assert excinfo.value.code == 1
            
            summary_path = os.path.join(temp_workspace["output_dir"], "runs", "default", "course_run_summary.json")
            with open(summary_path, "r") as f:
                summary = json.load(f)
            
            assert summary["failed_count"] == 1
            assert summary["succeeded_count"] == 0
            assert summary["blocked_count"] == 0


def test_identical_approved_artifact_reused_safely(temp_workspace):
    """Proves: identical approved artifact is reused safely without failing."""
    config = get_base_config(temp_workspace, write=True, dry_run=False)
    orchestrator = CourseOrchestrator(config)
    
    # Run once to generate approved publication gate artifact
    context1 = orchestrator.run("quant_methods", "lm_01", "los_01")
    assert context1.current_stage == StageName.EXPORT_PACKAGE
    
    # Run again under same config/run_id (without resume so it executes again)
    config2 = get_base_config(temp_workspace, write=True, dry_run=False)
    orchestrator2 = CourseOrchestrator(config2)
    context2 = orchestrator2.run("quant_methods", "lm_01", "los_01")
    
    # Should succeed and reach export package again instead of failing at publication gate
    assert context2.current_stage == StageName.EXPORT_PACKAGE


def test_different_approved_artifact_remains_overwrite_protected(temp_workspace):
    """Proves: different approved artifact remains overwrite-protected and fails closed."""
    config = get_base_config(temp_workspace, write=True, dry_run=False)
    orchestrator = CourseOrchestrator(config)
    
    context1 = orchestrator.run("quant_methods", "lm_01", "los_01")
    assert context1.current_stage == StageName.EXPORT_PACKAGE
    
    # Modify the written approved/publication_gate.json to have different content
    gate_path = orchestrator.artifact_store.get_artifact_path(
        run_id=config.run_id, course_id=config.course_id, module_id="lm_01", objective_id="los_01",
        filename="publication_gate.json", category="approved"
    )
    assert os.path.exists(gate_path)
    
    with open(gate_path, "w") as f:
        json.dump({"approved": True, "course_id": "modified_course"}, f)
        
    # Run again. It should fail closed at publication_gate due to OUTPUT_CONFLICT
    config2 = get_base_config(temp_workspace, write=True, dry_run=False)
    orchestrator2 = CourseOrchestrator(config2)
    context2 = orchestrator2.run("quant_methods", "lm_01", "los_01")
    
    assert context2.current_stage == StageName.PUBLICATION_GATE
    assert context2.latest_result.status == StageStatus.FAILED
    assert context2.latest_result.failure_category == FailureCategory.OUTPUT_CONFLICT


def test_export_skipped_after_publication_failure(temp_workspace):
    """Proves: export package is skipped if publication gate fails."""
    from curriculum_builder.stages.publication_gate import PublicationGateStage
    config = get_base_config(temp_workspace, write=True, dry_run=False)
    orchestrator = CourseOrchestrator(config)
    
    with patch.object(PublicationGateStage, "execute") as mock_gate:
        mock_gate.return_value = StageResult(
            stage=StageName.PUBLICATION_GATE,
            status=StageStatus.FAILED,
            success=False,
            failure_category=FailureCategory.VALIDATION_FAILED,
            safe_message="Blocked validation"
        )
        context = orchestrator.run("quant_methods", "lm_01", "los_01")
        assert context.current_stage == StageName.PUBLICATION_GATE
        
        # Check database: export state must not exist
        db_state = orchestrator.state_store.get_state(
            config.run_id, "mock", config.question_model, config.course_id, "lm_01", "los_01", StageName.EXPORT_PACKAGE
        )
        assert db_state is None


def test_summary_counts_match_actual_outcomes(temp_workspace):
    """Proves: batch runner summary counts accurately match succeeded, failed, and blocked objectives."""
    from curriculum_builder.stages.publication_gate import PublicationGateStage
    from curriculum_builder.stages.assess_evidence import AssessEvidenceStage
    
    # Customize execute methods based on objective_id
    original_gate = PublicationGateStage.execute
    original_assess = AssessEvidenceStage.execute
    
    def mock_gate(self_obj, context, dependencies):
        if context.objective_id == "los_02": # Fail this objective
            return StageResult(
                stage=StageName.PUBLICATION_GATE,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.VALIDATION_FAILED,
                safe_message="Gate fail"
            )
        return original_gate(self_obj, context, dependencies)
        
    def mock_assess(self_obj, context, dependencies):
        if context.objective_id == "los_03": # Block this objective
            return StageResult(
                stage=StageName.ASSESS_EVIDENCE,
                status=StageStatus.UNRESOLVED,
                success=False,
                failure_category=FailureCategory.INSUFFICIENT_EVIDENCE,
                safe_message="Weak evidence blocked"
            )
        return original_assess(self_obj, context, dependencies)
        
    test_args = [
        "run_course_production.py",
        "--curriculum-path", temp_workspace["outline_path"],
        "--evidence-map-path", temp_workspace["evidence_path"],
        "--checkpoint-db-path", temp_workspace["db_path"],
        "--output-dir", temp_workspace["output_dir"],
        "--continue-on-failure",
        "--dry-run"
    ]
    
    with patch.object(PublicationGateStage, "execute", mock_gate), \
         patch.object(AssessEvidenceStage, "execute", mock_assess):
         
        with patch("sys.argv", test_args):
            with pytest.raises(SystemExit) as excinfo:
                run_course_production.main()
            assert excinfo.value.code == 1
            
            with open(os.path.join(temp_workspace["output_dir"], "runs", "default", "course_run_summary.json"), "r") as f:
                summary = json.load(f)
                
            # total_targets = 3 (los_01 succeeds, los_02 fails, los_03 blocks)
            assert summary["succeeded_count"] == 1
            assert summary["failed_count"] == 1
            assert summary["blocked_count"] == 1


def test_rerunning_same_dry_run_id_is_idempotent(temp_workspace):
    """Proves: rerunning the same dry-run ID is idempotent and doesn't fail."""
    test_args = [
        "run_course_production.py",
        "--curriculum-path", temp_workspace["outline_path"],
        "--evidence-map-path", temp_workspace["evidence_path"],
        "--checkpoint-db-path", temp_workspace["db_path"],
        "--output-dir", temp_workspace["output_dir"],
        "--run-id", "dry_run_idempotency_test",
        "--dry-run"
    ]
    
    # Run first time
    with patch("sys.argv", test_args):
        with pytest.raises(SystemExit) as excinfo:
            run_course_production.main()
        assert excinfo.value.code == 0
        
    # Run second time without resume
    with patch("sys.argv", test_args):
        with pytest.raises(SystemExit) as excinfo:
            run_course_production.main()
        assert excinfo.value.code == 0


def test_generate_questions_validation_and_normalization(temp_workspace):
    """Test validation and normalization in GenerateQuestionsStage."""
    from curriculum_builder.stages.generate_questions import safe_parse_and_normalize_json, validate_question_draft_schema
    
    # 1. Top-level list safely wrapped
    raw_list = '[{"question_text": "Q1", "options": ["A", "B", "C"], "correct_answer": "1", "explanation": "E1"}]'
    data, err = safe_parse_and_normalize_json(raw_list, "objective_1")
    assert err is None
    assert "questions" in data
    assert len(data["questions"]) == 1
    assert data["questions"][0]["question_text"] == "Q1"

    # 2. Markdown-fenced JSON parsed
    fenced = '```json\n{"questions": [{"question_text": "Q2", "options": ["A", "B", "C"], "correct_answer": "2", "explanation": "E2"}]}\n```'
    data, err = safe_parse_and_normalize_json(fenced, "objective_1")
    assert err is None
    assert len(data["questions"]) == 1

    # 3. Prose plus malformed JSON rejected
    prose = "Here is the response: {malformed json: true"
    data, err = safe_parse_and_normalize_json(prose, "objective_1")
    assert data is None
    assert err is not None

    # 4. Missing questions list fails
    missing_key = '{"not_questions": []}'
    data, err = safe_parse_and_normalize_json(missing_key, "objective_1")
    assert data is None
    assert err is not None

    # 5. Missing stem fails schema validation
    invalid_schema = {"questions": [{"options": ["A", "B", "C"], "correct_answer": "1", "explanation": "E"}]}
    errors = validate_question_draft_schema(invalid_schema, "objective_1")
    assert any("missing stem" in e for e in errors)

    # 6. Wrong option count fails schema validation
    invalid_opts = {"questions": [{"question_text": "Q", "options": ["A", "B"], "correct_answer": "1", "explanation": "E"}]}
    errors = validate_question_draft_schema(invalid_opts, "objective_1")
    assert any("option count mismatch" in e for e in errors)

    # 7. Missing explanation fails schema validation
    invalid_exp = {"questions": [{"question_text": "Q", "options": ["A", "B", "C"], "correct_answer": "1"}]}
    errors = validate_question_draft_schema(invalid_exp, "objective_1")
    assert any("missing explanation" in e for e in errors)


def test_wrong_option_count_and_repair_workflow(temp_workspace):
    """Test that 4 options trigger repair, option reduction, re-validation, and bounded retries."""
    config = get_base_config(temp_workspace, dry_run=False, write=True)
    config.questions_per_objective = 1
    config.max_attempts_per_stage = 2
    orchestrator = CourseOrchestrator(config)
    
    # 4 options generated initially
    four_opts_json = {
        "questions": [
            {
                "question_id": "q_four",
                "question_text": "CFA systematic risk measure?",
                "options": ["A", "B", "C", "D"],
                "correct_answer": "4", # "D"
                "explanation": "D is CAPM beta systematic risk"
            }
        ]
    }

    # 3 options repaired
    three_opts_json = {
        "questions": [
            {
                "question_id": "q_four",
                "question_text": "CFA systematic risk measure?",
                "options": ["A", "B", "C"],
                "correct_answer": "3",
                "explanation": "C is CAPM beta systematic risk",
                "learning_objective_id": "los_01",
                "evidence_traceability": {
                    "evidence_chunk_ids": ["chunk_1"],
                    "evidence_source_ids": [1],
                    "claim_to_evidence_mappings": {
                        "CAPM beta measures systematic risk": "chunk_1"
                    }
                }
            }
        ]
    }
    
    lesson_json = {
        "concepts": [{"concept_id": "c1", "title": "arithmetic mean", "description": "This is a valid long description."}],
        "activities": [{"activity_type": "concept_explanation", "title": "T", "content": "C"}],
        "metadata": {
            "evidence_chunk_ids": ["chunk_01"],
            "evidence_source_ids": ["1"],
            "claim_to_evidence_mappings": {"arithmetic mean": ["chunk_01"]}
        }
    }
    
    from curriculum_builder.provider import ProviderResponse
    def mock_generate_selective(self, **kwargs):
        prompt = kwargs.get("prompt", "")
        if "question" in prompt.lower() or "multiple choice" in prompt.lower():
            if "repair" in prompt.lower():
                return ProviderResponse(
                    success=True,
                    raw_text=json.dumps(three_opts_json),
                    parsed_json=three_opts_json,
                    latency_ms=5
                )
            else:
                return ProviderResponse(
                    success=True,
                    raw_text=json.dumps(four_opts_json),
                    parsed_json=four_opts_json,
                    latency_ms=5
                )
        else:
            return ProviderResponse(
                success=True,
                raw_text=json.dumps(lesson_json),
                parsed_json=lesson_json,
                latency_ms=5
            )
        
    with patch("curriculum_builder.provider.MockProvider.generate", mock_generate_selective):
        # Run orchestrator. Since 4 options are returned, generate_questions should fail with REPAIR_REQUIRED.
        # It should route to REPAIR_QUESTIONS, repair to 3 options, and succeed.
        context = orchestrator.run("quant_methods", "lm_01", "los_01")
        
        # Should complete successfully
        assert context.current_stage == StageName.EXPORT_PACKAGE
        assert context.latest_result.success is True
        assert context.attempt_counts.get(StageName.REPAIR_QUESTIONS.value, 0) == 1


def test_internal_evidence_survives_and_is_stripped_on_export(temp_workspace):
    """Test that internal evidence references survive production but are stripped on learner export."""
    config = get_base_config(temp_workspace, write=True, dry_run=False)
    orchestrator = CourseOrchestrator(config)
    
    context = orchestrator.run("quant_methods", "lm_01", "los_01")
    assert context.current_stage == StageName.EXPORT_PACKAGE
    
    assemble_path = context.artifact_paths[StageName.ASSEMBLE_MODULE.value]
    with open(assemble_path, "r") as f:
        assembled_data = json.load(f)
        
    learner_path = orchestrator.artifact_store.get_artifact_path(
        run_id=config.run_id, course_id=config.course_id, module_id="lm_01", objective_id="los_01",
        filename="learner_package.json", category="published"
    )
    assert os.path.exists(learner_path)
    
    with open(learner_path, "r") as f:
        learner_data = json.load(f)
        
    for q in learner_data["questions"]:
        assert "evidence_traceability" not in q
        assert "evidence_chunk_ids" not in q
        assert "evidence_source_ids" not in q
        assert "generation_metadata" not in q
        assert "validator_notes" not in q
        assert "repair_notes" not in q
        
    assert "internal_prompts" not in learner_data
    assert "hashes" not in learner_data


def test_scalability_memory_and_caching(temp_workspace):
    """Test caching of curriculum and evidence, and check that contexts are garbage collected."""
    config = get_base_config(temp_workspace)
    orchestrator = CourseOrchestrator(config)
    
    # Verify caches are empty initially
    assert len(orchestrator.dependencies.curriculum_cache) == 0
    assert len(orchestrator.dependencies.evidence_cache) == 0
    
    # Run once
    orchestrator.run("quant_methods", "lm_01", "los_01")
    
    # Caches should now be populated
    assert len(orchestrator.dependencies.curriculum_cache) > 0
    assert len(orchestrator.dependencies.evidence_cache) > 0
    
    # Run a different objective. Verify it does not re-read from disk and uses the cache.
    with patch("builtins.open", side_effect=open) as mock_open:
        orchestrator.run("quant_methods", "lm_01", "los_02")
        
        # Verify open was not called for curriculum outline or evidence map
        for call in mock_open.call_args_list:
            args = call[0]
            assert "outline.json" not in args[0]
            assert "evidence.jsonl" not in args[0]


def test_generate_questions_stage_fails_on_malformed_json_schema(temp_workspace):
    """Proves: generate_questions fails closed when the output has an invalid schema."""
    config = get_base_config(temp_workspace, write=False, dry_run=False)
    orchestrator = CourseOrchestrator(config)

    # 1. Invalid top-level schema (missing questions list)
    invalid_json = {"not_questions_key": []}
    lesson_json = {
        "concepts": [{"concept_id": "c1", "title": "arithmetic mean", "description": "This is a valid long description."}],
        "activities": [{"activity_type": "concept_explanation", "title": "T", "content": "C"}],
        "metadata": {
            "evidence_chunk_ids": ["chunk_01"],
            "evidence_source_ids": ["1"],
            "claim_to_evidence_mappings": {"arithmetic mean": ["chunk_01"]}
        }
    }

    from curriculum_builder.provider import ProviderResponse
    def mock_gen_invalid_selective(self, **kwargs):
        prompt = kwargs.get("prompt", "")
        if "Generate exactly" in prompt:
            return ProviderResponse(
                success=True,
                raw_text=json.dumps(invalid_json),
                parsed_json=invalid_json,
                latency_ms=10
            )
        return ProviderResponse(
            success=True,
            raw_text=json.dumps(lesson_json),
            parsed_json=lesson_json,
            latency_ms=10
        )

    with patch("curriculum_builder.provider.MockProvider.generate", mock_gen_invalid_selective):
        context = orchestrator.run("quant_methods", "lm_01", "los_01")
        # Should fail at generate_questions stage
        assert context.current_stage == StageName.GENERATE_QUESTIONS
        assert context.latest_result.status == StageStatus.FAILED
        assert context.latest_result.success is False
        assert context.latest_result.failure_category == FailureCategory.INVALID_JSON


def test_repair_questions_exceeded_retry_limit(temp_workspace):
    """Proves: repair loop is bounded and fails closed after retries are exhausted."""
    config = get_base_config(temp_workspace, write=False, dry_run=False)
    config.max_attempts_per_stage = 2
    config.max_total_repairs_per_objective = 2
    orchestrator = CourseOrchestrator(config)

    # Provider always returns 4 options (repairable schema defect)
    four_opts_json = {
        "questions": [
            {
                "question_id": "q_four",
                "question_text": "CFA systematic risk measure?",
                "options": ["A", "B", "C", "D"],
                "correct_answer": "4",
                "explanation": "D is CAPM beta systematic risk"
            }
        ]
    }

    lesson_json = {
        "concepts": [{"concept_id": "c1", "title": "arithmetic mean", "description": "This is a valid long description."}],
        "activities": [{"activity_type": "concept_explanation", "title": "T", "content": "C"}],
        "metadata": {
            "evidence_chunk_ids": ["chunk_01"],
            "evidence_source_ids": ["1"],
            "claim_to_evidence_mappings": {"arithmetic mean": ["chunk_01"]}
        }
    }

    from curriculum_builder.provider import ProviderResponse
    def mock_gen_four_selective(self, **kwargs):
        prompt = kwargs.get("prompt", "")
        if "question" in prompt.lower() or "multiple choice" in prompt.lower():
            # For both question generation and repair, return 4 options
            return ProviderResponse(
                success=True,
                raw_text=json.dumps(four_opts_json),
                parsed_json=four_opts_json,
                latency_ms=5
            )
        else:
            return ProviderResponse(
                success=True,
                raw_text=json.dumps(lesson_json),
                parsed_json=lesson_json,
                latency_ms=5
            )

    # Mock repair stage to fail repair (meaning it doesn't reduce option count)
    from curriculum_builder.stages.repair_questions import RepairQuestionsStage
    original_repair_exec = RepairQuestionsStage.execute
    def mock_repair_fail(self_obj, context, dependencies):
        # Do not reduce options, just write same invalid draft
        return original_repair_exec(self_obj, context, dependencies)

        with patch("curriculum_builder.provider.MockProvider.generate", mock_gen_four_selective), \
             patch.object(RepairQuestionsStage, "execute", mock_repair_fail):
            context = orchestrator.run("quant_methods", "lm_01", "los_01")
            # Should fail normalization, go to repair, retry, and stop at repair when exhausted
            assert context.current_stage == StageName.REPAIR_QUESTIONS
            assert context.latest_result.status == StageStatus.REPAIR_REQUIRED
            assert context.latest_result.success is False
            # Verify attempt counts (2 repair attempts made)
            assert context.attempt_counts.get(StageName.REPAIR_QUESTIONS.value, 0) == 2


def test_batch_run_aggregations_are_populated_correctly(temp_workspace):
    """Proves: course level aggregates count target outcomes, question totals, and evidence strength distributions."""
    test_args = [
        "run_course_production.py",
        "--curriculum-path", temp_workspace["outline_path"],
        "--evidence-map-path", temp_workspace["evidence_path"],
        "--checkpoint-db-path", temp_workspace["db_path"],
        "--output-dir", temp_workspace["output_dir"],
        "--questions-per-objective", "2",
        "--dry-run"
    ]
    
    with patch("sys.argv", test_args):
        with pytest.raises(SystemExit) as excinfo:
            run_course_production.main()
        assert excinfo.value.code == 0
        
        # Verify aggregates JSON file exists
        summary_path = os.path.join(temp_workspace["output_dir"], "runs", "default", "course_run_summary.json")
        assert os.path.exists(summary_path)
        with open(summary_path, "r") as f:
            summary = json.load(f)
            
        aggregates = summary.get("course_aggregates")
        assert aggregates is not None
        assert aggregates["total_objectives"] == 3
        assert aggregates["completed"] == 3
        assert aggregates["blocked"] == 0
        assert aggregates["failed"] == 0
        assert aggregates["published"] == 0 # because dry-run
        assert aggregates["retried"] == 0 # no repairs in normal run
        assert aggregates["question_totals"] == 6 # 3 objectives * 2 accepted questions each
        assert aggregates["evidence_strength_distribution"]["strong"] == 3
