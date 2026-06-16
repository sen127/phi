import os
import sys
import json
import pytest
import copy
from unittest.mock import MagicMock, patch

# Ensure paths
test_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(test_dir, "..")))
sys.path.insert(0, os.path.abspath(os.path.join(test_dir, "..", "core", "content")))

from curriculum_builder.enums import StageName, StageStatus, FailureCategory, CourseType, CurriculumSourceType
from curriculum_builder.models import CourseConfig, PipelineContext, StageResult, InstructionalBlueprint
from curriculum_builder.stage import StageDependencies
from curriculum_builder.stages.repair_questions import RepairQuestionsStage
from curriculum_builder.provider import MockProvider, ProviderResponse

@pytest.fixture
def base_test_config():
    return CourseConfig(
        course_id="test_course",
        course_type=CourseType.CUSTOM,
        curriculum_version="2027",
        curriculum_source_type=CurriculumSourceType.AUTHORITATIVE,
        curriculum_path="dummy_outline.json",
        evidence_map_path="dummy_evidence.jsonl",
        output_dir="dummy_exports",
        checkpoint_db_path="dummy_checkpoint.sqlite",
        run_id="test_run",
        dry_run=False,
        write=False
    )

@pytest.fixture
def mock_dependencies():
    mock_prov = MockProvider()
    mock_store = MagicMock()
    mock_store.write_artifact.return_value = ("dummy_path", "dummy_hash")
    mock_state = MagicMock()
    return StageDependencies(provider=mock_prov, state_store=mock_state, artifact_store=mock_store)

@pytest.fixture
def sample_context(base_test_config):
    context = PipelineContext(course_config=base_test_config)
    context.objective_id = "o"
    context.evidence_metadata = [
        {
            "evidence_chunk_ids": ["chunk_1", "chunk_2"],
            "evidence_source_ids": ["source_1"]
        }
    ]
    return context

def setup_mock_repair(mock_resolve, response_json):
    mock_prov = MagicMock()
    mock_prov.generate.return_value = ProviderResponse(
        success=True,
        parsed_json=response_json
    )
    mock_resolve.return_value = (mock_prov, "model")
    return mock_prov

# --- IDENTITY AND CARDINALITY TESTS ---

def test_repair_questions_preserves_id(sample_context, mock_dependencies):
    stage = RepairQuestionsStage()
    original_qs = {
        "questions": [
            {
                "question_id": "q1",
                "question_text": "text1",
                "options": ["A", "B", "C"],
                "correct_answer": "A",
                "explanation": "exp1",
                "learning_objective_id": "o",
                "evidence_traceability": {
                    "evidence_chunk_ids": ["chunk_1"], 
                    "evidence_source_ids": ["source_1"],
                    "claim_to_evidence_mappings": {"text1": ["chunk_1"]}
                }
            }
        ]
    }
    sample_context.normalized_question_artifact = original_qs
    
    repaired_json = {
        "questions": [
            {
                "question_id": "q1",
                "question_text": "repaired",
                "options": ["A", "B", "C"],
                "correct_answer": "A",
                "explanation": "exp",
                "learning_objective_id": "o",
                "evidence_traceability": {
                    "evidence_chunk_ids": ["chunk_1"], 
                    "evidence_source_ids": ["source_1"],
                    "claim_to_evidence_mappings": {"repaired": ["chunk_1"]}
                }
            }
        ]
    }
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        setup_mock_repair(mock_resolve, repaired_json)
        res = stage.execute(sample_context, mock_dependencies)
        assert res.success is True
        assert res.status == StageStatus.GENERATED
        assert sample_context.question_artifact["questions"][0]["question_id"] == "q1"

def test_repair_questions_rejects_changed_id(sample_context, mock_dependencies):
    stage = RepairQuestionsStage()
    sample_context.normalized_question_artifact = {"questions": [{"question_id": "q1"}]}
    repaired_json = {"questions": [{"question_id": "changed"}]}
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        setup_mock_repair(mock_resolve, repaired_json)
        res = stage.execute(sample_context, mock_dependencies)
        assert res.success is False
        assert "Missing question IDs: ['q1']" in res.safe_message

def test_repair_questions_rejects_missing_id(sample_context, mock_dependencies):
    stage = RepairQuestionsStage()
    sample_context.normalized_question_artifact = {"questions": [{"question_id": "q1"}]}
    repaired_json = {"questions": [{"question_text": "no id"}]}
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        setup_mock_repair(mock_resolve, repaired_json)
        res = stage.execute(sample_context, mock_dependencies)
        assert res.success is False
        assert "Missing question IDs: ['q1']" in res.safe_message

def test_repair_questions_rejects_extra_id(sample_context, mock_dependencies):
    stage = RepairQuestionsStage()
    sample_context.normalized_question_artifact = {"questions": [{"question_id": "q1"}]}
    repaired_json = {
        "questions": [
            {"question_id": "q1"},
            {"question_id": "extra"}
        ]
    }
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        setup_mock_repair(mock_resolve, repaired_json)
        res = stage.execute(sample_context, mock_dependencies)
        assert res.success is False
        assert "Unexpected new question IDs: ['extra']" in res.safe_message

def test_repair_questions_rejects_duplicate_id(sample_context, mock_dependencies):
    stage = RepairQuestionsStage()
    sample_context.normalized_question_artifact = {"questions": [{"question_id": "q1"}, {"question_id": "q2"}]}
    repaired_json = {
        "questions": [
            {"question_id": "q1"},
            {"question_id": "q1"}
        ]
    }
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        setup_mock_repair(mock_resolve, repaired_json)
        res = stage.execute(sample_context, mock_dependencies)
        assert res.success is False
        assert "Duplicate question IDs returned" in res.safe_message

def test_repair_questions_rejects_deleted_question(sample_context, mock_dependencies):
    stage = RepairQuestionsStage()
    sample_context.normalized_question_artifact = {"questions": [{"question_id": "q1"}, {"question_id": "q2"}]}
    repaired_json = {"questions": [{"question_id": "q1"}]}
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        setup_mock_repair(mock_resolve, repaired_json)
        res = stage.execute(sample_context, mock_dependencies)
        assert res.success is False
        assert "Missing question IDs: ['q2']" in res.safe_message

# --- EVIDENCE AND TRACEABILITY TESTS ---

def test_repair_questions_rejects_invented_chunk_id(sample_context, mock_dependencies):
    stage = RepairQuestionsStage()
    sample_context.normalized_question_artifact = {"questions": [{"question_id": "q1"}]}
    repaired_json = {
        "questions": [{
            "question_id": "q1",
            "evidence_traceability": {
                "evidence_chunk_ids": ["invented"], 
                "evidence_source_ids": ["source_1"],
                "claim_to_evidence_mappings": {"q1": ["chunk_1"]}
            }
        }]
    }
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        setup_mock_repair(mock_resolve, repaired_json)
        res = stage.execute(sample_context, mock_dependencies)
        assert res.success is False
        assert res.failure_category == FailureCategory.PROVENANCE_FAILURE
        assert "unapproved chunk IDs: ['invented']" in res.safe_message

def test_repair_questions_rejects_invented_source_id(sample_context, mock_dependencies):
    stage = RepairQuestionsStage()
    sample_context.normalized_question_artifact = {"questions": [{"question_id": "q1"}]}
    repaired_json = {
        "questions": [{
            "question_id": "q1",
            "evidence_traceability": {
                "evidence_chunk_ids": ["chunk_1"], 
                "evidence_source_ids": ["invented_source"],
                "claim_to_evidence_mappings": {"q1": ["chunk_1"]}
            }
        }]
    }
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        setup_mock_repair(mock_resolve, repaired_json)
        res = stage.execute(sample_context, mock_dependencies)
        assert res.success is False
        assert "unapproved source IDs: ['invented_source']" in res.safe_message

def test_repair_questions_rejects_empty_traceability(sample_context, mock_dependencies):
    stage = RepairQuestionsStage()
    sample_context.normalized_question_artifact = {"questions": [{"question_id": "q1"}]}
    repaired_json = {
        "questions": [{
            "question_id": "q1",
            "evidence_traceability": {
                "evidence_chunk_ids": [], 
                "evidence_source_ids": ["source_1"],
                "claim_to_evidence_mappings": {"q1": ["chunk_1"]}
            }
        }]
    }
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        setup_mock_repair(mock_resolve, repaired_json)
        res = stage.execute(sample_context, mock_dependencies)
        assert res.success is False
        assert "missing required evidence traceability" in res.safe_message

def test_repair_questions_rejects_malformed_claim_mapping(sample_context, mock_dependencies):
    stage = RepairQuestionsStage()
    sample_context.normalized_question_artifact = {"questions": [{"question_id": "q1"}]}
    repaired_json = {
        "questions": [{
            "question_id": "q1",
            "evidence_traceability": {
                "evidence_chunk_ids": ["chunk_1"], 
                "evidence_source_ids": ["source_1"],
                "claim_to_evidence_mappings": "not a dict"
            }
        }]
    }
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        setup_mock_repair(mock_resolve, repaired_json)
        res = stage.execute(sample_context, mock_dependencies)
        assert res.success is False
        assert "missing granular claim-to-evidence mappings" in res.safe_message

def test_repair_questions_rejects_generic_traceability(sample_context, mock_dependencies):
    stage = RepairQuestionsStage()
    sample_context.normalized_question_artifact = {"questions": [{"question_id": "q1"}]}
    repaired_json = {
        "questions": [{
            "question_id": "q1",
            "evidence_traceability": {
                "evidence_chunk_ids": ["chunk_1"], 
                "evidence_source_ids": ["source_1"],
                "claim_to_evidence_mappings": {} # Empty is considered generic/missing
            }
        }]
    }
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        setup_mock_repair(mock_resolve, repaired_json)
        res = stage.execute(sample_context, mock_dependencies)
        assert res.success is False
        assert "missing granular claim-to-evidence mappings" in res.safe_message

# --- STATE AND ROUTING TESTS ---

def test_repair_questions_clears_stale_validation_surgically(sample_context, mock_dependencies):
    stage = RepairQuestionsStage()
    sample_context.validation_results = {
        "passed": False,
        "errors": ["stale error"],
        "other_field": "preserve me"
    }
    sample_context.normalized_question_artifact = {"questions": [{"question_id": "q1"}]}
    repaired_json = {
        "questions": [{
            "question_id": "q1",
            "evidence_traceability": {
                "evidence_chunk_ids": ["chunk_1"], 
                "evidence_source_ids": ["source_1"],
                "claim_to_evidence_mappings": {"q1": ["chunk_1"]}
            }
        }]
    }
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        setup_mock_repair(mock_resolve, repaired_json)
        stage.execute(sample_context, mock_dependencies)
        assert sample_context.validation_results["errors"] == []
        assert sample_context.validation_results["other_field"] == "preserve me"
        assert "repaired_at" in sample_context.validation_results

def test_repair_questions_returns_generated_status(sample_context, mock_dependencies):
    stage = RepairQuestionsStage()
    sample_context.normalized_question_artifact = {"questions": [{"question_id": "q1"}]}
    repaired_json = {
        "questions": [{
            "question_id": "q1",
            "evidence_traceability": {
                "evidence_chunk_ids": ["chunk_1"], 
                "evidence_source_ids": ["source_1"],
                "claim_to_evidence_mappings": {"q1": ["chunk_1"]}
            }
        }]
    }
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        setup_mock_repair(mock_resolve, repaired_json)
        res = stage.execute(sample_context, mock_dependencies)
        assert res.status == StageStatus.GENERATED
        assert res.success is True

def test_repair_questions_routes_to_normalize(sample_context):
    from curriculum_builder.router import determine_next_stage
    res = StageResult(stage=StageName.REPAIR_QUESTIONS, status=StageStatus.GENERATED, success=True)
    next_stage = determine_next_stage(sample_context, res)
    assert next_stage == StageName.NORMALIZE_QUESTIONS

def test_repair_questions_retry_loop_honored(sample_context):
    from curriculum_builder.router import determine_next_stage
    sample_context.course_config.max_attempts_per_stage = 2
    sample_context.attempt_counts[StageName.REPAIR_QUESTIONS.value] = 1
    
    res = StageResult(
        stage=StageName.REPAIR_QUESTIONS,
        status=StageStatus.REPAIR_REQUIRED,
        success=False,
        requires_repair=True
    )
    
    next_stage = determine_next_stage(sample_context, res)
    assert next_stage == StageName.REPAIR_QUESTIONS

def test_repair_questions_exhaustion_blocks(sample_context):
    from curriculum_builder.router import determine_next_stage
    sample_context.course_config.max_attempts_per_stage = 2
    sample_context.attempt_counts[StageName.REPAIR_QUESTIONS.value] = 2
    
    res = StageResult(
        stage=StageName.REPAIR_QUESTIONS,
        status=StageStatus.REPAIR_REQUIRED,
        success=False,
        requires_repair=True
    )
    
    next_stage = determine_next_stage(sample_context, res)
    assert next_stage is None

def test_repair_questions_records_history_on_failure(sample_context, mock_dependencies):
    stage = RepairQuestionsStage()
    sample_context.normalized_question_artifact = {"questions": [{"question_id": "q1"}]}
    repaired_json = {"questions": [{"question_id": "hallucinated"}]}
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        setup_mock_repair(mock_resolve, repaired_json)
        stage.execute(sample_context, mock_dependencies)
        assert len(sample_context.repair_history) > 0
        assert sample_context.repair_history[0]["identity_errors"] != []
