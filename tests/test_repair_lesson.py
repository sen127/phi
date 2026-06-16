import os
import sys
import json
import pytest
from unittest.mock import MagicMock, patch

# Ensure paths
test_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(test_dir, "..")))
sys.path.insert(0, os.path.abspath(os.path.join(test_dir, "..", "core", "content")))

from curriculum_builder.enums import StageName, StageStatus, FailureCategory, CourseType, CurriculumSourceType
from curriculum_builder.models import CourseConfig, PipelineContext, StageResult, InstructionalBlueprint
from curriculum_builder.stage import StageDependencies
from curriculum_builder.stages.repair_lesson import RepairLessonStage
from curriculum_builder.domain_profile import ValidationIssue, ValidationSeverity
from curriculum_builder.provider import MockProvider, ProviderResponse

@pytest.fixture
def base_test_config():
    return CourseConfig(
        course_id="test_course",
        course_type=CourseType.CUSTOM,
        curriculum_version="2027",
        curriculum_source_type=CurriculumSourceType.AUTHORITATIVE,
        curriculum_path="dummy.json",
        evidence_map_path="dummy.jsonl",
        output_dir="dummy_exports",
        checkpoint_db_path="dummy.sqlite",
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
    mock_domain = MagicMock()
    mock_domain.validate_lesson.return_value = []
    return StageDependencies(provider=mock_prov, state_store=mock_state, artifact_store=mock_store, domain_profile=mock_domain)

@pytest.fixture
def sample_context(base_test_config):
    context = PipelineContext(course_config=base_test_config)
    context.objective_id = "o"
    context.evidence_metadata = [{"evidence_chunk_ids": ["chunk_1"], "evidence_source_ids": ["source_1"]}]
    context.lesson_artifact = {"concepts": [], "activities": [], "metadata": {}}
    return context

def test_repair_lesson_reruns_full_review_including_critics(sample_context, mock_dependencies):
    stage = RepairLessonStage()
    
    repaired_json = {
        "concepts": [{"concept_id": "c1", "title": "T", "description": "D"}],
        "activities": [{"activity_type": "concept_explanation", "title": "A", "content": "C"}],
        "metadata": {
            "evidence_chunk_ids": ["chunk_1"], 
            "evidence_source_ids": ["source_1"],
            "claim_to_evidence_mappings": {"T": ["chunk_1"]}
        }
    }
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve, \
         patch("curriculum_builder.stages.review_lesson.perform_lesson_review") as mock_review:
        
        mock_prov = MagicMock()
        mock_prov.generate.return_value = ProviderResponse(success=True, parsed_json=repaired_json)
        mock_resolve.return_value = (mock_prov, "model")
        
        # Mock review to FAIL on first call (critics find issue)
        mock_review.return_value = (False, [ValidationIssue(code="CRITIC_ERR", message="Fail", severity=ValidationSeverity.ERROR)], {"all_issues": []})
        
        res = stage.execute(sample_context, mock_dependencies)
        assert res.success is False
        assert res.status == StageStatus.REPAIR_REQUIRED
        assert mock_review.called
        
        # Verify attempt was recorded
        assert len(sample_context.repair_history) == 1

def test_repair_lesson_rejects_invented_evidence(sample_context, mock_dependencies):
    stage = RepairLessonStage()
    
    repaired_json = {
        "concepts": [], "activities": [],
        "metadata": {
            "evidence_chunk_ids": ["invented"], 
            "evidence_source_ids": ["source_1"],
            "claim_to_evidence_mappings": {}
        }
    }
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        mock_prov = MagicMock()
        mock_prov.generate.return_value = ProviderResponse(success=True, parsed_json=repaired_json)
        mock_resolve.return_value = (mock_prov, "model")
        
        res = stage.execute(sample_context, mock_dependencies)
        assert res.success is False
        assert "Invented chunk IDs" in res.safe_message

def test_repair_lesson_rejects_empty_mappings(sample_context, mock_dependencies):
    stage = RepairLessonStage()
    
    repaired_json = {
        "concepts": [], "activities": [],
        "metadata": {
            "evidence_chunk_ids": ["chunk_1"], 
            "evidence_source_ids": ["source_1"],
            "claim_to_evidence_mappings": {} # Rejected
        }
    }
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        mock_prov = MagicMock()
        mock_prov.generate.return_value = ProviderResponse(success=True, parsed_json=repaired_json)
        mock_resolve.return_value = (mock_prov, "model")
        
        res = stage.execute(sample_context, mock_dependencies)
        assert res.success is False
        assert "mappings are missing" in res.safe_message

def test_repair_lesson_success_returns_generated_status(sample_context, mock_dependencies):
    stage = RepairLessonStage()
    
    repaired_json = {
        "concepts": [], "activities": [],
        "metadata": {
            "evidence_chunk_ids": ["chunk_1"], 
            "evidence_source_ids": ["source_1"],
            "claim_to_evidence_mappings": {"General": ["chunk_1"]}
        }
    }
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve, \
         patch("curriculum_builder.stages.review_lesson.perform_lesson_review") as mock_review:
        
        mock_prov = MagicMock()
        mock_prov.generate.return_value = ProviderResponse(success=True, parsed_json=repaired_json)
        mock_resolve.return_value = (mock_prov, "model")
        
        mock_review.return_value = (True, [], {"all_issues": []})
        
        res = stage.execute(sample_context, mock_dependencies)
        assert res.success is True
        assert res.status == StageStatus.GENERATED
