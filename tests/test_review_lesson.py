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
from curriculum_builder.stages.review_lesson import ReviewLessonStage, perform_lesson_review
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
def sample_lesson():
    return {
        "concepts": [{"concept_id": "c1", "title": "Concept 1", "description": "Desc"}],
        "activities": [{"activity_type": "concept_explanation", "title": "Act 1", "content": "Content"}],
        "metadata": {"evidence_chunk_ids": ["chunk_1"], "evidence_source_ids": ["source_1"], "claim_to_evidence_mappings": {"Concept 1": ["chunk_1"]}}
    }

def test_critic_exception_fails_closed(base_test_config, mock_dependencies, sample_lesson):
    stage = ReviewLessonStage()
    context = PipelineContext(course_config=base_test_config)
    context.lesson_artifact = sample_lesson
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        mock_prov = MagicMock()
        # Mock pedagogy critic to raise exception
        mock_prov.generate.side_effect = Exception("Provider explosion")
        mock_resolve.return_value = (mock_prov, "model")
        
        res = stage.execute(context, mock_dependencies)
        assert res.success is False
        assert res.status == StageStatus.REPAIR_REQUIRED
        
        # Verify specific issue code is present
        lesson_issues = context.validation_results["lesson_issues"]
        codes = [issue["code"] for issue in lesson_issues]
        assert "LESSON_PEDAGOGICAL_QUALITY_CRITIC_EXECUTION_FAILED" in codes

def test_critic_malformed_json_fails_closed(base_test_config, mock_dependencies, sample_lesson):
    stage = ReviewLessonStage()
    context = PipelineContext(course_config=base_test_config)
    context.lesson_artifact = sample_lesson
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        mock_prov = MagicMock()
        # Mock domain critic to return malformed/empty parsed_json
        mock_prov.generate.return_value = ProviderResponse(success=True, parsed_json=None)
        mock_resolve.return_value = (mock_prov, "model")
        
        res = stage.execute(context, mock_dependencies)
        assert res.success is False
        
        lesson_issues = context.validation_results["lesson_issues"]
        codes = [issue["code"] for issue in lesson_issues]
        assert "LESSON_FACTUAL_CORRECTNESS_CRITIC_RESPONSE_INVALID" in codes

def test_critic_missing_fields_fails_closed(base_test_config, mock_dependencies, sample_lesson):
    stage = ReviewLessonStage()
    context = PipelineContext(course_config=base_test_config)
    context.lesson_artifact = sample_lesson
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        mock_prov = MagicMock()
        # Mock clarity critic to return issue missing required fields
        mock_prov.generate.return_value = ProviderResponse(
            success=True, 
            parsed_json={"issues": [{"issue_code": "CLARITY_ERR"}]} # Missing severity, blocking_status
        )
        mock_resolve.return_value = (mock_prov, "model")
        
        res = stage.execute(context, mock_dependencies)
        assert res.success is False
        
        lesson_issues = context.validation_results["lesson_issues"]
        codes = [issue["code"] for issue in lesson_issues]
        assert "LESSON_CLARITY_CRITIC_RESPONSE_INVALID" in codes

def test_deterministic_failure_not_cleared_by_critic_approval(base_test_config, mock_dependencies, sample_lesson):
    stage = ReviewLessonStage()
    context = PipelineContext(course_config=base_test_config)
    context.lesson_artifact = sample_lesson
    
    # Inject a deterministic domain error
    mock_dependencies.domain_profile.validate_lesson.return_value = [
        ValidationIssue(code="DETERMINISTIC_ERR", message="Fail", severity=ValidationSeverity.ERROR)
    ]
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model") as mock_resolve:
        mock_prov = MagicMock()
        # Mock critics to return NO issues (approval)
        mock_prov.generate.return_value = ProviderResponse(success=True, parsed_json={"issues": []})
        mock_resolve.return_value = (mock_prov, "model")
        
        res = stage.execute(context, mock_dependencies)
        assert res.success is False
        assert any(i["code"] == "DETERMINISTIC_ERR" for i in context.validation_results["lesson_issues"])
