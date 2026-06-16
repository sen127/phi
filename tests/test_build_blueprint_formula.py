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
from curriculum_builder.stages.build_blueprint import BuildBlueprintStage

@pytest.fixture
def base_test_config():
    return CourseConfig(
        course_id="test_course",
        course_type=CourseType.CFA,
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
    mock_prov = MagicMock()
    mock_store = MagicMock()
    mock_store.write_artifact.return_value = ("dummy_path", "dummy_hash")
    mock_state = MagicMock()
    return StageDependencies(provider=mock_prov, state_store=mock_state, artifact_store=mock_store)

def test_formula_derivation_consistency_descriptive_objective(base_test_config, mock_dependencies):
    """Proves: descriptive objective with evidence formulas sets formula_section_required=True."""
    stage = BuildBlueprintStage()
    context = PipelineContext(course_config=base_test_config)
    context.subject_id = "quant_methods"
    context.module_id = "lm_01"
    context.objective_id = "los_01"
    context.curriculum_node = {"statement": "describe and interpret returns", "learning_module_title": "Returns of Assets"}
    context.evidence_strength = "strong"
    context.evidence_metadata = [{"evidence_chunk_ids": ["c1"], "evidence_document_ids": [1]}]
    
    # Evidence contains a formula name but it's not a calculation objective
    mock_chunk_details = [
        {"chunk_id": "c1", "doc_id": 1, "text": "The holding period return (HPR) is defined as...", "title": "Returns"}
    ]
    
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=mock_chunk_details):
        res = stage.execute(context, mock_dependencies)
        assert res.success is True
        assert context.blueprint.lesson_blueprint["formula_section_required"] is True
        assert "holding period return" in context.blueprint.formula_requirements

def test_no_formula_keeps_section_disabled(base_test_config, mock_dependencies):
    """Proves: objective without evidence formulas keeps formula_section_required=False."""
    stage = BuildBlueprintStage()
    context = PipelineContext(course_config=base_test_config)
    context.subject_id = "ethics"
    context.module_id = "lm_01"
    context.objective_id = "los_01"
    context.curriculum_node = {"statement": "describe ethical behavior", "learning_module_title": "Ethics and Professional Standards"}
    context.evidence_strength = "strong"
    context.evidence_metadata = [{"evidence_chunk_ids": ["c1"], "evidence_document_ids": [1]}]
    
    mock_chunk_details = [
        {"chunk_id": "c1", "doc_id": 1, "text": "Ethical behavior involves integrity and trust.", "title": "Ethics"}
    ]
    
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=mock_chunk_details):
        res = stage.execute(context, mock_dependencies)
        assert res.success is True
        assert context.blueprint.lesson_blueprint["formula_section_required"] is False
        assert context.blueprint.formula_requirements == []

def test_unsupported_formula_is_not_invented(base_test_config, mock_dependencies):
    """Proves: calculation objectives without named formula evidence fail closed."""
    stage = BuildBlueprintStage()
    context = PipelineContext(course_config=base_test_config)
    context.subject_id = "math"
    context.module_id = "lm_01"
    context.objective_id = "los_01"
    context.curriculum_node = {
        "statement": "calculate returns",
        "learning_module_title": "Quantitative Methods",
    }
    context.evidence_strength = "strong"
    context.evidence_metadata = [
        {"evidence_chunk_ids": ["c1"], "evidence_document_ids": [1]}
    ]

    # Generic notation is not sufficient evidence for a named instructional formula.
    mock_chunk_details = [
        {
            "chunk_id": "c1",
            "doc_id": 1,
            "text": "Returns calculation involves x = a + b",
            "title": "Math",
        }
    ]

    with patch(
        "curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details",
        return_value=mock_chunk_details,
    ):
        res = stage.execute(context, mock_dependencies)

        assert res.success is False
        assert res.status == StageStatus.UNRESOLVED
        assert res.failure_category == FailureCategory.INSUFFICIENT_EVIDENCE
        assert res.unresolved_reason == "MISSING_FORMULA_EVIDENCE"
        assert context.blueprint is None

def test_contradiction_rejection(base_test_config, mock_dependencies):
    """Proves: externally inconsistent blueprint is rejected (though builder now prevents it)."""
    stage = BuildBlueprintStage()
    context = PipelineContext(course_config=base_test_config)
    context.subject_id = "s"
    context.module_id = "m"
    context.objective_id = "o"
    context.curriculum_node = {"statement": "describe returns", "learning_module_title": "Returns"}
    context.evidence_strength = "strong"
    context.evidence_metadata = [{"evidence_chunk_ids": ["c1"], "evidence_document_ids": [1]}]
    
    from curriculum_builder.models import LessonBlueprint
    
    mock_chunk_details = [{"chunk_id": "c1", "text": "hpr", "doc_id": 1, "title": "T"}]
    
    # Force a contradiction by patching LessonBlueprint to disable formula_section_required 
    # even when formula_requirements is non-empty.
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=mock_chunk_details), \
         patch("curriculum_builder.stages.build_blueprint.LessonBlueprint", side_effect=lambda **kwargs: LessonBlueprint(**{**kwargs, "formula_section_required": False})):
        res = stage.execute(context, mock_dependencies)
        assert res.success is False
        assert res.failure_category == FailureCategory.BLUEPRINT_FORMULA_CONTRADICTION

