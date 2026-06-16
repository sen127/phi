import os
import json
import pytest
import tempfile
import sys
from unittest.mock import MagicMock

# Set import paths
test_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(test_dir, "..")))
sys.path.insert(0, os.path.abspath(os.path.join(test_dir, "..", "core", "content")))

from curriculum_builder.enums import StageName, StageStatus, FailureCategory, CourseType, CurriculumSourceType
from curriculum_builder.models import CourseConfig, PipelineContext, StageResult
from curriculum_builder.stage import StageDependencies
from curriculum_builder.stages.generate_questions import GenerateQuestionsStage
from curriculum_builder.stages.normalize_questions import NormalizeQuestionsStage
from curriculum_builder.artifact_store import ArtifactStore
from curriculum_builder.provider import MockProvider, ProviderResponse

@pytest.fixture
def temp_workspace():
    temp_dir = tempfile.TemporaryDirectory()
    yield temp_dir.name
    temp_dir.cleanup()

def create_test_context(
    temp_dir,
    dry_run=True,
    questions_per_objective=2
):
    config = CourseConfig(
        course_id="cfa_2027_l1",
        course_type=CourseType.CFA,
        curriculum_version="2027",
        curriculum_source_type=CurriculumSourceType.AUTHORITATIVE,
        curriculum_path=os.path.join(temp_dir, "curriculum.json"),
        evidence_map_path=os.path.join(temp_dir, "evidence.jsonl"),
        output_dir=os.path.join(temp_dir, "output"),
        checkpoint_db_path=os.path.join(temp_dir, "checkpoint.sqlite"),
        run_id="test_run",
        dry_run=dry_run,
        questions_per_objective=questions_per_objective
    )
    
    node = {
        "subject_id": "quant_methods",
        "subject_title": "Quantitative Methods",
        "learning_module_id": "lm_01",
        "learning_module_title": "Returns of Financial Assets",
        "learning_objective_id": "los_01",
        "statement": "describe returns"
    }
    
    context = PipelineContext(
        course_config=config,
        subject_id="quant_methods",
        module_id="lm_01",
        objective_id="los_01",
        curriculum_node=node,
        evidence_metadata=[]
    )
    return context

# 1 & 2. Successful handoff and identical canonical key/type
def test_successful_handoff_and_canonical_contract(temp_workspace):
    context = create_test_context(temp_workspace, dry_run=False, questions_per_objective=2)
    provider = MockProvider()
    provider.add_expected_response(ProviderResponse(
        success=True,
        parsed_json={
            "questions": [
                {
                    "question_id": "q1",
                    "question_text": "Sample text?",
                    "options": ["A) Opt 1", "B. Opt 2", "C - Opt 3"],
                    "correct_answer": "B",
                    "explanation": "Exp"
                },
                {
                    "question_id": "q2",
                    "question_text": "Sample text 2?",
                    "options": ["A) Opt 1", "B. Opt 2", "C - Opt 3"],
                    "correct_answer": "C",
                    "explanation": "Exp 2"
                }
            ]
        }
    ))
    deps = StageDependencies(provider=provider, state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    # Run questions generation
    gen_stage = GenerateQuestionsStage()
    gen_res = gen_stage.execute(context, deps)
    
    assert gen_res.success is True
    assert gen_res.artifact_type == "question_draft"
    assert "question_draft.json" in gen_res.artifact_path
    
    # Verify handoff key is in context.question_artifact
    assert context.question_artifact is not None
    assert len(context.question_artifact["questions"]) == 2
    
    # Run normalization
    norm_stage = NormalizeQuestionsStage()
    norm_res = norm_stage.execute(context, deps)
    
    assert norm_res.success is True
    assert norm_res.status == StageStatus.NORMALIZED
    assert context.normalized_question_artifact is not None
    
    # Verify answer normalization A/B/C/D to 1/2/3/4 worked
    q1 = context.normalized_question_artifact["questions"][0]
    assert q1["correct_answer"] == "2"
    
    # Verify option labels stripped
    assert q1["options"] == ["Opt 1", "Opt 2", "Opt 3"]

# 3 & 7. Dry-run handoff works without provider/model invocation and no learner publication
def test_dry_run_handoff_and_no_publication(temp_workspace):
    context = create_test_context(temp_workspace, dry_run=True, questions_per_objective=3)
    provider_mock = MagicMock()
    deps = StageDependencies(provider=provider_mock, state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    gen_stage = GenerateQuestionsStage()
    gen_res = gen_stage.execute(context, deps)
    
    assert gen_res.success is True
    provider_mock.generate.assert_not_called()
    assert "approved" not in gen_res.artifact_path
    assert "published" not in gen_res.artifact_path
    
    # Ensure placeholder satisfies schema
    norm_stage = NormalizeQuestionsStage()
    norm_res = norm_stage.execute(context, deps)
    
    assert norm_res.success is True
    assert len(context.normalized_question_artifact["questions"]) == 3

# 4. Genuine missing artifact fails clearly
def test_normalization_robustness():
    """Verify that safe_parse_and_normalize_json handles singular objects and different keys."""
    from curriculum_builder.stages.generate_questions import safe_parse_and_normalize_json
    
    # 1. Singular question object
    singular = {
        "question_text": "What is 1+1?",
        "options": ["1", "2", "3"],
        "correct_answer": "2"
    }
    data, err = safe_parse_and_normalize_json(json.dumps(singular), "obj_1")
    assert err is None
    assert len(data["questions"]) == 1
    assert data["questions"][0]["question_text"] == "What is 1+1?"
    
    # 2. Different root key
    diff_key = {
        "data": [
            {"stem": "Q1", "options": ["A", "B", "C"], "answer": "1"}
        ]
    }
    data, err = safe_parse_and_normalize_json(json.dumps(diff_key), "obj_1")
    assert err is None
    assert len(data["questions"]) == 1
    assert data["questions"][0]["question_text"] == "Q1"

def test_genuine_missing_artifact_fails_clearly(temp_workspace):
    context = create_test_context(temp_workspace, dry_run=True)
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    norm_stage = NormalizeQuestionsStage()
    res = norm_stage.execute(context, deps)
    
    assert res.success is False
    assert res.unresolved_reason == "MISSING_QUESTION_DRAFT"
    assert "No question draft artifact found" in res.safe_message

# 5. Malformed question draft fails clearly
def test_malformed_question_draft_fails(temp_workspace):
    context = create_test_context(temp_workspace, dry_run=True)
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    # Malformed inputs
    context.question_artifact = "not_a_dict"
    norm_stage = NormalizeQuestionsStage()
    res = norm_stage.execute(context, deps)
    assert res.success is False
    assert res.unresolved_reason == "MALFORMED_QUESTION_DRAFT"
    
    context.question_artifact = {"wrong_key": []}
    res2 = norm_stage.execute(context, deps)
    assert res2.success is False
    assert res2.unresolved_reason == "MALFORMED_QUESTION_DRAFT"

# 6. Artifact can be restored from ArtifactStore during resume
def test_artifact_restored_from_store(temp_workspace):
    context = create_test_context(temp_workspace, dry_run=True)
    artifact_store = ArtifactStore(context.course_config.output_dir)
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=artifact_store)
    
    draft_data = {
        "questions": [
            {
                "question_id": "q1",
                "question_text": "Sample?",
                "options": ["A", "B", "C"],
                "correct_answer": "A",
                "explanation": "Exp"
            }
        ]
    }
    
    # Write to store manually
    path, _ = artifact_store.write_artifact(
        run_id=context.course_config.run_id,
        course_id=context.course_config.course_id,
        module_id=context.module_id,
        objective_id=context.objective_id,
        filename="question_draft.json",
        content=draft_data,
        approved_output_protection=False
    )
    
    # Set artifact path in context but keep context.question_artifact empty (simulating resume load)
    context.artifact_paths[StageName.GENERATE_QUESTIONS.value] = path
    context.question_artifact = None
    
    norm_stage = NormalizeQuestionsStage()
    res = norm_stage.execute(context, deps)
    
    assert res.success is True
    assert context.question_artifact == draft_data
    assert "los_01" in context.normalized_question_artifact["questions"][0]["question_id"]

# 8, 9 & 10. Normalization rules, four-option repair requirements, and answer mapping
def test_normalization_rules_preserved(temp_workspace):
    context = create_test_context(temp_workspace, dry_run=True)
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    # Four-option question -> must return REPAIR_REQUIRED
    context.question_artifact = {
        "questions": [
            {
                "question_id": "q1",
                "question_text": "text",
                "options": ["Opt 1", "Opt 2", "Opt 3", "Opt 4"],
                "correct_answer": "C",
                "explanation": "exp"
            }
        ]
    }
    
    norm_stage = NormalizeQuestionsStage()
    res = norm_stage.execute(context, deps)
    
    assert res.success is False
    assert res.status == StageStatus.REPAIR_REQUIRED
    assert res.requires_repair is True
    assert "did not contain exactly 3 options" in res.safe_message
