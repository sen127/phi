import os
import json
import pytest
import tempfile
import sys
import dataclasses
from unittest.mock import MagicMock, patch

# Set import paths
test_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(test_dir, "..")))
sys.path.insert(0, os.path.abspath(os.path.join(test_dir, "..", "core", "content")))

from curriculum_builder.enums import StageName, StageStatus, FailureCategory, SkillType, CourseType, CurriculumSourceType
from curriculum_builder.models import CourseConfig, PipelineContext, StageResult, QuestionBlueprint, LessonBlueprint, InstructionalBlueprint
from curriculum_builder.stage import StageDependencies, StageExecutionError
from curriculum_builder.stages.build_blueprint import BuildBlueprintStage, parse_objective_verb_and_skill
from curriculum_builder.artifact_store import ArtifactStore
from curriculum_builder.state_store import StateStore

@pytest.fixture
def temp_workspace():
    temp_dir = tempfile.TemporaryDirectory()
    yield temp_dir.name
    temp_dir.cleanup()

def create_test_context(
    temp_dir,
    statement="describe, compare, and interpret returns",
    evidence_strength="strong",
    weak_evidence_allowed=False,
    questions_per_objective=8,
    evidence_metadata=None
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
        dry_run=True,
        weak_evidence_allowed=weak_evidence_allowed,
        questions_per_objective=questions_per_objective,
        provider_config={"provider": "mock"}
    )
    
    node = {
        "subject_id": "quant_methods",
        "subject_title": "Quantitative Methods",
        "learning_module_id": "lm_01",
        "learning_module_title": "Returns of Financial Assets",
        "learning_objective_id": "los_01",
        "statement": statement,
        "concepts": ["Return Estimation", "Holding Period Return"]
    }
    
    if evidence_metadata is None:
        evidence_metadata = [{
            "curriculum_version_id": "2027",
            "subject_id": "quant_methods",
            "learning_module_id": "lm_01",
            "learning_objective_id": "los_01",
            "evidence_chunk_ids": ["chunk_2", "chunk_1"],
            "evidence_document_ids": [2, 1],
            "evidence_strength": evidence_strength
        }]
        
    context = PipelineContext(
        course_config=config,
        subject_id="quant_methods",
        module_id="lm_01",
        objective_id="los_01",
        curriculum_node=node,
        evidence_metadata=evidence_metadata,
        evidence_strength=evidence_strength
    )
    return context

# 1. Strong calculation objective produces a valid blueprint
def test_strong_calculation_objective_produces_valid_blueprint(temp_workspace):
    context = create_test_context(temp_workspace, statement="calculate variance", evidence_strength="strong")
    artifact_store = ArtifactStore(context.course_config.output_dir)
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=artifact_store)
    
    mock_details = [{
        "chunk_id": "chunk_1",
        "doc_id": 1,
        "text": "The formula for variance is Var = sum(x - mean)^2 / N.",
        "path": "/doc1.pdf",
        "title": "Variance Formula"
    }]
    
    stage = BuildBlueprintStage()
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=mock_details):
        result = stage.execute(context, deps)
        
    assert result.success is True
    assert result.status == StageStatus.VALIDATED
    assert context.blueprint is not None
    assert context.blueprint.objective_skill_type == SkillType.CALCULATION.value
    assert "variance" in context.blueprint.formula_requirements

# 2. Strong conceptual objective produces a valid blueprint
def test_strong_conceptual_objective_produces_valid_blueprint(temp_workspace):
    context = create_test_context(temp_workspace, statement="describe correlation coefficient", evidence_strength="strong")
    artifact_store = ArtifactStore(context.course_config.output_dir)
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=artifact_store)
    
    stage = BuildBlueprintStage()
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=[]):
        result = stage.execute(context, deps)
        
    assert result.success is True
    assert context.blueprint.objective_skill_type == SkillType.CONCEPTUAL_EXPLANATION.value

# 3. Comparison verb maps to comparison skill type
def test_comparison_verb_maps_to_comparison_skill_type():
    verb, skill = parse_objective_verb_and_skill("compare variance and standard deviation")
    assert verb == "compare"
    assert skill == SkillType.COMPARISON.value
    
    verb, skill = parse_objective_verb_and_skill("distinguish between return types")
    assert verb == "distinguish"
    assert skill == SkillType.COMPARISON.value

# 4. Unknown verb maps to UNKNOWN
def test_unknown_verb_maps_to_unknown():
    verb, skill = parse_objective_verb_and_skill("glorp return metrics")
    assert verb == "unknown"
    assert skill == SkillType.UNKNOWN.value

# 5 & 6. Deterministic output and blueprint hash for identical inputs
def test_deterministic_output_and_hash(temp_workspace):
    context1 = create_test_context(temp_workspace, statement="describe returns", evidence_strength="strong")
    context2 = create_test_context(temp_workspace, statement="describe returns", evidence_strength="strong")
    
    # Set matching input hashes
    context1.input_hashes = {"assess_evidence": "abc"}
    context2.input_hashes = {"assess_evidence": "abc"}
    
    art_store = ArtifactStore(context1.course_config.output_dir)
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=art_store)
    
    stage = BuildBlueprintStage()
    
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=[]):
        res1 = stage.execute(context1, deps)
        
    # Re-instantiate to avoid memory bleed
    context2_new = create_test_context(temp_workspace, statement="describe returns", evidence_strength="strong")
    context2_new.input_hashes = {"assess_evidence": "abc"}
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=[]):
        res2 = stage.execute(context2_new, deps)
        
    assert res1.artifact_hash == res2.artifact_hash
    assert dataclasses.asdict(context1.blueprint) == dataclasses.asdict(context2_new.blueprint)

# 7. Evidence IDs are sorted and deduplicated
def test_evidence_ids_sorted_and_deduplicated(temp_workspace):
    metadata = [{
        "curriculum_version_id": "2027",
        "subject_id": "quant",
        "learning_module_id": "lm",
        "learning_objective_id": "los",
        "evidence_chunk_ids": ["chunk_b", "chunk_a", "chunk_b"],
        "evidence_document_ids": [2, 1, 2],
        "evidence_strength": "strong"
    }]
    context = create_test_context(temp_workspace, evidence_metadata=metadata)
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = BuildBlueprintStage()
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=[]):
        stage.execute(context, deps)
        
    assert context.blueprint.evidence_chunk_ids == ["chunk_a", "chunk_b"]
    assert context.blueprint.evidence_source_ids == ["1", "2"]

# 8. Concept IDs or names are sorted and deduplicated
def test_concepts_sorted_and_deduplicated(temp_workspace):
    context = create_test_context(temp_workspace)
    context.curriculum_node["concepts"] = ["Beta", "Alpha", "Beta"]
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = BuildBlueprintStage()
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=[]):
        stage.execute(context, deps)
        
    assert context.blueprint.core_concepts == ["Alpha", "Beta"]

# 9. questions-per-objective is reflected in question blueprint
def test_questions_per_objective_reflected(temp_workspace):
    context = create_test_context(temp_workspace, questions_per_objective=12)
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = BuildBlueprintStage()
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=[]):
        stage.execute(context, deps)
        
    assert context.blueprint.question_blueprint["required_question_count"] == 12

# 10. weak evidence blocked when not allowed
def test_weak_evidence_blocked_when_not_allowed(temp_workspace):
    context = create_test_context(temp_workspace, evidence_strength="weak", weak_evidence_allowed=False)
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = BuildBlueprintStage()
    result = stage.execute(context, deps)
    
    assert result.success is False
    assert result.status == StageStatus.UNRESOLVED
    assert result.unresolved_reason == "WEAK_EVIDENCE_BLOCKED"

# 11. weak evidence restricted when allowed
def test_weak_evidence_restricted_when_allowed(temp_workspace):
    context = create_test_context(temp_workspace, evidence_strength="weak", weak_evidence_allowed=True)
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = BuildBlueprintStage()
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=[]):
        result = stage.execute(context, deps)
        
    assert result.success is True
    assert context.blueprint.lesson_blueprint["worked_example_count"] == 0
    assert context.blueprint.lesson_blueprint["conceptual_example_count"] == 0
    assert context.blueprint.lesson_blueprint["formula_section_required"] is False
    assert any("weak evidence" in constraint for constraint in context.blueprint.must_not_claim)

# 12. unsupported evidence always blocked
def test_unsupported_evidence_always_blocked(temp_workspace):
    context = create_test_context(temp_workspace, evidence_strength="unsupported", weak_evidence_allowed=True)
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = BuildBlueprintStage()
    result = stage.execute(context, deps)
    
    assert result.success is False
    assert result.status == StageStatus.UNRESOLVED
    assert result.unresolved_reason == "UNSUPPORTED_EVIDENCE"

# 13. missing objective text fails
def test_missing_objective_text_fails(temp_workspace):
    context = create_test_context(temp_workspace, statement="")
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = BuildBlueprintStage()
    result = stage.execute(context, deps)
    assert result.success is False
    assert result.failure_category == FailureCategory.INVALID_INPUT

# 14. missing evidence references fails when required
def test_missing_evidence_references_fails(temp_workspace):
    context = create_test_context(temp_workspace, evidence_strength="strong")
    context.evidence_metadata[0]["evidence_chunk_ids"] = []
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = BuildBlueprintStage()
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=[]):
        result = stage.execute(context, deps)
        
    assert result.success is False
    assert result.failure_category == FailureCategory.PROVENANCE_FAILURE

# 15. calculation objective without supported formula records unresolved formula requirement
def test_calculation_objective_without_formula_fails_or_restricts(temp_workspace):
    # Weak evidence not allowed: calculation objective with no formula must fail
    context = create_test_context(temp_workspace, statement="calculate returns", evidence_strength="strong", weak_evidence_allowed=False)
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = BuildBlueprintStage()
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=[]):
        result = stage.execute(context, deps)
        
    assert result.success is False
    assert result.unresolved_reason == "MISSING_FORMULA_EVIDENCE"
    
    # Weak evidence allowed: calculation objective with no formula succeeds but restricts
    context_allowed = create_test_context(temp_workspace, statement="calculate returns", evidence_strength="strong", weak_evidence_allowed=True)
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=[]):
        result_allowed = stage.execute(context_allowed, deps)
        
    assert result_allowed.success is True
    assert "Calculation objective lacks supported formula evidence." in context_allowed.blueprint.unsupported_or_unresolved_items
    assert "do not claim any specific mathematical formula since formula evidence is missing" in context_allowed.blueprint.must_not_claim

# 16 & 17. No actual question text or lesson prose is generated
def test_no_actual_text_generated(temp_workspace):
    context = create_test_context(temp_workspace, statement="describe returns", evidence_strength="strong")
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = BuildBlueprintStage()
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=[]):
        stage.execute(context, deps)
        
    bp_dict = dataclasses.asdict(context.blueprint)
    serialized = json.dumps(bp_dict)
    
    # Ensure no actual prose paragraphs or question multiple choice options are in the output
    assert "What is the" not in serialized
    assert "Option A" not in serialized
    assert "In this lesson, we will" not in serialized

# 18. No provider method is called
def test_no_provider_called(temp_workspace):
    context = create_test_context(temp_workspace)
    provider_mock = MagicMock()
    deps = StageDependencies(provider=provider_mock, state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = BuildBlueprintStage()
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=[]):
        stage.execute(context, deps)
        
    provider_mock.generate.assert_not_called()

# 19. Output is JSON serializable
def test_json_serializable(temp_workspace):
    context = create_test_context(temp_workspace)
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = BuildBlueprintStage()
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=[]):
        stage.execute(context, deps)
        
    bp_dict = dataclasses.asdict(context.blueprint)
    try:
        json.dumps(bp_dict)
    except TypeError:
        pytest.fail("InstructionalBlueprint serialization raised TypeError")

# 20. Stage writes through ArtifactStore
def test_stage_writes_through_artifact_store(temp_workspace):
    context = create_test_context(temp_workspace)
    artifact_store = ArtifactStore(context.course_config.output_dir)
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=artifact_store)
    
    stage = BuildBlueprintStage()
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=[]):
        result = stage.execute(context, deps)
        
    assert result.artifact_path is not None
    assert os.path.exists(result.artifact_path)
    
    # Read back to verify
    content, _ = artifact_store.read_artifact(result.artifact_path)
    assert content["objective_id"] == "los_01"

# 21. Dry-run follows existing artifact behavior
def test_dry_run_behavior(temp_workspace):
    context = create_test_context(temp_workspace)
    context.course_config.dry_run = True
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = BuildBlueprintStage()
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=[]):
        result = stage.execute(context, deps)
        
    # In dry run, it writes to default path, category is None (not 'approved' or 'published')
    assert "approved" not in result.artifact_path
    assert "published" not in result.artifact_path

# 22. Success result contains blueprint metadata
def test_success_contains_metadata(temp_workspace):
    context = create_test_context(temp_workspace, statement="describe returns")
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = BuildBlueprintStage()
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=[]):
        result = stage.execute(context, deps)
        
    assert "objective_id" in result.metrics
    assert "evidence_strength" in result.metrics
    assert "skill_type" in result.metrics
    assert "blueprint_hash" in result.metrics

# 23. Failure result contains stable reason code
def test_failure_contains_stable_reason(temp_workspace):
    context = create_test_context(temp_workspace, evidence_strength="unsupported")
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = BuildBlueprintStage()
    result = stage.execute(context, deps)
    
    assert result.success is False
    assert result.unresolved_reason == "UNSUPPORTED_EVIDENCE"

# 24. Stage remains isolated from World, Auto, Tutor, and ask_phi.py
def test_stage_imports_isolation():
    stage_file = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "core", "content", "curriculum_builder", "stages", "build_blueprint.py"))
    with open(stage_file, "r") as f:
        content = f.read()
        
    assert "import world" not in content
    assert "from world" not in content
    assert "import auto" not in content
    assert "from auto" not in content
    assert "import tutor" not in content
    assert "from tutor" not in content
    assert "import ask_phi" not in content

# 25. Existing publication gate still refuses publication when later critical stages are unimplemented
def test_publication_gate_refuses_when_later_unimplemented(temp_workspace):
    from curriculum_builder.stages.publication_gate import PublicationGateStage
    context = create_test_context(temp_workspace)
    state_store = StateStore(context.course_config.checkpoint_db_path)
    deps = StageDependencies(provider=MagicMock(), state_store=state_store, artifact_store=ArtifactStore(context.course_config.output_dir))
    
    # Save all preceding stages as successful in the state store
    from curriculum_builder.models import StageState
    preceding_stages = [
        StageName.LOAD_CURRICULUM,
        StageName.VALIDATE_CURRICULUM,
        StageName.LOAD_EVIDENCE,
        StageName.ASSESS_EVIDENCE,
        StageName.BUILD_BLUEPRINT
    ]
    for stage_name in preceding_stages:
        state_store.set_state(StageState(
            run_id=context.course_config.run_id,
            provider="mock",
            model="phi:latest",
            course_id=context.course_config.course_id,
            subject_id="quant_methods",
            module_id="lm_01",
            objective_id="los_01",
            stage=stage_name,
            status=StageStatus.VALIDATED,
            attempt_count=1
        ))
    
    # Save generate_lesson as NOT_IMPLEMENTED in the state store
    state_store.set_state(StageState(
        run_id=context.course_config.run_id,
        provider="mock",
        model="phi:latest",
        course_id=context.course_config.course_id,
        subject_id="quant_methods",
        module_id="lm_01",
        objective_id="los_01",
        stage=StageName.GENERATE_LESSON,
        status=StageStatus.NOT_IMPLEMENTED,
        attempt_count=1
    ))
    
    gate_stage = PublicationGateStage()
    result = gate_stage.execute(context, deps)
    
    assert result.success is False
    assert result.status == StageStatus.NOT_IMPLEMENTED
    assert "Critical check 'generate_lesson' is NOT_IMPLEMENTED" in result.safe_message
