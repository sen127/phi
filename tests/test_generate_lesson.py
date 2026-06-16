import os
import json
import pytest
import tempfile
import sys
import duckdb
from unittest.mock import MagicMock

# Set import paths
test_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(test_dir, "..")))
sys.path.insert(0, os.path.abspath(os.path.join(test_dir, "..", "core", "content")))

from curriculum_builder.enums import StageName, StageStatus, FailureCategory, CourseType, CurriculumSourceType
from curriculum_builder.models import CourseConfig, PipelineContext, StageResult, InstructionalBlueprint
from curriculum_builder.stage import StageDependencies
from curriculum_builder.stages.generate_lesson import GenerateLessonStage, resolve_db_path, get_repo_root
from curriculum_builder.artifact_store import ArtifactStore
from curriculum_builder.state_store import StateStore
from curriculum_builder.provider import MockProvider, ProviderResponse

@pytest.fixture
def temp_workspace():
    temp_dir = tempfile.TemporaryDirectory()
    yield temp_dir.name
    temp_dir.cleanup()

@pytest.fixture
def dummy_db(temp_workspace):
    db_path = os.path.join(temp_workspace, "test.duckdb")
    conn = duckdb.connect(db_path)
    conn.execute("CREATE TABLE chunks (chunk_id VARCHAR, doc_id INTEGER, text VARCHAR)")
    conn.execute("CREATE TABLE documents (doc_id INTEGER, path VARCHAR, title VARCHAR, copilot BOOLEAN)")
    # Insert a dummy chunk and document
    conn.execute("INSERT INTO chunks VALUES ('chunk_1', 1, 'Standard deviation calculates dispersion.')")
    conn.execute("INSERT INTO documents VALUES (1, '/docs/std_dev.pdf', 'Standard Deviation Topic', false)")
    conn.close()
    return db_path

def create_test_context(
    temp_dir,
    dry_run=True,
    db_path=None
):
    provider_config = {}
    if db_path:
        provider_config["db_path"] = db_path
        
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
        provider_config=provider_config
    )
    
    node = {
        "subject_id": "quant_methods",
        "subject_title": "Quantitative Methods",
        "learning_module_id": "lm_01",
        "learning_module_title": "Returns of Financial Assets",
        "learning_objective_id": "los_01",
        "statement": "describe returns",
        "concepts": ["Return Estimation"]
    }
    
    evidence_metadata = [{
        "curriculum_version_id": "2027",
        "subject_id": "quant_methods",
        "learning_module_id": "lm_01",
        "learning_objective_id": "los_01",
        "evidence_chunk_ids": ["chunk_1"],
        "evidence_document_ids": [1],
        "evidence_strength": "strong"
    }]
    
    blueprint = InstructionalBlueprint(
        course_id="cfa_2027_l1",
        curriculum_version="2027",
        subject_id="quant_methods",
        module_id="lm_01",
        objective_id="los_01",
        objective_text="describe returns",
        learning_goal="Understand how to describe returns",
        objective_action_verb="describe",
        objective_skill_type="CONCEPTUAL_EXPLANATION",
        recommended_instruction_sequence=["define the concept"],
        prerequisite_concepts=["Core Financial Terminology"],
        core_concepts=["Return Estimation"],
        supporting_concepts=[],
        common_misconceptions=[],
        formula_requirements=[],
        worked_example_requirements=[],
        conceptual_example_requirements=[],
        assessment_requirements=[],
        evidence_strength="strong",
        evidence_chunk_ids=["chunk_1"],
        evidence_source_ids=["1"],
        claim_boundaries={},
        unsupported_or_unresolved_items=[],
        evidence_notes="",
        must_include=[],
        must_not_claim=[],
        terminology_constraints=[],
        notation_constraints=[],
        scope_constraints=[],
        question_blueprint={},
        lesson_blueprint={},
        input_hash="abc",
        blueprint_version="1.0.0",
        created_by_stage="build_blueprint",
        deterministic_builder_version="1.0.0"
    )
        
    context = PipelineContext(
        course_config=config,
        subject_id="quant_methods",
        module_id="lm_01",
        objective_id="los_01",
        curriculum_node=node,
        evidence_metadata=evidence_metadata,
        evidence_strength="strong",
        blueprint=blueprint
    )
    return context

# 1. Execution from a different working directory
def test_execution_from_different_working_directory(temp_workspace, dummy_db):
    context = create_test_context(temp_workspace, dry_run=True, db_path=dummy_db)
    deps = StageDependencies(provider=MockProvider(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    old_cwd = os.getcwd()
    os.chdir(temp_workspace)
    try:
        stage = GenerateLessonStage()
        result = stage.execute(context, deps)
        assert result.success is True
    finally:
        os.chdir(old_cwd)

# 2. Absolute path resolution
def test_absolute_path_resolution(temp_workspace, dummy_db):
    # Pass absolute path in config
    context = create_test_context(temp_workspace, dry_run=True, db_path=os.path.abspath(dummy_db))
    deps = StageDependencies(provider=MockProvider(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = GenerateLessonStage()
    result = stage.execute(context, deps)
    assert result.success is True

# 3. Repository-relative path resolution
def test_repo_relative_path_resolution(temp_workspace):
    # Default path core/db/phi.duckdb should resolve relative to repo root
    context = create_test_context(temp_workspace, dry_run=True)
    # The default path points to core/db/phi.duckdb.
    # In tests, if the actual core/db/phi.duckdb exists, it should resolve to it.
    resolved = resolve_db_path(context)
    assert os.path.isabs(resolved)
    assert resolved.endswith("core/db/phi.duckdb")

# 4. Missing database fails clearly with stable reason code and resolved absolute path
def test_missing_database_fails_clearly(temp_workspace):
    non_existent = os.path.join(temp_workspace, "does_not_exist.duckdb")
    context = create_test_context(temp_workspace, dry_run=True, db_path=non_existent)
    deps = StageDependencies(provider=MockProvider(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = GenerateLessonStage()
    result = stage.execute(context, deps)
    
    assert result.success is False
    assert result.unresolved_reason == "DUCKDB_DATABASE_NOT_FOUND"
    assert os.path.abspath(non_existent) in result.safe_message

# 5. No empty database creation
def test_no_empty_database_creation(temp_workspace):
    non_existent = os.path.join(temp_workspace, "should_not_be_created.duckdb")
    context = create_test_context(temp_workspace, dry_run=True, db_path=non_existent)
    deps = StageDependencies(provider=MockProvider(), state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = GenerateLessonStage()
    stage.execute(context, deps)
    
    # Verify the file was NOT created
    assert not os.path.exists(non_existent)

# 6. Dry-run does not invoke the provider/model
def test_dry_run_does_not_invoke_provider(temp_workspace, dummy_db):
    context = create_test_context(temp_workspace, dry_run=True, db_path=dummy_db)
    provider_mock = MagicMock()
    deps = StageDependencies(provider=provider_mock, state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = GenerateLessonStage()
    result = stage.execute(context, deps)
    
    assert result.success is True
    provider_mock.generate.assert_not_called()
    assert context.lesson_artifact is not None
    # Verify placeholder generated
    assert context.lesson_artifact["concepts"][0]["title"] == "Return Estimation"

# 7. Existing pipeline behavior remains unchanged (dry_run = False invokes provider)
def test_dry_run_false_invokes_provider(temp_workspace, dummy_db):
    context = create_test_context(temp_workspace, dry_run=False, db_path=dummy_db)
    provider = MockProvider()
    provider.add_expected_response(ProviderResponse(
        success=True,
        parsed_json={
            "concepts": [{"concept_id": "c1", "title": "Calculated Return", "description": "desc"}],
            "activities": [{"activity_type": "concept_explanation", "title": "act", "content": "content"}]
        }
    ))
    deps = StageDependencies(provider=provider, state_store=MagicMock(), artifact_store=ArtifactStore(context.course_config.output_dir))
    
    stage = GenerateLessonStage()
    result = stage.execute(context, deps)
    
    assert result.success is True
    assert context.lesson_artifact["concepts"][0]["title"] == "Calculated Return"
