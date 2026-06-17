import os
import json
import pytest
import tempfile
import sys
import copy
from unittest.mock import MagicMock, patch

# Ensure paths
test_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(test_dir, "..")))
sys.path.insert(0, os.path.abspath(os.path.join(test_dir, "..", "core", "content")))

from curriculum_builder.enums import StageName, StageStatus, FailureCategory, CourseType, CurriculumSourceType, SectionIssueCode
from curriculum_builder.models import CourseConfig, PipelineContext, StageResult, SectionPlan
from curriculum_builder.stage import StageDependencies
from curriculum_builder.stages.build_concept_packets import BuildConceptPacketsStage
from curriculum_builder.stages.decompose_objective import DecomposeObjectiveStage
from curriculum_builder.stages.build_section_plan import BuildSectionPlanStage
from curriculum_builder.stages.generate_section import GenerateSectionStage
from curriculum_builder.stages.review_section import ReviewSectionStage
from curriculum_builder.stages.repair_section import RepairSectionStage
from curriculum_builder.stages.assemble_lesson import AssembleLessonStage
from curriculum_builder.stages.review_assembled_lesson import ReviewAssembledLessonStage
from curriculum_builder.provider import MockProvider, ProviderResponse

@pytest.fixture
def temp_workspace():
    with tempfile.TemporaryDirectory() as temp_dir:
        yield temp_dir

def create_test_context(temp_dir, use_section_graph=True):
    config = CourseConfig(
        course_id="test_course",
        course_type=CourseType.CFA,
        curriculum_version="2027",
        curriculum_source_type=CurriculumSourceType.AUTHORITATIVE,
        curriculum_path="dummy.json",
        evidence_map_path="dummy.jsonl",
        output_dir=os.path.join(temp_dir, "output"),
        checkpoint_db_path=os.path.join(temp_dir, "checkpoint.sqlite"),
        run_id="test_run",
        dry_run=False,
        use_section_graph=use_section_graph
    )
    context = PipelineContext(course_config=config)
    context.objective_id = "los_01"
    context.blueprint = MagicMock()
    context.blueprint.objective_text = "describe, compare, and interpret returns"
    context.blueprint.core_concepts = [MagicMock(concept_name="arithmetic mean", source_chunk_ids=["chunk_1"])]
    context.blueprint.supporting_concepts = []
    context.blueprint.evidence_chunk_ids = ["chunk_1"]
    return context

def test_build_concept_packets_logic(temp_workspace):
    context = create_test_context(temp_workspace)
    mock_prov = MockProvider()
    mock_prov.add_expected_response(ProviderResponse(
        success=True,
        parsed_json={
            "arithmetic mean": {
                "concept_id": "am",
                "canonical_name": "Arithmetic Mean",
                "definition_claims": ["claim 1"],
                "status": "SUPPORTED"
            }
        }
    ))
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    stage = BuildConceptPacketsStage()
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
        res = stage.execute(context, deps)
        assert res.success is True
        assert "arithmetic mean" in context.concept_packets

def test_decompose_objective_logic(temp_workspace):
    context = create_test_context(temp_workspace)
    mock_prov = MockProvider()
    mock_prov.add_expected_response(ProviderResponse(
        success=True,
        parsed_json={
            "describe_demands": ["describe arithmetic mean"],
            "required_output_behaviors": ["must show formula"]
        }
    ))
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    stage = DecomposeObjectiveStage()
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
        res = stage.execute(context, deps)
        assert res.success is True
        assert context.objective_demands_artifact["describe_demands"] == ["describe arithmetic mean"]

def test_build_section_plan_logic(temp_workspace):
    context = create_test_context(temp_workspace)
    context.concept_packets = {"am": {}}
    context.objective_demands_artifact = {"describe_demands": []}
    mock_prov = MockProvider()
    mock_prov.add_expected_response(ProviderResponse(
        success=True,
        parsed_json={
            "sections": [
                {
                    "section_id": "sec_1",
                    "purpose": "Intro",
                    "required_concepts": ["am"]
                }
            ]
        }
    ))
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    stage = BuildSectionPlanStage()
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
        res = stage.execute(context, deps)
        assert res.success is True
        assert len(context.section_plan) == 1
        assert context.section_plan[0].section_id == "sec_1"

def test_generate_section_receives_only_relevant_context(temp_workspace):
    context = create_test_context(temp_workspace)
    context.concept_packets = {
        "am": {"data": "relevant"},
        "gm": {"data": "irrelevant"}
    }
    context.section_plan = [
        SectionPlan(section_id="sec_1", purpose="p", required_concepts=["am"], evidence_packet_ids=[], definitions_required=[], intuition_goal="", example_requirements=[], comparison_requirements=[], interpretation_requirements=[], misconception_requirements=[], expected_learner_outcome="")
    ]
    
    mock_prov = MagicMock()
    mock_prov.generate.return_value = ProviderResponse(success=True, parsed_json={"title": "T", "content": "C", "metadata": {}})
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    stage = GenerateSectionStage()
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")), \
         patch("curriculum_builder.instruction_profile_loader.load_profile", return_value=MagicMock(requirements=[])):
        res = stage.execute(context, deps)
        assert res.success is True
        
        # Verify prompt only contains "am" packet
        args, kwargs = mock_prov.generate.call_args
        prompt = kwargs["prompt"]
        assert "relevant" in prompt
        assert "irrelevant" not in prompt

def test_review_section_rejects_off_blueprint(temp_workspace):
    context = create_test_context(temp_workspace)
    # Include valid mapping to pass pre-review validation
    context.section_candidates["sec_1"] = {
        "content": "C", 
        "metadata": {"evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"claim": ["c1"]}}
    }
    context.section_plan = [
        SectionPlan(section_id="sec_1", purpose="p", required_concepts=["am"], evidence_packet_ids=[], definitions_required=[], intuition_goal="", example_requirements=[], comparison_requirements=[], interpretation_requirements=[], misconception_requirements=[], expected_learner_outcome="")
    ]
    context.concept_packets = {"am": {"approved_evidence_chunk_ids": ["c1"]}}
    
    mock_prov = MockProvider()
    mock_prov.add_expected_response(ProviderResponse(
        success=True,
        parsed_json={
            "issues": [
                {"code": "OFF_TOPIC", "message": "msg", "dimension": "off-blueprint"},
                {"code": "FACT_ERR", "message": "msg", "dimension": "factual"}
            ]
        }
    ))
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    stage = ReviewSectionStage()
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
        res = stage.execute(context, deps)
        assert res.status == StageStatus.REPAIR_REQUIRED
        # Should only have factual issue (normalized to UNKNOWN)
        assert len(context.section_review_results["sec_1"]) == 1
        assert context.section_review_results["sec_1"][0]["code"] == SectionIssueCode.UNKNOWN_ISSUE.value

def test_assemble_lesson_blocks_on_missing_sections(temp_workspace):
    context = create_test_context(temp_workspace)
    context.section_plan = [
        SectionPlan(section_id="sec_1", purpose="p", required_concepts=["am"], evidence_packet_ids=[], definitions_required=[], intuition_goal="", example_requirements=[], comparison_requirements=[], interpretation_requirements=[], misconception_requirements=[], expected_learner_outcome=""),
        SectionPlan(section_id="sec_2", purpose="p", required_concepts=["gm"], evidence_packet_ids=[], definitions_required=[], intuition_goal="", example_requirements=[], comparison_requirements=[], interpretation_requirements=[], misconception_requirements=[], expected_learner_outcome="")
    ]
    context.accepted_sections = {"sec_1": {"title": "T", "content": "C", "metadata": {}}}
    
    deps = StageDependencies(provider=MagicMock(), state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    
    stage = AssembleLessonStage()
    res = stage.execute(context, deps)
    assert res.success is False
    assert "Missing sections: ['sec_2']" in res.safe_message

def test_checkpoint_resume_skips_accepted_sections(temp_workspace):
    # This is more of an orchestrator test but we can mock it here
    from curriculum_builder.router import determine_next_stage
    
    context = create_test_context(temp_workspace)
    context.section_plan = [
        SectionPlan(section_id="sec_1", purpose="p", required_concepts=["am"], evidence_packet_ids=[], definitions_required=[], intuition_goal="", example_requirements=[], comparison_requirements=[], interpretation_requirements=[], misconception_requirements=[], expected_learner_outcome=""),
        SectionPlan(section_id="sec_2", purpose="p", required_concepts=["gm"], evidence_packet_ids=[], definitions_required=[], intuition_goal="", example_requirements=[], comparison_requirements=[], interpretation_requirements=[], misconception_requirements=[], expected_learner_outcome="")
    ]
    context.accepted_sections = {"sec_1": {}}
    
    latest_result = StageResult(stage=StageName.REVIEW_SECTION, status=StageStatus.VALIDATED, success=True)
    next_stage = determine_next_stage(context, latest_result)
    
        # Since sec_1 is accepted and sec_2 is not, it should go back to GENERATE_SECTION
    assert next_stage == StageName.GENERATE_SECTION

def test_build_concept_packets_with_legacy_string_concepts(temp_workspace):
    # Proves: build_concept_packets supports legacy plain string concepts
    context = create_test_context(temp_workspace)
    # Ensure blueprint chunks match concept chunks for tests
    context.blueprint.evidence_chunk_ids = ["c1", "c2"]
    context.blueprint.core_concepts = ["Legacy Concept A"]
    context.blueprint.supporting_concepts = ["Legacy Concept B"]
    
    mock_prov = MockProvider()
    # Mock return where claims are provided
    mock_prov.add_expected_response(ProviderResponse(
        success=True,
        parsed_json={
            "Legacy Concept A": {
                "concept_id": "lca",
                "canonical_name": "Legacy Concept A",
                "definition_claims": [{"claim": "D1", "evidence_chunk_ids": ["c1"]}],
                "status": "SUPPORTED"
            },
            "Legacy Concept B": {
                "concept_id": "lcb",
                "canonical_name": "Legacy Concept B",
                "definition_claims": [{"claim": "D2", "evidence_chunk_ids": ["c2"]}],
                "status": "SUPPORTED"
            }
        }
    ))
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    stage = BuildConceptPacketsStage()
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
        res = stage.execute(context, deps)
        assert res.success is True
        assert "Legacy Concept A" in context.concept_packets
        assert "Legacy Concept B" in context.concept_packets
        assert context.concept_packets["Legacy Concept A"]["canonical_name"] == "Legacy Concept A"

def test_section_repair_loop_enforces_limit_exactly(temp_workspace):
    # Proves: exactly 3 repair calls when max_attempts_per_stage=3
    # Proves: no fourth call (LLM call)
    # Proves: failure after three repairs blocks assembly
    context = create_test_context(temp_workspace)
    context.course_config.max_attempts_per_stage = 3
    context.section_plan = [SectionPlan(section_id="sec_1", purpose="p", required_concepts=["am"])]
    context.concept_packets = {"am": {}}
    context.section_candidates["sec_1"] = {"title": "Orig", "content": "Original Content", "metadata": {"section_id": "sec_1"}}
    
    # Simulate first review failure
    context.section_review_results["sec_1"] = [{"code": "ERR1", "message": "m1", "dimension": "factual"}]
    
    mock_prov = MagicMock()
    mock_prov.generate.return_value = ProviderResponse(success=True, parsed_json={"title": "T", "content": "Repaired", "metadata": {}})
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    repair_stage = RepairSectionStage()
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
        # Call 1
        context.attempt_counts[repair_stage.name.value] = 1
        res = repair_stage.execute(context, deps)
        assert res.success is True
        # history: [original, repair_1]
        assert len(context.section_repair_history["sec_1"]) == 2
        
        # Call 2
        context.attempt_counts[repair_stage.name.value] = 2
        res = repair_stage.execute(context, deps)
        assert res.success is True
        # history: [original, repair_1, repair_2]
        assert len(context.section_repair_history["sec_1"]) == 3
        
        # Call 3
        context.attempt_counts[repair_stage.name.value] = 3
        res = repair_stage.execute(context, deps)
        assert res.success is True
        # history: [original, repair_1, repair_2, repair_3]
        assert len(context.section_repair_history["sec_1"]) == 4
        
        # Call 4 (Exhaustion)
        context.attempt_counts[repair_stage.name.value] = 4
        res = repair_stage.execute(context, deps)
        assert res.success is False
        assert res.status == StageStatus.FAILED
        assert res.failure_category == FailureCategory.REPAIR_EXHAUSTED
        
        # Verify no 4th LLM call
        assert mock_prov.generate.call_count == 3
        
        # Verify diagnostics
        assert res.metrics["section_id"] == "sec_1"
        assert res.metrics["attempts_used"] == 3
        assert "ERR1" in res.metrics["final_issue_codes"]
        assert res.metrics["quarantine_reason"] == "Section repair attempts exhausted (including escalation if enabled)"
        
        # Verify original restoration
        assert context.section_candidates["sec_1"]["content"] == "Original Content"
        
        # Verify history contains original and terminal failure
        history = context.section_repair_history["sec_1"]
        assert history[0]["role"] == "original"
        assert history[-1]["role"] == "terminal_failure"
        assert len(history) == 5 # [original, r1, r2, r3, terminal]

def test_section_repair_advances_on_success(temp_workspace):
    # Proves: success on the third repair advances to the next section
    context = create_test_context(temp_workspace)
    context.course_config.max_attempts_per_stage = 3
    context.section_plan = [
        SectionPlan(section_id="sec_1", purpose="p1", required_concepts=["am"]),
        SectionPlan(section_id="sec_2", purpose="p2", required_concepts=["gm"])
    ]
    context.concept_packets = {
        "am": {"approved_evidence_chunk_ids": ["c1"]}, 
        "gm": {"approved_evidence_chunk_ids": ["c2"]}
    }
    context.section_candidates["sec_1"] = {
        "title": "Orig", "content": "C", 
        "metadata": {"evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}
    }
    context.section_review_results["sec_1"] = [{"code": "ERR", "message": "m", "dimension": "factual"}]
    
    # Mock Provider setup
    mock_prov = MagicMock()
    # 1. Gen sec_1 (NOT USED HERE)
    # 2. Repair 1 -> Candidate 1
    # 3. Review 2 -> Fails (E2)
    # 4. Repair 2 -> Candidate 2
    # 5. Review 3 -> Fails (E3)
    # 6. Repair 3 -> Candidate 3
    # 7. Review 4 -> Success
    
    mock_prov.generate.side_effect = [
        ProviderResponse(success=True, parsed_json={"title": "R1", "content": "C1", "metadata": {"evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}), # repair 1
        ProviderResponse(success=True, parsed_json={"issues": [{"code": SectionIssueCode.FACTUAL_ERROR.value, "message": "m2", "dimension": "factual"}]}), # review 2
        ProviderResponse(success=True, parsed_json={"title": "R2", "content": "C2", "metadata": {"evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}), # repair 2
        ProviderResponse(success=True, parsed_json={"issues": [{"code": SectionIssueCode.FACTUAL_ERROR.value, "message": "m3", "dimension": "factual"}]}), # review 3
        ProviderResponse(success=True, parsed_json={"title": "R3", "content": "C3", "metadata": {"evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}), # repair 3
        ProviderResponse(success=True, parsed_json={"issues": []}), # review success 4
        ProviderResponse(success=True, parsed_json={"title": "S2", "content": "C2", "metadata": {"evidence_chunk_ids": ["c2"], "claim_to_evidence_mappings": {"c": ["c2"]}}}), # gen sec_2
    ]
    
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    repair_stage = RepairSectionStage()
    review_stage = ReviewSectionStage()
    gen_stage = GenerateSectionStage()
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")), \
         patch("curriculum_builder.instruction_profile_loader.load_profile", return_value=MagicMock(requirements=[])):
        
        # Repair 1
        context.attempt_counts[repair_stage.name.value] = 1
        repair_stage.execute(context, deps)
        # Review 2 (Fail)
        context.attempt_counts[review_stage.name.value] = 2
        review_stage.execute(context, deps)
        
        # Repair 2
        context.attempt_counts[repair_stage.name.value] = 2
        repair_stage.execute(context, deps)
        # Review 3 (Fail)
        context.attempt_counts[review_stage.name.value] = 3
        review_stage.execute(context, deps)
        
        # Repair 3
        context.attempt_counts[repair_stage.name.value] = 3
        repair_stage.execute(context, deps)
        
        # history: [original, r1, r2, r3]
        assert len(context.section_repair_history["sec_1"]) == 4
        
        # Review 4 (Success)
        context.attempt_counts[review_stage.name.value] = 4
        res = review_stage.execute(context, deps)
        assert res.success is True
        assert "sec_1" in context.accepted_sections
        
        # Next stage should be GENERATE_SECTION for sec_2
        from curriculum_builder.router import determine_next_stage
        next_stage = determine_next_stage(context, res)
        assert next_stage == StageName.GENERATE_SECTION
        
        # Gen sec_2
        res = gen_stage.execute(context, deps)
        assert res.success is True
        assert "sec_2" in context.section_candidates

def test_section_repair_candidate_and_issue_alignment(temp_workspace):
    # Proves: latest candidate and matching issues are used on every attempt
    context = create_test_context(temp_workspace)
    context.section_plan = [SectionPlan(section_id="sec_1", purpose="p", required_concepts=["am"])]
    context.concept_packets = {"am": {"approved_evidence_chunk_ids": ["c1"]}}
    
    # Initial candidate from GENERATE_SECTION
    context.section_candidates["sec_1"] = {"title": "Initial", "content": "Initial Content", "metadata": {"section_id": "sec_1", "evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}
    
    # Review 1 fails with ISSUE_1
    context.section_review_results["sec_1"] = [{"code": SectionIssueCode.FACTUAL_ERROR.value, "message": "m1", "dimension": "factual"}]
    
    mock_prov = MagicMock()
    # Repair 1 produces Candidate 2
    # Review 2 fails with ISSUE_2
    # Repair 2 receives Candidate 2 and ISSUE_2
    mock_prov.generate.side_effect = [
        ProviderResponse(success=True, parsed_json={"title": "T2", "content": "Content 2", "metadata": {"section_id": "sec_1", "evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}), # repair 1
        ProviderResponse(success=True, parsed_json={"issues": [{"code": SectionIssueCode.PEDAGOGY_GAP.value, "message": "m2", "dimension": "pedagogy"}]}), # review 1
        ProviderResponse(success=True, parsed_json={"title": "T3", "content": "Content 3", "metadata": {"section_id": "sec_1", "evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}), # repair 2
    ]
    
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    repair_stage = RepairSectionStage()
    review_stage = ReviewSectionStage()
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
        # Call 1: Repair
        context.attempt_counts[repair_stage.name.value] = 1
        repair_stage.execute(context, deps)
        # Verify Repair 1 received "Initial Content" and "SEC_FACTUAL_ERROR"
        args, kwargs = mock_prov.generate.call_args_list[0]
        assert "Initial Content" in kwargs["prompt"]
        assert SectionIssueCode.FACTUAL_ERROR.value in kwargs["prompt"]
        
        # Call 2: Review
        context.attempt_counts[review_stage.name.value] = 2
        review_stage.execute(context, deps)
        assert context.section_review_results["sec_1"][0]["code"] == SectionIssueCode.PEDAGOGY_GAP.value
        
        # Call 3: Repair 2
        context.attempt_counts[repair_stage.name.value] = 2
        repair_stage.execute(context, deps)
        # Verify Repair 2 received "Content 2" and "SEC_PEDAGOGY_GAP"
        args, kwargs = mock_prov.generate.call_args_list[2] # skip review call
        assert "Content 2" in kwargs["prompt"]
        assert SectionIssueCode.PEDAGOGY_GAP.value in kwargs["prompt"]
        assert "Initial Content" not in kwargs["prompt"] # should use latest
        assert SectionIssueCode.FACTUAL_ERROR.value not in kwargs["prompt"]

def test_section_repair_integration_loop_enforces_limit(temp_workspace):
    # Proves: generate section -> fail review repeatedly -> run exactly 3 repairs -> no 4th -> quarantine
    # Exercises the REAL router loop.
    from curriculum_builder.router import determine_next_stage
    from curriculum_builder.registry import get_stage_class
    
    context = create_test_context(temp_workspace)
    context.course_config.max_attempts_per_stage = 3
    context.section_plan = [SectionPlan(section_id="sec_1", purpose="p", required_concepts=["am"])]
    context.concept_packets = {"am": {"approved_evidence_chunk_ids": ["c1"]}}
    
    # Mock Provider setup
    mock_prov = MagicMock()
    # 1. Gen sec_1
    # 2. Review fails (ISSUE 1) -> triggers Repair 1
    # 3. Repair 1 -> triggers Review 2
    # 4. Review 2 fails (ISSUE 2) -> triggers Repair 2
    # 5. Repair 2 -> triggers Review 3
    # 6. Review 3 fails (ISSUE 3) -> triggers Repair 3
    # 7. Repair 3 -> triggers Review 4
    # 8. Review 4 fails (ISSUE 4) -> triggers Repair 4 -> Exhaustion
    
    mock_prov.generate.side_effect = [
        ProviderResponse(success=True, parsed_json={"title": "T1", "content": "C1", "metadata": {"evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}), # Gen
        ProviderResponse(success=True, parsed_json={"issues": [{"code": SectionIssueCode.FACTUAL_ERROR.value, "message": "m1", "dimension": "factual"}]}), # Rev 1
        ProviderResponse(success=True, parsed_json={"title": "T2", "content": "C2", "metadata": {"evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}), # Rep 1
        ProviderResponse(success=True, parsed_json={"issues": [{"code": SectionIssueCode.PEDAGOGY_GAP.value, "message": "m2", "dimension": "pedagogy"}]}), # Rev 2
        ProviderResponse(success=True, parsed_json={"title": "T3", "content": "C3", "metadata": {"evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}), # Rep 2
        ProviderResponse(success=True, parsed_json={"issues": [{"code": SectionIssueCode.CLARITY_ISSUE.value, "message": "m3", "dimension": "clarity"}]}), # Rev 3
        ProviderResponse(success=True, parsed_json={"title": "T4", "content": "C4", "metadata": {"evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}), # Rep 3
        ProviderResponse(success=True, parsed_json={"issues": [{"code": SectionIssueCode.OFF_BLUEPRINT_CLAIM.value, "message": "m4", "dimension": "clarity"}]}), # Rev 4
    ]
    
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    current_stage_name = StageName.GENERATE_SECTION
    res = None
    
    repair_calls = 0
    review_calls = 0
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")), \
         patch("curriculum_builder.instruction_profile_loader.load_profile", return_value=MagicMock(requirements=[])):
             
        while current_stage_name:
            stage_cls = get_stage_class(current_stage_name)
            stage = stage_cls()
            
            # Simulate orchestrator increment
            context.attempt_counts[current_stage_name.value] = context.attempt_counts.get(current_stage_name.value, 0) + 1
            
            res = stage.execute(context, deps)
            
            if current_stage_name == StageName.REPAIR_SECTION:
                repair_calls += 1
            if current_stage_name == StageName.REVIEW_SECTION:
                review_calls += 1
                
            current_stage_name = determine_next_stage(context, res)
            
            if repair_calls > 4: # safety break
                break

    # verify exactly 3 repairs ran
    assert repair_calls == 3
    # verify 4 reviews ran (initial + 3 after each repair)
    assert review_calls == 4
    
    # Loop terminated because router returned None
    assert current_stage_name is None
    
    # The last result was from REVIEW_SECTION (4), which failed
    assert res.status == StageStatus.REPAIR_REQUIRED
    
    # Verify that assembly would be blocked
    assemble_stage = AssembleLessonStage()
    res_assemble = assemble_stage.execute(context, deps)
    assert res_assemble.success is False
    assert "Missing sections" in res_assemble.safe_message
    
    # verify no 4th repair call
    assert mock_prov.generate.call_count == 8 # 1 (gen) + 4 (rev) + 3 (rep)

def test_canonical_uuid_flow_and_rejection(temp_workspace):
    # Proves: canonical UUIDs survive, numeric IDs and unknown UUIDs are rejected
    context = create_test_context(temp_workspace)
    uuid_1 = "068cbc7d-8f01-4c8f-8569-36ca8dcf5922"
    uuid_2 = "25261f47-2af0-4a81-92ce-94474d5db258"
    
    context.concept_packets = {
        "am": {"approved_evidence_chunk_ids": [uuid_1, uuid_2]}
    }
    context.section_plan = [SectionPlan(section_id="sec_1", purpose="p", required_concepts=["am"])]
    
    # 1. Candidate with valid UUIDs
    context.section_candidates["sec_1"] = {
        "title": "T", "content": "C", 
        "metadata": {
            "evidence_chunk_ids": [uuid_1], 
            "claim_to_evidence_mappings": {"claim": [uuid_1]}
        }
    }
    
    deps = StageDependencies(provider=MockProvider(), state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    stage = ReviewSectionStage()
    res = stage.execute(context, deps)
    assert res.success is True
    
    # 2. Candidate with numeric ID "12" (must be rejected)
    context.accepted_sections.clear() # Clear to re-review same section
    context.section_candidates["sec_1"]["metadata"]["evidence_chunk_ids"] = ["12"]
    res = stage.execute(context, deps)
    assert res.status == StageStatus.REPAIR_REQUIRED
    codes = [i["code"] for i in context.section_review_results["sec_1"]]
    assert SectionIssueCode.INVALID_EVIDENCE_ID.value in codes
    
    # 3. Candidate with unknown UUID (must be rejected)
    context.accepted_sections.clear()
    unknown_uuid = "e9d5b028-c401-4252-9d49-51b324b8a519"
    context.section_candidates["sec_1"]["metadata"]["evidence_chunk_ids"] = [unknown_uuid]
    res = stage.execute(context, deps)
    assert res.status == StageStatus.REPAIR_REQUIRED
    codes = [i["code"] for i in context.section_review_results["sec_1"]]
    assert SectionIssueCode.INVALID_EVIDENCE_ID.value in codes

def test_issue_code_deduplication(temp_workspace):
    # Proves: duplicate issue codes in provenance are deduplicated while preserving order
    context = create_test_context(temp_workspace)
    context.section_plan = [SectionPlan(section_id="sec_1", purpose="p", required_concepts=["am"])]
    context.concept_packets = {"am": {"approved_evidence_chunk_ids": ["c1"]}}
    context.section_candidates["sec_1"] = {"title": "T", "content": "C", "metadata": {"evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}
    
    mock_prov = MockProvider()
    # Return duplicate codes
    mock_prov.add_expected_response(ProviderResponse(
        success=True,
        parsed_json={
            "issues": [
                {"code": SectionIssueCode.FACTUAL_ERROR.value, "message": "m1", "dimension": "factual"},
                {"code": SectionIssueCode.FACTUAL_ERROR.value, "message": "m2", "dimension": "factual"},
                {"code": SectionIssueCode.PEDAGOGY_GAP.value, "message": "m3", "dimension": "pedagogy"}
            ]
        }
    ))
    
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    stage = ReviewSectionStage()
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
        stage.execute(context, deps)
        
    # Check provenance
    args, kwargs = deps.artifact_store.write_artifact.call_args
    artifact = kwargs["content"]
    issue_codes = artifact["provenance"]["issue_codes"]
    assert issue_codes == [SectionIssueCode.FACTUAL_ERROR.value, SectionIssueCode.PEDAGOGY_GAP.value]

def test_assessment_label_filtering(temp_workspace):
    # Proves: assessment labels like "Module Quiz" are filtered from instructional concepts
    context = create_test_context(temp_workspace)
    context.blueprint.evidence_chunk_ids = ["c1", "c2", "c3"]
    context.blueprint.core_concepts = [
        MagicMock(concept_name="Valid Concept", source_chunk_ids=["c1"]),
        MagicMock(concept_name="Module Quiz 1.1", source_chunk_ids=["c2"])
    ]
    context.blueprint.supporting_concepts = [
        MagicMock(concept_name="Question 5", source_chunk_ids=["c3"])
    ]
    
    mock_prov = MockProvider()
    mock_prov.add_expected_response(ProviderResponse(
        success=True,
        parsed_json={
            "Valid Concept": {
                "concept_id": "vc", "canonical_name": "Valid Concept", 
                "definition_claims": [{"claim": "D", "evidence_chunk_ids": ["c1"]}],
                "status": "SUPPORTED"
            }
        }
    ))
    
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    stage = BuildConceptPacketsStage()
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
        stage.execute(context, deps)
        
    assert "Valid Concept" in context.concept_packets
    assert "Module Quiz 1.1" not in context.concept_packets
    assert "Question 5" not in context.concept_packets

def test_concept_packet_uuid_persistence(temp_workspace):
    # Proves: concept packets retain approved UUID evidence IDs in artifact
    context = create_test_context(temp_workspace)
    uuid = "068cbc7d-8f01-4c8f-8569-36ca8dcf5922"
    context.blueprint.evidence_chunk_ids = [uuid]
    context.blueprint.core_concepts = [
        MagicMock(concept_name="C1", source_chunk_ids=[uuid])
    ]
    
    mock_prov = MockProvider()
    mock_prov.add_expected_response(ProviderResponse(
        success=True,
        parsed_json={
            "C1": {
                "concept_id": "c1", "canonical_name": "C1", "status": "SUPPORTED",
                "definition_claims": [{"claim": "D", "evidence_chunk_ids": [uuid]}]
            }
        }
    ))
    
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    stage = BuildConceptPacketsStage()
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
        res = stage.execute(context, deps)
        assert res.success is True
        
    # Check artifact content
    assert deps.artifact_store.write_artifact.called
    args, kwargs = deps.artifact_store.write_artifact.call_args
    artifact = kwargs["content"]
    assert uuid in artifact["packets"]["C1"]["approved_evidence_chunk_ids"]

def test_section_review_validates_evidence_contracts(temp_workspace):
    # Proves: invalid evidence IDs (e.g. packet IDs) are caught
    # Proves: empty evidence mappings are caught
    context = create_test_context(temp_workspace)
    context.concept_packets = {
        "am": {"approved_evidence_chunk_ids": ["chunk_01"]}
    }
    context.section_plan = [SectionPlan(section_id="sec_1", purpose="p", required_concepts=["am"])]
    
    # 1. Candidate with packet ID as evidence ID
    context.section_candidates["sec_1"] = {
        "title": "T", "content": "C", 
        "metadata": {"evidence_chunk_ids": ["packet_01"], "claim_to_evidence_mappings": {"claim": ["packet_01"]}}
    }
    
    deps = StageDependencies(provider=MockProvider(), state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    stage = ReviewSectionStage()
    res = stage.execute(context, deps)
    
    assert res.status == StageStatus.REPAIR_REQUIRED
    codes = [i["code"] for i in context.section_review_results["sec_1"]]
    assert SectionIssueCode.INVALID_EVIDENCE_ID.value in codes

    # 2. Candidate with empty mappings
    context.section_candidates["sec_1"]["metadata"]["claim_to_evidence_mappings"] = {}
    res = stage.execute(context, deps)
    codes = [i["code"] for i in context.section_review_results["sec_1"]]
    assert SectionIssueCode.EVIDENCE_MAPPING_MISSING.value in codes

def test_repair_rejects_unsupported_concepts(temp_workspace):
    # Proves: Introduction of concepts not in the plan (e.g. IRR) is identified as an issue
    context = create_test_context(temp_workspace)
    context.section_plan = [SectionPlan(section_id="sec_1", purpose="p", required_concepts=["arithmetic mean"])]
    context.concept_packets = {"arithmetic mean": {"approved_evidence_chunk_ids": ["c1"]}}
    
    # Candidate introducing IRR
    context.section_candidates["sec_1"] = {
        "title": "Mean and IRR", 
        "content": "IRR is another metric.", 
        "metadata": {"evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"IRR": ["c1"]}}
    }
    
    mock_prov = MockProvider()
    mock_prov.add_expected_response(ProviderResponse(
        success=True,
        parsed_json={
            "issues": [
                {"code": SectionIssueCode.UNSUPPORTED_CONCEPT.value, "message": "Introduced IRR which is not in plan.", "dimension": "factual"}
            ]
        }
    ))
    
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    stage = ReviewSectionStage()
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
        res = stage.execute(context, deps)
        
    assert res.status == StageStatus.REPAIR_REQUIRED
    assert context.section_review_results["sec_1"][0]["code"] == SectionIssueCode.UNSUPPORTED_CONCEPT.value

def test_section_planner_produces_sequential_ids_and_bounds(temp_workspace):
    context = create_test_context(temp_workspace)
    context.objective_demands_artifact = {"required_output_behaviors": ["B1"]}
    context.concept_packets = {"C1": {}, "C2": {}, "C3": {}, "C4": {}, "C5": {}, "C6": {}, "C7": {}, "C8": {}}
    
    mock_prov = MockProvider()
    # Mocking 4 sections
    mock_prov.add_expected_response(ProviderResponse(
        success=True,
        parsed_json={
            "sections": [
                {"section_id": "sec_01", "purpose": "P1", "required_concepts": ["C1"]},
                {"section_id": "sec_02", "purpose": "P2", "required_concepts": ["C2"]},
                {"section_id": "sec_03", "purpose": "P3", "required_concepts": ["C3"]},
                {"section_id": "sec_04", "purpose": "P4", "required_concepts": ["C4"]}
            ]
        }
    ))
    
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    stage = BuildSectionPlanStage()
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
        res = stage.execute(context, deps)
        
    assert res.success is True
    ids = [s.section_id for s in context.section_plan]
    assert ids == ["sec_01", "sec_02", "sec_03", "sec_04"]
    assert 3 <= len(context.section_plan) <= 7

def test_blueprint_extraction_integration_path_filters_noise(temp_workspace):
    # Proves: noisy values do not reach concept packets in a real production-style flow
    from curriculum_builder.stages.build_blueprint import BuildBlueprintStage
    from curriculum_builder.stages.build_concept_packets import BuildConceptPacketsStage
    
    context = create_test_context(temp_workspace)
    context.subject_id = "quant"
    context.module_id = "lm_01"
    context.curriculum_node = {
        "learning_objective_id": "los_01",
        "statement": "describe and compare return measures",
        "concepts": ["Holding Period Return"]
    }
    context.evidence_strength = "strong"
    context.evidence_metadata = [{"evidence_chunk_ids": ["c1", "q1"], "evidence_document_ids": [1]}]
    
    # Mock chunks with real reported noise
    chunk_details = [
        {"chunk_id": "c1", "doc_id": 1, "title": "Common Measures Of Return", "text": "# Geometric Mean Return\nThe geometric mean return and holding period return are ...\n# OF ASSET RETURNS\nVARIOUS MEASURES OF RETURN"},
        {"chunk_id": "q1", "doc_id": 1, "title": "Quiz", "text": "Which is correct?\nA. 3.74\nB. 3.83\nCorrect Answer: A"}
    ]
    
    deps = StageDependencies(provider=MockProvider(), state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    bp_stage = BuildBlueprintStage()
    cp_stage = BuildConceptPacketsStage()
    
    # Run Blueprint Stage
    with patch("curriculum_builder.stages.build_blueprint.fetch_evidence_chunk_details", return_value=chunk_details):
        res = bp_stage.execute(context, deps)
        assert res.success is True
        
    # Run Concept Packets Stage (Dry-run to check filtering in CP input)
    context.course_config.dry_run = True
    res = cp_stage.execute(context, deps)
    assert res.success is True
    
    packets = context.concept_packets
    noisy_keys = ["A. 3.74", "B. 3.83", "Of Asset Returns", "Various Measures Of Return", "Quiz"]
    for key in noisy_keys:
        assert key not in packets
    
    # Verify legitimate concepts survived (should be titled case from extraction or from node)
    assert "Holding Period Return" in packets
    assert "Geometric Mean Return" in packets or "Specific Measures Of Return" in packets

# --- New Behavioral Tests ---

def test_two_planned_sections_sequential_acceptance(temp_workspace):
    # Proves: two planned sections are generated, reviewed, and accepted sequentially
    # Also proves: accepted section 1 is not regenerated while processing section 2
    context = create_test_context(temp_workspace)
    context.section_plan = [
        SectionPlan(section_id="sec_1", purpose="p1", required_concepts=["am"]),
        SectionPlan(section_id="sec_2", purpose="p2", required_concepts=["gm"])
    ]
    context.concept_packets = {
        "am": {"approved_evidence_chunk_ids": ["c1"]}, 
        "gm": {"approved_evidence_chunk_ids": ["c2"]}
    }
    
    mock_prov = MagicMock()
    # 1. Gen sec_1, 2. Review sec_1, 3. Gen sec_2, 4. Review sec_2
    mock_prov.generate.side_effect = [
        ProviderResponse(success=True, parsed_json={"title": "T1", "content": "C1", "metadata": {"evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}), # gen sec_1
        ProviderResponse(success=True, parsed_json={"issues": []}), # review sec_1
        ProviderResponse(success=True, parsed_json={"title": "T2", "content": "C2", "metadata": {"evidence_chunk_ids": ["c2"], "claim_to_evidence_mappings": {"c": ["c2"]}}}), # gen sec_2
        ProviderResponse(success=True, parsed_json={"issues": []}), # review sec_2
    ]
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    gen_stage = GenerateSectionStage()
    rev_stage = ReviewSectionStage()
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")), \
         patch("curriculum_builder.instruction_profile_loader.load_profile", return_value=MagicMock(requirements=[])):
        
        # Step 1: Gen sec_1
        res = gen_stage.execute(context, deps)
        assert res.success is True
        assert "sec_1" in context.section_candidates
        assert "sec_2" not in context.section_candidates
        
        # Step 2: Review sec_1
        res = rev_stage.execute(context, deps)
        assert res.success is True
        assert "sec_1" in context.accepted_sections
        
        # Step 3: Gen sec_2
        res = gen_stage.execute(context, deps)
        assert res.success is True
        assert "sec_2" in context.section_candidates
        
        # Verify sec_1 was not regenerated (count check)
        # 1 (gen sec_1) + 1 (rev sec_1) + 1 (gen sec_2) = 3 calls so far
        assert mock_prov.generate.call_count == 3
        
        # Step 4: Review sec_2
        res = rev_stage.execute(context, deps)
        assert res.success is True
        assert "sec_2" in context.accepted_sections

def test_unresolved_section_repair_is_bounded_and_blocks_assembly(temp_workspace):
    context = create_test_context(temp_workspace)
    context.course_config.max_attempts_per_stage = 2
    context.section_plan = [SectionPlan(section_id="sec_1", purpose="p", required_concepts=["am"])]
    context.concept_packets = {"am": {}}
    context.section_candidates["sec_1"] = {"content": "C", "metadata": {}}
    context.section_review_results["sec_1"] = [{"code": "ERR", "message": "msg", "dimension": "factual"}]
    
    mock_prov = MockProvider()
    mock_prov.add_expected_response(ProviderResponse(success=True, parsed_json={"title": "T", "content": "C", "metadata": {}})) # repair 1
    mock_prov.add_expected_response(ProviderResponse(success=True, parsed_json={"title": "T", "content": "C", "metadata": {}})) # repair 2
    
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    repair_stage = RepairSectionStage()
    assemble_stage = AssembleLessonStage()
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
        # Attempt 1
        context.attempt_counts[repair_stage.name.value] = 1
        res = repair_stage.execute(context, deps)
        assert res.success is True
        assert len(context.section_repair_history["sec_1"]) == 2
        
        # Attempt 2
        context.attempt_counts[repair_stage.name.value] = 2
        res = repair_stage.execute(context, deps)
        assert res.success is True
        assert len(context.section_repair_history["sec_1"]) == 3
        
        # Attempt 3 (Exhausted)
        context.attempt_counts[repair_stage.name.value] = 3
        res = repair_stage.execute(context, deps)
        assert res.success is False
        assert res.status == StageStatus.FAILED
        assert res.failure_category == FailureCategory.REPAIR_EXHAUSTED
        
        # Assemble blocks
        res = assemble_stage.execute(context, deps)
        assert res.success is False
        assert "Missing sections" in res.safe_message

def test_use_section_graph_false_follows_legacy_path():
    from curriculum_builder.router import determine_next_stage
    context = create_test_context("/tmp", use_section_graph=False)
    
    latest_result = StageResult(stage=StageName.BUILD_BLUEPRINT, status=StageStatus.GENERATED, success=True)
    next_stage = determine_next_stage(context, latest_result)
    
    assert next_stage == StageName.BUILD_LESSON_ARCHITECTURE

def test_dry_run_performs_zero_provider_calls(temp_workspace):
    context = create_test_context(temp_workspace)
    context.course_config.dry_run = True
    context.section_plan = [SectionPlan(section_id="sec_1", purpose="p", required_concepts=["am"])]
    context.concept_packets = {"am": {}}
    
    mock_prov = MagicMock()
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")

    stages = [
        BuildConceptPacketsStage(),
        DecomposeObjectiveStage(),
        BuildSectionPlanStage(),
        GenerateSectionStage(),
        ReviewSectionStage()
    ]
    
    for stage in stages:
        with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
            stage.execute(context, deps)
        
    mock_prov.generate.assert_not_called()

def test_cli_flag_enables_section_graph(temp_workspace):
    from run_course_production import main
    import sys
    
    # We need to mock CourseOrchestrator to avoid full run
    with patch("run_course_production.CourseOrchestrator") as mock_orch, \
         patch("run_course_production.parse_curriculum_objectives") as mock_parse, \
         patch("run_course_production.StateStore"), \
         patch("run_course_production.json.dump"):
             
        mock_parse.return_value = [{"subject_id": "s", "module_id": "m", "objective_id": "o", "statement": "st"}]
        
        # Setup a realistic mock context
        mock_context = MagicMock()
        mock_context.latest_result.success = True
        mock_context.latest_result.stage = StageName.EXPORT_PACKAGE
        mock_context.latest_result.status = StageStatus.PUBLISHED
        mock_context.attempt_counts = {}
        mock_context.validation_results = None
        mock_context.artifact_paths = {}
        mock_orch.return_value.run.return_value = mock_context

        # Simulate CLI call
        test_args = [
            "run_course_production.py",
            "--use-section-graph",
            "--objective-id", "o",
            "--curriculum-path", "dummy.json",
            "--dry-run"
        ]
        with patch.object(sys, 'argv', test_args):
            try:
                main()
            except SystemExit:
                pass
                
        # Check config passed to orchestrator
        assert mock_orch.called
        args, kwargs = mock_orch.call_args
        config = args[0]
        assert config.use_section_graph is True

def test_cli_propagation_escalation_flags(temp_workspace):
    from run_course_production import main
    import sys
    
    with patch("run_course_production.CourseOrchestrator") as mock_orch, \
         patch("run_course_production.parse_curriculum_objectives") as mock_parse, \
         patch("run_course_production.StateStore"), \
         patch("run_course_production.json.dump"):
             
        mock_parse.return_value = [{"subject_id": "s", "module_id": "m", "objective_id": "o", "statement": "st"}]
        
        mock_context = MagicMock()
        mock_context.latest_result.success = True
        mock_context.latest_result.stage = StageName.EXPORT_PACKAGE
        mock_context.latest_result.status = StageStatus.PUBLISHED
        mock_context.attempt_counts = {}
        mock_context.validation_results = None
        mock_context.artifact_paths = {}
        mock_orch.return_value.run.return_value = mock_context

        test_args = [
            "run_course_production.py",
            "--escalation-enabled",
            "--escalation-provider", "cloud_prov",
            "--escalation-model", "cloud_mod",
            "--max-escalation-attempts", "2",
            "--escalation-timeout", "600",
            "--escalation-cost-limit", "0.50",
            "--objective-id", "o",
            "--curriculum-path", "dummy.json",
            "--dry-run"
        ]
        with patch.object(sys, 'argv', test_args):
            try:
                main()
            except SystemExit:
                pass
                
        assert mock_orch.called
        args, kwargs = mock_orch.call_args
        config = args[0]
        assert config.escalation_enabled is True
        assert config.escalation_provider == "cloud_prov"
        assert config.escalation_model == "cloud_mod"
        assert config.max_escalation_attempts == 2
        assert config.escalation_timeout == 600
        assert config.escalation_cost_limit == 0.50

def test_cloud_escalation_runs_only_after_local_exhaustion(temp_workspace):
    # Proves: cloud escalation runs only after local attempts are exhausted
    # Proves: cloud escalation does not run when disabled
    context = create_test_context(temp_workspace)
    context.course_config.max_attempts_per_stage = 1
    context.course_config.escalation_enabled = False # Initially disabled
    context.course_config.max_escalation_attempts = 1
    
    context.section_plan = [SectionPlan(section_id="sec_1", purpose="p", required_concepts=["am"])]
    context.concept_packets = {"am": {"approved_evidence_chunk_ids": ["c1"]}}
    context.section_candidates["sec_1"] = {"title": "T", "content": "C", "metadata": {"section_id": "sec_1", "evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}
    context.section_review_results["sec_1"] = [{"code": "ERR", "message": "m", "dimension": "factual"}]
    
    mock_prov = MockProvider()
    mock_prov.add_expected_response(ProviderResponse(success=True, parsed_json={"title": "L1", "content": "Local 1", "metadata": {"section_id": "sec_1", "evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}))
    
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    repair_stage = RepairSectionStage()
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
        # Attempt 1 (Local)
        context.attempt_counts[repair_stage.name.value] = 1
        res = repair_stage.execute(context, deps)
        assert res.success is True
        assert not res.metrics.get("is_escalation", False)
        
        # Attempt 2 (Exhausted, escalation disabled)
        context.attempt_counts[repair_stage.name.value] = 2
        res = repair_stage.execute(context, deps)
        assert res.status == StageStatus.FAILED
        
        # Enable escalation
        context.course_config.escalation_enabled = True
        mock_prov.add_expected_response(ProviderResponse(success=True, parsed_json={"title": "C1", "content": "Cloud 1", "metadata": {"section_id": "sec_1", "evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}))
        
        # Attempt 2 (Escalated)
        res = repair_stage.execute(context, deps)
        assert res.success is True
        assert res.metrics["is_escalation"] is True

def test_successful_cloud_repair_advances(temp_workspace):
    # Proves: successful cloud repair advances to the next section
    # Exercises real router loop with escalation
    from curriculum_builder.router import determine_next_stage
    from curriculum_builder.registry import get_stage_class
    
    context = create_test_context(temp_workspace)
    context.course_config.max_attempts_per_stage = 1
    context.course_config.escalation_enabled = True
    context.course_config.max_escalation_attempts = 1
    
    context.section_plan = [
        SectionPlan(section_id="sec_1", purpose="p1", required_concepts=["am"]),
        SectionPlan(section_id="sec_2", purpose="p2", required_concepts=["gm"])
    ]
    context.concept_packets = {
        "am": {"approved_evidence_chunk_ids": ["c1"]},
        "gm": {"approved_evidence_chunk_ids": ["c2"]}
    }
    
    mock_prov = MockProvider()
    mock_prov.add_expected_response(ProviderResponse(success=True, parsed_json={"title": "T1", "content": "C1", "metadata": {"section_id": "sec_1", "evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}})) # gen
    mock_prov.add_expected_response(ProviderResponse(success=True, parsed_json={"issues": [{"code": "E1", "message": "m1", "dimension": "factual"}]})) # review 1 fail
    mock_prov.add_expected_response(ProviderResponse(success=True, parsed_json={"title": "R1", "content": "Local Repair", "metadata": {"section_id": "sec_1", "evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}})) # repair 1 local
    mock_prov.add_expected_response(ProviderResponse(success=True, parsed_json={"issues": [{"code": "E2", "message": "m2", "dimension": "factual"}]})) # review 2 fail
    mock_prov.add_expected_response(ProviderResponse(success=True, parsed_json={"title": "E1", "content": "Cloud Repair", "metadata": {"section_id": "sec_1", "evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}})) # repair 2 cloud
    mock_prov.add_expected_response(ProviderResponse(success=True, parsed_json={"issues": []})) # review 3 success
    mock_prov.add_expected_response(ProviderResponse(success=True, parsed_json={"title": "T2", "content": "C2", "metadata": {"section_id": "sec_2", "evidence_chunk_ids": ["c2"], "claim_to_evidence_mappings": {"c": ["c2"]}}})) # gen sec 2
    
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    current_stage_name = StageName.GENERATE_SECTION
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")), \
         patch("curriculum_builder.instruction_profile_loader.load_profile", return_value=MagicMock(requirements=[])):
             
        while current_stage_name:
            stage_cls = get_stage_class(current_stage_name)
            stage = stage_cls()
            context.attempt_counts[current_stage_name.value] = context.attempt_counts.get(current_stage_name.value, 0) + 1
            res = stage.execute(context, deps)
            current_stage_name = determine_next_stage(context, res)
            if len(context.accepted_sections) == 2:
                break

    assert "sec_1" in context.accepted_sections
    assert context.accepted_sections["sec_1"]["content"] == "Cloud Repair"

def test_failed_cloud_repair_quarantines(temp_workspace):
    # Proves: failed cloud repair quarantines and blocks assembly
    context = create_test_context(temp_workspace)
    context.course_config.max_attempts_per_stage = 1
    context.course_config.escalation_enabled = True
    context.course_config.max_escalation_attempts = 1
    
    context.section_plan = [SectionPlan(section_id="sec_1", purpose="p", required_concepts=["am"])]
    context.concept_packets = {"am": {"approved_evidence_chunk_ids": ["c1"]}}
    context.section_candidates["sec_1"] = {"title": "T", "content": "C", "metadata": {"section_id": "sec_1", "evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}
    context.section_review_results["sec_1"] = [{"code": "ERR", "message": "m", "dimension": "factual"}]
    
    mock_prov = MockProvider()
    mock_prov.add_expected_response(ProviderResponse(success=True, parsed_json={"title": "R1", "content": "Local", "metadata": {"section_id": "sec_1", "evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}))
    mock_prov.add_expected_response(ProviderResponse(success=True, parsed_json={"title": "R2", "content": "Cloud", "metadata": {"section_id": "sec_1", "evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}))
    
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    repair_stage = RepairSectionStage()
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
        # Attempt 1 (Local)
        context.attempt_counts[repair_stage.name.value] = 1
        repair_stage.execute(context, deps)
        
        # Attempt 2 (Cloud)
        context.attempt_counts[repair_stage.name.value] = 2
        repair_stage.execute(context, deps)
        
        # Attempt 3 (Exhausted)
        context.attempt_counts[repair_stage.name.value] = 3
        res = repair_stage.execute(context, deps)
        
        assert res.status == StageStatus.FAILED
        assert res.metrics["attempts_used"] == 2 # 1 local + 1 cloud
        
        # Blocked assembly
        assemble_stage = AssembleLessonStage()
        res_assemble = assemble_stage.execute(context, deps)
        assert res_assemble.success is False

def test_deterministic_validators_reject_cloud_hallucinations(temp_workspace):
    # Proves: cloud output cannot introduce unknown evidence IDs
    context = create_test_context(temp_workspace)
    context.course_config.max_attempts_per_stage = 1
    context.course_config.escalation_enabled = True
    context.course_config.max_escalation_attempts = 1
    
    context.section_plan = [SectionPlan(section_id="sec_1", purpose="p", required_concepts=["am"])]
    context.concept_packets = {"am": {"approved_evidence_chunk_ids": ["c1"]}}
    context.section_candidates["sec_1"] = {"title": "T", "content": "C", "metadata": {"section_id": "sec_1", "evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}
    context.section_review_results["sec_1"] = [{"code": "ERR", "message": "m", "dimension": "factual"}]
    
    mock_prov = MockProvider()
    # Cloud repair returns UNKNOWN evidence ID
    mock_prov.add_expected_response(ProviderResponse(success=True, parsed_json={
        "title": "T", "content": "C", 
        "metadata": {"section_id": "sec_1", "evidence_chunk_ids": ["unknown_uuid"], "claim_to_evidence_mappings": {"c": ["unknown_uuid"]}}
    }))
    
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    repair_stage = RepairSectionStage()
    review_stage = ReviewSectionStage()
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
        # Trigger Escalated Repair
        context.attempt_counts[repair_stage.name.value] = 2
        repair_stage.execute(context, deps)
        
        # Review should reject unknown evidence ID
        context.attempt_counts[review_stage.name.value] = 3
        res = review_stage.execute(context, deps)
        assert res.status == StageStatus.REPAIR_REQUIRED
        codes = [i["code"] for i in context.section_review_results["sec_1"]]
        assert SectionIssueCode.INVALID_EVIDENCE_ID.value in codes

def test_cloud_repair_rejects_off_plan_concepts(temp_workspace):
    # Proves: cloud output cannot add off-plan concepts
    context = create_test_context(temp_workspace)
    context.course_config.max_attempts_per_stage = 1
    context.course_config.escalation_enabled = True
    context.course_config.max_escalation_attempts = 1
    
    context.section_plan = [SectionPlan(section_id="sec_1", purpose="p", required_concepts=["arithmetic mean"])]
    context.concept_packets = {"arithmetic mean": {"approved_evidence_chunk_ids": ["c1"]}}
    context.section_candidates["sec_1"] = {"title": "T", "content": "C", "metadata": {"section_id": "sec_1", "evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"c": ["c1"]}}}
    context.section_review_results["sec_1"] = [{"code": "ERR", "message": "m", "dimension": "factual"}]
    
    mock_prov = MockProvider()
    # Cloud repair returns off-plan concept "Sharpe ratio"
    mock_prov.add_expected_response(ProviderResponse(success=True, parsed_json={
        "title": "Mean and Sharpe", 
        "content": "The Sharpe ratio measures risk-adjusted return.", 
        "metadata": {"section_id": "sec_1", "evidence_chunk_ids": ["c1"], "claim_to_evidence_mappings": {"Sharpe": ["c1"]}}
    }))
    # Reviewer detects off-plan concept
    mock_prov.add_expected_response(ProviderResponse(success=True, parsed_json={
        "issues": [{"code": SectionIssueCode.UNSUPPORTED_CONCEPT.value, "message": "Hallucinated Sharpe", "dimension": "factual"}]
    }))
    
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    repair_stage = RepairSectionStage()
    review_stage = ReviewSectionStage()
    
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
        # Escalated Repair
        context.attempt_counts[repair_stage.name.value] = 2
        repair_stage.execute(context, deps)
        
        # Review
        context.attempt_counts[review_stage.name.value] = 3
        res = review_stage.execute(context, deps)
        assert res.status == StageStatus.REPAIR_REQUIRED
        codes = [i["code"] for i in context.section_review_results["sec_1"]]
        assert SectionIssueCode.UNSUPPORTED_CONCEPT.value in codes

def test_insufficient_concept_support_blocks_objective(temp_workspace):
    # Proves: one insufficient required concept blocks the objective
    # Proves: zero provider calls occur after the gate
    # Proves: no section artifacts are created
    context = create_test_context(temp_workspace)
    context.blueprint.core_concepts = [
        MagicMock(concept_name="C1", source_chunk_ids=["c1"])
    ]
    
    mock_prov = MagicMock()
    # Model returns INSUFFICIENT_SUPPORT for C1
    mock_prov.generate.return_value = ProviderResponse(
        success=True,
        parsed_json={
            "C1": {
                "concept_id": "c1", "canonical_name": "C1", "definition_claims": [], "status": "INSUFFICIENT_SUPPORT"
            }
        }
    )
    
    deps = StageDependencies(provider=mock_prov, state_store=MagicMock(), artifact_store=MagicMock(), domain_profile=MagicMock())
    deps.artifact_store.write_artifact.return_value = ("path", "hash")
    
    stage = BuildConceptPacketsStage()
    with patch("curriculum_builder.provider.resolve_role_provider_and_model", return_value=(mock_prov, "model")):
        res = stage.execute(context, deps)
        
    assert res.success is False
    assert res.status == StageStatus.FAILED
    assert res.failure_category == FailureCategory.INSUFFICIENT_EVIDENCE
    assert "C1" in res.metrics["unsupported_concepts"]
    
    # Verify no more stages run (using real router logic)
    from curriculum_builder.router import determine_next_stage
    next_stage = determine_next_stage(context, res)
    assert next_stage is None
    
    # verify zero provider calls occur after the gate (mock_prov only had 1 call for BuildConceptPackets)
    assert mock_prov.generate.call_count == 1
    
    # No section artifacts should be in context
    assert not context.section_plan
    assert not context.section_candidates
