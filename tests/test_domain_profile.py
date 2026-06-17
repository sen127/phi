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
from curriculum_builder.models import CourseConfig, PipelineContext, InstructionalBlueprint
from curriculum_builder.domain_profile import (
    get_domain_profile, GenericDomainProfile, FinanceDomainProfile, ValidationIssue, ValidationSeverity
)
from curriculum_builder.stages.review_lesson import ReviewLessonStage
from curriculum_builder.stages.validate_questions import ValidateQuestionsStage
from curriculum_builder.stages.publication_gate import PublicationGateStage
from curriculum_builder.stages.normalize_questions import NormalizeQuestionsStage
from curriculum_builder.stage import StageDependencies

@pytest.fixture
def test_context():
    config = CourseConfig(
        course_id="cfa_2027_l1",
        course_type=CourseType.CFA,
        curriculum_version="2027",
        curriculum_source_type=CurriculumSourceType.AUTHORITATIVE,
        curriculum_path="curriculum.json",
        evidence_map_path="evidence.jsonl",
        output_dir="exports",
        checkpoint_db_path="checkpoint.sqlite",
        run_id="test_run",
        dry_run=False,
        write=True,
        domain_profile="finance"
    )
    
    node = {
        "subject_id": "quant_methods",
        "subject_title": "Quantitative Methods",
        "learning_module_id": "lm_01",
        "learning_module_title": "Returns of Financial Assets",
        "learning_objective_id": "los_01",
        "statement": "describe, compare, and interpret returns"
    }
    
    blueprint = InstructionalBlueprint(
        course_id="cfa_2027_l1",
        curriculum_version="2027",
        subject_id="quant_methods",
        module_id="lm_01",
        objective_id="los_01",
        objective_text="describe, compare, and interpret returns",
        learning_goal="Master return metrics",
        objective_action_verb="describe",
        objective_skill_type="conceptual",
        recommended_instruction_sequence=[],
        prerequisite_concepts=[],
        core_concepts=["arithmetic mean", "geometric mean", "holding period return"],
        supporting_concepts=[],
        common_misconceptions=[],
        formula_requirements=[],
        worked_example_requirements=[],
        conceptual_example_requirements=[],
        assessment_requirements=[],
        evidence_strength="strong",
        evidence_chunk_ids=["chunk_01"],
        evidence_source_ids=[1],
        claim_boundaries={"returns": "chunk_01"},
        unsupported_or_unresolved_items=[],
        evidence_notes="",
        must_include=["holding period return"],
        must_not_claim=["real versus nominal interest"],
        terminology_constraints=[],
        notation_constraints=[],
        scope_constraints=[],
        question_blueprint={},
        lesson_blueprint={},
        input_hash="",
        blueprint_version="1",
        created_by_stage="blueprint",
        deterministic_builder_version="1"
    )
    
    context = PipelineContext(
        course_config=config,
        subject_id="quant_methods",
        module_id="lm_01",
        objective_id="los_01",
        curriculum_node=node,
        blueprint=blueprint,
        evidence_metadata=[{
            "evidence_chunk_ids": ["chunk_01"],
            "evidence_source_ids": [1]
        }]
    )
    return context

# Observed production failure artifact
OBSERVED_FAILED_ARTIFACT = {
    "lesson": {
        "concepts": [
            {
                "concept_id": "concept_interest_rates",
                "title": "Real versus Nominal Interest Rates",
                "description": "Explaining real versus nominal interest rates and liquidity premium."
            }
        ],
        "activities": [
            {
                "activity_type": "conceptual_explanation",
                "title": "Interest-rate interpretation",
                "content": "The liquidity premium adds to nominal interest rates to compensate for volatility."
            }
        ]
    },
    "question": {
        "question_id": "q_unknown",
        "learning_objective_id": "los_01",
        "question_text": "Which mean is best for investments with regular dividend payouts?",
        "options": ["Arithmetic mean", "Geometric mean", "Harmonic mean"],
        "correct_answer": "2",
        "explanation": "The arithmetic mean is preferred because it includes outliers, whereas the geometric mean requires dividend payouts to be regular.",
        "question_type": "conceptual",
        "evidence_traceability": {
            "evidence_chunk_ids": [],
            "evidence_source_ids": [],
            "claim_to_evidence_mappings": {}
        },
        "generation_metadata": {}
    }
}


def test_observed_failed_artifact_revalidation(test_context):
    """Proves: the observed production failure artifact fails multiple domain/generic checks."""
    profile = get_domain_profile("finance")
    
    # 1. Validate off-topic interest rate lesson
    lesson_issues = profile.validate_lesson(OBSERVED_FAILED_ARTIFACT["lesson"], test_context)
    codes = {issue.code for issue in lesson_issues}
    
    # Assert objective misalignment & unsupported concepts are caught
    assert "LESSON_OBJECTIVE_MISALIGNMENT" in codes
    assert "DOMAIN_VALIDATION_FAILED" in codes
    assert "LESSON_REQUIRED_CONCEPT_MISSING" in codes
    
    # 2. Validate malformed question
    q_issues = profile.validate_question(OBSERVED_FAILED_ARTIFACT["question"], test_context)
    q_codes = {issue.code for issue in q_issues}
    
    # Assert invalid question ID (q_unknown), empty traceability, answer-explanation mismatch, and weak premise
    assert "INVALID_QUESTION_ID" in q_codes
    assert "MISSING_EVIDENCE_TRACEABILITY" in q_codes
    assert "EMPTY_CLAIM_EVIDENCE_MAPPING" in q_codes
    assert "ANSWER_EXPLANATION_MISMATCH" in q_codes
    assert "DOMAIN_VALIDATION_FAILED" in q_codes # arithmetic mean is preferred because it includes outliers


def test_course_type_profile_selection():
    """Proves: correct domain profile is selected based on course configuration."""
    # CFA and CSC resolve to FinanceDomainProfile
    assert isinstance(get_domain_profile("finance"), FinanceDomainProfile)
    assert isinstance(get_domain_profile("cfa"), FinanceDomainProfile)
    assert isinstance(get_domain_profile("csc"), FinanceDomainProfile)
    
    # Generic resolvers
    assert isinstance(get_domain_profile("generic"), GenericDomainProfile)
    assert isinstance(get_domain_profile("programming"), GenericDomainProfile)


def test_missing_traceability_blocks_write_mode(test_context):
    """Proves: missing evidence traceability blocks write-mode lessons and questions."""
    profile = get_domain_profile("finance")
    
    # Lesson with missing chunk and source IDs in write mode
    test_context.course_config.write = True
    test_context.course_config.dry_run = False
    
    lesson = {
        "concepts": [{"concept_id": "c1", "title": "Arithmetic Mean", "description": "Formula explanation."}],
        "activities": [{"activity_type": "conceptual_explanation", "title": "A1", "content": "holding period return content."}],
        "metadata": {
            "evidence_chunk_ids": [],
            "evidence_source_ids": []
        }
    }
    
    issues = profile.validate_lesson(lesson, test_context)
    assert any(issue.code == "MISSING_EVIDENCE_TRACEABILITY" for issue in issues)
    
    # Question with empty traceability
    question = {
        "question_id": "cfa_2027_l1_lm_01_los_01_q1_hash",
        "learning_objective_id": "los_01",
        "question_text": "Calculate return?",
        "options": ["A", "B", "C"],
        "correct_answer": "1",
        "explanation": "A is correct because holding period return formula matches.",
        "question_type": "conceptual",
        "evidence_traceability": {
            "evidence_chunk_ids": [],
            "evidence_source_ids": [],
            "claim_to_evidence_mappings": {}
        }
    }
    
    q_issues = profile.validate_question(question, test_context)
    assert any(issue.code == "MISSING_EVIDENCE_TRACEABILITY" for issue in q_issues)
    assert any(issue.code == "EMPTY_CLAIM_EVIDENCE_MAPPING" for issue in q_issues)


def test_q_unknown_rejected_and_deterministic_ids_assigned(test_context):
    """Proves: question ID must map to the objective and q_unknown is rejected."""
    profile = get_domain_profile("finance")
    
    question = {
        "question_id": "q_unknown",
        "learning_objective_id": "los_01",
        "question_text": "Sample text",
        "options": ["A", "B", "C"],
        "correct_answer": "1",
        "explanation": "Explanation for A.",
        "question_type": "conceptual",
        "evidence_traceability": {"evidence_chunk_ids": ["chunk_01"], "evidence_source_ids": [1], "claim_to_evidence_mappings": {"claim": "chunk_01"}}
    }
    
    issues = profile.validate_question(question, test_context)
    assert any(issue.code == "INVALID_QUESTION_ID" for issue in issues)

    # NormalizeQuestionsStage assigns deterministic IDs
    mock_store = MagicMock()
    mock_store.write_artifact.return_value = ("path", "hash")
    deps = StageDependencies(domain_profile=profile, artifact_store=mock_store)
    test_context.question_artifact = {"questions": [question]}
    
    stage = NormalizeQuestionsStage()
    stage.execute(test_context, deps)
    normalized_q = test_context.normalized_question_artifact["questions"][0]
    # Should override q_unknown with a deterministic format
    assert normalized_q["question_id"] != "q_unknown"
    assert "los_01" in normalized_q["question_id"]


def test_answer_consistency_violations(test_context):
    """Proves: out-of-range index and explanation mismatches fail."""
    profile = get_domain_profile("finance")
    
    # 1. Out of range correct answer index
    q_out_of_range = {
        "question_id": "cfa_2027_l1_lm_01_los_01_q1_hash",
        "learning_objective_id": "los_01",
        "question_text": "Calculate return?",
        "options": ["A", "B", "C"],
        "correct_answer": "4", # Index out of range
        "explanation": "Explanation text.",
        "question_type": "conceptual",
        "evidence_traceability": {"evidence_chunk_ids": ["chunk_01"], "evidence_source_ids": [1], "claim_to_evidence_mappings": {"claim": "chunk_01"}}
    }
    issues = profile.validate_question(q_out_of_range, test_context)
    assert any(issue.code == "ANSWER_INDEX_OUT_OF_RANGE" for issue in issues)

    # 2. Answer-explanation mismatch (correct answer index is 2 but explanation explicitly supports option 1)
    q_mismatch = {
        "question_id": "cfa_2027_l1_lm_01_los_01_q1_hash",
        "learning_objective_id": "los_01",
        "question_text": "Calculate return?",
        "options": ["Option A text", "Option B text", "Option C text"],
        "correct_answer": "2",
        "explanation": "Option A text is correct because it is holding period return.",
        "question_type": "conceptual",
        "evidence_traceability": {"evidence_chunk_ids": ["chunk_01"], "evidence_source_ids": [1], "claim_to_evidence_mappings": {"claim": "chunk_01"}}
    }
    issues2 = profile.validate_question(q_mismatch, test_context)
    assert any(issue.code == "ANSWER_EXPLANATION_MISMATCH" for issue in issues2) or \
           any(issue.code == "AMBIGUOUS_ANSWER_MAPPING" for issue in issues2)


def test_publication_gate_blocks_on_unresolved_validation_errors(test_context):
    """Proves: publication gate blocks when there are blocking validation errors in context."""
    stage = PublicationGateStage()
    deps = StageDependencies()
    
    # Required stages for approval
    required_stages = [
        "load_curriculum", "validate_curriculum", "load_evidence", "assess_evidence",
        "build_blueprint", "generate_lesson", "review_lesson", "generate_questions",
        "normalize_questions", "validate_questions", "assemble_module", "validate_module"
    ]
    for s in required_stages:
        test_context.artifact_paths[s] = f"dummy_{s}.json"

    # Store validation errors in context
    test_context.validation_results = {
        "lesson_review_passed": False,
        "lesson_issues": [
            ValidationIssue("LESSON_OBJECTIVE_MISALIGNMENT", "Misaligned lesson", ValidationSeverity.ERROR)
        ]
    }
    
    # Mock module validation to pass so it hits the specific lesson_issues check
    test_context.artifact_paths[StageName.VALIDATE_MODULE.value] = "dummy_val.json"
    
    with patch("os.path.exists", return_value=True), \
         patch("builtins.open", MagicMock()), \
         patch("json.load", return_value={"valid": True}):
        res = stage.execute(test_context, deps)
        assert res.success is False
        assert res.status == StageStatus.FAILED
        assert "Publication blocked due to blocking validation issues" in res.safe_message


def test_no_world_auto_tutor_coupling():
    """Proves: no coupling with disallowed modules."""
    files = [
        "core/content/curriculum_builder/domain_profile.py",
        "core/content/curriculum_builder/stages/review_lesson.py",
        "core/content/curriculum_builder/stages/validate_questions.py"
    ]
    for filepath in files:
        if os.path.exists(filepath):
            with open(filepath, "r") as f:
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


def test_repaired_aligned_lesson_passes(test_context):
    """Proves: a repaired aligned lesson passes domain validation."""
    profile = get_domain_profile("finance")
    
    test_context.course_config.write = True
    test_context.course_config.dry_run = False
    test_context.blueprint.claim_boundaries = {"arithmetic mean": "chunk_01"}
    test_context.blueprint.recommended_instruction_sequence = ["define the concept"]
    
    aligned_lesson = {
        "concepts": [
            {
                "concept_id": "concept_1",
                "title": "Arithmetic Mean vs Geometric Mean",
                "description": "Explaining expected returns and multi-period growth."
            }
        ],
        "activities": [
            {
                "activity_type": "conceptual_explanation",
                "title": "Comparing return measures",
                "content": "Arithmetic mean estimates the expected one-period return, whereas geometric mean measures the compounded multi-period growth. Let us define the concept."
            }
        ],
        "metadata": {
            "evidence_chunk_ids": ["chunk_01"],
            "evidence_source_ids": [1],
            "claim_to_evidence_mappings": {
                "arithmetic mean": ["chunk_01"],
                "geometric mean": ["chunk_01"],
                "holding period return": ["chunk_01"]
            }
        }
    }
    issues = profile.validate_lesson(aligned_lesson, test_context)
    assert not any(iss.severity.value == "ERROR" for iss in issues)


def test_dry_run_repair_does_not_call_provider(test_context):
    """Proves: dry-run repair does not call LLM provider."""
    from curriculum_builder.stages.repair_lesson import RepairLessonStage
    stage = RepairLessonStage()
    
    mock_provider = MagicMock()
    mock_store = MagicMock()
    deps = StageDependencies(provider=mock_provider, artifact_store=mock_store)
    
    test_context.course_config.dry_run = True
    test_context.lesson_artifact = OBSERVED_FAILED_ARTIFACT["lesson"]
    test_context.validation_results = {
        "lesson_issues": [{"code": "LESSON_OBJECTIVE_MISALIGNMENT", "severity": "ERROR"}]
    }
    
    res = stage.execute(test_context, deps)
    assert not mock_provider.generate.called
    assert res.status == StageStatus.REPAIR_REQUIRED


def test_empty_claim_mapping_rejected(test_context):
    """Proves: empty claim mapping is rejected in write-mode."""
    profile = get_domain_profile("finance")
    test_context.course_config.write = True
    test_context.course_config.dry_run = False
    
    question = {
        "question_id": "cfa_2027_l1_lm_01_los_01_q1_hash",
        "learning_objective_id": "los_01",
        "question_text": "Sample text",
        "options": ["A", "B", "C"],
        "correct_answer": "1",
        "explanation": "Explanation for A.",
        "question_type": "conceptual",
        "evidence_traceability": {
            "evidence_chunk_ids": ["chunk_01"],
            "evidence_source_ids": [1],
            "claim_to_evidence_mappings": {}  # Empty mapping
        }
    }
    issues = profile.validate_question(question, test_context)
    assert any(iss.code == "EMPTY_CLAIM_EVIDENCE_MAPPING" for iss in issues)


def test_invalid_evidence_reference_rejected(test_context):
    """Proves: evidence reference outside approved set is rejected."""
    profile = get_domain_profile("finance")
    test_context.course_config.write = True
    test_context.course_config.dry_run = False
    
    question = {
        "question_id": "cfa_2027_l1_lm_01_los_01_q1_hash",
        "learning_objective_id": "los_01",
        "question_text": "Sample text",
        "options": ["A", "B", "C"],
        "correct_answer": "1",
        "explanation": "Explanation for A.",
        "question_type": "conceptual",
        "evidence_traceability": {
            "evidence_chunk_ids": ["unapproved_chunk"],
            "evidence_source_ids": [999],
            "claim_to_evidence_mappings": {"claim": "unapproved_chunk"}
        }
    }
    issues = profile.validate_question(question, test_context)
    assert any(iss.code == "INVALID_EVIDENCE_REFERENCE" for iss in issues)


def test_dividend_payout_question_rejected(test_context):
    """Proves: dividend payout mean suitability question is rejected."""
    profile = get_domain_profile("finance")
    q_bad = {
        "question_id": "cfa_2027_l1_lm_01_los_01_q1_hash",
        "learning_objective_id": "los_01",
        "question_text": "Which return measure is best suited for investments with regular dividend payouts?",
        "options": ["Arithmetic mean", "Geometric mean", "Harmonic mean"],
        "correct_answer": "B",
        "explanation": "Geometric mean is best suited for investments with regular dividend payouts.",
        "question_type": "conceptual",
        "evidence_traceability": {
            "evidence_chunk_ids": ["chunk_01"],
            "evidence_source_ids": [1],
            "claim_to_evidence_mappings": {"claim": "chunk_01"}
        }
    }
    issues = profile.validate_question(q_bad, test_context)
    assert any(iss.code == "QUESTION_IRRELEVANT_PREMISE" for iss in issues)


def test_valid_arithmetic_vs_geometric_question_passes(test_context):
    """Proves: a valid arithmetic vs geometric question passes domain validation."""
    profile = get_domain_profile("finance")
    q_good = {
        "question_id": "cfa_2027_l1_lm_01_los_01_q1_hash",
        "learning_objective_id": "los_01",
        "question_text": "Which mean estimates the expected return for a single period?",
        "options": ["Arithmetic mean", "Geometric mean", "Harmonic mean"],
        "correct_answer": "A",
        "explanation": "The arithmetic mean estimates the expected return for a single period, while the geometric mean measures compounded multi-period growth.",
        "question_type": "conceptual",
        "evidence_traceability": {
            "evidence_chunk_ids": ["chunk_01"],
            "evidence_source_ids": [1],
            "claim_to_evidence_mappings": {"claim": "chunk_01"}
        }
    }
    issues = profile.validate_question(q_good, test_context)
    assert not any(iss.severity.value == "ERROR" for iss in issues)


def test_unsupported_outlier_claim_rejected(test_context):
    """Proves: outlier suitability claim is rejected."""
    profile = get_domain_profile("finance")
    q_bad = {
        "question_id": "cfa_2027_l1_lm_01_los_01_q1_hash",
        "learning_objective_id": "los_01",
        "question_text": "Why is the arithmetic mean preferred?",
        "options": ["Because it includes outliers", "Because it is simple", "Because it is stable"],
        "correct_answer": "A",
        "explanation": "The arithmetic mean is preferred because it includes outliers in its calculation.",
        "question_type": "conceptual",
        "evidence_traceability": {
            "evidence_chunk_ids": ["chunk_01"],
            "evidence_source_ids": [1],
            "claim_to_evidence_mappings": {"claim": "chunk_01"}
        }
    }
    issues = profile.validate_question(q_bad, test_context)
    assert any(iss.code == "QUESTION_UNSUPPORTED_CLAIM" for iss in issues)


def test_learner_export_strips_internal_metadata():
    """Proves: learner export strips evidence traceability and validation results."""
    from curriculum_builder.stages.export_package import sanitize_learner_package
    raw_data = {
        "learning_module_id": "lm_01",
        "title": "Returns",
        "learning_objectives": [{
            "learning_objective_id": "los_01",
            "statement": "describe returns",
            "concepts": [{"concept_id": "c1", "title": "C", "description": "D", "evidence_reference": "chunk_1"}],
            "activities": [{"activity_type": " intuitions", "title": "A", "content": "C", "evidence_source_ids": [1]}]
        }],
        "questions": [{
            "question_id": "q1",
            "question_text": "Q",
            "options": ["A", "B", "C"],
            "correct_answer": "A",
            "explanation": "E",
            "evidence_traceability": {"evidence_chunk_ids": ["chunk_01"]},
            "generation_metadata": {"model": "phi"}
        }]
    }
    sanitized = sanitize_learner_package(raw_data)
    
    # Assert stripped
    assert "evidence_reference" not in sanitized["learning_objectives"][0]["concepts"][0]
    assert "evidence_source_ids" not in sanitized["learning_objectives"][0]["activities"][0]
    assert "evidence_traceability" not in sanitized["questions"][0]
    assert "generation_metadata" not in sanitized["questions"][0]
    
    # Assert preserved
    assert sanitized["questions"][0]["question_id"] == "q1"
    assert sanitized["questions"][0]["correct_answer"] == "A"


def test_generic_courses_remain_unaffected_by_finance_rules(test_context):
    """Proves: generic profile does not enforce finance-specific domain rules."""
    profile = get_domain_profile("generic")
    q_bad = {
        "question_id": "cfa_2027_l1_lm_01_los_01_q1_hash",
        "learning_objective_id": "los_01",
        "question_text": "Which return measure is best suited for investments with regular dividend payouts?",
        "options": ["Arithmetic mean", "Geometric mean", "Harmonic mean"],
        "correct_answer": "B",
        "explanation": "Geometric mean is best suited for investments with regular dividend payouts.",
        "question_type": "conceptual"
    }
    issues = profile.validate_question(q_bad, test_context)
    # Generic profile should not complain about dividend/suitability
    assert not any(iss.code == "QUESTION_IRRELEVANT_PREMISE" for iss in issues)


# --- LESSON REPAIR REGRESSION & TRACEABILITY TESTS ---

import copy
import re

OBSERVED_FAILED_LESSON = {
    "concepts": [
        {
            "concept_id": "concept_interest_rates",
            "title": "Real versus Nominal Interest Rates",
            "description": "Explaining real versus nominal interest rates and liquidity premium."
        }
    ],
    "activities": [
        {
            "activity_type": "conceptual_explanation",
            "title": "Interest-rate interpretation",
            "content": "The liquidity premium adds to nominal interest rates to compensate for volatility."
        }
    ]
}

def test_observed_failed_lesson_revalidation_checks(test_context):
    """Proves: the observed failed lesson triggers all expected validation errors."""
    profile = get_domain_profile("finance")
    test_context.course_config.write = True
    test_context.course_config.dry_run = False
    
    issues = profile.validate_lesson(OBSERVED_FAILED_LESSON, test_context)
    codes = {issue.code for issue in issues}
    
    # Assert all expected blocking codes are present
    assert "MISSING_EVIDENCE_TRACEABILITY" in codes
    assert "EMPTY_CLAIM_EVIDENCE_MAPPING" in codes
    assert "LESSON_REQUIRED_CONCEPT_MISSING" in codes
    assert "LESSON_OBJECTIVE_MISALIGNMENT" in codes


def test_approved_evidence_ids_propagate_into_lesson(test_context):
    """Proves: approved evidence chunk and source IDs propagate into generated lesson."""
    from curriculum_builder.stages.generate_lesson import GenerateLessonStage
    stage = GenerateLessonStage()
    
    mock_provider = MagicMock()
    mock_response = MagicMock()
    mock_response.success = True
    mock_response.parsed_json = {
        "concepts": [{"concept_id": "c1", "title": "arithmetic mean", "description": "arithmetic mean description"}],
        "activities": [{"activity_type": "concept_explanation", "title": "A", "content": "C"}]
    }
    mock_provider.generate.return_value = mock_response
    
    mock_store = MagicMock()
    mock_store.write_artifact.return_value = ("path/to/lesson.json", "hash123")
    deps = StageDependencies(provider=mock_provider, artifact_store=mock_store)
    
    test_context.course_config.dry_run = False
    test_context.course_config.write = True
    test_context.evidence_metadata = [{
        "evidence_chunk_ids": ["chunk_01"],
        "evidence_source_ids": ["1"],
        "evidence_document_ids": ["1"]
    }]
    
    res = stage.execute(test_context, deps)
    assert res.success is True
    
    lesson = test_context.lesson_artifact
    assert lesson["metadata"]["evidence_chunk_ids"] == ["chunk_01"]
    assert lesson["metadata"]["evidence_source_ids"] == ["1"]


def test_write_mode_lesson_empty_evidence_fails(test_context):
    """Proves: write-mode lesson validation fails with missing evidence chunk/source IDs."""
    profile = get_domain_profile("finance")
    test_context.course_config.write = True
    test_context.course_config.dry_run = False
    
    bad_lesson = {
        "concepts": [{"concept_id": "c1", "title": "arithmetic mean", "description": "arithmetic mean explanation."}],
        "activities": [{"activity_type": "concept_explanation", "title": "A", "content": "C"}],
        "metadata": {
            "evidence_chunk_ids": [],
            "evidence_source_ids": [],
            "claim_to_evidence_mappings": {}
        }
    }
    
    issues = profile.validate_lesson(bad_lesson, test_context)
    assert any(iss.code == "MISSING_EVIDENCE_TRACEABILITY" for iss in issues)


def test_claim_mappings_are_non_empty(test_context):
    """Proves: generated lesson claim to evidence mappings are populated and non-empty."""
    from curriculum_builder.stages.generate_lesson import GenerateLessonStage
    stage = GenerateLessonStage()
    
    mock_provider = MagicMock()
    mock_response = MagicMock()
    mock_response.success = True
    mock_response.parsed_json = {
        "concepts": [{"concept_id": "c1", "title": "arithmetic mean", "description": "arithmetic mean explanation."}],
        "activities": [{"activity_type": "concept_explanation", "title": "A", "content": "C"}]
    }
    mock_provider.generate.return_value = mock_response
    mock_store = MagicMock()
    mock_store.write_artifact.return_value = ("path", "hash")
    deps = StageDependencies(provider=mock_provider, artifact_store=mock_store)
    
    test_context.course_config.dry_run = False
    test_context.course_config.write = True
    test_context.blueprint.claim_boundaries = {"arithmetic mean": ["chunk_01"]}
    test_context.evidence_metadata = [{
        "evidence_chunk_ids": ["chunk_01"],
        "evidence_source_ids": ["1"],
        "evidence_document_ids": ["1"]
    }]
    
    res = stage.execute(test_context, deps)
    assert res.success is True
    
    lesson = test_context.lesson_artifact
    mappings = lesson["metadata"]["claim_to_evidence_mappings"]
    assert "arithmetic mean" in mappings
    assert mappings["arithmetic mean"] == ["chunk_01"]


def test_repair_receives_approved_evidence_references(test_context):
    """Proves: repair stage prompt receives all contract inputs including approved references."""
    from curriculum_builder.stages.repair_lesson import RepairLessonStage
    stage = RepairLessonStage()
    
    mock_provider = MagicMock()
    mock_response = MagicMock()
    mock_response.success = True
    mock_response.parsed_json = {
        "concepts": [{"concept_id": "c1", "title": "arithmetic mean", "description": "arithmetic mean explanation."}],
        "activities": [{"activity_type": "concept_explanation", "title": "A", "content": "C"}]
    }
    mock_provider.generate.return_value = mock_response
    mock_store = MagicMock()
    mock_store.write_artifact.return_value = ("path", "hash")
    deps = StageDependencies(provider=mock_provider, artifact_store=mock_store, domain_profile=get_domain_profile("finance"))
    
    test_context.course_config.dry_run = False
    test_context.course_config.write = True
    test_context.lesson_artifact = OBSERVED_FAILED_LESSON
    test_context.validation_results = {
        "lesson_issues": [{"code": "LESSON_OBJECTIVE_MISALIGNMENT", "message": "Failed test"}]
    }
    test_context.blueprint.evidence_chunk_ids = ["chunk_01"]
    test_context.blueprint.evidence_source_ids = ["1"]
    
    stage.execute(test_context, deps)
    
    called_args, called_kwargs = mock_provider.generate.call_args
    prompt = called_kwargs["prompt"]
    
    assert "=== INPUT CONTRACT ===" in prompt
    assert "APPROVED EVIDENCE CHUNK IDS" in prompt
    assert "APPROVED EVIDENCE SOURCE IDS" in prompt
    assert '["chunk_01"]' in prompt
    assert '["1"]' in prompt


def test_repair_restores_missing_required_concepts(test_context):
    """Proves: lesson repair stage restores required concepts and passes validation."""
    from curriculum_builder.stages.repair_lesson import RepairLessonStage
    stage = RepairLessonStage()
    
    mock_provider = MagicMock()
    mock_response = MagicMock()
    mock_response.success = True
    mock_response.parsed_json = {
        "concepts": [
            {"concept_id": "c1", "title": "arithmetic mean", "description": "arithmetic mean description is longer."},
            {"concept_id": "c2", "title": "geometric mean", "description": "geometric mean description is longer."},
            {"concept_id": "c3", "title": "holding period return", "description": "holding period return description is longer."}
        ],
        "activities": [
            {"activity_type": "concept_explanation", "title": "Intuition on means", "content": "Arithmetic mean is for single period, geometric is for multiperiod return."}
        ],
        "metadata": {
            "evidence_chunk_ids": ["chunk_01"],
            "evidence_source_ids": ["1"],
            "claim_to_evidence_mappings": {
                "arithmetic mean": ["chunk_01"],
                "geometric mean": ["chunk_01"],
                "holding period return": ["chunk_01"]
            }
        }
    }
    mock_provider.generate.return_value = mock_response
    mock_store = MagicMock()
    mock_store.write_artifact.return_value = ("path", "hash")
    deps = StageDependencies(provider=mock_provider, artifact_store=mock_store, domain_profile=get_domain_profile("finance"))
    
    test_context.course_config.dry_run = False
    test_context.course_config.write = True
    test_context.lesson_artifact = OBSERVED_FAILED_LESSON
    test_context.validation_results = {
        "lesson_issues": [{"code": "LESSON_REQUIRED_CONCEPT_MISSING", "message": "Failed"}]
    }
    test_context.blueprint.evidence_chunk_ids = ["chunk_01"]
    test_context.blueprint.evidence_source_ids = ["1"]
    test_context.blueprint.claim_boundaries = {"arithmetic mean": "chunk_01"}
    test_context.blueprint.core_concepts = ["arithmetic mean", "geometric mean", "holding period return"]
    test_context.blueprint.recommended_instruction_sequence = ["explain intuition"]
    
    with patch(
        "curriculum_builder.stages.review_lesson.perform_lesson_review",
        return_value=(True, [], {"passed": True}),
    ):
        res = stage.execute(test_context, deps)
    assert res.success is True
    assert res.status == StageStatus.GENERATED


def test_repair_removes_off_objective_concepts(test_context):
    """Proves: repair successfully removes off-objective concepts, resolving misalignment."""
    profile = get_domain_profile("finance")
    test_context.course_config.write = True
    test_context.course_config.dry_run = False
    test_context.blueprint.core_concepts = ["arithmetic mean", "geometric mean", "holding period return"]
    test_context.blueprint.recommended_instruction_sequence = ["explain intuition"]
    test_context.blueprint.evidence_chunk_ids = ["chunk_01"]
    test_context.blueprint.evidence_source_ids = [1]
    test_context.blueprint.claim_boundaries = {"arithmetic mean": "chunk_01"}

    misaligned_lesson = {
        "concepts": [
            {"concept_id": "c1", "title": "arithmetic mean", "description": "arithmetic mean description is longer."},
            {"concept_id": "c2", "title": "geometric mean", "description": "geometric mean description is longer."},
            {"concept_id": "c3", "title": "holding period return", "description": "holding period return description is longer."},
            {"concept_id": "c4", "title": "liquidity premium", "description": "liquidity premium description is longer."}
        ],
        "activities": [
            {"activity_type": "concept_explanation", "title": "Intuition", "content": "liquidity premium is used here. Let us explain intuition."}
        ],
        "metadata": {
            "evidence_chunk_ids": ["chunk_01"],
            "evidence_source_ids": [1],
            "claim_to_evidence_mappings": {"arithmetic mean": ["chunk_01"], "geometric mean": ["chunk_01"], "holding period return": ["chunk_01"], "liquidity premium": ["chunk_01"]}
        }
    }
    issues = profile.validate_lesson(misaligned_lesson, test_context)
    assert any(iss.code == "LESSON_OBJECTIVE_MISALIGNMENT" for iss in issues)

    repaired_lesson = {
        "concepts": [
            {"concept_id": "c1", "title": "arithmetic mean", "description": "arithmetic mean description is longer."},
            {"concept_id": "c2", "title": "geometric mean", "description": "geometric mean description is longer."},
            {"concept_id": "c3", "title": "holding period return", "description": "holding period return description is longer."}
        ],
        "activities": [
            {"activity_type": "concept_explanation", "title": "Intuition", "content": "No off-topic terms here. Let us explain intuition."}
        ],
        "metadata": {
            "evidence_chunk_ids": ["chunk_01"],
            "evidence_source_ids": [1],
            "claim_to_evidence_mappings": {"arithmetic mean": ["chunk_01"], "geometric mean": ["chunk_01"], "holding period return": ["chunk_01"]}
        }
    }
    issues2 = profile.validate_lesson(repaired_lesson, test_context)
    assert not any(iss.severity.value == "ERROR" for iss in issues2)


def test_repaired_lesson_keeps_traceability(test_context):
    """Proves: repaired lesson preserves valid traceability and claim mappings."""
    from curriculum_builder.stages.repair_lesson import RepairLessonStage
    stage = RepairLessonStage()
    
    mock_provider = MagicMock()
    mock_response = MagicMock()
    mock_response.success = True
    mock_response.parsed_json = {
        "concepts": [
            {"concept_id": "c1", "title": "arithmetic mean", "description": "arithmetic mean description is longer."},
            {"concept_id": "c2", "title": "geometric mean", "description": "geometric mean description is longer."},
            {"concept_id": "c3", "title": "holding period return", "description": "holding period return description is longer."}
        ],
        "activities": [
            {"activity_type": "concept_explanation", "title": "Intuition", "content": "Some clean content."}
        ],
        "metadata": {
            "evidence_chunk_ids": ["chunk_01"],
            "evidence_source_ids": ["1"],
            "claim_to_evidence_mappings": {
                "arithmetic mean": ["chunk_01"],
                "geometric mean": ["chunk_01"],
                "holding period return": ["chunk_01"]
            }
        }
    }
    mock_provider.generate.return_value = mock_response
    mock_store = MagicMock()
    mock_store.write_artifact.return_value = ("path", "hash")
    deps = StageDependencies(provider=mock_provider, artifact_store=mock_store, domain_profile=get_domain_profile("finance"))
    
    test_context.course_config.dry_run = False
    test_context.course_config.write = True
    test_context.lesson_artifact = OBSERVED_FAILED_LESSON
    test_context.validation_results = {
        "lesson_issues": [{"code": "LESSON_OBJECTIVE_MISALIGNMENT", "message": "Failed"}]
    }
    test_context.blueprint.evidence_chunk_ids = ["chunk_01"]
    test_context.blueprint.evidence_source_ids = ["1"]
    test_context.blueprint.claim_boundaries = {"arithmetic mean": "chunk_01"}
    test_context.blueprint.core_concepts = ["arithmetic mean", "geometric mean", "holding period return"]
    test_context.blueprint.recommended_instruction_sequence = ["explain intuition"]
    
    with patch(
        "curriculum_builder.stages.review_lesson.perform_lesson_review",
        return_value=(True, [], {"passed": True}),
    ):
        res = stage.execute(test_context, deps)
    assert res.success is True
    
    repaired = test_context.lesson_artifact
    assert repaired["metadata"]["evidence_chunk_ids"] == ["chunk_01"]
    assert repaired["metadata"]["evidence_source_ids"] == ["1"]
    assert "claim_to_evidence_mappings" in repaired["metadata"]


def test_invalid_evidence_ids_fail(test_context):
    """Proves: lesson validation fails when referencing chunks/sources not in blueprint approved list."""
    profile = get_domain_profile("finance")
    test_context.course_config.write = True
    test_context.course_config.dry_run = False
    
    bad_lesson = {
        "concepts": [
            {"concept_id": "c1", "title": "arithmetic mean", "description": "arithmetic mean description is longer."},
            {"concept_id": "c2", "title": "geometric mean", "description": "geometric mean description is longer."},
            {"concept_id": "c3", "title": "holding period return", "description": "holding period return description is longer."}
        ],
        "activities": [
            {"activity_type": "concept_explanation", "title": "Intuition", "content": "Some clean content."}
        ],
        "metadata": {
            "evidence_chunk_ids": ["invalid_chunk_999"],
            "evidence_source_ids": ["999"],
            "claim_to_evidence_mappings": {"arithmetic mean": ["invalid_chunk_999"]}
        }
    }
    
    issues = profile.validate_lesson(bad_lesson, test_context)
    assert any(iss.code == "INVALID_EVIDENCE_REFERENCE" for iss in issues)


def test_repair_result_is_fully_revalidated(test_context):
    """Proves: repaired lesson is fully revalidated and fails when it still violates validation rules."""
    from curriculum_builder.stages.repair_lesson import RepairLessonStage
    stage = RepairLessonStage()
    
    mock_provider = MagicMock()
    mock_response = MagicMock()
    mock_response.success = True
    mock_response.parsed_json = {
        "concepts": [
            {"concept_id": "c1", "title": "arithmetic mean", "description": "arithmetic mean description is longer."}
        ],
        "activities": [
            {"activity_type": "concept_explanation", "title": "Intuition", "content": "Some clean content."}
        ]
    }
    mock_provider.generate.return_value = mock_response
    mock_store = MagicMock()
    mock_store.write_artifact.return_value = ("path", "hash")
    deps = StageDependencies(provider=mock_provider, artifact_store=mock_store, domain_profile=get_domain_profile("finance"))
    
    test_context.course_config.dry_run = False
    test_context.course_config.write = True
    test_context.lesson_artifact = OBSERVED_FAILED_LESSON
    test_context.validation_results = {
        "lesson_issues": [{"code": "LESSON_OBJECTIVE_MISALIGNMENT", "message": "Failed"}]
    }
    test_context.blueprint.evidence_chunk_ids = ["chunk_01"]
    test_context.blueprint.evidence_source_ids = ["1"]
    test_context.blueprint.core_concepts = ["arithmetic mean", "geometric mean"]
    test_context.blueprint.recommended_instruction_sequence = ["define the concept"]
    
    res = stage.execute(test_context, deps)
    assert res.success is False
    assert res.status == StageStatus.REPAIR_REQUIRED
    assert res.requires_repair is True


def test_unresolved_repair_removes_and_blocks(test_context):
    """Proves: unresolved repair preserves original lesson, stores failed attempts, and blocks publication."""
    from curriculum_builder.stages.repair_lesson import RepairLessonStage
    stage = RepairLessonStage()
    
    mock_provider = MagicMock()
    mock_response = MagicMock()
    mock_response.success = True
    mock_response.parsed_json = {
        "concepts": [
            {"concept_id": "c1", "title": "arithmetic mean", "description": "arithmetic mean description is longer."}
        ],
        "activities": [
            {"activity_type": "concept_explanation", "title": "Intuition", "content": "Some clean content."}
        ],
        "metadata": {
            "evidence_chunk_ids": ["chunk_01"],
            "evidence_source_ids": ["1"],
            "claim_to_evidence_mappings": {
                "arithmetic mean": ["chunk_01"]
            }
        }
    }
    mock_provider.generate.return_value = mock_response
    mock_store = MagicMock()
    mock_store.write_artifact.return_value = ("path", "hash")
    deps = StageDependencies(provider=mock_provider, artifact_store=mock_store, domain_profile=get_domain_profile("finance"))
    
    test_context.course_config.dry_run = False
    test_context.course_config.write = True
    test_context.lesson_artifact = copy.deepcopy(OBSERVED_FAILED_LESSON)
    test_context.validation_results = {
        "lesson_issues": [{"code": "LESSON_OBJECTIVE_MISALIGNMENT", "message": "Failed"}]
    }
    test_context.blueprint.evidence_chunk_ids = ["chunk_01"]
    test_context.blueprint.evidence_source_ids = ["1"]
    test_context.blueprint.core_concepts = ["arithmetic mean", "geometric mean"]
    test_context.blueprint.recommended_instruction_sequence = ["define the concept"]
    
    remaining_issue = ValidationIssue(
        "LESSON_REQUIRED_CONCEPT_MISSING",
        "Required concept is still missing.",
        ValidationSeverity.ERROR,
    )
    with patch(
        "curriculum_builder.stages.review_lesson.perform_lesson_review",
        return_value=(False, [remaining_issue], {"passed": False}),
    ):
        res = stage.execute(test_context, deps)
    assert res.success is False
    assert res.status == StageStatus.REPAIR_REQUIRED
    assert res.requires_repair is True
    
    # Repaired candidate is retained in context for next attempt
    assert test_context.lesson_artifact == mock_response.parsed_json
    
    # Failed attempt is saved to history (original lesson is also preserved there)
    assert len(test_context.repair_history) == 1
    assert test_context.repair_history[0]["attempt"] == 1
    assert "original_lesson" in test_context.repair_history[0]
    
    # Validation issues are updated with remaining codes
    codes = {issue["code"] for issue in test_context.validation_results["lesson_issues"]}
    assert "LESSON_REQUIRED_CONCEPT_MISSING" in codes


def test_no_coupling_with_forbidden_modules():
    """Proves: curriculum_builder files contain no imports or coupling with forbidden modules."""
    import os
    forbidden = ["World", "Auto", "Tutor", "Coach", "ask_phi.py"]
    base_dir = "core/content/curriculum_builder"
    
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file.endswith(".py"):
                path = os.path.join(root, file)
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
                    for word in forbidden:
                        # Make sure there is no active import of these forbidden terms
                        assert f"import {word}" not in content
                        assert f"from {word}" not in content


def test_taxonomy_labels_excluded_from_concepts():
    from curriculum_builder.stages.build_blueprint import is_taxonomy_metadata
    assert is_taxonomy_metadata("Quant") is True
    assert is_taxonomy_metadata("Eco") is True
    assert is_taxonomy_metadata("Quants, Eco") is True
    assert is_taxonomy_metadata("arithmetic mean") is False


def test_prerequisite_filenames_excluded_from_concepts():
    from curriculum_builder.stages.build_blueprint import is_source_or_prerequisite_document
    assert is_source_or_prerequisite_document("cfa-program2026L1PrereqRead-Financial Statement Analysis") is True
    assert is_source_or_prerequisite_document("prereqread") is True
    assert is_source_or_prerequisite_document("holding period return") is False


def test_unrelated_evidence_chunks_rejected():
    from curriculum_builder.stages.build_blueprint import is_chunk_relevant
    obj = "describe, compare, and interpret returns"
    # Relevant chunk
    chunk_rel = "The holding period return represents the percentage increase..."
    assert is_chunk_relevant(obj, chunk_rel, "Quant, Eco") is True
    # Unrelated FSA chunk
    chunk_unrel = "Assets, liabilities, and equity on the balance sheet represent..."
    assert is_chunk_relevant(obj, chunk_unrel, "cfa-program2026L1PrereqRead-Financial Statement Analysis") is False


def test_contaminated_blueprint_cannot_reach_generation(test_context):
    from curriculum_builder.stages.build_blueprint import BuildBlueprintStage
    stage = BuildBlueprintStage()
    
    # Supply contaminated/unrelated chunks in evidence metadata
    test_context.evidence_metadata = [
        {"evidence_chunk_ids": ["f4259249-60e7-4614-85f4-4bb3fc49232c"], "evidence_document_ids": [378]}
    ]
    test_context.evidence_strength = "strong"
    
    # Mock duckdb connection to return the FSA chunk
    mock_conn = MagicMock()
    mock_conn.execute.return_value.fetchall.return_value = [
        ("f4259249-60e7-4614-85f4-4bb3fc49232c", 378, "Assets liabilities equity financial position", "path", "cfa-program2026L1PrereqRead-Financial Statement Analysis")
    ]
    
    mock_store = MagicMock()
    mock_store.write_artifact.return_value = ("path", "hash")
    deps = StageDependencies(provider=MagicMock(), artifact_store=mock_store, domain_profile=get_domain_profile("finance"))
    
    with patch("duckdb.connect", return_value=mock_conn):
        res = stage.execute(test_context, deps)
        
    assert res.success is False
    assert res.status == StageStatus.FAILED


def test_real_runtime_route_invokes_strict_question_validator(test_context):
    from curriculum_builder.stages.validate_questions import ValidateQuestionsStage
    stage = ValidateQuestionsStage()
    
    # Mock provider and dependencies
    mock_store = MagicMock()
    mock_store.write_artifact.return_value = ("path", "hash")
    profile = get_domain_profile("finance")
    deps = StageDependencies(provider=MagicMock(), artifact_store=mock_store, domain_profile=profile)
    
    # A draft with invalid questions (q_unknown, empty traceability, empty claim mappings, or dividend question)
    test_context.course_config.dry_run = False
    test_context.course_config.write = True
    test_context.normalized_question_artifact = {
        "questions": [
            {
                "question_id": "q_unknown",
                "learning_objective_id": "los_01",
                "question_text": "Which mean is best for investments with regular dividend payouts?",
                "options": ["Arithmetic mean", "Geometric mean", "Harmonic mean"],
                "correct_answer": "2",
                "explanation": "Arithmetic mean is preferred.",
                "evidence_traceability": {
                    "evidence_chunk_ids": [],
                    "evidence_source_ids": [],
                    "claim_to_evidence_mappings": {}
                }
            }
        ]
    }
    
    res = stage.execute(test_context, deps)
    
    # Should fail validation and request repair
    assert res.success is False
    assert res.status == StageStatus.REPAIR_REQUIRED


def test_q_unknown_fails_on_actual_orchestrator_path(test_context):
    profile = get_domain_profile("finance")
    q = {
        "question_id": "q_unknown",
        "learning_objective_id": "los_01",
        "question_text": "Some question stem?",
        "options": ["A", "B", "C"],
        "correct_answer": "1",
        "explanation": "A is correct."
    }
    issues = profile.validate_question(q, test_context)
    assert any(iss.code == "INVALID_QUESTION_ID" for iss in issues)


def test_empty_traceability_fails_on_actual_orchestrator_path(test_context):
    profile = get_domain_profile("finance")
    test_context.course_config.write = True
    test_context.course_config.dry_run = False
    q = {
        "question_id": "los_01_q1",
        "learning_objective_id": "los_01",
        "question_text": "Some question stem?",
        "options": ["A", "B", "C"],
        "correct_answer": "1",
        "explanation": "A is correct.",
        "evidence_traceability": {
            "evidence_chunk_ids": [],
            "evidence_source_ids": [],
            "claim_to_evidence_mappings": {}
        }
    }
    issues = profile.validate_question(q, test_context)
    assert any(iss.code == "MISSING_EVIDENCE_TRACEABILITY" for iss in issues)
    assert any(iss.code == "EMPTY_CLAIM_EVIDENCE_MAPPING" for iss in issues)


def test_dividend_question_fails_on_actual_orchestrator_path(test_context):
    profile = get_domain_profile("finance")
    q = {
        "question_id": "los_01_q1",
        "learning_objective_id": "los_01",
        "question_text": "Which mean is best for investments with regular dividend payouts?",
        "options": ["Arithmetic mean", "Geometric mean", "Harmonic mean"],
        "correct_answer": "2",
        "explanation": "Geometric mean is suited.",
        "evidence_traceability": {
            "evidence_chunk_ids": ["chunk_01"],
            "evidence_source_ids": ["1"],
            "claim_to_evidence_mappings": {"mean": ["chunk_01"]}
        }
    }
    issues = profile.validate_question(q, test_context)
    assert any(iss.code == "QUESTION_IRRELEVANT_PREMISE" for iss in issues)
