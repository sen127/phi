import os
import json
import sqlite3
import pytest
import shutil
import tempfile
import duckdb
import sys
from unittest.mock import patch, MagicMock
import requests

# Setup paths
content_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'core', 'content'))
if content_dir not in sys.path:
    sys.path.insert(0, content_dir)

from run_curriculum_pipeline import (
    init_db,
    get_checkpoint,
    set_checkpoint,
    run_pipeline_for_module,
    validate_pipeline_artifacts
)
from generate_learning_module import check_verbatim_copy

def get_local_temp_dir():
    local_tmp_base = os.path.abspath(os.path.join(os.path.dirname(__file__), "tmp"))
    os.makedirs(local_tmp_base, exist_ok=True)
    return tempfile.mkdtemp(dir=local_tmp_base)

@pytest.fixture(autouse=True)
def mock_requests_get():
    with patch('requests.get') as mock_get:
        mock_get.return_value.status_code = 200
        yield mock_get

@pytest.fixture
def pipeline_setup():
    temp_dir = get_local_temp_dir()
    db_path = os.path.join(temp_dir, "test_phi.duckdb")
    outline_path = os.path.join(temp_dir, "test_outline.json")
    evidence_map_path = os.path.join(temp_dir, "test_evidence_map.jsonl")
    checkpoint_db = os.path.join(temp_dir, "test_pipeline_state.sqlite")
    
    # Init sqlite state db
    init_db(checkpoint_db)
    
    # Init DuckDB
    conn = duckdb.connect(db_path)
    conn.execute("CREATE SEQUENCE doc_id_seq;")
    conn.execute("""
        CREATE TABLE documents (
            doc_id INTEGER PRIMARY KEY DEFAULT nextval('doc_id_seq'),
            copilot TEXT,
            path TEXT UNIQUE,
            sha256 TEXT,
            mtime_ns BIGINT,
            size_bytes BIGINT,
            title TEXT,
            file_type TEXT,
            ingested_at TIMESTAMP
        );
    """)
    conn.execute("""
        CREATE TABLE chunks (
            chunk_id VARCHAR PRIMARY KEY,
            doc_id INTEGER,
            copilot TEXT,
            page INTEGER,
            chunk_index INTEGER,
            text TEXT,
            char_start INTEGER,
            char_end INTEGER,
            created_at TIMESTAMP
        );
    """)
    conn.execute("""
        INSERT INTO documents (doc_id, copilot, path, sha256, title, file_type, size_bytes)
        VALUES (1, 'fin', '/cfa/level1/reading1.pdf', 'hash1', 'Quant Returns', 'pdf', 1000);
    """)
    conn.execute("""
        INSERT INTO chunks (chunk_id, doc_id, copilot, page, chunk_index, text)
        VALUES ('1:1:0', 1, 'fin', 1, 0, 'This is a source passage about required rate of return measurement.');
    """)
    conn.close()
    
    # Outline JSON
    outline_data = {
      "curriculum_version": {"curriculum_version_id": "cfa_level_1_2027"},
      "level": {"level_id": "cfa_level_1"},
      "subjects": [
        {
          "subject_id": "cfa_2027_l1_subject_01_quantitative_methods",
          "title": "Quantitative Methods",
          "topics": [
            {
              "topic_id": "quant_topic",
              "learning_modules": [
                {
                  "learning_module_id": "cfa_2027_l1_quantitative_methods_lm_01",
                  "title": "Returns of Financial Assets",
                  "learning_objectives": [
                    {
                      "learning_objective_id": "cfa_2027_l1_quantitative_methods_lm_01_los_01",
                      "statement": "describe, compare, and interpret returns"
                    }
                  ]
                }
              ]
            }
          ]
        }
      ]
    }
    with open(outline_path, "w") as f:
        json.dump(outline_data, f)
        
    # Evidence JSONL
    evidence = {
        "curriculum_version_id": "cfa_level_1_2027",
        "level_id": "cfa_level_1",
        "subject_id": "cfa_2027_l1_subject_01_quantitative_methods",
        "learning_module_id": "cfa_2027_l1_quantitative_methods_lm_01",
        "learning_objective_id": "cfa_2027_l1_quantitative_methods_lm_01_los_01",
        "evidence_chunk_ids": ["1:1:0"],
        "evidence_document_ids": [1],
        "retrieval_scores": [0.95],
        "evidence_strength": "strong",
        "validation_status": "unverified",
        "mapping_warnings": []
    }
    with open(evidence_map_path, "w") as f:
        f.write(json.dumps(evidence) + "\n")
        
    yield db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir
    
    try:
        shutil.rmtree(temp_dir)
    except OSError:
        pass

def test_common_technical_phrases_do_not_trigger_overlap_failure():
    """Verify that approved financial terms and objective statements do not trigger overlap."""
    source_chunks = ["The required rate of return is used for risk premium pricing."]
    
    # 1. Approved terms
    gen_text_1 = "We must calculate the required rate of return for the holding period return."
    warnings = check_verbatim_copy(source_chunks, gen_text_1, n=12, similarity_threshold=0.85)
    assert len(warnings) == 0
    
    # 2. Objective statement
    gen_text_2 = "describe, compare, and interpret returns"
    warnings = check_verbatim_copy(source_chunks, gen_text_2, n=12, similarity_threshold=0.85, objective_statement="describe, compare, and interpret returns")
    assert len(warnings) == 0

def test_long_copied_passages_still_fail():
    """Verify that contiguous overlap of 12+ words or similarity > 0.85 still triggers overlap warning."""
    source_chunks = ["this is a very specific sequence of more than twelve words that is copied directly into output text without changes"]
    
    # exact copy
    gen_text_1 = "this is a very specific sequence of more than twelve words that is copied directly into output text without changes"
    warnings = check_verbatim_copy(source_chunks, gen_text_1, n=12, similarity_threshold=0.85)
    assert len(warnings) > 0
    assert any("Verbatim overlap" in w for w in warnings)

@patch('requests.post')
def test_resume_skips_completed_work(mock_post, pipeline_setup):
    """Verify that resume skips modules where save_validated_drafts is already completed."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    set_checkpoint(checkpoint_db, entity_id, "save_validated_drafts", "default", "phi:latest", "completed")
    
    # Create the completed output file so the path existence check passes
    out_file = os.path.join(temp_dir, f"{entity_id}_learning_module.json")
    with open(out_file, "w") as f:
        f.write("{}")
        
    class Args:
        resume = True
        max_modules = 1
        questions_per_los = 8
        ollama_timeout_seconds = 300.0
        output_dir = temp_dir
        dry_run = True
        write = False
        model = "phi:latest"
        
    args = Args()
    module = {
        "learning_module_id": entity_id,
        "learning_objectives": []
    }
    
    success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
    assert success is True
    # Verify requests.post was not called (generation skipped)
    assert mock_post.call_count == 0

@patch('requests.post')
def test_failed_stages_are_checkpointed(mock_post, pipeline_setup):
    """Verify that stage failures are recorded in the SQLite checkpoint database."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    
    # Cause generation stage to fail by returning connection error
    mock_post.side_effect = requests.exceptions.ConnectionError("Offline")
    
    class Args:
        resume = False
        max_modules = 1
        questions_per_los = 8
        ollama_timeout_seconds = 300.0
        output_dir = temp_dir
        dry_run = True
        write = False
        model = "phi:latest"
        
    args = Args()
    module = {
        "learning_module_id": entity_id,
        "learning_objectives": [{"learning_objective_id": "cfa_2027_l1_quantitative_methods_lm_01_los_01", "statement": "describe returns"}]
    }
    
    success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
    assert success is False
    
    # Verify database state
    chk = get_checkpoint(checkpoint_db, "cfa_2027_l1_quantitative_methods_lm_01_los_01", "generate_and_validate_objective", "default", "phi:latest")
    assert chk is not None
    assert chk["status"] == "failed"
    assert chk["failure_category"] == "ollama_unreachable"
    assert chk["attempt_count"] == 1

@patch('requests.post')
def test_retry_count_is_bounded(mock_post, pipeline_setup):
    """Verify that retry count is bounded and stage does not run if attempts >= 2."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    
    # Set attempt_count to 2
    set_checkpoint(checkpoint_db, "cfa_2027_l1_quantitative_methods_lm_01_los_01", "generate_and_validate_objective", "default", "phi:latest", "failed")
    set_checkpoint(checkpoint_db, "cfa_2027_l1_quantitative_methods_lm_01_los_01", "generate_and_validate_objective", "default", "phi:latest", "failed")
    
    class Args:
        resume = False
        max_modules = 1
        questions_per_los = 8
        ollama_timeout_seconds = 300.0
        output_dir = temp_dir
        dry_run = True
        write = False
        model = "phi:latest"
        
    args = Args()
    module = {
        "learning_module_id": entity_id,
        "learning_objectives": [{"learning_objective_id": "cfa_2027_l1_quantitative_methods_lm_01_los_01", "statement": "describe returns"}]
    }
    
    success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
    assert success is False
    # Verify no call to LLM happened
    assert mock_post.call_count == 0

@patch('requests.post')
def test_dry_run_writes_no_learner_content(mock_post, pipeline_setup):
    """Verify that dry-run mode does not write draft files to the output directory."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    
    # Mock successful response
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "response": json.dumps({
            "concepts": [{"concept_id": "c1", "title": "t", "description": "d"}],
            "activities": [],
            "questions": []
        })
    }
    mock_post.return_value = mock_response
    
    class Args:
        resume = False
        max_modules = 1
        questions_per_los = 1
        ollama_timeout_seconds = 300.0
        output_dir = temp_dir
        dry_run = True
        write = False
        model = "phi:latest"
        
    args = Args()
    module = {
        "learning_module_id": entity_id,
        "learning_objectives": [{"learning_objective_id": "cfa_2027_l1_quantitative_methods_lm_01_los_01", "statement": "describe returns"}]
    }
    
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": [{
            "question_id": "q1",
            "learning_objective_id": "cfa_2027_l1_quantitative_methods_lm_01_los_01",
            "question_text": "Q text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        }]}, None)
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
        assert success is True
    
    # Verify no files were created
    out_module = os.path.join(temp_dir, f"{entity_id}_learning_module.json")
    out_questions = os.path.join(temp_dir, f"{entity_id}_questions.json")
    assert not os.path.exists(out_module)
    assert not os.path.exists(out_questions)

@patch('requests.post')
def test_approved_outputs_are_never_overwritten(mock_post, pipeline_setup):
    """Verify that writing over already existing output files raises an error."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    
    # Create the files ahead of time
    out_module = os.path.join(temp_dir, f"{entity_id}_learning_module.json")
    with open(out_module, "w") as f:
        f.write("approved module content")
        
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "response": json.dumps({
            "concepts": [{"concept_id": "c1", "title": "t", "description": "d"}],
            "activities": [],
            "questions": []
        })
    }
    mock_post.return_value = mock_response
    
    class Args:
        resume = False
        max_modules = 1
        questions_per_los = 1
        ollama_timeout_seconds = 300.0
        output_dir = temp_dir
        dry_run = False
        write = True
        model = "phi:latest"
        
    args = Args()
    module = {
        "learning_module_id": entity_id,
        "learning_objectives": [{"learning_objective_id": "cfa_2027_l1_quantitative_methods_lm_01_los_01", "statement": "describe returns"}]
    }
    
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": [{
            "question_id": "q1",
            "learning_objective_id": "cfa_2027_l1_quantitative_methods_lm_01_los_01",
            "question_text": "Q text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        }]}, None)
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
        assert success is False
    
    # Check that original content was not changed
    with open(out_module, "r") as f:
        assert f.read() == "approved module content"

@patch('requests.post')
def test_invalid_generation_never_advances(mock_post, pipeline_setup):
    """Verify that pipeline stops executing stages immediately upon a stage failure."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    
    # Mock generation step to fail by returning None
    mock_post.return_value.status_code = 500
    
    class Args:
        resume = False
        max_modules = 1
        questions_per_los = 8
        ollama_timeout_seconds = 300.0
        output_dir = temp_dir
        dry_run = False
        write = True
        model = "phi:latest"
        
    args = Args()
    module = {
        "learning_module_id": entity_id,
        "learning_objectives": [{"learning_objective_id": "cfa_2027_l1_quantitative_methods_lm_01_los_01", "statement": "describe returns"}]
    }
    
    success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
    assert success is False
    
    # Verify that the stage save_validated_drafts was never run/started
    chk_val = get_checkpoint(checkpoint_db, entity_id, "save_validated_drafts", "default", "phi:latest")
    assert chk_val is None

def test_questions_per_los_limit_enforced():
    """Verify that we call Ollama with the requested number of questions per LOS."""
    module_data = {
        "learning_module_id": "lm_01",
        "learning_objectives": [{"learning_objective_id": "los_01", "objective_statement": "statement"}]
    }
    
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call:
        mock_call.return_value = ({"questions": []}, None)
        from run_curriculum_pipeline import generate_questions_for_module
        
        generate_questions_for_module(module_data, [], questions_per_los=5, model="phi:latest", timeout=300.0)
        assert mock_call.call_count == 1
        prompt = mock_call.call_args[0][0]
        assert "exactly 5" in prompt

def test_mixed_letter_and_numeric_answer_formats():
    """Verify that letter correct answers are rejected in favor of numeric 1-3 indices."""
    module_data = {"learning_module_id": "lm_01", "learning_objectives": []}
    question_drafts = {
        "learning_module_id": "lm_01",
        "questions": [
            {
                "question_id": "q1",
                "question_text": "Q text",
                "options": ["Opt 1", "Opt 2", "Opt 3"],
                "correct_answer": "A",
                "explanation": "Explanation text"
            }
        ]
    }
    res = validate_pipeline_artifacts(module_data, question_drafts, [])
    assert res["passed"] is False
    assert any("Incorrect correct_answer format" in err for err in res["errors"])

def test_option_labels_embedded_inside_option_strings():
    """Verify that embedded option labels (A), B., etc.) in option strings are rejected."""
    module_data = {"learning_module_id": "lm_01", "learning_objectives": []}
    question_drafts = {
        "learning_module_id": "lm_01",
        "questions": [
            {
                "question_id": "q1",
                "question_text": "Q text",
                "options": ["A) Opt 1", "B) Opt 2", "C) Opt 3"],
                "correct_answer": "1",
                "explanation": "Explanation text"
            }
        ]
    }
    res = validate_pipeline_artifacts(module_data, question_drafts, [])
    assert res["passed"] is False
    assert any("Embedded option label found in option string" in err for err in res["errors"])

def test_four_option_cfa_level_i_questions():
    """Verify that questions with 4 options are rejected for CFA Level I."""
    module_data = {"learning_module_id": "lm_01", "learning_objectives": []}
    question_drafts = {
        "learning_module_id": "lm_01",
        "questions": [
            {
                "question_id": "q1",
                "question_text": "Q text",
                "options": ["Opt 1", "Opt 2", "Opt 3", "Opt 4"],
                "correct_answer": "1",
                "explanation": "Explanation text"
            }
        ]
    }
    res = validate_pipeline_artifacts(module_data, question_drafts, [])
    assert res["passed"] is False
    assert any("must have exactly 3 options" in err for err in res["errors"])

def test_answer_and_explanation_mismatch():
    """Verify that when explanation asserts a different result than correct_answer it is rejected."""
    module_data = {"learning_module_id": "lm_01", "learning_objectives": []}
    question_drafts = {
        "learning_module_id": "lm_01",
        "questions": [
            {
                "question_id": "q1",
                "question_text": "Real risk-free rate calculation",
                "options": ["1%", "5%", "-1%"],
                "correct_answer": "1",
                "explanation": "Subtracting inflation: 2% - 3% = -1%, which means the real risk-free rate is -1%."
            }
        ]
    }
    res = validate_pipeline_artifacts(module_data, question_drafts, [])
    assert res["passed"] is False
    assert any("Answer mismatch" in err for err in res["errors"])

def test_excess_return_versus_risk_premium_confusion():
    """Verify that confusion between excess return and risk premium is caught and rejected."""
    module_data = {"learning_module_id": "lm_01", "learning_objectives": []}
    
    question_drafts_1 = {
        "learning_module_id": "lm_01",
        "questions": [
            {
                "question_id": "q1",
                "question_text": "Define excess return",
                "options": ["Opt 1", "Opt 2", "Opt 3"],
                "correct_answer": "1",
                "explanation": "Excess return is required return minus the risk-free rate."
            }
        ]
    }
    res1 = validate_pipeline_artifacts(module_data, question_drafts_1, [])
    assert res1["passed"] is False
    assert any("Excess return versus risk premium confusion" in err for err in res1["errors"])
    
    question_drafts_2 = {
        "learning_module_id": "lm_01",
        "questions": [
            {
                "question_id": "q1",
                "question_text": "Define risk premium",
                "options": ["Opt 1", "Opt 2", "Opt 3"],
                "correct_answer": "1",
                "explanation": "The risk premium equals actual return minus risk-free rate."
            }
        ]
    }
    res2 = validate_pipeline_artifacts(module_data, question_drafts_2, [])
    assert res2["passed"] is False
    assert any("Excess return versus risk premium confusion" in err for err in res2["errors"])

@patch('requests.post')
def test_model_isolation_checkpoints(mock_post, pipeline_setup):
    """Verify that a failure checkpoint for phi:latest does not block phi-qwen3:latest from running."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    los_id = "cfa_2027_l1_quantitative_methods_lm_01_los_01"
    
    # 1. Record failed attempt count = 2 for phi:latest
    set_checkpoint(checkpoint_db, los_id, "generate_and_validate_objective", "default", "phi:latest", "failed")
    set_checkpoint(checkpoint_db, los_id, "generate_and_validate_objective", "default", "phi:latest", "failed")
    
    # Mock post returns a valid response for phi-qwen3:latest
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "response": json.dumps({
            "concepts": [{"concept_id": "c1", "title": "t", "description": "d"}],
            "activities": [{"activity_type": "concept_explanation", "title": "t", "content": "c"}]
        })
    }
    mock_post.return_value = mock_response
    
    # Mock structured questions call inside generate_questions_for_module
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": [{"question_id": "q1", "question_text": "Q", "options": ["A", "B", "C"], "correct_answer": "1", "explanation": "E"}]}, None)
        
        class Args:
            resume = False
            max_modules = 1
            questions_per_los = 1
            ollama_timeout_seconds = 300.0
            output_dir = temp_dir
            dry_run = True
            write = False
            model = "phi-qwen3:latest"
            run_id = "default"
            
        args = Args()
        module = {
            "learning_module_id": entity_id,
            "learning_objectives": [{"learning_objective_id": los_id, "statement": "describe returns"}]
        }
        
        # Runs successfully for phi-qwen3:latest since it is not blocked by phi:latest failures
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
        assert success is True
        
        # Verify that call_llm_structured_questions was indeed called for phi-qwen3:latest
        assert mock_call_q.call_count > 0

@patch('requests.post')
def test_run_id_isolation_checkpoints(mock_post, pipeline_setup):
    """Verify that different run IDs have independent retry counts."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    los_id = "cfa_2027_l1_quantitative_methods_lm_01_los_01"
    
    # 1. Record failed attempt count = 2 for run_id="default"
    set_checkpoint(checkpoint_db, los_id, "generate_and_validate_objective", "default", "phi:latest", "failed")
    set_checkpoint(checkpoint_db, los_id, "generate_and_validate_objective", "default", "phi:latest", "failed")
    
    # Mock post returns a valid response for run_id="experimental"
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "response": json.dumps({
            "concepts": [{"concept_id": "c1", "title": "t", "description": "d"}],
            "activities": [{"activity_type": "concept_explanation", "title": "t", "content": "c"}]
        })
    }
    mock_post.return_value = mock_response
    
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": [{"question_id": "q1", "question_text": "Q", "options": ["A", "B", "C"], "correct_answer": "1", "explanation": "E"}]}, None)
        
        class Args:
            resume = False
            max_modules = 1
            questions_per_los = 1
            ollama_timeout_seconds = 300.0
            output_dir = temp_dir
            dry_run = True
            write = False
            model = "phi:latest"
            run_id = "experimental"
            
        args = Args()
        module = {
            "learning_module_id": entity_id,
            "learning_objectives": [{"learning_objective_id": los_id, "statement": "describe returns"}]
        }
        
        # Runs successfully for run_id="experimental" since it is not blocked by run_id="default" failures
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
        assert success is True
        assert mock_call_q.call_count > 0

@patch('requests.post')
def test_resume_uses_only_matching_model_and_run_id(mock_post, pipeline_setup):
    """Verify that resume skips only when both run_id and model match a completed checkpoint."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    los_id = "cfa_2027_l1_quantitative_methods_lm_01_los_01"
    
    # 1. Complete checkpoint for model="phi:latest" and run_id="default"
    set_checkpoint(checkpoint_db, los_id, "generate_and_validate_objective", "default", "phi:latest", "completed")
    checkpoint_dir = os.path.join(temp_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_file = os.path.join(checkpoint_dir, f"{los_id}_default_phi:latest.json")
    with open(checkpoint_file, "w") as f:
        json.dump({
            "objective_node": {
                "learning_objective_id": los_id,
                "objective_statement": "describe returns",
                "evidence_strength": "strong",
                "generation_status": "success",
                "concepts": [],
                "activities": []
            },
            "questions": []
        }, f)
        
    # Mock post returns a valid response for other runs
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "response": json.dumps({
            "concepts": [{"concept_id": "c1", "title": "t", "description": "d"}],
            "activities": [{"activity_type": "concept_explanation", "title": "t", "content": "c"}]
        })
    }
    mock_post.return_value = mock_response
    
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": [{
            "question_id": "q1",
            "learning_objective_id": "cfa_2027_l1_quantitative_methods_lm_01_los_01",
            "question_text": "Q text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        }]}, None)
        
        # Case A: Resume matching run_id and model -> Skips Ollama calls completely
        class ArgsA:
            resume = True
            max_modules = 1
            questions_per_los = 1
            ollama_timeout_seconds = 300.0
            output_dir = temp_dir
            dry_run = True
            write = False
            model = "phi:latest"
            run_id = "default"
            
        args_a = ArgsA()
        module = {
            "learning_module_id": entity_id,
            "learning_objectives": [{"learning_objective_id": los_id, "statement": "describe returns"}]
        }
        
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args_a)
        assert success is True
        assert mock_post.call_count == 0  # No Ollama calls
        
        # Case B: Resume with mismatched model -> Runs (doesn't skip)
        class ArgsB:
            resume = True
            max_modules = 1
            questions_per_los = 1
            ollama_timeout_seconds = 300.0
            output_dir = temp_dir
            dry_run = True
            write = False
            model = "phi-qwen3:latest"
            run_id = "default"
            
        args_b = ArgsB()
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args_b)
        assert success is True
        assert mock_call_q.call_count > 0  # Ollama was called


def test_each_major_validator_maps_to_correct_safe_reason_code():
    """Verify that each major validator maps to its corresponding safe reason code."""
    module_data = {
        "learning_module_id": "lm_01",
        "learning_objectives": [{"learning_objective_id": "los_01", "evidence_strength": "strong"}]
    }
    
    # 1. wrong_question_count
    q_drafts_1 = {"questions": []}
    res1 = validate_pipeline_artifacts(module_data, q_drafts_1, [], expected_questions_per_los=3)
    assert "wrong_question_count" in res1["question_diagnostics"]["los_01"]["rejection_reasons"]
    
    # 2. invalid_option_count
    q_drafts_2 = {
        "questions": [{
            "question_id": "q1",
            "learning_objective_id": "los_01",
            "question_text": "text",
            "options": ["A", "B"],  # Only 2 options
            "correct_answer": "1",
            "explanation": "explanation"
        }]
    }
    res2 = validate_pipeline_artifacts(module_data, q_drafts_2, [])
    assert "invalid_option_count" in res2["question_diagnostics"]["los_01"]["rejection_reasons"]
    
    # 3. duplicate_options
    q_drafts_3 = {
        "questions": [{
            "question_id": "q1",
            "learning_objective_id": "los_01",
            "question_text": "text",
            "options": ["A", "B", "A"],  # Duplicate options
            "correct_answer": "1",
            "explanation": "explanation"
        }]
    }
    res3 = validate_pipeline_artifacts(module_data, q_drafts_3, [])
    assert "duplicate_options" in res3["question_diagnostics"]["los_01"]["rejection_reasons"]
    
    # 4. missing_correct_answer / invalid_correct_answer
    q_drafts_4 = {
        "questions": [{
            "question_id": "q1",
            "learning_objective_id": "los_01",
            "question_text": "text",
            "options": ["A", "B", "C"],
            "correct_answer": "4",  # Invalid correct answer
            "explanation": "explanation"
        }]
    }
    res4 = validate_pipeline_artifacts(module_data, q_drafts_4, [])
    assert "invalid_correct_answer" in res4["question_diagnostics"]["los_01"]["rejection_reasons"]
    
    # 5. answer_explanation_mismatch
    q_drafts_5 = {
        "questions": [{
            "question_id": "q1",
            "learning_objective_id": "los_01",
            "question_text": "What is the return?",
            "options": ["5%", "10%", "15%"],
            "correct_answer": "1",
            "explanation": "The actual return equals 10%."  # Suggests option 2 (10%), but correct_answer says 1 (5%)
        }]
    }
    res5 = validate_pipeline_artifacts(module_data, q_drafts_5, [])
    assert "answer_explanation_mismatch" in res5["question_diagnostics"]["los_01"]["rejection_reasons"]
    
    # 6. unsupported_claim
    q_drafts_6 = {
        "questions": [{
            "question_id": "q1",
            "learning_objective_id": "los_01",
            "question_text": "Define excess return",
            "options": ["A", "B", "C"],
            "correct_answer": "1",
            "explanation": "Excess return is the required return minus risk-free rate."
        }]
    }
    res6 = validate_pipeline_artifacts(module_data, q_drafts_6, [])
    assert "unsupported_claim" in res6["question_diagnostics"]["los_01"]["rejection_reasons"]
    
    # 7. numerical_validation_failed
    q_drafts_7 = {
        "questions": [{
            "question_id": "q1",
            "learning_objective_id": "los_01",
            "question_text": "Calculate 3 + 5 = 10%.",
            "options": ["A", "B", "C"],
            "correct_answer": "1",
            "explanation": "The sum is 3 + 5 = 10%."
        }]
    }
    res7 = validate_pipeline_artifacts(module_data, q_drafts_7, [])
    assert "numerical_validation_failed" in res7["question_diagnostics"]["los_01"]["rejection_reasons"]
    
    # 8. overlap_validation_failed
    q_drafts_8 = {
        "questions": [{
            "question_id": "q1",
            "learning_objective_id": "los_01",
            "question_text": "This is a very specific sequence of more than twelve words that is copied directly.",
            "options": ["A", "B", "C"],
            "correct_answer": "1",
            "explanation": "This is a very specific sequence of more than twelve words that is copied directly."
        }]
    }
    res8 = validate_pipeline_artifacts(module_data, q_drafts_8, [], source_chunks=["This is a very specific sequence of more than twelve words that is copied directly."])
    assert "overlap_validation_failed" in res8["question_diagnostics"]["los_01"]["rejection_reasons"]
    
    # 9. private_provenance_exposed
    q_drafts_9 = {
        "questions": [{
            "question_id": "q1",
            "learning_objective_id": "los_01",
            "question_text": "Refer to chunk 1:1:0 and path reading1.pdf.",
            "options": ["A", "B", "C"],
            "correct_answer": "1",
            "explanation": "The answer is found in /Users/bhim/cfa/reading.pdf."
        }]
    }
    res9 = validate_pipeline_artifacts(module_data, q_drafts_9, [])
    assert "private_provenance_exposed" in res9["question_diagnostics"]["los_01"]["rejection_reasons"]


def test_multiple_failures_reported_for_one_objective():
    """Verify that multiple question failures can be reported and aggregated for one objective."""
    module_data = {
        "learning_module_id": "lm_01",
        "learning_objectives": [{"learning_objective_id": "los_01", "evidence_strength": "strong"}]
    }
    q_drafts = {
        "questions": [
            {
                "question_id": "q1",
                "learning_objective_id": "los_01",
                "question_text": "Q1 text",
                "options": ["A", "B"],  # invalid_option_count
                "correct_answer": "1",
                "explanation": "Explanation 1"
            },
            {
                "question_id": "q2",
                "learning_objective_id": "los_01",
                "question_text": "Q2 text",
                "options": ["A", "B", "C"],
                "correct_answer": "4",  # invalid_correct_answer
                "explanation": "Explanation 2"
            }
        ]
    }
    res = validate_pipeline_artifacts(module_data, q_drafts, [])
    diag = res["question_diagnostics"]["los_01"]
    assert diag["generated"] == 2
    assert diag["rejected"] == 2
    assert diag["accepted"] == 0
    assert "invalid_option_count" in diag["rejection_reasons"]
    assert "invalid_correct_answer" in diag["rejection_reasons"]


def test_diagnostics_contain_no_raw_question_or_evidence_text():
    """Verify that validation results and diagnostics do not contain raw question/evidence details or file paths."""
    module_data = {
        "learning_module_id": "lm_01",
        "learning_objectives": [{"learning_objective_id": "los_01", "evidence_strength": "strong"}]
    }
    q_drafts = {
        "questions": [{
            "question_id": "secret_q1",
            "learning_objective_id": "los_01",
            "question_text": "Secret formula: A + B = C",
            "options": ["A", "B", "C"],
            "correct_answer": "1",
            "explanation": "Secret explanation text referencing /Users/bhim/secret.pdf"
        }]
    }
    res = validate_pipeline_artifacts(module_data, q_drafts, [])
    diag = res["question_diagnostics"]["los_01"]
    
    # Convert diagnostics to string and verify it does not leak raw text or paths
    diag_str = json.dumps(diag)
    assert "Secret formula" not in diag_str
    assert "A + B = C" not in diag_str
    assert "secret.pdf" not in diag_str
    assert "/Users/bhim" not in diag_str


@patch('requests.post')
def test_failed_question_validation_prevents_module_advancement(mock_post, pipeline_setup):
    """Verify that failing question validation prevents final module advancement."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    los_id = "cfa_2027_l1_quantitative_methods_lm_01_los_01"
    
    # Mock post returns a valid concepts/activities response
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "response": json.dumps({
            "concepts": [{"concept_id": "c1", "title": "t", "description": "d"}],
            "activities": [{"activity_type": "concept_explanation", "title": "t", "content": "c"}]
        })
    }
    mock_post.return_value = mock_response
    
    # Mock question generation to return an invalid question (2 options)
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": [{
            "question_id": "q1",
            "question_text": "Q",
            "options": ["A", "B"],  # Invalid option count
            "correct_answer": "1",
            "explanation": "E"
        }]}, None)
        
        class Args:
            resume = False
            max_modules = 1
            questions_per_los = 1
            ollama_timeout_seconds = 300.0
            output_dir = temp_dir
            dry_run = False
            write = True
            model = "phi:latest"
            run_id = "default"
            
        args = Args()
        module = {
            "learning_module_id": entity_id,
            "learning_objectives": [{"learning_objective_id": los_id, "statement": "describe returns"}]
        }
        
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
        # Pipeline execution fails
        assert success is False
        
        # Verify that save_validated_drafts is not completed
        chk = get_checkpoint(checkpoint_db, entity_id, "save_validated_drafts", "default", "phi:latest")
        assert chk is None or chk["status"] != "completed"


def test_successful_questions_pass_unchanged():
    """Verify that valid questions pass validation successfully."""
    module_data = {
        "learning_module_id": "lm_01",
        "learning_objectives": [{"learning_objective_id": "los_01", "evidence_strength": "strong"}]
    }
    q_drafts = {
        "questions": [{
            "question_id": "q1",
            "learning_objective_id": "los_01",
            "question_text": "Holding return calculation",
            "options": ["10%", "15%", "20%"],
            "correct_answer": "1",
            "explanation": "Using standard math: (110 - 100) / 100 = 10%."
        }]
    }
    res = validate_pipeline_artifacts(module_data, q_drafts, [])
    assert res["passed"] is True
    diag = res["question_diagnostics"]["los_01"]
    assert diag["accepted"] == 1
    assert diag["rejected"] == 0


@patch('requests.post')
def test_partial_question_checkpointing_preserves_accepted(mock_post, pipeline_setup):
    """Verify that when 7 questions are accepted and 1 is rejected, the 7 accepted are checkpointed."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    los_id = "cfa_2027_l1_quantitative_methods_lm_01_los_01"
    
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "response": json.dumps({
            "concepts": [{"concept_id": "c1", "title": "t", "description": "d"}],
            "activities": [{"activity_type": "concept_explanation", "title": "t", "content": "c"}]
        })
    }
    mock_post.return_value = mock_response
    
    # 7 valid questions + 1 invalid question (missing correct answer)
    questions = []
    for i in range(7):
        questions.append({
            "question_id": f"q{i}",
            "question_text": f"Q{i} text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        })
    questions.append({
        "question_id": "q_bad",
        "question_text": "Q bad text",
        "options": ["Opt 1", "Opt 2", "Opt 3"],
        "correct_answer": "", # invalid correct answer
        "explanation": "Explanation text"
    })
    
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": questions}, None)
        
        class Args:
            resume = False
            max_modules = 1
            questions_per_los = 8
            ollama_timeout_seconds = 300.0
            output_dir = temp_dir
            dry_run = True
            write = False
            model = "phi:latest"
            run_id = "default"
            
        args = Args()
        module = {
            "learning_module_id": entity_id,
            "learning_objectives": [{"learning_objective_id": los_id, "statement": "describe returns"}]
        }
        
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
        assert success is False  # Must fail because 1 question was rejected
        
        # Checkpoint file should contain exactly the 7 accepted questions
        checkpoint_file = os.path.join(temp_dir, "checkpoints", f"{los_id}_default_phi:latest.json")
        assert os.path.exists(checkpoint_file)
        with open(checkpoint_file, "r") as f:
            data = json.load(f)
        assert len(data.get("questions", [])) == 7
        assert all(q["question_id"] != "q_bad" for q in data["questions"])


@patch('requests.post')
def test_resume_requests_exactly_needed_replacements(mock_post, pipeline_setup):
    """Verify that resume requests exactly 1 replacement and does not regenerate concepts or accepted questions."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    los_id = "cfa_2027_l1_quantitative_methods_lm_01_los_01"
    
    # 1. Write checkpoint with 7 accepted questions
    checkpoint_dir = os.path.join(temp_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_file = os.path.join(checkpoint_dir, f"{los_id}_default_phi:latest.json")
    
    obj_node = {
        "learning_objective_id": los_id,
        "objective_statement": "describe returns",
        "evidence_strength": "strong",
        "generation_status": "success",
        "concepts": [],
        "activities": []
    }
    
    questions = []
    for i in range(7):
        questions.append({
            "question_id": f"q{i}",
            "learning_objective_id": los_id,
            "question_text": f"Q{i} text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        })
        
    pkg = {
        "objective_node": obj_node,
        "questions": questions
    }
    with open(checkpoint_file, "w") as f:
        json.dump(pkg, f, indent=2)
        
    set_checkpoint(checkpoint_db, los_id, "generate_and_validate_objective", "default", "phi:latest", "failed", output_path=checkpoint_file)
    
    # Mock LLM structure questions to return 1 valid replacement question
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": [{
            "question_id": "q_new",
            "question_text": "Q new text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        }]}, None)
        
        class Args:
            resume = True
            max_modules = 1
            questions_per_los = 8
            ollama_timeout_seconds = 300.0
            output_dir = temp_dir
            dry_run = True
            write = False
            model = "phi:latest"
            run_id = "default"
            
        args = Args()
        module = {
            "learning_module_id": entity_id,
            "learning_objectives": [{"learning_objective_id": los_id, "statement": "describe returns"}]
        }
        
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
        assert success is True
        
        # Verify call_llm_structured_questions requested exactly 1 question
        assert mock_call_q.call_count == 1
        assert "exactly 1" in mock_call_q.call_args[0][0]
        
        # Verify concepts/activities were NOT regenerated (requests.post was not called for concepts)
        assert mock_post.call_count == 0
        
        # Verify checkpoint file now contains 8 questions
        with open(checkpoint_file, "r") as f:
            data = json.load(f)
        assert len(data.get("questions", [])) == 8


@patch('requests.post')
def test_duplicate_replacement_is_rejected(mock_post, pipeline_setup):
    """Verify that a replacement question duplicate of an existing accepted question is rejected."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    los_id = "cfa_2027_l1_quantitative_methods_lm_01_los_01"
    
    checkpoint_dir = os.path.join(temp_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_file = os.path.join(checkpoint_dir, f"{los_id}_default_phi:latest.json")
    
    obj_node = {
        "learning_objective_id": los_id,
        "objective_statement": "describe returns",
        "evidence_strength": "strong",
        "generation_status": "success",
        "concepts": [],
        "activities": []
    }
    
    questions = []
    for i in range(7):
        questions.append({
            "question_id": f"q{i}",
            "learning_objective_id": los_id,
            "question_text": f"Q{i} text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        })
        
    pkg = {
        "objective_node": obj_node,
        "questions": questions
    }
    with open(checkpoint_file, "w") as f:
        json.dump(pkg, f, indent=2)
        
    set_checkpoint(checkpoint_db, los_id, "generate_and_validate_objective", "default", "phi:latest", "failed", output_path=checkpoint_file)
    
    # Mock structured questions to return a duplicate question with text "Q0 text" (same as q0)
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": [{
            "question_id": "q_dup",
            "question_text": "Q0 text",  # Duplicate text!
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        }]}, None)
        
        class Args:
            resume = True
            max_modules = 1
            questions_per_los = 8
            ollama_timeout_seconds = 300.0
            output_dir = temp_dir
            dry_run = True
            write = False
            model = "phi:latest"
            run_id = "default"
            
        args = Args()
        module = {
            "learning_module_id": entity_id,
            "learning_objectives": [{"learning_objective_id": los_id, "statement": "describe returns"}]
        }
        
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
        assert success is False  # Must fail due to duplicate rejection
        
        # Checkpoint file should still have only 7 questions (duplicate was rejected)
        with open(checkpoint_file, "r") as f:
            data = json.load(f)
        assert len(data.get("questions", [])) == 7


@patch('requests.post')
def test_module_advances_only_after_target_count_reached(mock_post, pipeline_setup):
    """Verify that final module advancement only succeeds when all objectives have reached target count."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    los_id = "cfa_2027_l1_quantitative_methods_lm_01_los_01"
    
    checkpoint_dir = os.path.join(temp_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_file = os.path.join(checkpoint_dir, f"{los_id}_default_phi:latest.json")
    
    obj_node = {
        "learning_objective_id": los_id,
        "objective_statement": "describe returns",
        "evidence_strength": "strong",
        "generation_status": "success",
        "concepts": [],
        "activities": []
    }
    
    questions = []
    for i in range(7):
        questions.append({
            "question_id": f"q{i}",
            "learning_objective_id": los_id,
            "question_text": f"Q{i} text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        })
        
    pkg = {
        "objective_node": obj_node,
        "questions": questions
    }
    with open(checkpoint_file, "w") as f:
        json.dump(pkg, f, indent=2)
        
    set_checkpoint(checkpoint_db, los_id, "generate_and_validate_objective", "default", "phi:latest", "failed", output_path=checkpoint_file)
    
    class Args:
        resume = True
        max_modules = 1
        questions_per_los = 8
        ollama_timeout_seconds = 300.0
        output_dir = temp_dir
        dry_run = True
        write = False
        model = "phi:latest"
        run_id = "default"
        
    args = Args()
    module = {
        "learning_module_id": entity_id,
        "learning_objectives": [{"learning_objective_id": los_id, "statement": "describe returns"}]
    }
    
    # 1. First attempt: mock returns invalid replacement (fails count validation)
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": []}, None)
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
        assert success is False
        
        # Verify save_validated_drafts is not completed or validated
        chk = get_checkpoint(checkpoint_db, entity_id, "save_validated_drafts", "default", "phi:latest")
        assert chk is None or chk["status"] not in {"completed", "validated"}
        
    # 2. Second attempt: mock returns valid replacement
    # Reset retry count in checkpoint DB to prevent max_retry_limit_reached skip
    conn = sqlite3.connect(checkpoint_db)
    cursor = conn.cursor()
    cursor.execute("UPDATE pipeline_checkpoints SET attempt_count = 0 WHERE entity_id = ?", (los_id,))
    conn.commit()
    conn.close()

    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": [{
            "question_id": "q_final",
            "question_text": "Q final text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        }]}, None)
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
        assert success is True
        
        # Verify save_validated_drafts is validated
        chk = get_checkpoint(checkpoint_db, entity_id, "save_validated_drafts", "default", "phi:latest")
        assert chk is not None and chk["status"] == "validated"


@patch('requests.post')
def test_one_validation_failure_increments_attempt_count_exactly_once(mock_post, pipeline_setup):
    """Verify that a validation failure increments attempt_count exactly once, not twice."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    los_id = "cfa_2027_l1_quantitative_methods_lm_01_los_01"
    
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "response": json.dumps({
            "concepts": [{"concept_id": "c1", "title": "t", "description": "d"}],
            "activities": []
        })
    }
    mock_post.return_value = mock_response

    class Args:
        resume = False
        max_modules = 1
        questions_per_los = 1
        ollama_timeout_seconds = 300.0
        output_dir = temp_dir
        dry_run = True
        write = False
        model = "phi:latest"
        run_id = "default"
        
    args = Args()
    module = {
        "learning_module_id": entity_id,
        "learning_objectives": [{"learning_objective_id": los_id, "statement": "describe returns"}]
    }
    
    # Mock generation to return questions that fail validation (e.g. invalid option count)
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": [{
            "question_id": "q1",
            "question_text": "Q1 text",
            "options": ["Opt 1", "Opt 2"], # fails option count validation
            "correct_answer": "1",
            "explanation": "Explanation text"
        }]}, None)
        
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
        assert success is False
        
    # Check DB state - attempt_count must be exactly 1
    chk = get_checkpoint(checkpoint_db, los_id, "generate_and_validate_objective", "default", "phi:latest")
    assert chk is not None
    assert chk["status"] == "failed"
    assert chk["attempt_count"] == 1


@patch('requests.post')
def test_accepted_questions_checkpointed_after_partial_validation(mock_post, pipeline_setup):
    """Verify that when only some questions fail validation, accepted questions are saved to JSON checkpoint."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    los_id = "cfa_2027_l1_quantitative_methods_lm_01_los_01"
    
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "response": json.dumps({
            "concepts": [{"concept_id": "c1", "title": "t", "description": "d"}],
            "activities": []
        })
    }
    mock_post.return_value = mock_response

    class Args:
        resume = False
        max_modules = 1
        questions_per_los = 2
        ollama_timeout_seconds = 300.0
        output_dir = temp_dir
        dry_run = True
        write = False
        model = "phi:latest"
        run_id = "default"
        
    args = Args()
    module = {
        "learning_module_id": entity_id,
        "learning_objectives": [{"learning_objective_id": los_id, "statement": "describe returns"}]
    }
    
    # 1 valid, 1 invalid question
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": [
            {
                "question_id": "q_valid",
                "question_text": "Q valid text",
                "options": ["Opt 1", "Opt 2", "Opt 3"],
                "correct_answer": "1",
                "explanation": "Explanation text"
            },
            {
                "question_id": "q_invalid",
                "question_text": "Q invalid text",
                "options": ["Opt 1", "Opt 2"], # fails option count
                "correct_answer": "1",
                "explanation": "Explanation text"
            }
        ]}, None)
        
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
        assert success is False
        
    # Verify that the valid question was saved to checkpoints JSON
    checkpoint_file = os.path.join(temp_dir, "checkpoints", f"{los_id}_default_phi:latest.json")
    assert os.path.exists(checkpoint_file)
    with open(checkpoint_file, "r") as f:
        data = json.load(f)
    assert len(data["questions"]) == 1
    assert data["questions"][0]["question_id"] == "q_valid"


@patch('requests.post')
def test_resume_with_high_attempts_and_partial_accepted_questions_requests_replacements(mock_post, pipeline_setup):
    """Verify that resume is not blocked solely by attempts >= 2 if partial accepted questions exist, and requests replacements."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    los_id = "cfa_2027_l1_quantitative_methods_lm_01_los_01"
    
    # Setup partial checkpoint file
    checkpoint_dir = os.path.join(temp_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_file = os.path.join(checkpoint_dir, f"{los_id}_default_phi:latest.json")
    
    obj_node = {
        "learning_objective_id": los_id,
        "objective_statement": "describe returns",
        "evidence_strength": "strong",
        "generation_status": "success",
        "concepts": [],
        "activities": []
    }
    pkg = {
        "objective_node": obj_node,
        "questions": [{
            "question_id": "q_prev",
            "learning_objective_id": los_id,
            "question_text": "Q prev text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        }]
    }
    with open(checkpoint_file, "w") as f:
        json.dump(pkg, f, indent=2)
        
    # Write checkpoint to DB with attempt_count = 2 (exceeding limit)
    set_checkpoint(checkpoint_db, los_id, "generate_and_validate_objective", "default", "phi:latest", "failed", output_path=checkpoint_file)
    # Re-fail it to increment attempt_count to 2
    conn = sqlite3.connect(checkpoint_db)
    cursor = conn.cursor()
    cursor.execute("UPDATE pipeline_checkpoints SET attempt_count = 2 WHERE entity_id = ?", (los_id,))
    conn.commit()
    conn.close()
    
    class Args:
        resume = True
        max_modules = 1
        questions_per_los = 2 # 1 existing + 1 replacement
        ollama_timeout_seconds = 300.0
        output_dir = temp_dir
        dry_run = True
        write = False
        model = "phi:latest"
        run_id = "default"
        
    args = Args()
    module = {
        "learning_module_id": entity_id,
        "learning_objectives": [{"learning_objective_id": los_id, "statement": "describe returns"}]
    }
    
    # Mock LLM to return 1 valid replacement question
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": [{
            "question_id": "q_new",
            "question_text": "Q new text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        }]}, None)
        
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
        assert success is True
        
        # Verify exactly 1 replacement was requested in prompt
        assert mock_call_q.call_count == 1
        assert "exactly 1" in mock_call_q.call_args[0][0]
        
    # Verify both questions now exist in checkpoint
    with open(checkpoint_file, "r") as f:
        data = json.load(f)
    assert len(data["questions"]) == 2


@patch('requests.post')
def test_resume_does_not_regenerate_accepted_questions(mock_post, pipeline_setup):
    """Verify that when resuming, accepted questions are not re-requested or modified."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    los_id = "cfa_2027_l1_quantitative_methods_lm_01_los_01"
    
    checkpoint_dir = os.path.join(temp_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_file = os.path.join(checkpoint_dir, f"{los_id}_default_phi:latest.json")
    
    obj_node = {
        "learning_objective_id": los_id,
        "objective_statement": "describe returns",
        "evidence_strength": "strong",
        "generation_status": "success",
        "concepts": [],
        "activities": []
    }
    pkg = {
        "objective_node": obj_node,
        "questions": [{
            "question_id": "q_prev",
            "learning_objective_id": los_id,
            "question_text": "Q prev text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        }]
    }
    with open(checkpoint_file, "w") as f:
        json.dump(pkg, f, indent=2)
        
    set_checkpoint(checkpoint_db, los_id, "generate_and_validate_objective", "default", "phi:latest", "failed", output_path=checkpoint_file)
    
    class Args:
        resume = True
        max_modules = 1
        questions_per_los = 2
        ollama_timeout_seconds = 300.0
        output_dir = temp_dir
        dry_run = True
        write = False
        model = "phi:latest"
        run_id = "default"
        
    args = Args()
    module = {
        "learning_module_id": entity_id,
        "learning_objectives": [{"learning_objective_id": los_id, "statement": "describe returns"}]
    }
    
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": [{
            "question_id": "q_new",
            "question_text": "Q new text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        }]}, None)
        
        run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
        
    with open(checkpoint_file, "r") as f:
        data = json.load(f)
    # Check that q_prev is preserved and not mutated
    q_prev = [q for q in data["questions"] if q["question_id"] == "q_prev"][0]
    assert q_prev["question_text"] == "Q prev text"


@patch('requests.post')
def test_exception_handling_records_err_cat_no_name_error(mock_post, pipeline_setup):
    """Verify that pipeline exception handling records err_cat and does not crash on NameError."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    los_id = "cfa_2027_l1_quantitative_methods_lm_01_los_01"
    
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "response": json.dumps({
            "concepts": [{"concept_id": "c1", "title": "t", "description": "d"}],
            "activities": []
        })
    }
    mock_post.return_value = mock_response

    class Args:
        resume = False
        max_modules = 1
        questions_per_los = 1
        ollama_timeout_seconds = 300.0
        output_dir = temp_dir
        dry_run = True
        write = False
        model = "phi:latest"
        run_id = "default"
        
    args = Args()
    module = {
        "learning_module_id": entity_id,
        "learning_objectives": [{"learning_objective_id": los_id, "statement": "describe returns"}]
    }
    
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.side_effect = requests.exceptions.Timeout("Ollama timed out")
        
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
        assert success is False
        
    chk = get_checkpoint(checkpoint_db, los_id, "generate_and_validate_objective", "default", "phi:latest")
    assert chk is not None
    assert chk["status"] == "failed"
    assert chk["failure_category"] == "timeout"


@patch('requests.post')
def test_fresh_objective_with_no_accepted_checkpoint_respects_retry_cap(mock_post, pipeline_setup):
    """Verify that a fresh objective with no accepted questions checkpoint respects retry cap and is skipped."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    los_id = "cfa_2027_l1_quantitative_methods_lm_01_los_01"
    
    # Write checkpoint to DB with attempt_count = 2 (exceeding limit) but NO checkpoint file exists
    set_checkpoint(checkpoint_db, los_id, "generate_and_validate_objective", "default", "phi:latest", "failed")
    # Re-fail it to increment attempt_count to 2
    conn = sqlite3.connect(checkpoint_db)
    cursor = conn.cursor()
    cursor.execute("UPDATE pipeline_checkpoints SET attempt_count = 2 WHERE entity_id = ?", (los_id,))
    conn.commit()
    conn.close()
    
    class Args:
        resume = True
        max_modules = 1
        questions_per_los = 8
        ollama_timeout_seconds = 300.0
        output_dir = temp_dir
        dry_run = True
        write = False
        model = "phi:latest"
        run_id = "default"
        
    args = Args()
    module = {
        "learning_module_id": entity_id,
        "learning_objectives": [{"learning_objective_id": los_id, "statement": "describe returns"}]
    }
    
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
        assert success is False
        assert mock_call_q.call_count == 0  # skipped completely


@patch('requests.post')
def test_resume_merges_and_completes_objective(mock_post, pipeline_setup):
    """Verify that when 4 questions are accepted, resume generates 4 replacements, merges them to 8, objective passes, and module processes 1/1."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    los_id = "cfa_2027_l1_quantitative_methods_lm_01_los_01"
    
    # 1. Setup checkpoint with 4 accepted questions
    checkpoint_dir = os.path.join(temp_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_file = os.path.join(checkpoint_dir, f"{los_id}_default_phi:latest.json")
    
    obj_node = {
        "learning_objective_id": los_id,
        "objective_statement": "describe returns",
        "evidence_strength": "strong",
        "generation_status": "success",
        "concepts": [],
        "activities": []
    }
    
    questions = []
    for i in range(4):
        questions.append({
            "question_id": f"q{i}",
            "learning_objective_id": los_id,
            "question_text": f"Q{i} text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        })
        
    pkg = {
        "objective_node": obj_node,
        "questions": questions
    }
    with open(checkpoint_file, "w") as f:
        json.dump(pkg, f, indent=2)
        
    set_checkpoint(checkpoint_db, los_id, "generate_and_validate_objective", "default", "phi:latest", "failed", output_path=checkpoint_file)
    
    class Args:
        resume = True
        max_modules = 1
        questions_per_los = 8
        ollama_timeout_seconds = 300.0
        output_dir = temp_dir
        dry_run = True
        write = False
        model = "phi:latest"
        run_id = "default"
        
    args = Args()
    module = {
        "learning_module_id": entity_id,
        "learning_objectives": [{"learning_objective_id": los_id, "statement": "describe returns"}]
    }
    
    # 2. Mock LLM to return 4 valid replacement questions
    new_questions = []
    for i in range(4, 8):
        new_questions.append({
            "question_id": f"q{i}",
            "question_text": f"Q{i} text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        })
        
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": new_questions}, None)
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
        assert success is True
        
        # Verify call_llm_structured_questions requested exactly 4 questions (needed = 8 - 4)
        assert mock_call_q.call_count == 1
        assert "exactly 4" in mock_call_q.call_args[0][0]
        
    # Verify both checkpoint in DB and checkpoint file are updated
    chk = get_checkpoint(checkpoint_db, los_id, "generate_and_validate_objective", "default", "phi:latest")
    assert chk is not None
    assert chk["status"] == "completed"
    
    with open(checkpoint_file, "r") as f:
        data = json.load(f)
    assert len(data["questions"]) == 8


@patch('requests.post')
def test_dry_run_vs_write_completed_states(mock_post, pipeline_setup):
    """Verify dry-run checkpoint state, writing output, resuming, protection, and skipping."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    los_id = "cfa_2027_l1_quantitative_methods_lm_01_los_01"
    
    # Mock requests.post for generate_learning_module prerequisite
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "response": json.dumps({
            "concepts": [{"concept_id": "c1", "title": "t", "description": "d"}],
            "activities": [],
            "questions": []
        })
    }
    mock_post.return_value = mock_response
    
    # 1. First run: dry run
    class DryRunArgs:
        resume = False
        max_modules = 1
        questions_per_los = 1
        ollama_timeout_seconds = 300.0
        output_dir = temp_dir
        dry_run = True
        write = False
        model = "phi:latest"
        run_id = "test_run"
        
    args_dry = DryRunArgs()
    module = {
        "learning_module_id": entity_id,
        "learning_objectives": [{"learning_objective_id": los_id, "statement": "describe returns"}]
    }
    
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": [{
            "question_id": "q1",
            "question_text": "Q1 text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        }]}, None)
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args_dry)
        assert success is True
        
    # Verify that save_validated_drafts is marked 'validated' and output files are NOT written
    chk = get_checkpoint(checkpoint_db, entity_id, "save_validated_drafts", "test_run", "phi:latest")
    assert chk is not None
    assert chk["status"] == "validated"
    
    out_module = os.path.join(temp_dir, f"{entity_id}_learning_module.json")
    out_questions = os.path.join(temp_dir, f"{entity_id}_questions.json")
    assert not os.path.exists(out_module)
    assert not os.path.exists(out_questions)
    
    # 2. Second run: write run with resume
    class WriteArgs:
        resume = True
        max_modules = 1
        questions_per_los = 1
        ollama_timeout_seconds = 300.0
        output_dir = temp_dir
        dry_run = False
        write = True
        model = "phi:latest"
        run_id = "test_run"
        
    args_write = WriteArgs()
    
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args_write)
        assert success is True
        assert mock_call_q.call_count == 0  # Reused checkpoints, did NOT call Ollama!
        
    # Verify save_validated_drafts is now marked 'completed' and output files exist
    chk = get_checkpoint(checkpoint_db, entity_id, "save_validated_drafts", "test_run", "phi:latest")
    assert chk is not None
    assert chk["status"] == "completed"
    assert os.path.exists(out_module)
    assert os.path.exists(out_questions)
    
    # 3. Third run: repeat write run with resume -> should be skipped
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args_write)
        assert success is True  # returns True immediately
        assert mock_call_q.call_count == 0
        
    # 4. Fourth run: write run with new run_id, trying to overwrite -> should fail protection
    class NewWriteArgs:
        resume = False
        max_modules = 1
        questions_per_los = 1
        ollama_timeout_seconds = 300.0
        output_dir = temp_dir
        dry_run = False
        write = True
        model = "phi:latest"
        run_id = "new_run"
        
    args_new_write = NewWriteArgs()
    
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": [{
            "question_id": "q1",
            "question_text": "Q1 text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        }]}, None)
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args_new_write)
        assert success is False  # Fails due to approved-output protection!


@patch('requests.post')
def test_resume_reuses_legacy_dry_run_completed_checkpoint(mock_post, pipeline_setup):
    """Verify that a legacy dry-run checkpoint (status='completed', output_path=None) is not skipped in a write run and writes output."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    los_id = "cfa_2027_l1_quantitative_methods_lm_01_los_01"
    
    # 1. Setup legacy dry-run completed checkpoint (status='completed', but output_path=None)
    set_checkpoint(checkpoint_db, entity_id, "save_validated_drafts", "legacy_run", "phi:latest", "completed", output_path=None)
    
    # Setup objective checkpoint as completed
    checkpoint_dir = os.path.join(temp_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_file = os.path.join(checkpoint_dir, f"{los_id}_legacy_run_phi:latest.json")
    obj_node = {
        "learning_objective_id": los_id,
        "objective_statement": "describe returns",
        "evidence_strength": "strong",
        "generation_status": "success",
        "concepts": [],
        "activities": []
    }
    pkg = {
        "objective_node": obj_node,
        "questions": [{
            "question_id": "q1",
            "learning_objective_id": los_id,
            "question_text": "Q1 text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        }]
    }
    with open(checkpoint_file, "w") as f:
        json.dump(pkg, f, indent=2)
    set_checkpoint(checkpoint_db, los_id, "generate_and_validate_objective", "legacy_run", "phi:latest", "completed", output_path=checkpoint_file)
    
    class WriteArgs:
        resume = True
        max_modules = 1
        questions_per_los = 1
        ollama_timeout_seconds = 300.0
        output_dir = temp_dir
        dry_run = False
        write = True
        model = "phi:latest"
        run_id = "legacy_run"
        
    args_write = WriteArgs()
    module = {
        "learning_module_id": entity_id,
        "learning_objectives": [{"learning_objective_id": los_id, "statement": "describe returns"}]
    }
    
    out_module = os.path.join(temp_dir, f"{entity_id}_learning_module.json")
    
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args_write)
        assert success is True
        assert mock_call_q.call_count == 0  # Reused checkpoints, did NOT call Ollama!
        
    # Verify save_validated_drafts is now completed with output_path populated
    chk = get_checkpoint(checkpoint_db, entity_id, "save_validated_drafts", "legacy_run", "phi:latest")
    assert chk is not None
    assert chk["status"] == "completed"
    assert chk["output_path"] == out_module
    assert os.path.exists(out_module)


def test_dry_run_to_write_transition_success_and_skip(pipeline_setup):
    """Verify the dry-run to write-resume sequence and overwrite conflict rules:
    1. Dry run validates the module and saves 'validated' checkpoint.
    2. Module output file is not written.
    3. If output files exist (pre-existing), a write run fails safely with 'output_conflict' and does not modify them.
    4. If output files do not exist, a write run succeeds, writes files, and marks completed.
    5. A subsequent write run when written checkpoint and output files exist skips safely.
    """
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    
    module = {
        "learning_module_id": entity_id,
        "title": "Returns of Financial Assets",
        "learning_objectives": [
            {"learning_objective_id": "los_01", "statement": "Describe returns", "evidence_strength": "strong"},
            {"learning_objective_id": "los_02", "statement": "Explain risk premium", "evidence_strength": "strong"}
        ]
    }
    with open(outline_path, "w") as f:
        json.dump({"subjects": [{"subject_id": "sub_1", "topics": [{"topic_id": "top_1", "learning_modules": [module]}]}]}, f)
        
    with open(evidence_map_path, "w") as f:
        f.write(json.dumps({"learning_module_id": entity_id, "learning_objective_id": "los_01", "evidence_strength": "strong"}) + "\n")
        f.write(json.dumps({"learning_module_id": entity_id, "learning_objective_id": "los_02", "evidence_strength": "strong"}) + "\n")
        
    checkpoint_dir = os.path.join(temp_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    for los_id in ["los_01", "los_02"]:
        chk_file = os.path.join(checkpoint_dir, f"{los_id}_test_run_phi:latest.json")
        obj_node = {
            "learning_objective_id": los_id,
            "objective_statement": "statement",
            "evidence_strength": "strong",
            "generation_status": "success",
            "concepts": [],
            "activities": []
        }
        pkg = {
            "objective_node": obj_node,
            "questions": [{
                "question_id": f"{los_id}_q1",
                "learning_objective_id": los_id,
                "question_text": f"Question text for {los_id}",
                "options": ["Opt 1", "Opt 2", "Opt 3"],
                "correct_answer": "1",
                "explanation": "Explanation text"
            }]
        }
        with open(chk_file, "w") as f:
            json.dump(pkg, f, indent=2)
        set_checkpoint(checkpoint_db, los_id, "generate_and_validate_objective", "test_run", "phi:latest", "completed", output_path=chk_file)

    import argparse
    args_dry = argparse.Namespace(
        resume=True,
        max_modules=1,
        questions_per_los=1,
        ollama_timeout_seconds=300.0,
        output_dir=temp_dir,
        dry_run=True,
        write=False,
        model="phi:latest",
        run_id="test_run",
        db_path=db_path,
        outline_path=outline_path,
        evidence_map_path=evidence_map_path
    )
    
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args_dry)
        assert success is True
        assert mock_call_q.call_count == 0
        
    chk = get_checkpoint(checkpoint_db, entity_id, "save_validated_drafts", "test_run", "phi:latest")
    assert chk is not None
    assert chk["status"] == "validated"
    
    out_module = os.path.join(temp_dir, f"{entity_id}_learning_module.json")
    out_questions = os.path.join(temp_dir, f"{entity_id}_questions.json")
    assert not os.path.exists(out_module)
    assert not os.path.exists(out_questions)
    
    args_write = argparse.Namespace(
        resume=True,
        max_modules=1,
        questions_per_los=1,
        ollama_timeout_seconds=300.0,
        output_dir=temp_dir,
        dry_run=False,
        write=True,
        model="phi:latest",
        run_id="test_run",
        db_path=db_path,
        outline_path=outline_path,
        evidence_map_path=evidence_map_path
    )
    
    # Case 2 & 3: pre-existing output files block writing, fail safely with output_conflict, and remain byte-for-byte unchanged
    dummy_content = b"Pre-existing approved output content"
    with open(out_module, "wb") as f:
        f.write(dummy_content)
    with open(out_questions, "wb") as f:
        f.write(dummy_content)
        
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args_write)
        assert success is False
        
    chk = get_checkpoint(checkpoint_db, entity_id, "save_validated_drafts", "test_run", "phi:latest")
    assert chk is not None
    assert chk["status"] == "failed"
    assert chk["failure_category"] == "output_conflict"
    
    with open(out_module, "rb") as f:
        assert f.read() == dummy_content
    with open(out_questions, "rb") as f:
        assert f.read() == dummy_content
        
    os.remove(out_module)
    os.remove(out_questions)
    
    set_checkpoint(checkpoint_db, entity_id, "save_validated_drafts", "test_run", "phi:latest", "validated")
    
    # Case 1: validated checkpoint plus no output files writes successfully
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args_write)
        assert success is True
        
    chk = get_checkpoint(checkpoint_db, entity_id, "save_validated_drafts", "test_run", "phi:latest")
    assert chk is not None
    assert chk["status"] == "completed"
    assert os.path.exists(out_module)
    assert os.path.exists(out_questions)
    
    # Case 4: written checkpoint plus existing recorded files skips safely
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args_write)
        assert success is True
        assert mock_call_q.call_count == 0


def test_final_assembly_failure_produces_safe_failure_result(pipeline_setup):
    """Verify that a final assembly/write failure records a failure and exits main() with a non-zero code."""
    import builtins
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    
    module = {
        "learning_module_id": entity_id,
        "title": "Returns of Financial Assets",
        "learning_objectives": [
            {"learning_objective_id": "los_01", "statement": "Describe returns", "evidence_strength": "strong"}
        ]
    }
    with open(outline_path, "w") as f:
        json.dump({"subjects": [{"subject_id": "sub_1", "topics": [{"topic_id": "top_1", "learning_modules": [module]}]}]}, f)
        
    with open(evidence_map_path, "w") as f:
        f.write(json.dumps({"learning_module_id": entity_id, "learning_objective_id": "los_01", "evidence_strength": "strong"}) + "\n")
        
    checkpoint_dir = os.path.join(temp_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    chk_file = os.path.join(checkpoint_dir, f"los_01_test_run_phi:latest.json")
    pkg = {
        "objective_node": {
            "learning_objective_id": "los_01",
            "objective_statement": "statement",
            "evidence_strength": "strong",
            "generation_status": "success",
            "concepts": [],
            "activities": []
        },
        "questions": [{
            "question_id": "los_01_q1",
            "learning_objective_id": "los_01",
            "question_text": "Question text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        }]
    }
    with open(chk_file, "w") as f:
        json.dump(pkg, f, indent=2)
    set_checkpoint(checkpoint_db, "los_01", "generate_and_validate_objective", "test_run", "phi:latest", "completed", output_path=chk_file)
    
    import argparse
    args_write = argparse.Namespace(
        resume=True,
        max_modules=1,
        questions_per_los=1,
        ollama_timeout_seconds=300.0,
        output_dir=temp_dir,
        dry_run=False,
        write=True,
        model="phi:latest",
        run_id="test_run",
        db_path=db_path,
        outline_path=outline_path,
        evidence_map_path=evidence_map_path
    )

    original_open = builtins.open
    def mock_open(file, *args, **kwargs):
        if "_learning_module.json" in str(file) or "_questions.json" in str(file):
            raise IOError("Simulated write error")
        return original_open(file, *args, **kwargs)

    with patch('builtins.open', mock_open):
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args_write)
        assert success is False

    chk = get_checkpoint(checkpoint_db, entity_id, "save_validated_drafts", "test_run", "phi:latest")
    assert chk is not None
    assert chk["status"] == "failed"
    assert chk["failure_category"] == "save_failed"
    
    test_args = [
        "run_curriculum_pipeline.py",
        "--module-id", entity_id,
        "--output-dir", temp_dir,
        "--outline-path", outline_path,
        "--evidence-map-path", evidence_map_path,
        "--db-path", db_path,
        "--run-id", "test_run",
        "--resume",
        "--write"
    ]
    with patch('sys.argv', test_args):
        with patch('run_curriculum_pipeline.run_pipeline_for_module', return_value=False):
            with pytest.raises(SystemExit) as excinfo:
                from run_curriculum_pipeline import main
                main()
            assert excinfo.value.code == 1


def test_quality_review_validation_defects():
    """Verify that all six quality review defects are rejected by the validator."""
    module_data = {
        "learning_module_id": "lm_01",
        "learning_objectives": [
            {"learning_objective_id": "los_01", "statement": "Describe returns", "evidence_strength": "strong"},
            {"learning_objective_id": "los_02", "statement": "Explain risk premium", "evidence_strength": "strong"}
        ]
    }
    mappings = []

    # Defect 1: Option reverses defined terms (excess return defined using required/expected return)
    q_defect1 = {
        "question_id": "q1",
        "learning_objective_id": "los_01",
        "question_text": "Define terms.",
        "options": [
            "Excess return is the required return minus the risk-free return.",
            "Valid option 2",
            "Valid option 3"
        ],
        "correct_answer": "2",
        "explanation": "Valid explanation."
    }
    res1 = validate_pipeline_artifacts(module_data, {"questions": [q_defect1]}, mappings)
    assert res1["passed"] is False
    assert "invalid_question_structure" in res1["question_diagnostics"]["los_01"]["rejection_reasons"]

    # Defect 2: 5% risk premium treated as 5% required return
    q_defect2 = {
        "question_id": "q2",
        "learning_objective_id": "los_01",
        "question_text": "If risk premium is 5%...",
        "options": ["5%", "10%", "15%"],
        "correct_answer": "1",
        "explanation": "The expected required return is 5% on the investment."
    }
    res2 = validate_pipeline_artifacts(module_data, {"questions": [q_defect2]}, mappings)
    assert res2["passed"] is False
    assert "unsupported_claim" in res2["question_diagnostics"]["los_01"]["rejection_reasons"]

    # Defect 3: Explanation uses a unstated variable input not present in the stem
    q_defect3 = {
        "question_id": "q3",
        "learning_objective_id": "los_01",
        "question_text": "If a stock's required return is 8% and its excess return is 5%, what was the actual return?",
        "options": ["-3%", "13%", "3%"],
        "correct_answer": "2",
        "explanation": "Actual return = excess return + risk-free rate = 5% + 3% = 8%."
    }
    res3 = validate_pipeline_artifacts(module_data, {"questions": [q_defect3]}, mappings)
    assert res3["passed"] is False
    assert "unsupported_claim" in res3["question_diagnostics"]["los_01"]["rejection_reasons"]

    # Defect 4: Explanation contains inconsistent arithmetic
    q_defect4 = {
        "question_id": "q4",
        "learning_objective_id": "los_01",
        "question_text": "If an investment's actual return is 7% and its excess return is -2%, what was the risk-free rate?",
        "options": ["-5%", "5%", "9%"],
        "correct_answer": "3",
        "explanation": "Risk-free rate = actual return - excess return = 7% - 2% = 9%."
    }
    res4 = validate_pipeline_artifacts(module_data, {"questions": [q_defect4]}, mappings)
    assert res4["passed"] is False
    assert "numerical_validation_failed" in res4["question_diagnostics"]["los_01"]["rejection_reasons"]

    # Defect 5: Computed numerical answer is absent from options
    q_defect5 = {
        "question_id": "q5",
        "learning_objective_id": "los_02",
        "question_text": "If required rate of return of 7% and risk-free rate is 3% is given, find risk premium.",
        "options": ["2%", "-4%", "10%"],
        "correct_answer": "1",
        "explanation": "Risk premium = Required Rate of Return - Risk-Free Rate = 7% - 3% = 4%."
    }
    res5 = validate_pipeline_artifacts(module_data, {"questions": [q_defect5]}, mappings)
    assert res5["passed"] is False
    assert "numerical_validation_failed" in res5["question_diagnostics"]["los_02"]["rejection_reasons"]

    # Defect 6: Marked answer does not match the computed answer
    q_defect6 = {
        "question_id": "q6",
        "learning_objective_id": "los_02",
        "question_text": "If required return is 6% and risk-free rate is 3%, find required rate minus risk-free rate.",
        "options": ["-1%", "-3%", "9%"],
        "correct_answer": "2",
        "explanation": "Risk Premium = Required Rate of Return - Risk-Free Rate = 6% - 3% = 3%."
    }
    res6 = validate_pipeline_artifacts(module_data, {"questions": [q_defect6]}, mappings)
    assert res6["passed"] is False
    assert "numerical_validation_failed" in res6["question_diagnostics"]["los_02"]["rejection_reasons"]

    # Defect 7: Mislabeled or incorrect formula
    q_defect7 = {
        "question_id": "q7",
        "learning_objective_id": "los_02",
        "question_text": "Find required return.",
        "options": ["1%", "2%", "3%"],
        "correct_answer": "1",
        "explanation": "Required return = actual return + risk-free rate = 1%."
    }
    res7 = validate_pipeline_artifacts(module_data, {"questions": [q_defect7]}, mappings)
    assert res7["passed"] is False
    assert "unsupported_claim" in res7["question_diagnostics"]["los_02"]["rejection_reasons"]

def test_rejection_reason_count_matches_rejected_questions():
    """Verify that multiple errors for one question only increment rejected by 1 and rejection_reasons by 1."""
    module_data = {
        "learning_module_id": "lm_01",
        "learning_objectives": [{"learning_objective_id": "los_01", "evidence_strength": "strong"}]
    }
    # This question fails two checks for answer_explanation_mismatch
    q = {
        "question_id": "q1",
        "learning_objective_id": "los_01",
        "question_text": "If the excess return is 10%, what is the actual return? 15%",
        "options": ["5%", "10%", "15%"],
        "correct_answer": "1", # Marked as 5%, but text says 15% (trigger 1)
        "explanation": "Actual return = 5% + 10% = 15%. So it is 10%." # Math says 15%, explanation says 10% (trigger 2)
    }
    res = validate_pipeline_artifacts(module_data, {"questions": [q]}, [])
    diag = res["question_diagnostics"]["los_01"]
    assert diag["rejected"] == 1
    assert diag["rejection_reasons"]["answer_explanation_mismatch"] == 1
    assert sum(diag["rejection_reasons"].values()) == diag["rejected"]

def test_empty_question_generation_returns_error():
    """Verify that generate_questions_for_module returns an error if 0 questions are generated when some were requested."""
    module_data = {
        "learning_module_id": "lm_01",
        "learning_objectives": [{"learning_objective_id": "los_01", "objective_statement": "statement", "evidence_strength": "strong"}]
    }
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call:
        mock_call.return_value = ({"questions": []}, None)
        from run_curriculum_pipeline import generate_questions_for_module
        
        _, err = generate_questions_for_module(module_data, [], questions_per_los=3, model="phi:latest", timeout=300.0)
        assert err == "empty_response"

@patch('requests.post')
def test_resume_succeeds_with_overgeneration_and_partial_rejection(mock_post, pipeline_setup):
    """Verify that if LLM generates more than needed, and some fail but enough pass, the objective succeeds."""
    db_path, outline_path, evidence_map_path, checkpoint_db, temp_dir = pipeline_setup
    entity_id = "cfa_2027_l1_quantitative_methods_lm_01"
    los_id = "cfa_2027_l1_quantitative_methods_lm_01_los_01"
    
    # 1. Setup checkpoint with 7 accepted questions
    checkpoint_dir = os.path.join(temp_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_file = os.path.join(checkpoint_dir, f"{los_id}_default_phi:latest.json")
    
    obj_node = {
        "learning_objective_id": los_id,
        "objective_statement": "describe returns",
        "evidence_strength": "strong",
        "generation_status": "success",
        "concepts": [],
        "activities": []
    }
    
    questions = []
    for i in range(7):
        questions.append({
            "question_id": f"q{i}",
            "learning_objective_id": los_id,
            "question_text": f"Q{i} text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        })
        
    pkg = {"objective_node": obj_node, "questions": questions}
    with open(checkpoint_file, "w") as f:
        json.dump(pkg, f, indent=2)
    set_checkpoint(checkpoint_db, los_id, "generate_and_validate_objective", "default", "phi:latest", "failed", output_path=checkpoint_file)
    
    # 2. Mock LLM to return 2 questions (1 valid, 1 invalid) when only 1 is needed
    new_questions = [
        {
            "question_id": "q_valid",
            "question_text": "Q valid text",
            "options": ["Opt 1", "Opt 2", "Opt 3"],
            "correct_answer": "1",
            "explanation": "Explanation text"
        },
        {
            "question_id": "q_invalid",
            "question_text": "Q invalid text",
            "options": ["Opt 1", "Opt 2"], # invalid option count
            "correct_answer": "1",
            "explanation": "Explanation text"
        }
    ]
    
    with patch('run_curriculum_pipeline.call_llm_structured_questions') as mock_call_q:
        mock_call_q.return_value = ({"questions": new_questions}, None)
        
        class Args:
            resume = True
            max_modules = 1
            questions_per_los = 8
            ollama_timeout_seconds = 300.0
            output_dir = temp_dir
            dry_run = True
            write = False
            model = "phi:latest"
            run_id = "default"
            
        args = Args()
        module = {
            "learning_module_id": entity_id,
            "learning_objectives": [{"learning_objective_id": los_id, "statement": "describe returns"}]
        }
        
        from run_curriculum_pipeline import run_pipeline_for_module
        success = run_pipeline_for_module(module, db_path, outline_path, evidence_map_path, checkpoint_db, args)
        
        # Should succeed because 7 (existing) + 1 (new valid) = 8 questions reached!
        assert success is True
        
        # Verify checkpoint file now contains exactly 8 questions (q_invalid discarded)
        with open(checkpoint_file, "r") as f:
            data = json.load(f)
        assert len(data["questions"]) == 8
        assert any(q["question_id"] == "q_valid" for q in data["questions"])
        assert not any(q["question_id"] == "q_invalid" for q in data["questions"])

def test_cloud_model_compatibility_success():
    """Verify that a model name ending with :cloud omits format=json, requires JSON in prompt, and parses a valid JSON object."""
    from run_curriculum_pipeline import call_llm_structured_questions
    
    with patch('requests.post') as mock_post:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": '{"questions": []}'}
        mock_post.return_value = mock_response
        
        parsed, err = call_llm_structured_questions("Give me questions", "gpt-4:cloud", timeout=30.0)
        
        assert err is None
        assert parsed == {"questions": []}
        
        called_args, called_kwargs = mock_post.call_args
        payload = called_kwargs["json"]
        assert "format" not in payload
        assert "Return ONLY a valid JSON object" in payload["prompt"]

def test_cloud_model_compatibility_extra_text_fails():
    """Verify that a cloud model fails with invalid_json if extra conversational text is returned around the JSON object."""
    from run_curriculum_pipeline import call_llm_structured_questions
    
    with patch('requests.post') as mock_post:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": 'Here is your JSON: {"questions": []} Hope it helps!'}
        mock_post.return_value = mock_response
        
        parsed, err = call_llm_structured_questions("Give me questions", "gpt-4:cloud", timeout=30.0)
        
        assert err == "invalid_json"
        assert parsed is None

def test_cloud_model_compatibility_non_dict_fails():
    """Verify that a cloud model fails with invalid_json if the parsed output is not a JSON object (dict) (e.g. list)."""
    from run_curriculum_pipeline import call_llm_structured_questions
    
    with patch('requests.post') as mock_post:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": '[{"question_id": "q1"}]'}
        mock_post.return_value = mock_response
        
        parsed, err = call_llm_structured_questions("Give me questions", "gpt-4:cloud", timeout=30.0)
        
        assert err == "invalid_json"
        assert parsed is None

def test_cloud_model_compatibility_local_model_unchanged():
    """Verify that a local model name (not ending with :cloud) still passes format=json and behaves normally."""
    from run_curriculum_pipeline import call_llm_structured_questions
    
    with patch('requests.post') as mock_post:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": '{"questions": []}'}
        mock_post.return_value = mock_response
        
        parsed, err = call_llm_structured_questions("Give me questions", "phi:latest", timeout=30.0)
        
        assert err is None
        assert parsed == {"questions": []}
        
        called_args, called_kwargs = mock_post.call_args
        payload = called_kwargs["json"]
        assert payload["format"] == "json"
        assert "Return ONLY a valid JSON object" not in payload["prompt"]

def test_cloud_model_compatibility_hyphen_cloud_suffix():
    """Verify that a model name ending with -cloud omits format=json, uses cloud payload, but does NOT strip the -cloud suffix."""
    from run_curriculum_pipeline import call_llm_structured_questions
    
    with patch('requests.post') as mock_post:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": '{"questions": []}'}
        mock_post.return_value = mock_response
        
        parsed, err = call_llm_structured_questions("Give me questions", "qwen3-vl:235b-cloud", timeout=30.0)
        
        assert err is None
        assert parsed == {"questions": []}
        
        called_args, called_kwargs = mock_post.call_args
        payload = called_kwargs["json"]
        assert "format" not in payload
        assert "Return ONLY a valid JSON object" in payload["prompt"]
        assert payload["model"] == "qwen3-vl:235b-cloud"

def test_cloud_model_diagnostics_http_error(capsys):
    """Verify that HTTP status failure prints safe diagnostics to stderr."""
    from run_curriculum_pipeline import call_llm_structured_questions
    
    with patch('requests.post') as mock_post:
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_post.return_value = mock_response
        
        parsed, err = call_llm_structured_questions("Give me questions", "phi:latest", timeout=30.0)
        
        assert err == "ollama_unreachable"
        assert parsed is None
        
        captured = capsys.readouterr()
        assert "Ollama HTTP error: status=500" in captured.err

def test_cloud_model_prompt_requirements():
    """Verify that cloud model prompt includes strict formatting constraints for options and answers."""
    from run_curriculum_pipeline import call_llm_structured_questions
    
    with patch('requests.post') as mock_post:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": '{"questions": []}'}
        mock_post.return_value = mock_response
        
        _, _ = call_llm_structured_questions("test prompt", "qwen:cloud", 10.0)
        
        _, kwargs = mock_post.call_args
        sent_prompt = kwargs["json"]["prompt"]
        
        assert "exactly 3 options" in sent_prompt
        assert "plain text" in sent_prompt
        assert '"correct_answer" must be "1", "2", or "3"' in sent_prompt

def test_cloud_model_json_shape_validation(capsys):
    """Verify that cloud model returns wrong_json_shape and logs keys if 'questions' is missing."""
    from run_curriculum_pipeline import call_llm_structured_questions
    
    with patch('requests.post') as mock_post:
        # Case 1: Valid root key "questions" passes
        mock_response_ok = MagicMock()
        mock_response_ok.status_code = 200
        mock_response_ok.json.return_value = {"response": '{"questions": [{"id": 1}]}'}
        mock_post.return_value = mock_response_ok
        
        parsed, err = call_llm_structured_questions("test", "qwen:cloud", 10.0)
        assert err is None
        assert parsed == {"questions": [{"id": 1}]}
        
        # Verify prompt requirement
        _, kwargs = mock_post.call_args
        assert 'exact root shape: {"questions": [...]}' in kwargs["json"]["prompt"]
        
        # Case 2: Valid JSON but missing "questions" key fails as wrong_json_shape
        mock_response_wrong = MagicMock()
        mock_response_wrong.status_code = 200
        mock_response_wrong.json.return_value = {"response": '{"wrong_key": 1, "another_key": 2}'}
        mock_post.return_value = mock_response_wrong
        
        parsed, err = call_llm_structured_questions("test", "qwen:cloud", 10.0)
        assert err == "wrong_json_shape"
        assert parsed is None
        
        captured = capsys.readouterr()
        assert "Cloud JSON missing 'questions' key. Found keys: ['another_key', 'wrong_key']" in captured.err

def test_cloud_model_diagnostics_exceptions(capsys):
    """Verify that timeout and connection exceptions print safe diagnostics to stderr."""
    from run_curriculum_pipeline import call_llm_structured_questions
    
    with patch('requests.post') as mock_post:
        # 1. Timeout
        mock_post.side_effect = requests.exceptions.Timeout("Timed out")
        parsed, err = call_llm_structured_questions("Give me questions", "phi:latest", timeout=30.0)
        assert err == "timeout"
        captured = capsys.readouterr()
        assert "Ollama timeout error: Timeout" in captured.err
        
        # 2. ConnectionError
        mock_post.side_effect = requests.exceptions.ConnectionError("Connection failed")
        parsed, err = call_llm_structured_questions("Give me questions", "phi:latest", timeout=30.0)
        assert err == "ollama_unreachable"
        captured = capsys.readouterr()
        assert "Ollama connection/other error: ConnectionError" in captured.err
