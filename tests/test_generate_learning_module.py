import os
import json
import pytest
import shutil
import tempfile
import duckdb
import sys
from unittest.mock import patch, MagicMock
import requests

# Setup paths to import from core/content
content_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'core', 'content'))
if content_dir not in sys.path:
    sys.path.insert(0, content_dir)

from generate_learning_module import (
    generate_learning_module,
    validate_numerical_assertions,
    check_verbatim_copy
)

def get_local_temp_dir():
    local_tmp_base = os.path.abspath(os.path.join(os.path.dirname(__file__), "tmp"))
    os.makedirs(local_tmp_base, exist_ok=True)
    return tempfile.mkdtemp(dir=local_tmp_base)

@pytest.fixture(autouse=True)
def mock_requests_get():
    """Autouse fixture to mock requests.get globally to prevent sandboxed network blocks during dry-run diagnostics."""
    with patch('requests.get') as mock_get:
        mock_get.return_value.status_code = 200
        yield mock_get

@pytest.fixture
def generator_setup():
    """Sets up temporary database, outline file, and evidence map file for testing the generator."""
    temp_dir = get_local_temp_dir()
    db_path = os.path.join(temp_dir, "test_phi.duckdb")
    outline_path = os.path.join(temp_dir, "test_outline.json")
    evidence_map_path = os.path.join(temp_dir, "test_evidence_map.jsonl")
    
    # 1. Initialize DuckDB schema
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
    
    # Insert mock document
    conn.execute("""
        INSERT INTO documents (doc_id, copilot, path, sha256, title, file_type, size_bytes)
        VALUES (1, 'fin', '/cfa/level1/reading1.pdf', 'hash1', 'Quant Returns', 'pdf', 1000);
    """)
    conn.execute("""
        INSERT INTO chunks (chunk_id, doc_id, copilot, page, chunk_index, text)
        VALUES ('1:1:0', 1, 'fin', 1, 0, 'This is a source passage about returns measurement.');
    """)
    
    conn.close()
    
    # 2. Mock Outline with 3 official objectives for LM01
    outline_data = {
      "curriculum_version": {
        "curriculum_version_id": "cfa_level_1_2027"
      },
      "level": {
        "level_id": "cfa_level_1"
      },
      "subjects": [
        {
          "subject_id": "cfa_2027_l1_subject_01_quantitative_methods",
          "title": "Quantitative Methods",
          "topics": [
            {
              "topic_id": "quant_topic",
              "learning_modules": [
                {
                  "learning_module_id": "cfa_2027_l1_quantitative_methods_lm_01_returns_of_financial_assets_and_instruments",
                  "title": "Returns of Financial Assets and Instruments",
                  "learning_objectives": [
                    {
                      "learning_objective_id": "cfa_2027_l1_quantitative_methods_lm_01_los_01",
                      "statement": "describe, compare, and interpret returns"
                    },
                    {
                      "learning_objective_id": "cfa_2027_l1_quantitative_methods_lm_01_los_02",
                      "statement": "describe, compare, and interpret required rates of return..."
                    },
                    {
                      "learning_objective_id": "cfa_2027_l1_quantitative_methods_lm_01_los_03",
                      "statement": "unsupported objective statement"
                    }
                  ]
                }
              ]
            }
          ]
        }
      ]
    }
    
    with open(outline_path, "w", encoding="utf-8") as f:
        json.dump(outline_data, f)
        
    # 3. Mock Evidence Map (los_01 and los_02 have strong evidence, los_03 is left unsupported/missing)
    evidence_records = [
        {
            "curriculum_version_id": "cfa_level_1_2027",
            "level_id": "cfa_level_1",
            "subject_id": "cfa_2027_l1_subject_01_quantitative_methods",
            "learning_module_id": "cfa_2027_l1_quantitative_methods_lm_01_returns_of_financial_assets_and_instruments",
            "learning_objective_id": "cfa_2027_l1_quantitative_methods_lm_01_los_01",
            "evidence_chunk_ids": ["1:1:0"],
            "evidence_document_ids": [1],
            "retrieval_scores": [0.85],
            "evidence_strength": "strong",
            "validation_status": "unverified",
            "mapping_warnings": []
        },
        {
            "curriculum_version_id": "cfa_level_1_2027",
            "level_id": "cfa_level_1",
            "subject_id": "cfa_2027_l1_subject_01_quantitative_methods",
            "learning_module_id": "cfa_2027_l1_quantitative_methods_lm_01_returns_of_financial_assets_and_instruments",
            "learning_objective_id": "cfa_2027_l1_quantitative_methods_lm_01_los_02",
            "evidence_chunk_ids": ["1:1:0"],
            "evidence_document_ids": [1],
            "retrieval_scores": [0.90],
            "evidence_strength": "strong",
            "validation_status": "unverified",
            "mapping_warnings": []
        }
    ]
    
    with open(evidence_map_path, "w", encoding="utf-8") as f:
        for rec in evidence_records:
            f.write(json.dumps(rec) + "\n")
            
    yield db_path, outline_path, evidence_map_path, temp_dir
    
    try:
        shutil.rmtree(temp_dir)
    except OSError:
        pass

@patch('requests.post')
def test_total_failure_produces_no_module_recap(mock_post, generator_setup):
    """Verify that total generation failure produces no module recap or learner-facing activities."""
    db_path, outline_path, evidence_map_path, temp_dir = generator_setup
    
    mock_post.side_effect = requests.exceptions.ConnectionError("Ollama offline")
    
    data = generate_learning_module(
        db_path=db_path,
        outline_path=outline_path,
        evidence_map_path=evidence_map_path,
        module_id_arg="cfa_2027_l1_quantitative_methods_lm_01",
        dry_run=True,
        output_dir=temp_dir
    )
    
    # Module-level activities must be empty when everything fails
    assert data["activities"] == []
    assert data["validation_summary"]["examples_validated"] == 0

@patch('requests.post')
def test_partial_failure_recap_derivation(mock_post, generator_setup):
    """Verify that partial failure produces recap derived only from successful objectives and correct validated counts."""
    db_path, outline_path, evidence_map_path, temp_dir = generator_setup
    
    # Mock requests to succeed only for los_01
    def mock_post_impl(*args, **kwargs):
        json_data = kwargs.get("json", {})
        prompt = json_data.get("prompt", "")
        response = MagicMock()
        response.status_code = 200
        if "describe, compare, and interpret returns" in prompt:
            response.json.return_value = {
                "response": json.dumps({
                    "concepts": [{"concept_id": "concept_returns", "title": "Returns Title", "description": "Returns Desc"}],
                    "activities": [{"activity_type": "concept_explanation", "title": "Returns Expl", "content": "3 + 5 = 8"}]
                })
            }
        else:
            raise requests.exceptions.ConnectionError("Ollama offline")
        return response
        
    mock_post.side_effect = mock_post_impl
    
    data = generate_learning_module(
        db_path=db_path,
        outline_path=outline_path,
        evidence_map_path=evidence_map_path,
        module_id_arg="cfa_2027_l1_quantitative_methods_lm_01",
        dry_run=True,
        output_dir=temp_dir
    )
    
    # Verify objectives status
    obj_los1 = [o for o in data["learning_objectives"] if o["learning_objective_id"] == "cfa_2027_l1_quantitative_methods_lm_01_los_01"][0]
    obj_los2 = [o for o in data["learning_objectives"] if o["learning_objective_id"] == "cfa_2027_l1_quantitative_methods_lm_01_los_02"][0]
    
    assert obj_los1["generation_status"] == "success"
    assert obj_los2["generation_status"] == "generation_failed"
    
    # Recap must only mention los_01 content
    assert len(data["activities"]) == 1
    recap = data["activities"][0]
    assert "holding period return (HPR) measurement and comparison" in recap["content"]
    assert "required rate of return" not in recap["content"]
    
    # Only 1 activity was successfully generated and validated
    assert data["validation_summary"]["examples_validated"] == 1

@patch('requests.post')
def test_safe_failure_categories_recorded(mock_post, generator_setup):
    """Verify that different generation errors map to safe machine-readable categories and do not leak internal details."""
    db_path, outline_path, evidence_map_path, temp_dir = generator_setup
    
    # 1. Connection error -> ollama_unreachable
    mock_post.side_effect = requests.exceptions.ConnectionError("Connection Refused")
    data = generate_learning_module(db_path, outline_path, evidence_map_path, "cfa_2027_l1_quantitative_methods_lm_01", True, temp_dir)
    los1 = [o for o in data["learning_objectives"] if o["learning_objective_id"] == "cfa_2027_l1_quantitative_methods_lm_01_los_01"][0]
    assert "ollama_unreachable" in los1["warnings"]
    assert los1["concepts"] == []
    assert los1["activities"] == []
    
    for obj in data["learning_objectives"]:
        assert not any("Connection Refused" in str(c) for c in obj["concepts"])
        assert not any("Connection Refused" in str(a) for a in obj["activities"])
    assert not any("Connection Refused" in str(a) for a in data["activities"])
    
    # 2. Timeout -> timeout
    mock_post.side_effect = requests.exceptions.Timeout("Timeout occurred")
    data = generate_learning_module(db_path, outline_path, evidence_map_path, "cfa_2027_l1_quantitative_methods_lm_01", True, temp_dir)
    los1 = [o for o in data["learning_objectives"] if o["learning_objective_id"] == "cfa_2027_l1_quantitative_methods_lm_01_los_01"][0]
    assert "timeout" in los1["warnings"]
    
    for obj in data["learning_objectives"]:
        assert not any("Timeout occurred" in str(c) for c in obj["concepts"])
        assert not any("Timeout occurred" in str(a) for a in obj["activities"])
    assert not any("Timeout occurred" in str(a) for a in data["activities"])
    
    # 3. HTTP 404 -> model_not_found
    mock_response = MagicMock()
    mock_response.status_code = 404
    mock_post.side_effect = None
    mock_post.return_value = mock_response
    data = generate_learning_module(db_path, outline_path, evidence_map_path, "cfa_2027_l1_quantitative_methods_lm_01", True, temp_dir)
    los1 = [o for o in data["learning_objectives"] if o["learning_objective_id"] == "cfa_2027_l1_quantitative_methods_lm_01_los_01"][0]
    assert "model_not_found" in los1["warnings"]
    
    # 4. Invalid JSON -> invalid_json
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"response": "invalid text, not json"}
    mock_post.return_value = mock_response
    data = generate_learning_module(db_path, outline_path, evidence_map_path, "cfa_2027_l1_quantitative_methods_lm_01", True, temp_dir)
    los1 = [o for o in data["learning_objectives"] if o["learning_objective_id"] == "cfa_2027_l1_quantitative_methods_lm_01_los_01"][0]
    assert "invalid_json" in los1["warnings"]
    
    # 5. Schema violation -> schema_validation_failed
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"response": json.dumps({"wrong_key": []})}
    mock_post.return_value = mock_response
    data = generate_learning_module(db_path, outline_path, evidence_map_path, "cfa_2027_l1_quantitative_methods_lm_01", True, temp_dir)
    los1 = [o for o in data["learning_objectives"] if o["learning_objective_id"] == "cfa_2027_l1_quantitative_methods_lm_01_los_01"][0]
    assert "schema_validation_failed" in los1["warnings"]

@patch('requests.post')
def test_failed_validation_prevents_writing(mock_post, generator_setup):
    """Verify that failed validation (e.g. Ollama offline) prevents writing in write mode."""
    db_path, outline_path, evidence_map_path, temp_dir = generator_setup
    out_dir = os.path.join(temp_dir, "out_failed_validation")
    
    # Ollama offline
    mock_post.side_effect = requests.exceptions.ConnectionError("Ollama offline")
    
    with pytest.raises(ValueError, match="failed validation"):
        generate_learning_module(
            db_path=db_path,
            outline_path=outline_path,
            evidence_map_path=evidence_map_path,
            module_id_arg="cfa_2027_l1_quantitative_methods_lm_01",
            dry_run=False,
            output_dir=out_dir
        )
        
    assert not os.path.exists(out_dir)

def test_numerical_examples_pass_validation():
    """Verify numerical validator evaluates assertions correctly and returns logs/errors."""
    # Valid math
    valid_text = "Holding return is calculated as: (110 - 100 + 5) / 100 = 0.15 or 15%."
    errors = validate_numerical_assertions(valid_text)
    assert len(errors) == 0
    
    # Invalid math
    invalid_text = "Required return is: 3 + 5 = 10%."
    errors = validate_numerical_assertions(invalid_text)
    assert len(errors) == 1
    assert "validation failure" in errors[0].lower()

def test_no_raw_text_copied_verbatim():
    """Verify that verbatim checker flags passages that are duplicated from sources."""
    source_chunks = ["This is a source passage about returns measurement."]
    gen_verbatim = "Here is a fact: This is a source passage about returns."
    warnings = check_verbatim_copy(source_chunks, gen_verbatim, n=5)
    assert len(warnings) > 0

@patch('requests.post')
def test_objective_math_validation_failure(mock_post, generator_setup):
    """Verify that when an objective's generation succeeds but fails math validation, the content is cleared and it fails closed."""
    db_path, outline_path, evidence_map_path, temp_dir = generator_setup
    
    # Mock Ollama to return invalid math assertion (3 + 5 = 10%)
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "response": json.dumps({
            "concepts": [{"concept_id": "concept_returns", "title": "Returns Title", "description": "Returns Desc"}],
            "activities": [{"activity_type": "concept_explanation", "title": "Returns Expl", "content": "The required return is: 3 + 5 = 10%."}]
        })
    }
    mock_post.return_value = mock_response
    
    data = generate_learning_module(
        db_path=db_path,
        outline_path=outline_path,
        evidence_map_path=evidence_map_path,
        module_id_arg="cfa_2027_l1_quantitative_methods_lm_01",
        dry_run=True,
        output_dir=temp_dir
    )
    
    # Verify objective node fail-closed behavior
    for obj in data["learning_objectives"]:
        if obj["evidence_strength"] in {"strong", "moderate"}:
            assert obj["generation_status"] == "generation_failed"
            assert obj["concepts"] == []
            assert obj["activities"] == []
            assert "math_validation_failed" in obj["warnings"]
            
    # Module-level activities must be empty
    assert data["activities"] == []
    
    # Examples validated must be 0
    assert data["validation_summary"]["examples_validated"] == 0
    assert len(data["validation_summary"]["math_validation_errors"]) > 0
    assert data["validation_summary"]["passed_validation"] is False

@patch('requests.post')
def test_default_timeout_is_180_seconds(mock_post, generator_setup):
    """Verify that calling generate_learning_module without passing ollama_timeout uses 180.0 as the default."""
    db_path, outline_path, evidence_map_path, temp_dir = generator_setup
    mock_post.return_value.status_code = 200
    mock_post.return_value.json.return_value = {"response": json.dumps({"concepts": [], "activities": []})}
    
    generate_learning_module(db_path, outline_path, evidence_map_path, "cfa_2027_l1_quantitative_methods_lm_01", True, temp_dir)
    assert mock_post.call_count > 0
    for call in mock_post.call_args_list:
        assert call.kwargs.get("timeout") == 180.0

@patch('requests.post')
def test_explicit_timeout_overrides_default(mock_post, generator_setup):
    """Verify that calling generate_learning_module with an explicit timeout passes it to requests."""
    db_path, outline_path, evidence_map_path, temp_dir = generator_setup
    mock_post.return_value.status_code = 200
    mock_post.return_value.json.return_value = {"response": json.dumps({"concepts": [], "activities": []})}
    
    generate_learning_module(db_path, outline_path, evidence_map_path, "cfa_2027_l1_quantitative_methods_lm_01", True, temp_dir, ollama_timeout=45.0)
    assert mock_post.call_count > 0
    for call in mock_post.call_args_list:
        assert call.kwargs.get("timeout") == 45.0

@patch('requests.post')
def test_timeout_fails_closed(mock_post, generator_setup):
    """Verify that requests timeout triggers the fail-closed path."""
    db_path, outline_path, evidence_map_path, temp_dir = generator_setup
    mock_post.side_effect = requests.exceptions.Timeout("Ollama request timed out")
    
    data = generate_learning_module(db_path, outline_path, evidence_map_path, "cfa_2027_l1_quantitative_methods_lm_01", True, temp_dir)
    
    assert data["activities"] == []
    assert data["validation_summary"]["examples_validated"] == 0
    for obj in data["learning_objectives"]:
        if obj["evidence_strength"] in {"strong", "moderate"}:
            assert obj["generation_status"] == "generation_failed"
            assert "timeout" in obj["warnings"]
            assert obj["concepts"] == []
            assert obj["activities"] == []
            
    out_dir = os.path.join(temp_dir, "out_timeout_fail")
    with pytest.raises(ValueError, match="failed validation"):
        generate_learning_module(db_path, outline_path, evidence_map_path, "cfa_2027_l1_quantitative_methods_lm_01", False, out_dir)
    assert not os.path.exists(out_dir)
