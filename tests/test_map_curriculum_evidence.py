import os
import json
import pytest
import shutil
import tempfile
import duckdb
import sys

# Setup paths to import from core/content
content_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'core', 'content'))
if content_dir not in sys.path:
    sys.path.insert(0, content_dir)

from map_curriculum_evidence import map_curriculum_evidence, classify_evidence_strength

def get_local_temp_dir():
    local_tmp_base = os.path.abspath(os.path.join(os.path.dirname(__file__), "tmp"))
    os.makedirs(local_tmp_base, exist_ok=True)
    return tempfile.mkdtemp(dir=local_tmp_base)

@pytest.fixture
def test_setup():
    """Sets up a temporary database and temporary outline JSON file for tests."""
    temp_dir = get_local_temp_dir()
    db_path = os.path.join(temp_dir, "test_phi.duckdb")
    outline_path = os.path.join(temp_dir, "test_outline.json")
    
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
    conn.execute("""
        CREATE TABLE chunk_embeddings (
            chunk_id VARCHAR PRIMARY KEY,
            doc_id INTEGER,
            embedding FLOAT[],
            created_at TIMESTAMP
        );
    """)
    
    # 2. Insert mock documents
    # Doc 1: Valid CFA Level I Quant document
    conn.execute("""
        INSERT INTO documents (doc_id, copilot, path, sha256, title, file_type, size_bytes)
        VALUES (1, 'fin', '/cfa/level1/1.02 The Time Value of Money.pdf', 'hash1', 'Time Value of Money', 'pdf', 1000);
    """)
    # Chunks for Doc 1
    conn.execute("""
        INSERT INTO chunks (chunk_id, doc_id, copilot, page, chunk_index, text)
        VALUES ('1:1:0', 1, 'fin', 1, 0, 'This is some text about time value of money calculations.'),
               ('1:1:1', 1, 'fin', 1, 1, 'We can calculate discounting rates here.');
    """)
    
    # Doc 2: Answer key (quarantined)
    conn.execute("""
        INSERT INTO documents (doc_id, copilot, path, sha256, title, file_type, size_bytes)
        VALUES (2, 'fin', '/cfa/level1/1.06 Simulation - Answers.pdf', 'hash2', 'Simulation Answers', 'pdf', 500);
    """)
    conn.execute("""
        INSERT INTO chunks (chunk_id, doc_id, copilot, page, chunk_index, text)
        VALUES ('2:1:0', 2, 'fin', 1, 0, 'The correct option is A and correct answer is negative.');
    """)
    
    # Doc 3: CFA Level II document (excluded)
    conn.execute("""
        INSERT INTO documents (doc_id, copilot, path, sha256, title, file_type, size_bytes)
        VALUES (3, 'fin', '/cfa/level2/L2 reading.pdf', 'hash3', 'Level 2 Quant', 'pdf', 800);
    """)
    conn.execute("""
        INSERT INTO chunks (chunk_id, doc_id, copilot, page, chunk_index, text)
        VALUES ('3:1:0', 3, 'fin', 1, 0, 'This is a level 2 text about discounting rates.');
    """)
    
    # Doc 4: Non-fin copilot (excluded)
    conn.execute("""
        INSERT INTO documents (doc_id, copilot, path, sha256, title, file_type, size_bytes)
        VALUES (4, 'eng', '/eng/probability.pdf', 'hash4', 'Engineering Probability', 'pdf', 1500);
    """)
    conn.execute("""
        INSERT INTO chunks (chunk_id, doc_id, copilot, page, chunk_index, text)
        VALUES ('4:1:0', 4, 'eng', 1, 0, 'Probability and calculations in engineering.');
    """)
    
    # Doc 5: Valid Formula sheet
    conn.execute("""
        INSERT INTO documents (doc_id, copilot, path, sha256, title, file_type, size_bytes)
        VALUES (5, 'fin', '/cfa/level1/simplesheet.pdf', 'hash5', 'Formula sheet', 'pdf', 400);
    """)
    conn.execute("""
        INSERT INTO chunks (chunk_id, doc_id, copilot, page, chunk_index, text)
        VALUES ('5:1:0', 5, 'fin', 1, 0, 'formula list of discounting rates.');
    """)
    
    conn.close()
    
    # 3. Create mock outline JSON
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
                  "learning_module_id": "lm_01",
                  "title": "Time Value of Money",
                  "learning_objectives": [
                    {
                      "learning_objective_id": "los_01",
                      "statement": "describe and compare returns"
                    },
                    {
                      "learning_objective_id": "los_02",
                      "statement": "calculate discounting rates"
                    },
                    {
                      "learning_objective_id": "los_03",
                      "statement": "explain inflation risk"
                    }
                  ]
                }
              ]
            }
          ]
        },
        {
          "subject_id": "cfa_2027_l1_subject_02_economics",
          "title": "Economics",
          "topics": []
        }
      ]
    }
    
    with open(outline_path, "w", encoding="utf-8") as f:
        json.dump(outline_data, f)
        
    yield db_path, outline_path, temp_dir
    
    try:
        shutil.rmtree(temp_dir)
    except OSError:
        pass

def test_quant_subject_selection(test_setup):
    """Verify subject selection filters correctly and raises error on invalid subjects."""
    db_path, outline_path, temp_dir = test_setup
    
    # Valid subject (Quantitative Methods) should succeed
    summary = map_curriculum_evidence(
        db_path=db_path,
        outline_path=outline_path,
        subject_id_arg="Quantitative Methods",
        los_limit=1,
        top_k=5,
        dry_run=True,
        output_dir=temp_dir
    )
    assert summary["los_inspected"] == 1
    
    # Valid subject by ID should succeed
    summary = map_curriculum_evidence(
        db_path=db_path,
        outline_path=outline_path,
        subject_id_arg="cfa_2027_l1_subject_01_quantitative_methods",
        los_limit=1,
        top_k=5,
        dry_run=True,
        output_dir=temp_dir
    )
    assert summary["los_inspected"] == 1
    
    # Non-existent subject should raise ValueError
    with pytest.raises(ValueError):
        map_curriculum_evidence(
            db_path=db_path,
            outline_path=outline_path,
            subject_id_arg="Invalid Subject",
            los_limit=1,
            top_k=5,
            dry_run=True,
            output_dir=temp_dir
        )

def test_los_limit_enforcement(test_setup):
    """Verify that --los-limit correctly restricts the number of learning outcomes processed."""
    db_path, outline_path, temp_dir = test_setup
    
    # Limit to 2
    summary = map_curriculum_evidence(
        db_path=db_path,
        outline_path=outline_path,
        subject_id_arg="Quantitative Methods",
        los_limit=2,
        top_k=5,
        dry_run=True,
        output_dir=temp_dir
    )
    assert summary["los_inspected"] == 2
    
    # Limit to 10 (which is more than the 3 mock objectives, so it should process all 3)
    summary = map_curriculum_evidence(
        db_path=db_path,
        outline_path=outline_path,
        subject_id_arg="Quantitative Methods",
        los_limit=10,
        top_k=5,
        dry_run=True,
        output_dir=temp_dir
    )
    assert summary["los_inspected"] == 3

def test_answer_key_exclusion(test_setup):
    """Verify that chunks from documents classified as answer keys are excluded."""
    db_path, outline_path, temp_dir = test_setup
    
    # Output dir where files will be written
    out_dir = os.path.join(temp_dir, "out")
    
    # Query matching 'correct answer' should NOT fetch chunk 2:1:0 (which contains 'correct answer')
    # because Doc 2 contains 'Answers' in path and title.
    map_curriculum_evidence(
        db_path=db_path,
        outline_path=outline_path,
        subject_id_arg="Quantitative Methods",
        los_limit=3,
        top_k=5,
        dry_run=False,
        output_dir=out_dir
    )
    
    # Read the output records
    map_file = os.path.join(out_dir, "cfa_2027_l1_quant_evidence_map.jsonl")
    with open(map_file, "r") as f:
        for line in f:
            rec = json.loads(line)
            # Verify no chunk from doc 2 was mapped
            assert 2 not in rec["evidence_document_ids"]

def test_level_1_restriction(test_setup):
    """Verify that chunks from documents not classified as Level I (e.g. Level II/III) are excluded."""
    db_path, outline_path, temp_dir = test_setup
    out_dir = os.path.join(temp_dir, "out")
    
    map_curriculum_evidence(
        db_path=db_path,
        outline_path=outline_path,
        subject_id_arg="Quantitative Methods",
        los_limit=3,
        top_k=5,
        dry_run=False,
        output_dir=out_dir
    )
    
    map_file = os.path.join(out_dir, "cfa_2027_l1_quant_evidence_map.jsonl")
    with open(map_file, "r") as f:
        for line in f:
            rec = json.loads(line)
            # Doc 3 is Level II, so it must not be in mapped doc IDs
            assert 3 not in rec["evidence_document_ids"]

def test_no_raw_text_in_output(test_setup):
    """Verify that output files do not contain raw chunk text or paths."""
    db_path, outline_path, temp_dir = test_setup
    out_dir = os.path.join(temp_dir, "out")
    
    map_curriculum_evidence(
        db_path=db_path,
        outline_path=outline_path,
        subject_id_arg="Quantitative Methods",
        los_limit=3,
        top_k=5,
        dry_run=False,
        output_dir=out_dir
    )
    
    map_file = os.path.join(out_dir, "cfa_2027_l1_quant_evidence_map.jsonl")
    with open(map_file, "r") as f:
        for line in f:
            rec = json.loads(line)
            # Ensure only the required fields are exported
            keys = set(rec.keys())
            expected_keys = {
                "curriculum_version_id",
                "level_id",
                "subject_id",
                "learning_module_id",
                "learning_objective_id",
                "evidence_chunk_ids",
                "evidence_document_ids",
                "retrieval_scores",
                "evidence_strength",
                "validation_status",
                "mapping_warnings"
            }
            assert keys == expected_keys
            
            # Check values are correct types and contain no text snippet
            assert isinstance(rec["evidence_chunk_ids"], list)
            assert isinstance(rec["evidence_document_ids"], list)

def test_deterministic_evidence_strength_classification():
    """Verify deterministic evidence-strength classification rules."""
    # Strong: Multiple chunks with high scores from curriculum/formula sheets
    chunks_strong = [
        {"score": 0.8, "doc_id": 1, "source_type": "curriculum", "retrieval_type": "vector"},
        {"score": 0.7, "doc_id": 5, "source_type": "formula_sheet", "retrieval_type": "vector"}
    ]
    assert classify_evidence_strength(chunks_strong) == "strong"
    
    # Moderate: Multiple chunks with medium scores
    chunks_moderate = [
        {"score": 0.55, "doc_id": 1, "source_type": "curriculum", "retrieval_type": "vector"},
        {"score": 0.52, "doc_id": 5, "source_type": "formula_sheet", "retrieval_type": "vector"}
    ]
    assert classify_evidence_strength(chunks_moderate) == "moderate"
    
    # Weak: Single chunk with medium score
    chunks_weak = [
        {"score": 0.55, "doc_id": 1, "source_type": "curriculum", "retrieval_type": "vector"}
    ]
    assert classify_evidence_strength(chunks_weak) == "weak"
    
    # Unsupported: All chunks with low scores
    chunks_unsupported = [
        {"score": 0.3, "doc_id": 1, "source_type": "curriculum", "retrieval_type": "vector"}
    ]
    assert classify_evidence_strength(chunks_unsupported) == "unsupported"
    
    # Single low quality doc should never be strong
    chunks_low_quality = [
        {"score": 0.8, "doc_id": 10, "source_type": "unknown", "retrieval_type": "vector"},
        {"score": 0.75, "doc_id": 10, "source_type": "unknown", "retrieval_type": "vector"}
    ]
    assert classify_evidence_strength(chunks_low_quality) != "strong"

def test_unsupported_los_behavior(test_setup):
    """Verify that unmatched LOS has unsupported evidence strength and appropriate warning."""
    db_path, outline_path, temp_dir = test_setup
    out_dir = os.path.join(temp_dir, "out")
    
    # Objective 3: 'explain inflation risk' - does not match any words in mock database chunks
    map_curriculum_evidence(
        db_path=db_path,
        outline_path=outline_path,
        subject_id_arg="Quantitative Methods",
        los_limit=3,
        top_k=5,
        dry_run=False,
        output_dir=out_dir
    )
    
    map_file = os.path.join(out_dir, "cfa_2027_l1_quant_evidence_map.jsonl")
    records = []
    with open(map_file, "r") as f:
        for line in f:
            records.append(json.loads(line))
            
    # Find record for los_03
    rec_los3 = [r for r in records if r["learning_objective_id"] == "los_03"][0]
    assert rec_los3["evidence_strength"] == "unsupported"
    assert "no_chunks_found" in rec_los3["mapping_warnings"]

def test_stable_output_ordering(test_setup):
    """Verify output records are sorted consistently by learning_module_id and learning_objective_id."""
    db_path, outline_path, temp_dir = test_setup
    out_dir = os.path.join(temp_dir, "out")
    
    map_curriculum_evidence(
        db_path=db_path,
        outline_path=outline_path,
        subject_id_arg="Quantitative Methods",
        los_limit=3,
        top_k=5,
        dry_run=False,
        output_dir=out_dir
    )
    
    map_file = os.path.join(out_dir, "cfa_2027_l1_quant_evidence_map.jsonl")
    records = []
    with open(map_file, "r") as f:
        for line in f:
            records.append(json.loads(line))
            
    # Check ordering is stable: los_01, los_02, los_03
    objective_ids = [r["learning_objective_id"] for r in records]
    assert objective_ids == ["los_01", "los_02", "los_03"]

def test_dry_run_creates_no_files(test_setup):
    """Verify that running with dry-run creates no files on disk."""
    db_path, outline_path, temp_dir = test_setup
    out_dir = os.path.join(temp_dir, "out_dry")
    
    map_curriculum_evidence(
        db_path=db_path,
        outline_path=outline_path,
        subject_id_arg="Quantitative Methods",
        los_limit=3,
        top_k=5,
        dry_run=True,
        output_dir=out_dir
    )
    
    assert not os.path.exists(out_dir)
