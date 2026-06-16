import os
import tempfile
import json
import pytest
import duckdb
import sys
import shutil

# Add core/content to sys.path to resolve compile_metadata_export imports
content_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'core', 'content'))
if content_dir not in sys.path:
    sys.path.insert(0, content_dir)

from compile_metadata_export import compile_exporter, classify_record, compute_slug

def get_local_temp_dir():
    """Helper to get a temp directory within the workspace to respect sandbox constraints."""
    local_tmp_base = os.path.abspath(os.path.join(os.path.dirname(__file__), "tmp"))
    os.makedirs(local_tmp_base, exist_ok=True)
    return tempfile.mkdtemp(dir=local_tmp_base)

@pytest.fixture
def temp_db():
    """Fixture to create a temporary DuckDB database with mock data."""
    temp_dir = get_local_temp_dir()
    db_path = os.path.join(temp_dir, "test_phi.duckdb")
    
    # Connect and initialize schema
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
    
    # Insert mock document 1: Standard curriculum document for level 1 TVM
    conn.execute("""
        INSERT INTO documents (doc_id, copilot, path, sha256, title, file_type, size_bytes)
        VALUES (1, 'fin', '/cfa/level1/1.02 The Time Value of Money.pdf', 'hash1234567890abcdef', 'Time Value of Money', 'pdf', 1000);
    """)
    # Insert chunks for doc 1
    conn.execute("""
        INSERT INTO chunks (chunk_id, doc_id, copilot, page, chunk_index, text)
        VALUES ('1:1:0', 1, 'fin', 1, 0, 'This is some text about time value of money.'),
               ('1:1:1', 1, 'fin', 1, 1, 'Another sentence about discounting rates.');
    """)
    
    # Insert mock document 2: Answer key (quarantined)
    conn.execute("""
        INSERT INTO documents (doc_id, copilot, path, sha256, title, file_type, size_bytes)
        VALUES (2, 'fin', '/cfa/level1/1.06 Simulation Methods - Answers.pdf', 'hash987654321', 'Simulation Answers', 'pdf', 500);
    """)
    conn.execute("""
        INSERT INTO chunks (chunk_id, doc_id, copilot, page, chunk_index, text)
        VALUES ('2:1:0', 2, 'fin', 1, 0, 'The correct option is C because NPV is positive.');
    """)
    
    # Insert mock document 3: Formula sheet
    conn.execute("""
        INSERT INTO documents (doc_id, copilot, path, sha256, title, file_type, size_bytes)
        VALUES (3, 'fin', '/cfa/level2/L2 simplesheet.pdf', 'hashformulakey', 'Formula Reference Sheet', 'pdf', 400);
    """)
    conn.execute("""
        INSERT INTO chunks (chunk_id, doc_id, copilot, page, chunk_index, text)
        VALUES ('3:1:0', 3, 'fin', 1, 0, 'WACC = (E/V)*Re + (D/V)*Rd*(1-Tc)');
    """)
    
    # Insert mock document 4: Duplicate file hash of doc 1
    conn.execute("""
        INSERT INTO documents (doc_id, copilot, path, sha256, title, file_type, size_bytes)
        VALUES (4, 'fin', '/cfa/level1/copies/1.02 Copy of TVM.pdf', 'hash1234567890abcdef', 'Copy of TVM', 'pdf', 1000);
    """)
    conn.execute("""
        INSERT INTO chunks (chunk_id, doc_id, copilot, page, chunk_index, text)
        VALUES ('4:1:0', 4, 'fin', 1, 0, 'Duplicate text segment.');
    """)
    
    conn.close()
    yield db_path
    
    # Cleanup files
    try:
        shutil.rmtree(temp_dir)
    except OSError:
        pass

def test_deterministic_stable_ids(temp_db):
    """Verify that source_document_id and source_chunk_id are deterministic and properly prefixed."""
    out_dir = get_local_temp_dir()
    try:
        summary = compile_exporter(temp_db, out_dir, dry_run=False)
        
        manifest_path = os.path.join(out_dir, "cfa_curriculum_evidence_manifest.jsonl")
        records = []
        with open(manifest_path, "r") as f:
            for line in f:
                records.append(json.loads(line))
                
        # Check document ID stability
        expected_doc_id = "doc_hash1234_1_02_the_time_value_of_money"
        rec_doc1 = [r for r in records if r["source_document_id"] == expected_doc_id]
        assert len(rec_doc1) == 2
        
        # Check chunk ID format
        chunk_ids = [r["source_chunk_id"] for r in rec_doc1]
        assert "chunk_quant_hash1234_p1_i0" in chunk_ids
        assert "chunk_quant_hash1234_p1_i1" in chunk_ids
    finally:
        shutil.rmtree(out_dir)

def test_missing_metadata_unresolved(temp_db):
    """Verify that records with unrecognized keywords set unresolved tags."""
    res = classify_record("/some/unrelated/textbook.pdf", "Generic Textbook")
    assert res["level_id"] == "level_unresolved"
    assert res["subject_id"] == "subject_unresolved"
    assert res["topic_id"] == "topic_unresolved"
    assert "learning_objective_unresolved" in res["learning_objective_ids"]
    assert "concept_unresolved" in res["concept_ids"]
    assert res["curriculum_version"] == "curriculum_version_unknown"

def test_answer_keys_quarantined(temp_db):
    """Verify that answer keys receive 'answer_key' type, are quarantined, and warn."""
    out_dir = get_local_temp_dir()
    try:
        compile_exporter(temp_db, out_dir, dry_run=False)
        
        manifest_path = os.path.join(out_dir, "cfa_curriculum_evidence_manifest.jsonl")
        records = []
        with open(manifest_path, "r") as f:
            for line in f:
                records.append(json.loads(line))
                
        rec_ans = [r for r in records if "answers" in r["source_document_id"]][0]
        assert rec_ans["source_type"] == "answer_key"
        assert rec_ans["validation_status"] == "quarantined"
        assert "quarantined_answer_key" in rec_ans["classification_warnings"]
    finally:
        shutil.rmtree(out_dir)

def test_formula_sheets_verified(temp_db):
    """Verify that formula sheets receive correct type and verified status."""
    out_dir = get_local_temp_dir()
    try:
        compile_exporter(temp_db, out_dir, dry_run=False)
        
        manifest_path = os.path.join(out_dir, "cfa_curriculum_evidence_manifest.jsonl")
        records = []
        with open(manifest_path, "r") as f:
            for line in f:
                records.append(json.loads(line))
                
        rec_form = [r for r in records if "simplesheet" in r["source_document_id"]][0]
        assert rec_form["source_type"] == "formula_sheet"
        assert rec_form["validation_status"] == "verified"
    finally:
        shutil.rmtree(out_dir)

def test_duplicate_file_hashes_flagged(temp_db):
    """Verify duplicate file hashes receive duplicate warning."""
    out_dir = get_local_temp_dir()
    try:
        compile_exporter(temp_db, out_dir, dry_run=False)
        
        manifest_path = os.path.join(out_dir, "cfa_curriculum_evidence_manifest.jsonl")
        records = []
        with open(manifest_path, "r") as f:
            for line in f:
                records.append(json.loads(line))
                
        rec_dup = [r for r in records if "copy_of_tvm" in r["source_document_id"]][0]
        assert "duplicate_file_hash" in rec_dup["classification_warnings"]
    finally:
        shutil.rmtree(out_dir)

def test_raw_text_never_exported(temp_db):
    """Verify that the manifest does not leak raw text content."""
    out_dir = get_local_temp_dir()
    try:
        compile_exporter(temp_db, out_dir, dry_run=False)
        
        manifest_path = os.path.join(out_dir, "cfa_curriculum_evidence_manifest.jsonl")
        with open(manifest_path, "r") as f:
            for line in f:
                record = json.loads(line)
                assert "text" not in record
                assert "chunk_text" not in record
                assert "snippet" not in record
    finally:
        shutil.rmtree(out_dir)

def test_output_records_match_contract(temp_db):
    """Verify that records conform exactly to the Pydantic schema contract properties."""
    out_dir = get_local_temp_dir()
    try:
        compile_exporter(temp_db, out_dir, dry_run=False)
        
        manifest_path = os.path.join(out_dir, "cfa_curriculum_evidence_manifest.jsonl")
        required_keys = {
            "source_document_id", "source_chunk_id", "source_type", "curriculum_version",
            "level_id", "subject_id", "topic_id", "learning_module_id", "learning_objective_ids",
            "concept_ids", "formula_ids", "evidence_strength", "metadata_quality", "validation_status",
            "classification_warnings"
        }
        with open(manifest_path, "r") as f:
            for line in f:
                record = json.loads(line)
                assert required_keys.issubset(record.keys())
    finally:
        shutil.rmtree(out_dir)

def test_repeated_runs_deterministic(temp_db):
    """Verify compiled results remain exactly identical on repeated executions."""
    out_dir1 = get_local_temp_dir()
    out_dir2 = get_local_temp_dir()
    try:
        summary1 = compile_exporter(temp_db, out_dir1, dry_run=False)
        summary2 = compile_exporter(temp_db, out_dir2, dry_run=False)
        
        assert summary1["exported_records"] == summary2["exported_records"]
        assert summary1["records_by_source_type"] == summary2["records_by_source_type"]
        assert summary1["average_metadata_quality"] == summary2["average_metadata_quality"]
    finally:
        shutil.rmtree(out_dir1)
        shutil.rmtree(out_dir2)

def test_limit_bounds_output(temp_db):
    """Verify that --limit restricts the total exported manifest chunks."""
    out_dir = get_local_temp_dir()
    try:
        summary = compile_exporter(temp_db, out_dir, limit=2, dry_run=False)
        assert summary["exported_records"] == 2
        
        manifest_path = os.path.join(out_dir, "cfa_curriculum_evidence_manifest.jsonl")
        count = 0
        with open(manifest_path, "r") as f:
            for line in f:
                count += 1
        assert count == 2
    finally:
        shutil.rmtree(out_dir)

def test_copilot_filter_excludes_non_fin(temp_db):
    """Verify that copilot_filter='fin' excludes documents from other copilots."""
    # Add an eng-copilot document with its own chunk to the fixture DB
    conn = duckdb.connect(temp_db)
    conn.execute("""
        INSERT INTO documents (doc_id, copilot, path, sha256, title, file_type, size_bytes)
        VALUES (99, 'eng', '/eng/inbox/Some CS Textbook.epub', 'hashengonly', 'Some CS Textbook', 'epub', 800);
    """)
    conn.execute("""
        INSERT INTO chunks (chunk_id, doc_id, copilot, page, chunk_index, text)
        VALUES ('99:1:0', 99, 'eng', 1, 0, 'Binary search runs in O(log n).');
    """)
    conn.close()

    out_dir = get_local_temp_dir()
    try:
        # copilot_filter='fin': 4 fin docs in fixture (doc1-4), eng doc excluded
        summary_fin = compile_exporter(temp_db, out_dir, dry_run=True, copilot_filter="fin")
        assert summary_fin["total_documents_inspected"] == 4

        # copilot_filter='eng': only the inserted eng doc
        summary_eng = compile_exporter(temp_db, out_dir, dry_run=True, copilot_filter="eng")
        assert summary_eng["total_documents_inspected"] == 1
        assert summary_eng["exported_records"] == 1

        # no filter: all 5 docs
        summary_all = compile_exporter(temp_db, out_dir, dry_run=True)
        assert summary_all["total_documents_inspected"] == 5
    finally:
        shutil.rmtree(out_dir)
