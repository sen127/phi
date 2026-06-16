import sqlite3
import time
from typing import Optional, Dict, Any
from .enums import StageName, StageStatus, FailureCategory
from .models import StageState, BatchRunState

class StateStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.init_db()

    def init_db(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS orchestrator_stage_state (
                run_id TEXT,
                provider TEXT,
                model TEXT,
                course_id TEXT,
                module_id TEXT,
                objective_id TEXT,
                stage TEXT,
                status TEXT,
                attempt_count INTEGER DEFAULT 0,
                started_at TIMESTAMP,
                completed_at TIMESTAMP,
                failure_category TEXT,
                artifact_path TEXT,
                artifact_hash TEXT,
                input_hash TEXT,
                PRIMARY KEY (run_id, provider, model, course_id, module_id, objective_id, stage)
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS orchestrator_batch_run_state (
                run_id TEXT,
                course_id TEXT,
                subject_id TEXT,
                module_id TEXT,
                objective_id TEXT,
                attempt_count INTEGER DEFAULT 0,
                final_stage TEXT,
                final_status TEXT,
                reason_code TEXT,
                artifact_hash TEXT,
                publication_eligibility INTEGER DEFAULT 0,
                export_status TEXT,
                PRIMARY KEY (run_id, course_id, subject_id, module_id, objective_id)
            )
        """)
        conn.commit()
        conn.close()

    def get_state(
        self,
        run_id: str,
        provider: str,
        model: str,
        course_id: str,
        module_id: Optional[str],
        objective_id: Optional[str],
        stage: StageName
    ) -> Optional[StageState]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        # SQL handles NULL value comparisons differently, so we coalesce or match exact
        cursor.execute("""
            SELECT * FROM orchestrator_stage_state 
            WHERE run_id = ? 
              AND provider = ? 
              AND model = ? 
              AND course_id = ? 
              AND (module_id = ? OR (module_id IS NULL AND ? IS NULL))
              AND (objective_id = ? OR (objective_id IS NULL AND ? IS NULL))
              AND stage = ?
        """, (
            run_id, provider, model, course_id, 
            module_id, module_id, 
            objective_id, objective_id, 
            stage.value
        ))
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            # Reconstruct StageState
            r = dict(row)
            
            # Map status
            status_enum = StageStatus(r["status"])
            
            # Map failure_category
            fail_cat = None
            if r["failure_category"]:
                fail_cat = FailureCategory(r["failure_category"])
                
            return StageState(
                run_id=r["run_id"],
                provider=r["provider"],
                model=r["model"],
                course_id=r["course_id"],
                subject_id=None, # Subject ID is not in PK, can be ignored or mapped
                module_id=r["module_id"],
                objective_id=r["objective_id"],
                stage=StageName(r["stage"]),
                status=status_enum,
                attempt_count=r["attempt_count"],
                started_at=r["started_at"],
                completed_at=r["completed_at"],
                failure_category=fail_cat,
                artifact_path=r["artifact_path"],
                artifact_hash=r["artifact_hash"],
                input_hash=r["input_hash"]
            )
        return None

    def set_state(self, state: StageState) -> None:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Check if row exists to update attempt count or retrieve existing
        cursor.execute("""
            SELECT attempt_count FROM orchestrator_stage_state 
            WHERE run_id = ? 
              AND provider = ? 
              AND model = ? 
              AND course_id = ? 
              AND (module_id = ? OR (module_id IS NULL AND ? IS NULL))
              AND (objective_id = ? OR (objective_id IS NULL AND ? IS NULL))
              AND stage = ?
        """, (
            state.run_id, state.provider, state.model, state.course_id,
            state.module_id, state.module_id,
            state.objective_id, state.objective_id,
            state.stage.value
        ))
        row = cursor.fetchone()
        
        now = time.strftime('%Y-%m-%d %H:%M:%S')
        started_at = state.started_at
        completed_at = state.completed_at
        
        if state.status == StageStatus.RUNNING:
            started_at = now
            
        if state.status in (StageStatus.GENERATED, StageStatus.NORMALIZED, StageStatus.VALIDATED, StageStatus.APPROVED, StageStatus.PUBLISHED, StageStatus.FAILED, StageStatus.NOT_IMPLEMENTED, StageStatus.UNRESOLVED):
            completed_at = now
            
        fail_cat_str = state.failure_category.value if state.failure_category else None
        
        if row:
            # Row exists: update
            cursor.execute("""
                UPDATE orchestrator_stage_state 
                SET status = ?, 
                    attempt_count = ?, 
                    started_at = COALESCE(?, started_at), 
                    completed_at = COALESCE(?, completed_at), 
                    failure_category = ?, 
                    artifact_path = ?, 
                    artifact_hash = ?, 
                    input_hash = ?
                WHERE run_id = ? 
                  AND provider = ? 
                  AND model = ? 
                  AND course_id = ? 
                  AND (module_id = ? OR (module_id IS NULL AND ? IS NULL))
                  AND (objective_id = ? OR (objective_id IS NULL AND ? IS NULL))
                  AND stage = ?
            """, (
                state.status.value, state.attempt_count, started_at, completed_at,
                fail_cat_str, state.artifact_path, state.artifact_hash, state.input_hash,
                state.run_id, state.provider, state.model, state.course_id,
                state.module_id, state.module_id,
                state.objective_id, state.objective_id,
                state.stage.value
            ))
        else:
            cursor.execute("""
                INSERT INTO orchestrator_stage_state (
                    run_id, provider, model, course_id, module_id, objective_id, stage,
                    status, attempt_count, started_at, completed_at, failure_category,
                    artifact_path, artifact_hash, input_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                state.run_id, state.provider, state.model, state.course_id, state.module_id, state.objective_id, state.stage.value,
                state.status.value, state.attempt_count, started_at or now, completed_at, fail_cat_str,
                state.artifact_path, state.artifact_hash, state.input_hash
            ))
            
        conn.commit()
        conn.close()

    def get_batch_state(
        self,
        run_id: str,
        course_id: str,
        subject_id: str,
        module_id: str,
        objective_id: str
    ) -> Optional[BatchRunState]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM orchestrator_batch_run_state
            WHERE run_id = ?
              AND course_id = ?
              AND subject_id = ?
              AND module_id = ?
              AND objective_id = ?
        """, (run_id, course_id, subject_id, module_id, objective_id))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            r = dict(row)
            return BatchRunState(
                run_id=r["run_id"],
                course_id=r["course_id"],
                subject_id=r["subject_id"],
                module_id=r["module_id"],
                objective_id=r["objective_id"],
                attempt_count=r["attempt_count"],
                final_stage=r["final_stage"],
                final_status=r["final_status"],
                reason_code=r["reason_code"],
                artifact_hash=r["artifact_hash"],
                publication_eligibility=bool(r["publication_eligibility"]),
                export_status=r["export_status"]
            )
        return None

    def set_batch_state(self, state: BatchRunState) -> None:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO orchestrator_batch_run_state (
                run_id, course_id, subject_id, module_id, objective_id,
                attempt_count, final_stage, final_status, reason_code,
                artifact_hash, publication_eligibility, export_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            state.run_id, state.course_id, state.subject_id, state.module_id, state.objective_id,
            state.attempt_count, state.final_stage, state.final_status, state.reason_code,
            state.artifact_hash, 1 if state.publication_eligibility else 0, state.export_status
        ))
        conn.commit()
        conn.close()
