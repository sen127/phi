import os
import json
import duckdb
from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage

# Helper fallback for classify_record
try:
    from compile_metadata_export import classify_record
except ImportError:
    def classify_record(path: str, title: str, copilot = None):
        return {"source_type": "unknown", "validation_status": "unverified"}

def get_repo_root() -> str:
    # Find the repository root dynamically by walking up from this file's directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    while current_dir and current_dir != "/":
        if os.path.exists(os.path.join(current_dir, "core")) or os.path.exists(os.path.join(current_dir, ".git")):
            return os.path.abspath(current_dir)
        current_dir = os.path.dirname(current_dir)
    # Fallback to 4 levels up
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))

def resolve_db_path(context: PipelineContext) -> str:
    configured_path = context.course_config.provider_config.get("db_path", "core/db/phi.duckdb")
    if os.path.isabs(configured_path):
        return os.path.abspath(configured_path)
    return os.path.abspath(os.path.join(get_repo_root(), configured_path))

@register_stage(StageName.GENERATE_LESSON)
class GenerateLessonStage:
    name = StageName.GENERATE_LESSON

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        if not context.curriculum_node:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INVALID_INPUT,
                safe_message="No curriculum node loaded in context."
            )
            
        objective_statement = context.curriculum_node.get("statement", "")
        mappings = context.evidence_metadata or []
        
        # Gather all chunk IDs
        chunk_ids = []
        for m in mappings:
            chunk_ids.extend(m.get("evidence_chunk_ids", []))
            
        # Resolve DuckDB path using explicit configuration or repository-relative default
        db_path = resolve_db_path(context)
        
        # Validate that database exists
        if not os.path.exists(db_path):
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INTERNAL_ERROR,
                unresolved_reason="DUCKDB_DATABASE_NOT_FOUND",
                safe_message=f"DuckDB database not found at resolved absolute path: {db_path}"
            )
            
        source_texts = []
        if chunk_ids:
            try:
                # Open read-only to prevent creating an empty database
                conn = duckdb.connect(db_path, read_only=True)
                placeholders = ",".join("?" for _ in chunk_ids)
                sql = f"""
                    SELECT c.chunk_id, c.doc_id, c.text, d.path, d.title, d.copilot
                    FROM chunks c
                    JOIN documents d ON c.doc_id = d.doc_id
                    WHERE c.chunk_id IN ({placeholders})
                """
                rows = conn.execute(sql, chunk_ids).fetchall()
                conn.close()
                
                for row in rows:
                    c_id, doc_id, text, path, title, copilot = row
                    
                    # Security validation: check answer keys
                    cls = classify_record(path, title, copilot)
                    if cls.get("source_type") == "answer_key" or cls.get("validation_status") == "quarantined":
                        return StageResult(
                            stage=self.name,
                            status=StageStatus.FAILED,
                            success=False,
                            failure_category=FailureCategory.PROVENANCE_FAILURE,
                            safe_message=f"Security violation: Chunk {c_id} belongs to a quarantined/answer-key source."
                        )
                    source_texts.append(text)
            except Exception as e:
                return StageResult(
                    stage=self.name,
                    status=StageStatus.FAILED,
                    success=False,
                    failure_category=FailureCategory.INTERNAL_ERROR,
                    safe_message=f"DuckDB query failed: {str(e)}"
                )

        # Dry-run handling
        if context.course_config.dry_run:
            # Validate configuration & input and generate safe placeholders
            # without invoking the provider or publishing learner output
            concepts = []
            if context.blueprint and context.blueprint.core_concepts:
                def get_name(c):
                    if isinstance(c, str):
                        return c
                    if isinstance(c, dict):
                        return c.get("concept_name", str(c))
                    return getattr(c, "concept_name", str(c))
                    
                concepts = [
                    {"concept_id": f"c_{i}", "title": get_name(concept), "description": f"Dry-run explanation of {get_name(concept)}"}
                    for i, concept in enumerate(context.blueprint.core_concepts)
                ]
            else:
                concepts = [{"concept_id": "c_0", "title": "Introductory Concept", "description": "Dry-run intro description."}]
                
            lesson_data = {
                "concepts": concepts,
                "activities": [
                    {
                        "activity_type": "concept_explanation",
                        "title": "Core Explanation",
                        "content": f"Dry-run explanation content for objective: {objective_statement}"
                    }
                ]
            }
            context.lesson_artifact = lesson_data
            
            try:
                artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                    run_id=context.course_config.run_id,
                    course_id=context.course_config.course_id,
                    module_id=context.module_id,
                    objective_id=context.objective_id,
                    filename="lesson_draft.json",
                    content=lesson_data,
                    approved_output_protection=context.course_config.approved_output_protection
                )
                context.artifact_paths[self.name.value] = artifact_path
                context.input_hashes[self.name.value] = artifact_hash
            except Exception as e:
                return StageResult(
                    stage=self.name,
                    status=StageStatus.FAILED,
                    success=False,
                    failure_category=FailureCategory.INTERNAL_ERROR,
                    safe_message=f"Failed to write lesson_draft artifact in dry-run: {str(e)}"
                )
                
            return StageResult(
                stage=self.name,
                status=StageStatus.GENERATED,
                success=True,
                artifact_type="lesson_draft",
                artifact_path=artifact_path,
                artifact_hash=artifact_hash,
                metrics={"dry_run": True}
            )

        source_context = "\n\n".join(source_texts) if source_texts else "Mock pass: source chunks text placeholder."

        prompt = (
            f"Generate structured tutor concepts and activities based ONLY on the following source chunks:\n\n"
            f"SOURCE CHUNKS:\n{source_context}\n\n"
            f"OBJECTIVE:\n{objective_statement}"
        )

        schema = {
            "type": "object",
            "properties": {
                "concepts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "concept_id": {"type": "string"},
                            "title": {"type": "string"},
                            "description": {"type": "string"}
                        },
                        "required": ["concept_id", "title", "description"]
                    }
                },
                "activities": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "activity_type": {
                                "type": "string",
                                "enum": ["concept_explanation", "definition", "formula_or_rule", "intuition", "worked_example", "guided_question", "independent_question", "misconception_check", "recap"]
                            },
                            "title": {"type": "string"},
                            "content": {"type": "string"}
                        },
                        "required": ["activity_type", "title", "content"]
                    }
                }
            },
            "required": ["concepts", "activities"]
        }

        # Invoke provider using resolved lesson_writer role and teaching standard profile
        try:
            from ..provider import resolve_role_provider_and_model
            role_provider, role_model = resolve_role_provider_and_model(context, dependencies, "lesson_writer")
            
            from ..instruction_profile_loader import load_profile
            lesson_profile = load_profile(context.course_config.lesson_profile_id, context.course_config.lesson_profile_version)
            profile_reqs = "\n".join(f"- {req}" for req in lesson_profile.requirements)
            
            prompt_with_profile = (
                f"You MUST generate the lesson adhering strictly to these instruction profile requirements:\n"
                f"{profile_reqs}\n\n"
                f"{prompt}"
            )
            
            response = role_provider.generate(
                model=role_model,
                prompt=prompt_with_profile,
                timeout_seconds=300,
                response_mode=schema,
                metadata={"objective_id": context.objective_id}
            )
        except Exception as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.PROVIDER_UNAVAILABLE,
                safe_message=f"Provider call failed: {str(e)}",
                retryable=True
            )


        if not response.success:
            err_cat = FailureCategory.GENERATION_FAILED
            if response.error_category == "timeout":
                err_cat = FailureCategory.TIMEOUT
            elif response.error_category == "ollama_unreachable":
                err_cat = FailureCategory.PROVIDER_UNAVAILABLE
                
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=err_cat,
                safe_message=f"Lesson generation LLM call failed: {response.error_category}",
                retryable=True
            )

        lesson_data = response.parsed_json or {}
        source_ids = []
        for m in mappings:
            source_ids.extend([str(sid) for sid in (m.get("evidence_source_ids") or m.get("evidence_document_ids") or [])])
        source_ids = sorted(list(set(source_ids)))

        claim_to_evidence_mappings = {}
        if context.blueprint:
            blueprint_claims = context.blueprint.claim_boundaries or {}
            for c in lesson_data.get("concepts", []):
                title = c.get("title", "")
                title_lower = title.lower()
                matched = False
                for bp_concept, chunks in blueprint_claims.items():
                    if bp_concept.lower() in title_lower or title_lower in bp_concept.lower():
                        claim_to_evidence_mappings[title] = chunks
                        matched = True
                        break
                if not matched and chunk_ids:
                    claim_to_evidence_mappings[title] = [chunk_ids[0]]
                    
        if not claim_to_evidence_mappings and chunk_ids:
            claim_to_evidence_mappings["General Lesson Content"] = chunk_ids

        traceability = {
            "evidence_chunk_ids": chunk_ids,
            "evidence_source_ids": source_ids,
            "claim_to_evidence_mappings": claim_to_evidence_mappings
        }
        lesson_data["metadata"] = traceability
        lesson_data["evidence_traceability"] = traceability
        context.lesson_artifact = lesson_data

        try:
            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="lesson_draft.json",
                content=lesson_data,
                approved_output_protection=context.course_config.approved_output_protection
            )
        except Exception as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INTERNAL_ERROR,
                safe_message=f"Failed to write lesson_draft artifact: {str(e)}"
            )

        context.artifact_paths[self.name.value] = artifact_path
        context.input_hashes[self.name.value] = artifact_hash

        return StageResult(
            stage=self.name,
            status=StageStatus.GENERATED,
            success=True,
            artifact_type="lesson_draft",
            artifact_path=artifact_path,
            artifact_hash=artifact_hash,
            metrics={"latency_ms": response.latency_ms}
        )
