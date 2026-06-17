import os
import json
import copy
from typing import Dict, List, Any, Optional
from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage
from .generate_lesson import resolve_db_path

@register_stage(StageName.BUILD_CONCEPT_PACKETS)
class BuildConceptPacketsStage:
    name = StageName.BUILD_CONCEPT_PACKETS

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        blueprint = context.blueprint
        if not blueprint:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INVALID_INPUT,
                safe_message="Missing blueprint."
            )

        # Normalize concepts to support both typed objects and legacy strings
        def normalize_concept(c):
            if isinstance(c, str):
                return {"name": c, "chunks": []}
            if isinstance(c, dict):
                return {"name": c.get("concept_name", str(c)), "chunks": c.get("source_chunk_ids", [])}
            return {"name": getattr(c, "concept_name", str(c)), "chunks": getattr(c, "source_chunk_ids", [])}

        # Filter assessment labels from instructional concepts before section planning
        ASSESSMENT_LABELS = ["module quiz", "question", "assessment", "quiz", "check your understanding", "los_"]
        
        all_concepts_raw = blueprint.core_concepts + blueprint.supporting_concepts
        instructional_concepts_raw = []
        for c in all_concepts_raw:
            name = getattr(c, "concept_name", str(c)) if not isinstance(c, dict) else c.get("concept_name", str(c))
            if not any(label in name.lower() for label in ASSESSMENT_LABELS):
                instructional_concepts_raw.append(c)

        concepts = [normalize_concept(c) for c in instructional_concepts_raw]
        if not concepts:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.BLUEPRINT_REQUIRED_CONCEPTS_EMPTY,
                safe_message="No instructional concepts found in blueprint after filtering assessment labels."
            )

        # 1. Gather all evidence text
        db_path = resolve_db_path(context)
        evidence_text = ""
        if os.path.exists(db_path):
            try:
                import duckdb
                conn = duckdb.connect(db_path, read_only=True)
                chunk_ids = blueprint.evidence_chunk_ids
                if chunk_ids:
                    placeholders = ",".join("?" for _ in chunk_ids)
                    sql = f"SELECT text FROM chunks WHERE chunk_id IN ({placeholders})"
                    rows = conn.execute(sql, chunk_ids).fetchall()
                    evidence_text = "\n\n".join(r[0] for r in rows)
                conn.close()
            except Exception as e:
                print(f"Warning: failed to load evidence for concept packets: {e}")

        # 2. Build packets for each concept
        # For this prototype/MVP, we use one model call to extract details for all concepts
        # to stay within machine constraints while following the "narrow role" rule.
        # The role is "Extract concept details from evidence".

        # Whitelist of allowed UUIDs for the entire objective
        allowed_uuids = sorted(list(set(blueprint.evidence_chunk_ids)))

        prompt = (
            f"You are an expert curriculum knowledge engineer. Extract detailed 'Concept Packets' from the provided evidence.\n\n"
            f"=== TARGET CONCEPTS ===\n"
            f"{json.dumps([c['name'] for c in concepts], indent=2)}\n\n"
            f"=== ALLOWED EVIDENCE CHUNK IDS (Canonical UUIDs) ===\n"
            f"{json.dumps(allowed_uuids, indent=2)}\n\n"
            f"=== EVIDENCE CONTEXT ===\n"
            f"{evidence_text[:10000]}\n\n" # Bounded context
            f"=== INSTRUCTIONS ===\n"
            f"For each concept, provide a structured packet containing substantive claims.\n"
            f"1. For each claim (definition, relationship, comparison, interpretation), assign only the relevant granular UUIDs from the 'ALLOWED EVIDENCE CHUNK IDS' list.\n"
            f"2. Do NOT use packet IDs (e.g. 'packet_01') or numeric IDs as evidence.\n"
            f"3. Do NOT attach every chunk to every claim. Be surgical.\n"
            f"4. If evidence is insufficient for a concept's core claims, mark its status as 'INSUFFICIENT_SUPPORT'.\n"
            f"5. Do NOT invent information. Use ONLY the provided evidence.\n"
            f"Return a JSON object mapping concept names to their packets."
        )

        schema = {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "concept_id": {"type": "string"},
                    "canonical_name": {"type": "string"},
                    "definition_claims": {
                        "type": "array", 
                        "items": {
                            "type": "object",
                            "properties": {
                                "claim": {"type": "string"},
                                "evidence_chunk_ids": {"type": "array", "items": {"type": "string"}}
                            }
                        }
                    },
                    "relationship_claims": {"type": "array", "items": {"type": "object"}},
                    "comparison_claims": {"type": "array", "items": {"type": "object"}},
                    "interpretation_requirements": {"type": "array", "items": {"type": "string"}},
                    "misconceptions": {"type": "array", "items": {"type": "string"}},
                    "approved_evidence_chunk_ids": {"type": "array", "items": {"type": "string"}},
                    "status": {"type": "string", "enum": ["SUPPORTED", "INSUFFICIENT_SUPPORT"]}
                },
                "required": ["concept_id", "canonical_name", "status"]
            }
        }

        if context.course_config.dry_run:
            packets = {
                c["name"]: {
                    "concept_id": c["name"].lower().replace(" ", "_"),
                    "canonical_name": c["name"],
                    "definition_claims": [{"claim": "Dry-run placeholder", "evidence_chunk_ids": c["chunks"]}],
                    "status": "SUPPORTED",
                    "approved_evidence_chunk_ids": c["chunks"]
                }
                for c in concepts
            }
            context.concept_packets = packets

            # Persist artifact in dry run
            artifact_content = {
                "metadata": {"objective_id": context.objective_id, "dry_run": True},
                "packets": packets
            }
            dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="concept_packets.json",
                content=artifact_content,
                approved_output_protection=context.course_config.approved_output_protection
            )

            return StageResult(
                stage=self.name,
                status=StageStatus.GENERATED,
                success=True,
                artifact_type="concept_packets",
                metrics={"dry_run": True}
            )

        try:
            from ..provider import resolve_role_provider_and_model
            role_provider, role_model = resolve_role_provider_and_model(context, dependencies, "concept_packet_extractor")

            response = role_provider.generate(
                model=role_model,
                prompt=prompt,
                timeout_seconds=300,
                response_mode=schema,
                metadata={"objective_id": context.objective_id}
            )

            if not response.success:
                 return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.GENERATION_FAILED, f"LLM failed: {response.error_category}")

            packets = response.parsed_json or {}

            # Deterministic enrichment and claim-level evidence enforcement
            for c in concepts:
                name = c["name"]
                if name not in packets:
                    packets[name] = {
                        "concept_id": name.lower().replace(" ", "_"),
                        "canonical_name": name,
                        "definition_claims": [],
                        "status": "INSUFFICIENT_SUPPORT"
                    }

                p = packets[name]
                # Aggregate granular chunk IDs from all claims
                claim_uuids = set()

                # Support both new structured claims and legacy list-of-strings
                for key in ["definition_claims", "relationship_claims", "comparison_claims"]:
                    claim_set = p.get(key, [])
                    if not isinstance(claim_set, list):
                        continue

                    for claim in claim_set:
                        if isinstance(claim, dict):
                            # New granular mapping
                            for cid in claim.get("evidence_chunk_ids", []):
                                if cid in allowed_uuids:
                                    claim_uuids.add(cid)
                        elif isinstance(claim, str):
                            # Fallback for string claims: they inherit blueprint chunks
                            for cid in c["chunks"]:
                                if cid in allowed_uuids:
                                    claim_uuids.add(cid)

                # Also check top-level list if model provided it directly
                for cid in p.get("approved_evidence_chunk_ids", []):
                    if cid in allowed_uuids:
                        claim_uuids.add(cid)

                # Concept status enforcement: must have at least one substantive claim with direct evidence
                p["approved_evidence_chunk_ids"] = sorted(list(claim_uuids))

                if not claim_uuids:
                    p["status"] = "INSUFFICIENT_SUPPORT"
                else:
                    p["status"] = "SUPPORTED"
            # --- Concept Sufficiency Gate ---

            # Identify instructional concepts with insufficient support
            insufficient_concepts = {
                name: {
                    "concept_id": p.get("concept_id"),
                    "canonical_name": name,
                    "approved_evidence_ids": p.get("approved_evidence_chunk_ids", []),
                    "status": p.get("status")
                }
                for name, p in packets.items() if p["status"] == "INSUFFICIENT_SUPPORT"
            }
            
            if insufficient_concepts:
                return StageResult(
                    stage=self.name,
                    status=StageStatus.FAILED,
                    success=False,
                    failure_category=FailureCategory.INSUFFICIENT_EVIDENCE,
                    safe_message=f"Blocking: required instructional concepts have insufficient support: {list(insufficient_concepts.keys())}",
                    metrics={
                        "unsupported_concepts": insufficient_concepts,
                        "block_reason": "INSUFFICIENT_CONCEPT_SUPPORT",
                        "objective_id": context.objective_id
                    }
                )

            context.concept_packets = packets
            
            artifact_content = {
                "metadata": {
                    "objective_id": context.objective_id,
                    "role": "concept_packet_extractor",
                    "provider": role_provider.__class__.__name__,
                    "model": role_model,
                    "attempt": context.attempt_counts.get(self.name.value, 1),
                    "status": StageStatus.GENERATED.value,
                    "input_hash": context.input_hashes.get(self.name.value, ""),
                },
                "packets": packets
            }
            
            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="concept_packets.json",
                content=artifact_content,
                approved_output_protection=context.course_config.approved_output_protection
            )
            
            context.artifact_paths[self.name.value] = artifact_path
            context.input_hashes[self.name.value] = artifact_hash
            
            return StageResult(
                stage=self.name,
                status=StageStatus.GENERATED,
                success=True,
                artifact_type="concept_packets",
                artifact_path=artifact_path,
                artifact_hash=artifact_hash
            )

        except Exception as e:
            return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.INTERNAL_ERROR, str(e))
