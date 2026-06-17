import json
from typing import Dict, List, Any, Optional
from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage

@register_stage(StageName.GENERATE_SECTION)
class GenerateSectionStage:
    name = StageName.GENERATE_SECTION

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        # Determine which section to generate next
        accepted_section_ids = set(context.accepted_sections.keys())
        # We also need to check if a section is currently being repaired or just generated
        # For simplicity, we'll pick the first one from the plan that isn't accepted yet.
        # But we must be careful: if a section failed review and needs repair, 
        # the router should have sent us to REPAIR_SECTION instead.
        
        target_section = None
        for section in context.section_plan:
            if section.section_id not in accepted_section_ids:
                target_section = section
                break
                
        if not target_section:
             return StageResult(self.name, StageStatus.SKIPPED, True, safe_message="All sections already accepted.")

        # Gather relevant concept packets
        relevant_packets = {
            cid: context.concept_packets[cid] 
            for cid in target_section.required_concepts 
            if cid in context.concept_packets
        }

        # Approved granular evidence IDs for this section (Canonical UUIDs)
        approved_chunk_ids = []
        for packet in relevant_packets.values():
            approved_chunk_ids.extend(packet.get("approved_evidence_chunk_ids", []))
        approved_chunk_ids = sorted(list(set(approved_chunk_ids)))

        # Load profiles
        from ..instruction_profile_loader import load_profile
        universal_profile = load_profile(context.course_config.lesson_profile_id, context.course_config.lesson_profile_version)
        
        prompt = (
            f"You are an expert educator. Generate one lesson section based on the provided plan and concept packets.\n\n"
            f"=== SECTION PLAN ===\n{json.dumps(target_section.__dict__, indent=2)}\n\n"
            f"=== APPROVED CONCEPT PACKETS ===\n{json.dumps(relevant_packets, indent=2)}\n\n"
            f"=== ALLOWED EVIDENCE CHUNK IDS (Canonical UUIDs) ===\n"
            f"{json.dumps(approved_chunk_ids, indent=2)}\n\n"
            f"=== TEACHING STANDARDS ===\n{json.dumps(universal_profile.requirements, indent=2)}\n\n"
            f"=== INSTRUCTIONS ===\n"
            f"1. Generate only the content for this specific section.\n"
            f"2. Adhere strictly to the teaching standards and the section's purpose.\n"
            f"3. Use ONLY information from the APPROVED CONCEPT PACKETS.\n"
            f"4. Map substantive claims ONLY to the granular chunk IDs found in 'ALLOWED EVIDENCE CHUNK IDS' above.\n"
            f"5. You MUST copy the UUIDs exactly. Do NOT use numeric IDs (e.g. '12', '16'), renumber, shorten, or positional aliases.\n"
            f"6. If you cannot find a UUID for a claim, do NOT provide a mapping for it.\n"
            f"7. Metadata MUST include valid 'evidence_chunk_ids' and 'claim_to_evidence_mappings' using ONLY the provided UUIDs."
        )

        schema = {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "content": {"type": "string"},
                "metadata": {
                    "type": "object",
                    "properties": {
                        "section_id": {"type": "string"},
                        "evidence_chunk_ids": {"type": "array", "items": {"type": "string"}},
                        "claim_to_evidence_mappings": {"type": "object"}
                    }
                }
            },
            "required": ["title", "content", "metadata"]
        }

        if context.course_config.dry_run:
            candidate = {
                "title": f"Dry-run: {target_section.section_id}",
                "content": "Dry-run placeholder content.",
                "metadata": {
                    "section_id": target_section.section_id,
                    "evidence_chunk_ids": [],
                    "claim_to_evidence_mappings": {}
                }
            }
            context.section_candidates[target_section.section_id] = candidate
            return StageResult(
                stage=self.name,
                status=StageStatus.GENERATED,
                success=True,
                artifact_type="section_candidate",
                metrics={"dry_run": True, "section_id": target_section.section_id}
            )

        try:
            from ..provider import resolve_role_provider_and_model
            role_provider, role_model = resolve_role_provider_and_model(context, dependencies, "section_writer")
            
            response = role_provider.generate(
                model=role_model,
                prompt=prompt,
                timeout_seconds=300,
                response_mode=schema,
                metadata={"objective_id": context.objective_id, "section_id": target_section.section_id}
            )
            
            if not response.success:
                 return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.GENERATION_FAILED, f"LLM failed: {response.error_category}")

            candidate = response.parsed_json or {}
            # Force section_id match
            candidate["metadata"]["section_id"] = target_section.section_id
            
            context.section_candidates[target_section.section_id] = candidate
            
            artifact_content = {
                "provenance": {
                    "objective_id": context.objective_id,
                    "section_id": target_section.section_id,
                    "role": "section_writer",
                    "provider": role_provider.__class__.__name__,
                    "model": role_model,
                    "attempt": context.attempt_counts.get(self.name.value, 1),
                    "status": StageStatus.GENERATED.value,
                    "input_hash": context.input_hashes.get(self.name.value, ""),
                },
                "data": candidate
            }

            filename = f"sections/candidate_{target_section.section_id}.json"
            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename=filename,
                content=artifact_content,
                approved_output_protection=context.course_config.approved_output_protection
            )
            
            # We don't overwrite context.artifact_paths[self.name.value] because it's per-section
            # instead we can store it in a sub-dict or just rely on the candidate dict in context
            
            return StageResult(
                stage=self.name,
                status=StageStatus.GENERATED,
                success=True,
                artifact_type="section_candidate",
                artifact_path=artifact_path,
                artifact_hash=artifact_hash
            )

        except Exception as e:
            return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.INTERNAL_ERROR, str(e))
