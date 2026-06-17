import json
from typing import Dict, List, Any, Optional
from ..enums import StageName, StageStatus, FailureCategory, SectionIssueCode
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage

@register_stage(StageName.REVIEW_SECTION)
class ReviewSectionStage:
    name = StageName.REVIEW_SECTION

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        # Determine which section to review
        accepted_section_ids = set(context.accepted_sections.keys())
        target_section_id = None
        for sid in context.section_candidates.keys():
            if sid not in accepted_section_ids:
                target_section_id = sid
                break
                
        if not target_section_id:
             return StageResult(self.name, StageStatus.SKIPPED, True, safe_message="No section candidate to review.")

        candidate = context.section_candidates[target_section_id]
        plan = next(s for s in context.section_plan if s.section_id == target_section_id)
        relevant_packets = {
            cid: context.concept_packets[cid] 
            for cid in plan.required_concepts 
            if cid in context.concept_packets
        }

        # Approved granular evidence IDs for this section
        approved_chunk_ids = set()
        for packet in relevant_packets.values():
            approved_chunk_ids.update(packet.get("approved_evidence_chunk_ids", []))

        # --- Part 1: Deterministic Validation ---
        all_issues = []
        
        # 1.1 Empty Content
        if not candidate.get("content"):
            all_issues.append({"code": SectionIssueCode.EMPTY_CONTENT.value, "message": "Section content is empty.", "dimension": "deterministic"})
        
        # 1.2 Evidence Mapping Presence
        metadata = candidate.get("metadata", {})
        mappings = metadata.get("claim_to_evidence_mappings", {})
        chunk_ids = metadata.get("evidence_chunk_ids", [])
        
        if not mappings:
            all_issues.append({"code": SectionIssueCode.EVIDENCE_MAPPING_MISSING.value, "message": "No claim-to-evidence mappings found in metadata.", "dimension": "deterministic"})
            
        # 1.3 Invalid Evidence IDs (e.g. packet IDs)
        for chunk_id in chunk_ids:
            if chunk_id not in approved_chunk_ids:
                all_issues.append({"code": SectionIssueCode.INVALID_EVIDENCE_ID.value, "message": f"Invalid evidence chunk ID: {chunk_id}. Must be from approved evidence list.", "dimension": "deterministic"})

        # --- Part 2: Factual/Pedagogy/Clarity Review (Model-based) ---
        prompt = (
            f"You are a pedagogical critic. Review the following lesson section candidate against its plan and concept packets.\n\n"
            f"=== SECTION PLAN ===\n{json.dumps(plan.__dict__, indent=2)}\n\n"
            f"=== CONCEPT PACKETS ===\n{json.dumps(relevant_packets, indent=2)}\n\n"
            f"=== SECTION CANDIDATE ===\n{json.dumps(candidate, indent=2)}\n\n"
            f"=== INSTRUCTIONS ===\n"
            f"Identify any factual errors, pedagogical gaps, or clarity issues.\n"
            f"Only use the provided concept packets and blueprint concepts for reference.\n"
            f"Reject requirements that are off-blueprint.\n"
            f"Map each identified defect to one of these canonical issue codes:\n"
            f"- {SectionIssueCode.FACTUAL_ERROR.value}: Incorrect information based on evidence.\n"
            f"- {SectionIssueCode.PEDAGOGY_GAP.value}: Missing explanations or poor flow.\n"
            f"- {SectionIssueCode.CLARITY_ISSUE.value}: Confusing phrasing or terminology.\n"
            f"- {SectionIssueCode.UNSUPPORTED_CONCEPT.value}: Introduction of concepts not in the plan (e.g. IRR, Sharpe ratio).\n"
            f"- {SectionIssueCode.OFF_BLUEPRINT_CLAIM.value}: Claims not supported by approved evidence.\n"
            f"Return a JSON object with a list of issues."
        )

        schema = {
            "type": "object",
            "properties": {
                "issues": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "code": {"type": "string"},
                            "message": {"type": "string"},
                            "dimension": {"type": "string", "enum": ["factual", "pedagogy", "clarity", "off-blueprint"]}
                        },
                        "required": ["code", "message", "dimension"]
                    }
                }
            },
            "required": ["issues"]
        }

        if context.course_config.dry_run:
            context.section_review_results[target_section_id] = all_issues
            if not all_issues:
                context.accepted_sections[target_section_id] = candidate
            return StageResult(
                stage=self.name,
                status=StageStatus.VALIDATED if not all_issues else StageStatus.REPAIR_REQUIRED,
                success=not all_issues,
                metrics={"dry_run": True, "section_id": target_section_id}
            )

        try:
            from ..provider import resolve_role_provider_and_model
            role_provider, role_model = resolve_role_provider_and_model(context, dependencies, "section_critic")
            
            response = role_provider.generate(
                model=role_model,
                prompt=prompt,
                timeout_seconds=300,
                response_mode=schema,
                metadata={"objective_id": context.objective_id, "section_id": target_section_id}
            )
            
            if not response.success:
                 return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.GENERATION_FAILED, f"LLM failed: {response.error_category}")

            review_issues = response.parsed_json.get("issues", [])
            
            # --- Part 3: Taxonomy Normalization and Filtering ---
            valid_codes = {c.value for c in SectionIssueCode}
            for issue in review_issues:
                code = issue.get("code")
                # Normalize to canonical codes if possible
                if code not in valid_codes:
                    issue["code"] = SectionIssueCode.UNKNOWN_ISSUE.value
                
                # Filter out off-blueprint dimension
                if issue.get("dimension") != "off-blueprint":
                    all_issues.append(issue)
            
            context.section_review_results[target_section_id] = all_issues
            
            status = StageStatus.VALIDATED if not all_issues else StageStatus.REPAIR_REQUIRED
            
            # Deduplicate issue codes in provenance while preserving order
            seen_codes = set()
            deduped_issue_codes = []
            for i in all_issues:
                code = i["code"]
                if code not in seen_codes:
                    deduped_issue_codes.append(code)
                    seen_codes.add(code)

            artifact_content = {
                "provenance": {
                    "objective_id": context.objective_id,
                    "section_id": target_section_id,
                    "role": "section_critic",
                    "provider": role_provider.__class__.__name__,
                    "model": role_model,
                    "attempt": context.attempt_counts.get(self.name.value, 1),
                    "status": status.value,
                    "input_hash": context.input_hashes.get(self.name.value, ""),
                    "issue_codes": deduped_issue_codes
                },
                "data": {"issues": all_issues}
            }

            filename = f"sections/review_{target_section_id}.json"
            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename=filename,
                content=artifact_content,
                approved_output_protection=context.course_config.approved_output_protection
            )
            
            if not all_issues:
                # Accept section
                context.accepted_sections[target_section_id] = candidate
                return StageResult(self.name, StageStatus.VALIDATED, True, artifact_type="accepted_section", artifact_path=artifact_path, artifact_hash=artifact_hash)
            else:
                return StageResult(self.name, StageStatus.REPAIR_REQUIRED, False, requires_repair=True, failure_category=FailureCategory.VALIDATION_FAILED, safe_message=f"Section {target_section_id} failed review with {len(all_issues)} issues.", artifact_path=artifact_path, artifact_hash=artifact_hash)

        except Exception as e:
            return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.INTERNAL_ERROR, str(e))
