import json
import copy
from typing import Dict, List, Any, Optional
from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage

@register_stage(StageName.REPAIR_SECTION)
class RepairSectionStage:
    name = StageName.REPAIR_SECTION

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        # Determine which section to repair
        # We look for sections in section_candidates that have review issues and are NOT in accepted_sections
        target_section_id = None
        for sid, issues in context.section_review_results.items():
            if sid not in context.accepted_sections and issues:
                target_section_id = sid
                break
                
        if not target_section_id:
             return StageResult(self.name, StageStatus.SKIPPED, True, safe_message="No section candidate to repair.")

        candidate = context.section_candidates[target_section_id]
        issues = context.section_review_results[target_section_id]
        plan = next(s for s in context.section_plan if s.section_id == target_section_id)
        relevant_packets = {
            cid: context.concept_packets[cid] 
            for cid in plan.required_concepts 
            if cid in context.concept_packets
        }

        # Approved granular evidence IDs for this section (Canonical UUIDs)
        approved_chunk_ids = []
        for packet in relevant_packets.values():
            approved_chunk_ids.extend(packet.get("approved_evidence_chunk_ids", []))
        approved_chunk_ids = sorted(list(set(approved_chunk_ids)))

        prompt = (
            f"You are a curriculum editor. Repair the following lesson section candidate to resolve identified issues.\n\n"
            f"=== SECTION PLAN ===\n{json.dumps(plan.__dict__, indent=2)}\n\n"
            f"=== APPROVED CONCEPT PACKETS ===\n{json.dumps(relevant_packets, indent=2)}\n\n"
            f"=== ALLOWED EVIDENCE CHUNK IDS (Canonical UUIDs) ===\n"
            f"{json.dumps(approved_chunk_ids, indent=2)}\n\n"
            f"=== SECTION CANDIDATE ===\n{json.dumps(candidate, indent=2)}\n\n"
            f"=== IDENTIFIED ISSUES ===\n{json.dumps(issues, indent=2)}\n\n"
            f"=== INSTRUCTIONS ===\n"
            f"1. Resolve ALL identified issues while preserving valid content.\n"
            f"2. Use ONLY concepts listed in the SECTION PLAN. Do NOT introduce new concepts (e.g. IRR, Sharpe ratio if not planned).\n"
            f"3. Use ONLY information from the APPROVED CONCEPT PACKETS.\n"
            f"4. Map substantive claims ONLY to the granular chunk IDs found in 'ALLOWED EVIDENCE CHUNK IDS' above.\n"
            f"5. You MUST copy the UUIDs exactly. Do NOT use numeric IDs (e.g. '12', '16'), renumber, shorten, or positional aliases.\n"
            f"6. Do NOT use packet IDs (e.g. 'packet_01') as evidence IDs.\n"
            f"7. Return the full repaired section including title, content, and metadata."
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

        # Check for repair exhaustion and handle original candidate preservation
        history = context.section_repair_history.setdefault(target_section_id, [])
        if not history:
            history.append({
                "role": "original",
                "candidate": copy.deepcopy(candidate),
                "timestamp": context.timestamps.get(self.name.value, "")
            })

        # Define repair_attempts for both exhaustion check and normal execution
        repair_attempts = [h for h in history if h.get("role") == "repair"]

        # Use orchestrator's attempt count for the limit check
        attempt_num = context.attempt_counts.get(self.name.value, 1)
        max_local_attempts = context.course_config.max_attempts_per_stage

        # Determine if we are in escalation phase
        is_escalation = attempt_num > max_local_attempts
        max_escalation_attempts = context.course_config.max_escalation_attempts if context.course_config.escalation_enabled else 0
        total_allowed_attempts = max_local_attempts + max_escalation_attempts

        if attempt_num > total_allowed_attempts:
            final_issues = context.section_review_results.get(target_section_id, [])
            issue_codes_raw = [i.get("code") for i in final_issues]

            # Deduplicate issue codes
            seen_codes = set()
            deduped_issue_codes = []
            for c in issue_codes_raw:
                if c and c not in seen_codes:
                    deduped_issue_codes.append(c)
                    seen_codes.add(c)

            # Retrieve latest candidate hash if available
            latest_hash = "unknown"
            if repair_attempts:
                latest_hash = repair_attempts[-1].get("artifact_hash", "unknown")

            metrics = {
                "section_id": target_section_id,
                "attempts_used": len(repair_attempts),
                "final_issue_codes": deduped_issue_codes,
                "final_review_result": "FAILED",
                "candidate_output_hash": latest_hash,
                "quarantine_reason": "Section repair attempts exhausted (including escalation if enabled)"
            }

            # Record terminal failure in history
            history.append({
                "role": "terminal_failure",
                "metrics": metrics
            })

            # Restore original pre-repair section to candidates
            original_entry = next((h for h in history if h.get("role") == "original"), None)
            if original_entry:
                context.section_candidates[target_section_id] = copy.deepcopy(original_entry["candidate"])

            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.REPAIR_EXHAUSTED,
                safe_message=f"Section {target_section_id} repair attempts exhausted.",
                metrics=metrics
            )

        if context.course_config.dry_run:
            repaired_candidate = copy.deepcopy(candidate)
            repaired_candidate["content"] += " (Dry-run repaired)"
            context.section_candidates[target_section_id] = repaired_candidate

            # Record dry-run attempt
            history.append({
                "role": "repair",
                "attempt": attempt_num,
                "candidate": repaired_candidate,
                "issues": issues,
                "dry_run": True,
                "is_escalation": is_escalation
            })

            return StageResult(
                stage=self.name,
                status=StageStatus.GENERATED,
                success=True,
                artifact_type="repaired_section_candidate",
                metrics={"dry_run": True, "section_id": target_section_id, "attempt": attempt_num, "is_escalation": is_escalation}
            )

        try:
            from ..provider import resolve_role_provider_and_model

            # role resolution logic
            if is_escalation:
                role = "section_repair_escalated"
                timeout = context.course_config.escalation_timeout
            else:
                role = "section_repair"
                timeout = 300

            role_provider, role_model = resolve_role_provider_and_model(context, dependencies, role)

            # Use explicit escalation model if set
            if is_escalation and context.course_config.escalation_model:
                role_model = context.course_config.escalation_model

            response = role_provider.generate(
                model=role_model,
                prompt=prompt,
                timeout_seconds=timeout,
                response_mode=schema,
                metadata={"objective_id": context.objective_id, "section_id": target_section_id, "attempt": attempt_num, "is_escalation": is_escalation}
            )

            if not response.success:
                 return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.GENERATION_FAILED, f"LLM failed: {response.error_category}")

            repaired_candidate = response.parsed_json or {}
            repaired_candidate["metadata"]["section_id"] = target_section_id

            context.section_candidates[target_section_id] = repaired_candidate

            # Deduplicate issue codes
            seen_codes = set()
            deduped_issue_codes = []
            for i in issues:
                code = i["code"]
                if code not in seen_codes:
                    deduped_issue_codes.append(code)
                    seen_codes.add(code)

            artifact_content = {
                "provenance": {
                    "objective_id": context.objective_id,
                    "section_id": target_section_id,
                    "role": role,
                    "provider": role_provider.__class__.__name__,
                    "model": role_model,
                    "attempt": attempt_num,
                    "status": StageStatus.GENERATED.value,
                    "input_hash": context.input_hashes.get(self.name.value, ""),
                    "issue_codes": deduped_issue_codes,
                    "is_escalation": is_escalation
                },
                "data": repaired_candidate
            }

            filename = f"sections/repair_{target_section_id}_{attempt_num}.json"
            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename=filename,
                content=artifact_content,
                approved_output_protection=context.course_config.approved_output_protection
            )

            # Record successful repair attempt in history
            history.append({
                "role": "repair",
                "attempt": attempt_num,
                "candidate": repaired_candidate,
                "issues": issues,
                "artifact_path": artifact_path,
                "artifact_hash": artifact_hash,
                "is_escalation": is_escalation,
                "provider": role_provider.__class__.__name__,
                "model": role_model
            })

            return StageResult(
                stage=self.name,
                status=StageStatus.GENERATED,
                success=True,
                artifact_type="repaired_section_candidate",
                artifact_path=artifact_path,
                artifact_hash=artifact_hash,
                metrics={"is_escalation": is_escalation, "attempt": attempt_num}
            )


        except Exception as e:
            return StageResult(self.name, StageStatus.FAILED, False, FailureCategory.INTERNAL_ERROR, str(e))
