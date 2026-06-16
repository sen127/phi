from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage

@register_stage(StageName.ASSESS_EVIDENCE)
class AssessEvidenceStage:
    name = StageName.ASSESS_EVIDENCE

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        mappings = context.evidence_metadata
        if not mappings:
            return StageResult(
                stage=self.name,
                status=StageStatus.UNRESOLVED,
                success=False,
                failure_category=FailureCategory.MISSING_EVIDENCE,
                safe_message="No evidence mappings available to assess."
            )

        # Determine overall strength (take the strongest or first, since we filter per objective)
        # Standard strengths: strong, moderate, weak, unsupported
        strengths = [m.get("evidence_strength") for m in mappings if m.get("evidence_strength")]
        
        if not strengths:
            overall_strength = "unsupported"
        else:
            # Let's say if 'strong' is present, it's strong. Then moderate, then weak, else unsupported.
            if "strong" in strengths:
                overall_strength = "strong"
            elif "moderate" in strengths:
                overall_strength = "moderate"
            elif "weak" in strengths:
                overall_strength = "weak"
            else:
                overall_strength = "unsupported"

        context.evidence_strength = overall_strength

        # Evaluate rules
        success = True
        status = StageStatus.VALIDATED
        failure_category = None
        safe_message = f"Evidence assessed as: {overall_strength}"

        if overall_strength == "unsupported":
            success = False
            status = StageStatus.UNRESOLVED
            failure_category = FailureCategory.INSUFFICIENT_EVIDENCE
            safe_message = "Evidence is unsupported. Cannot proceed."
        elif overall_strength == "weak":
            if not context.course_config.weak_evidence_allowed:
                success = False
                status = StageStatus.UNRESOLVED
                failure_category = FailureCategory.INSUFFICIENT_EVIDENCE
                safe_message = "Weak evidence is blocked by default configuration."

        assessment_data = {
            "overall_strength": overall_strength,
            "success": success,
            "status": status.value,
            "allowed_weak": context.course_config.weak_evidence_allowed,
            "all_evidence_strengths": strengths
        }

        try:
            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="assess_evidence.json",
                content=assessment_data,
                approved_output_protection=context.course_config.approved_output_protection
            )
        except Exception as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INTERNAL_ERROR,
                safe_message=f"Failed to write assess_evidence artifact: {str(e)}"
            )

        context.artifact_paths[self.name.value] = artifact_path
        context.input_hashes[self.name.value] = artifact_hash

        return StageResult(
            stage=self.name,
            status=status,
            success=success,
            failure_category=failure_category,
            safe_message=safe_message,
            artifact_type="evidence_assessment",
            artifact_path=artifact_path,
            artifact_hash=artifact_hash
        )
