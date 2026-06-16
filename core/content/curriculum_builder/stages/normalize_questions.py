import re
from ..enums import StageName, StageStatus, FailureCategory
from ..models import PipelineContext, StageResult
from ..stage import StageDependencies
from ..registry import register_stage

@register_stage(StageName.NORMALIZE_QUESTIONS)
class NormalizeQuestionsStage:
    name = StageName.NORMALIZE_QUESTIONS

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        draft = context.question_artifact
        if not draft or not isinstance(draft, dict) or "questions" not in draft:
            path = context.artifact_paths.get(StageName.GENERATE_QUESTIONS.value)
            if path:
                try:
                    content, _ = dependencies.artifact_store.read_artifact(path)
                    draft = content
                    context.question_artifact = draft
                except Exception as e:
                    return StageResult(
                        stage=self.name,
                        status=StageStatus.FAILED,
                        success=False,
                        failure_category=FailureCategory.INTERNAL_ERROR,
                        unresolved_reason="MISSING_QUESTION_DRAFT",
                        safe_message=f"Failed to load question draft from artifact store: {str(e)}"
                    )
                    
        # Check presence and schema validity
        if not draft:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INVALID_INPUT,
                unresolved_reason="MISSING_QUESTION_DRAFT",
                safe_message="No question draft artifact found in context or artifact store."
            )
            
        if not isinstance(draft, dict) or "questions" not in draft or not isinstance(draft["questions"], list):
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INVALID_JSON,
                unresolved_reason="MALFORMED_QUESTION_DRAFT",
                safe_message="Question draft is malformed (expected a JSON object with a 'questions' list)."
            )

        normalized_questions = []
        has_option_mismatch = False
        
        # Regex to match option prefix labels: e.g., 'A)', 'B.', '1 -', 'a)', etc.
        label_pattern = re.compile(r'^[A-D1-4]\s*[\)\.\-]\s*', re.IGNORECASE)

        for q in draft.get("questions", []):
            if not isinstance(q, dict):
                continue
                
            # Standardize key names
            q_id = q.get("question_id") or q.get("id") or "q_unknown"
            q_text = q.get("question_text") or q.get("question") or q.get("text") or ""
            opts = q.get("options") or q.get("choices") or []
            ca = q.get("correct_answer") or q.get("answer") or ""
            exp = q.get("explanation") or q.get("rationale") or ""
            lo_id = q.get("learning_objective_id") or context.objective_id

            # Check option count
            if len(opts) != 3:
                has_option_mismatch = True

            # Normalize options: strip leading A), B., 1., etc.
            normalized_opts = []
            for o in opts:
                if isinstance(o, str):
                    clean_opt = label_pattern.sub("", o.strip())
                    normalized_opts.append(clean_opt)
                else:
                    normalized_opts.append(str(o))

            # Normalize correct_answer to option keys 1, 2, 3
            normalized_ca = str(ca).strip().upper()
            mapping = {
                "0": "1", "1": "1", "2": "2", "3": "3", "4": "4",
                "A": "1", "B": "2", "C": "3", "D": "4",
                "a": "1", "b": "2", "c": "3", "d": "4"
            }
            if normalized_ca in mapping:
                normalized_ca = mapping[normalized_ca]

            # Preserve evidence_traceability, generation_metadata and question_type
            q_type = q.get("question_type") or q.get("type") or "conceptual"
            evidence_traceability = q.get("evidence_traceability") or {
                "evidence_chunk_ids": q.get("evidence_chunk_ids") or [],
                "evidence_source_ids": q.get("evidence_source_ids") or [],
                "claim_to_evidence_mappings": q.get("claim_to_evidence_mappings") or {}
            }
            generation_metadata = q.get("generation_metadata") or {}

            # Generate deterministic question ID if original ID is missing or invalid
            if not q_id or q_id == "q_unknown" or context.objective_id not in str(q_id):
                content_str = f"{q_text}:{','.join(normalized_opts)}"
                import hashlib
                content_hash = hashlib.sha256(content_str.encode('utf-8')).hexdigest()[:8]
                q_id = f"{context.course_config.course_id}_{context.module_id}_{context.objective_id}_q{len(normalized_questions)}_{content_hash}"

            normalized_q = {
                "question_id": str(q_id),
                "learning_objective_id": str(lo_id),
                "question_text": str(q_text),
                "options": normalized_opts,
                "correct_answer": normalized_ca,
                "explanation": str(exp),
                "question_type": str(q_type),
                "evidence_traceability": evidence_traceability,
                "generation_metadata": generation_metadata
            }
            normalized_questions.append(normalized_q)

        normalized_artifact = {
            "objective_id": context.objective_id,
            "questions": normalized_questions
        }
        context.normalized_question_artifact = normalized_artifact

        # Write stage artifact
        try:
            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="normalized_questions.json",
                content=normalized_artifact,
                approved_output_protection=context.course_config.approved_output_protection
            )
        except Exception as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INTERNAL_ERROR,
                safe_message=f"Failed to write normalized_questions artifact: {str(e)}"
            )

        context.artifact_paths[self.name.value] = artifact_path
        context.input_hashes[self.name.value] = artifact_hash

        if has_option_mismatch:
            return StageResult(
                stage=self.name,
                status=StageStatus.REPAIR_REQUIRED,
                success=False,
                failure_category=FailureCategory.INVALID_STRUCTURE,
                safe_message="One or more questions did not contain exactly 3 options. Repair required.",
                artifact_type="normalized_questions",
                artifact_path=artifact_path,
                artifact_hash=artifact_hash,
                requires_repair=True
            )

        return StageResult(
            stage=self.name,
            status=StageStatus.NORMALIZED,
            success=True,
            artifact_type="normalized_questions",
            artifact_path=artifact_path,
            artifact_hash=artifact_hash
        )
