from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple
from .enums import (
    StageName,
    StageStatus,
    FailureCategory,
    CourseType,
    CurriculumSourceType,
    SkillType,
    FormulaDecision,
)

import os

# ---------------------------------------------------------------------------
# Typed sub-structures introduced by the blueprint-contract redesign
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ApprovedEvidenceRef:
    """Immutable snapshot of one approved evidence chunk carried by a blueprint.

    Downstream stages read from blueprint.approved_evidence_snapshot; they
    must not mutate or replace context.evidence_metadata.  chunk-to-source
    relationships are explicit here.
    """
    chunk_id: str
    source_id: str
    supported_concepts: Tuple[str, ...]
    supported_formulas: Tuple[str, ...]
    relevance_score: Optional[float]
    confidence: Optional[float]


@dataclass
class EvidencedConcept:
    """A concept that is grounded in approved evidence or curriculum metadata.

    derivation must be one of:
        "evidence_heading"   – extracted from a # heading in a chunk
        "evidence_entity"    – extracted from an entity in chunk text
        "curriculum_node"    – listed explicitly in the curriculum node
    Never "synthetic".
    """
    concept_name: str
    source_chunk_ids: List[str]
    derivation: str  # "evidence_heading" | "evidence_entity" | "curriculum_node"


@dataclass
class PrerequisiteConcept:
    """A prerequisite concept with an explicit origin.

    source must be one of:
        "domain_profile"     – from the active domain profile's prerequisite map
        "evidence_explicit"  – a chunk heading/title identified as a prerequisite
        "curriculum_node"    – listed explicitly in the curriculum node
    Never derived from subject_id string contents.
    """
    concept_name: str
    source: str  # "domain_profile" | "evidence_explicit" | "curriculum_node"
    evidence_chunk_id: Optional[str] = None


@dataclass
class Misconception:
    """A misconception grounded in domain profile and concept/evidence alignment.

    Only included when it aligns with at least one required concept AND is
    supported by approved evidence or explicit domain-profile rules.
    """
    description: str
    source: str  # "domain_profile" | "evidence_explicit"
    relevance_to_objective: str   # the matched required concept name(s)


@dataclass
class FormulaRequirement:
    """A typed formula requirement carrying the full instructional contract.

    Only produced for FormulaDecision.REQUIRED_AND_SUPPORTED.
    All fields that cannot be grounded in evidence are left as empty
    strings/lists rather than invented.
    """
    canonical_name: str
    normalized_expression: str          # e.g. "HPR = (P1 - P0 + D) / P0"
    variable_definitions: List[str]     # e.g. ["P0 = beginning price", "P1 = ending price"]
    assumptions: List[str]              # e.g. ["single-period", "no taxes"]
    units_or_conventions: str           # e.g. "decimal or percentage"
    interpretation_requirement: str     # what the learner must be able to say about the result
    approved_chunk_ids: List[str]
    approved_source_ids: List[str]


@dataclass
class ComparisonDimension:
    """A pair of concepts to compare, grounded in approved evidence."""
    pair: Tuple[str, str]           # e.g. ("arithmetic mean", "geometric mean")
    grounding_chunk_ids: List[str]
    unsupported: bool = False       # True when evidence found no grounding for this pair


@dataclass
class InterpretationTarget:
    """A metric or value that must be interpreted, grounded in approved evidence."""
    metric: str
    grounding_chunk_ids: List[str]


@dataclass
class ExampleRequirement:
    """A worked or conceptual example requirement grounded in approved evidence."""
    description: str
    grounding_chunk_ids: List[str]


@dataclass
class InstructionStep:
    """One step in the recommended instruction sequence with requirement flags."""
    step: str
    required_by_skill: bool
    required_by_evidence: bool


@dataclass
class ObjectiveDemands:
    """Structured parse of what the objective statement semantically requires.

    Derived from objective_text alone – no evidence, no subject_id,
    no hardcoded domain knowledge.
    """
    verbs: List[str]
    skill_types: List[str]           # SkillType.value strings
    primary_skill: str               # SkillType.value; MIXED if len > 1
    comparison_targets: Optional[List[Tuple[str, str]]]  # pairs to compare; None if no compare verb
    interpretation_targets: Optional[List[str]]          # noun phrases to interpret; None if no interpret verb


# ---------------------------------------------------------------------------
# Existing dataclasses (unchanged public interface)
# ---------------------------------------------------------------------------

@dataclass
class CourseConfig:
    course_id: str
    course_type: CourseType
    curriculum_version: str
    curriculum_source_type: CurriculumSourceType
    curriculum_path: str
    evidence_map_path: str
    output_dir: str
    checkpoint_db_path: str
    run_id: str
    dry_run: bool = True
    write: bool = False
    resume: bool = False
    use_section_graph: bool = False
    questions_per_objective: int = 8
    lesson_model: str = "phi:latest"
    question_model: str = "phi:latest"
    repair_model: str = "phi:latest"
    critic_model: str = "phi:latest"
    provider_config: Dict[str, Any] = field(default_factory=dict)
    max_attempts_per_stage: int = 2
    max_total_repairs_per_objective: int = 3
    concurrency: int = 1
    allowed_evidence_strengths: List[str] = field(default_factory=list)
    weak_evidence_allowed: bool = False
    approved_output_protection: bool = True
    domain_profile: str = "generic"
    
    # Escalation configuration
    escalation_enabled: bool = False
    escalation_provider: Optional[str] = None
    escalation_model: Optional[str] = None
    max_escalation_attempts: int = 1
    escalation_timeout: int = 300
    escalation_cost_limit: Optional[float] = None
    
    # New Quality Architecture fields
    lesson_profile_id: str = "universal_teaching_standard"
    lesson_profile_version: str = "v1"
    question_profile_id: str = "exam_question_standard"
    question_profile_version: str = "v1"
    critic_profile_id: str = "semantic_critic_standard"
    critic_profile_version: str = "v1"
    
    model_routing_path: Optional[str] = None
    model_roles: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    profile_hashes: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        # 1. Resolve domain-specific default profiles on startup
        if self.domain_profile == "finance" or self.course_type in (CourseType.CFA, CourseType.FINANCIAL_MODELING):
            self.lesson_profile_id = "finance_teaching_profile"

        # 2. Validate and load instruction profiles on startup
        try:
            from .instruction_profile_loader import load_profile
            lp = load_profile(self.lesson_profile_id, self.lesson_profile_version)
            qp = load_profile(self.question_profile_id, self.question_profile_version)
            cp = load_profile(self.critic_profile_id, self.critic_profile_version)
            
            self.profile_hashes = {
                self.lesson_profile_id: lp.content_hash,
                self.question_profile_id: qp.content_hash,
                self.critic_profile_id: cp.content_hash
            }
        except Exception as e:
            raise ValueError(f"Failed to load/validate instruction profiles on startup: {e}")

        # 3. Resolve legacy flags into new logical roles
        default_provider = self.provider_config.get("provider", "ollama_local")
        legacy_mapping = {
            "lesson_writer": (self.lesson_model, default_provider),
            "lesson_pedagogy_critic": (self.critic_model, default_provider),
            "lesson_domain_critic": (self.critic_model, default_provider),
            "lesson_clarity_critic": (self.critic_model, default_provider),
            "lesson_repair": (self.repair_model, default_provider),
            "question_writer": (self.question_model, default_provider),
            "question_domain_critic": (self.critic_model, default_provider),
            "question_repair": (self.repair_model, default_provider)
        }
        
        for role, (model, provider) in legacy_mapping.items():
            if role not in self.model_roles:
                self.model_roles[role] = {
                    "model": model,
                    "provider": provider
                }

        # 4. Apply model routing path if provided
        if self.model_routing_path and os.path.exists(self.model_routing_path):
            try:
                import json
                import yaml
                with open(self.model_routing_path, "r", encoding="utf-8") as f:
                    content = f.read()
                if self.model_routing_path.endswith(".json"):
                    loaded_roles = json.loads(content)
                else:
                    loaded_roles = yaml.safe_load(content)
                if isinstance(loaded_roles, dict) and "roles" in loaded_roles:
                    for role, conf in loaded_roles["roles"].items():
                        if isinstance(conf, dict):
                            self.model_roles[role] = {
                                "model": conf.get("model", self.model_roles.get(role, {}).get("model")),
                                "provider": conf.get("provider", self.model_roles.get(role, {}).get("provider"))
                            }
            except Exception as e:
                print(f"Warning: failed to load model-routing file: {e}")

        # 5. Handle escalation logical role
        if self.escalation_enabled:
            role = "section_repair_escalated"
            if role not in self.model_roles:
                self.model_roles[role] = {
                    "model": self.escalation_model or self.model_roles.get("section_repair", {}).get("model", self.repair_model),
                    "provider": self.escalation_provider or self.model_roles.get("section_repair", {}).get("provider", default_provider)
                }


@dataclass
class QuestionBlueprint:
    required_question_count: int
    allowed_question_types: List[str]
    required_skill_coverage: List[str]
    misconception_targets: List[str]
    calculation_required: bool
    explanation_required: bool
    evidence_citation_required: bool
    prohibited_question_patterns: List[str]

@dataclass
class LessonBlueprint:
    required_sections: List[str]
    optional_sections: List[str]
    worked_example_count: int
    conceptual_example_count: int
    formula_section_required: bool
    misconception_section_required: bool
    summary_required: bool
    assessment_bridge_required: bool

@dataclass
class InstructionalBlueprint:
    # --- Identity / provenance (unchanged) ---
    course_id: str
    curriculum_version: str
    subject_id: str
    module_id: str
    objective_id: str
    objective_text: str

    # --- Objective semantics ---
    learning_goal: str
    objective_action_verb: str
    objective_skill_type: str

    # --- Instruction plan ---
    recommended_instruction_sequence: List[str]

    # --- Concepts & prerequisites (typed) ---
    # Public names kept the same for serialization compatibility.
    # Types changed from List[str] to typed dataclasses; downstream
    # generators that serialized via dataclasses.asdict() are unaffected.
    prerequisite_concepts: List[PrerequisiteConcept]
    core_concepts: List[EvidencedConcept]
    supporting_concepts: List[EvidencedConcept]
    common_misconceptions: List[Misconception]

    # --- Formula (typed) ---
    formula_requirements: List[FormulaRequirement]

    # --- Examples (typed) ---
    worked_example_requirements: List[ExampleRequirement]
    conceptual_example_requirements: List[ExampleRequirement]
    assessment_requirements: List[str]

    # --- Evidence (unchanged field names, typed snapshot added) ---
    evidence_strength: str
    evidence_chunk_ids: List[str]
    evidence_source_ids: List[str]

    claim_boundaries: Dict[str, List[str]]
    unsupported_or_unresolved_items: List[str]
    evidence_notes: str

    # --- Constraints (unchanged) ---
    must_include: List[str]
    must_not_claim: List[str]
    terminology_constraints: List[str]
    notation_constraints: List[str]
    scope_constraints: List[str]

    # --- Sub-blueprints ---
    question_blueprint: Dict[str, Any]
    lesson_blueprint: Dict[str, Any]

    # --- Comparison / interpretation (new typed fields) ---

    # --- Versioning (unchanged) ---
    input_hash: str
    blueprint_version: str
    created_by_stage: str
    deterministic_builder_version: str

    # --- Backward-compatible blueprint-contract extensions ---
    # These fields were added after the original public constructor was in use.
    # Keep them optional until all production callers and fixtures are migrated.
    formula_decision: FormulaDecision = FormulaDecision.NOT_RELEVANT
    approved_evidence_snapshot: Tuple[ApprovedEvidenceRef, ...] = field(default_factory=tuple)
    objective_demands: Optional[ObjectiveDemands] = None
    comparison_dimensions: Optional[List[ComparisonDimension]] = field(default_factory=list)
    interpretation_targets_typed: Optional[List[InterpretationTarget]] = field(default_factory=list)

@dataclass
class SectionPlan:
    section_id: str
    purpose: str
    required_concepts: List[str]
    evidence_packet_ids: List[str] = field(default_factory=list)
    definitions_required: List[str] = field(default_factory=list)
    intuition_goal: str = ""
    example_requirements: List[str] = field(default_factory=list)
    comparison_requirements: List[str] = field(default_factory=list)
    interpretation_requirements: List[str] = field(default_factory=list)
    misconception_requirements: List[str] = field(default_factory=list)
    expected_learner_outcome: str = ""

@dataclass
class PipelineContext:
    course_config: CourseConfig
    subject_id: Optional[str] = None
    module_id: Optional[str] = None
    objective_id: Optional[str] = None
    current_stage: StageName = StageName.LOAD_CURRICULUM
    curriculum_node: Optional[Dict[str, Any]] = None
    evidence_metadata: Optional[List[Dict[str, Any]]] = None
    evidence_strength: Optional[str] = None
    blueprint: Optional[InstructionalBlueprint] = None
    lesson_architecture: Optional['LessonArchitecture'] = None
    lesson_artifact: Optional[Dict[str, Any]] = None
    question_artifact: Optional[Dict[str, Any]] = None
    normalized_question_artifact: Optional[Dict[str, Any]] = None
    validation_results: Optional[Dict[str, Any]] = None
    repair_history: List[Dict[str, Any]] = field(default_factory=list)
    provenance_metadata: Optional[Dict[str, Any]] = None
    input_hashes: Dict[str, str] = field(default_factory=dict)
    artifact_paths: Dict[str, str] = field(default_factory=dict)
    attempt_counts: Dict[str, int] = field(default_factory=dict)
    timestamps: Dict[str, str] = field(default_factory=dict)
    latest_result: Optional['StageResult'] = None

    # --- Section Graph Artifacts ---
    concept_packets: Dict[str, Any] = field(default_factory=dict)
    objective_demands_artifact: Optional[Dict[str, Any]] = None
    section_plan: List[SectionPlan] = field(default_factory=list)
    section_candidates: Dict[str, Any] = field(default_factory=dict)
    accepted_sections: Dict[str, Any] = field(default_factory=dict)
    section_review_results: Dict[str, Any] = field(default_factory=dict)
    section_repair_history: Dict[str, List[Any]] = field(default_factory=dict)
    assembled_lesson: Optional[Dict[str, Any]] = None

@dataclass
class StageResult:
    stage: StageName
    status: StageStatus
    success: bool
    failure_category: Optional[FailureCategory] = None
    safe_message: Optional[str] = None
    artifact_type: Optional[str] = None
    artifact_path: Optional[str] = None
    artifact_hash: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    next_stage_hint: Optional[StageName] = None
    retryable: bool = False
    requires_repair: bool = False
    unresolved_reason: Optional[str] = None

@dataclass
class ArtifactRecord:
    artifact_id: str
    course_id: str
    curriculum_version: str
    subject_id: Optional[str]
    module_id: Optional[str]
    objective_id: Optional[str]
    stage: StageName
    schema_version: str
    prompt_version: str
    provider: str
    model: str
    input_hash: str
    output_hash: str
    status: StageStatus
    path: str
    created_at: str

@dataclass
class StageState:
    run_id: str
    provider: str
    model: str
    course_id: str
    subject_id: Optional[str]
    module_id: Optional[str]
    objective_id: Optional[str]
    stage: StageName
    status: StageStatus
    attempt_count: int
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    failure_category: Optional[FailureCategory] = None
    artifact_path: Optional[str] = None
    artifact_hash: Optional[str] = None
    input_hash: Optional[str] = None

@dataclass
class CoverageRecord:
    objective_id: str
    concept: Optional[str] = None
    lesson_explanation: Optional[str] = None
    definition: Optional[str] = None
    formula: Optional[str] = None
    intuition: Optional[str] = None
    worked_example: Optional[str] = None
    guided_question: Optional[str] = None
    independent_question: Optional[str] = None
    misconception_check: Optional[str] = None
    recap: Optional[str] = None
    practice_question_count: int = 0
    status: str = "PENDING"

@dataclass
class BatchRunState:
    run_id: str
    course_id: str
    subject_id: str
    module_id: str
    objective_id: str
    attempt_count: int
    final_stage: str
    final_status: str
    reason_code: Optional[str] = None
    artifact_hash: Optional[str] = None
    publication_eligibility: bool = False
    export_status: str = "PENDING"

@dataclass
class LessonArchitecture:
    course_id: str
    curriculum_version: str
    subject_id: str
    module_id: str
    objective_id: str
    objective_text: str
    objective_skill_type: str
    required_concepts: List[str]
    supporting_concepts: List[str]
    concept_dependency_order: List[str]
    definitions_to_teach: List[str]
    comparisons_to_make: List[str]
    formulas_to_explain: List[str]
    assumptions_to_state: List[str]
    worked_examples_required: List[str]
    conceptual_examples_required: List[str]
    interpretations_required: List[str]
    realistic_misconceptions: List[str]
    prohibited_neighboring_concepts: List[str]
    required_summary_points: List[str]
    visual_aid_specifications: List[str]
    assessment_bridge: List[str]
    section_evidence_mappings: Dict[str, List[str]]
    input_hash: str
    architecture_version: str = "1.0.0"
    created_by_stage: str = "build_lesson_architecture"
