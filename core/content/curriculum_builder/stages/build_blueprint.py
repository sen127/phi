import os
import json
import re
import hashlib
import dataclasses
from enum import Enum
from typing import Dict, List, Any, Optional

from ..enums import StageName, StageStatus, FailureCategory, SkillType
from ..models import PipelineContext, StageResult, QuestionBlueprint, LessonBlueprint, InstructionalBlueprint
from ..stage import StageDependencies, StageExecutionError
from ..registry import register_stage

VERB_TO_SKILL = {
    "calculate": SkillType.CALCULATION,
    "describe": SkillType.CONCEPTUAL_EXPLANATION,
    "explain": SkillType.CONCEPTUAL_EXPLANATION,
    "define": SkillType.CONCEPTUAL_EXPLANATION,
    "demonstrate": SkillType.CONCEPTUAL_EXPLANATION,
    "compare": SkillType.COMPARISON,
    "contrast": SkillType.COMPARISON,
    "distinguish": SkillType.COMPARISON,
    "interpret": SkillType.INTERPRETATION,
    "evaluate": SkillType.EVALUATION,
    "identify": SkillType.IDENTIFICATION,
}


def to_json_safe(value: Any) -> Any:
    """Recursively convert dataclass output into JSON-serializable primitives."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {key: to_json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [to_json_safe(item) for item in value]
    return value


def parse_objective_verb_and_skill(statement: str):
    statement_lower = statement.lower()
    
    matched_verbs = []
    matched_skills = set()
    
    for verb, skill in VERB_TO_SKILL.items():
        pattern = r'\b' + re.escape(verb) + r'\b'
        if re.search(pattern, statement_lower):
            matched_verbs.append(verb)
            matched_skills.add(skill)
            
    matched_verbs.sort()
    
    if not matched_verbs:
        primary_verb = "unknown"
        skill_type = SkillType.UNKNOWN
    elif len(matched_skills) > 1:
        primary_verb = "/".join(matched_verbs)
        skill_type = SkillType.MIXED
    else:
        primary_verb = matched_verbs[0]
        skill_type = list(matched_skills)[0]
        
    return primary_verb, skill_type.value

def fetch_evidence_chunk_details(context: PipelineContext) -> List[Dict[str, Any]]:
    mappings = context.evidence_metadata or []
    chunk_ids = []
    for m in mappings:
        chunk_ids.extend(m.get("evidence_chunk_ids", []))
        
    if not chunk_ids:
        return []
        
    db_path = context.course_config.provider_config.get("db_path", "phi.duckdb")
    if not os.path.exists(db_path):
        possible_paths = [
            db_path,
            "core/db/phi.duckdb",
            "../db/phi.duckdb",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "db", "phi.duckdb"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "db", "phi.duckdb")
        ]
        for p in possible_paths:
            if os.path.exists(p):
                db_path = p
                break
                
    if not os.path.exists(db_path):
        return []
        
    try:
        import duckdb
        conn = duckdb.connect(db_path, read_only=True)
        placeholders = ",".join("?" for _ in chunk_ids)
        sql = f"""
            SELECT c.chunk_id, c.doc_id, c.text, d.path, d.title
            FROM chunks c
            JOIN documents d ON c.doc_id = d.doc_id
            WHERE c.chunk_id IN ({placeholders})
        """
        rows = conn.execute(sql, chunk_ids).fetchall()
        conn.close()
        
        details = []
        for r in rows:
            details.append({
                "chunk_id": r[0],
                "doc_id": r[1],
                "text": r[2],
                "path": r[3],
                "title": r[4]
            })
        return details
    except Exception:
        return []

def is_taxonomy_metadata(concept: str) -> bool:
    val = concept.strip().lower()
    taxonomy_terms = {
        "quant", "eco", "quants", "quants, eco", "quant, eco", 
        "quantitative methods", "economics", "finance", "portfolio management", 
        "equity", "fixed income", "derivatives", "alternative investments", "corporate issuers"
    }
    if val in taxonomy_terms:
        return True
    parts = [p.strip() for p in val.split(",")]
    if len(parts) > 1 and all(p in {"quant", "eco", "quants", "economics", "quant methods"} for p in parts):
        return True
    return False

def is_source_or_prerequisite_document(concept: str) -> bool:
    val = concept.strip().lower()
    if "cfa-program" in val or "prereqread" in val or "prereq" in val or val.endswith(".pdf") or val.endswith(".epub"):
        return True
    return False

def is_prerequisite_concept(concept: str) -> bool:
    val = concept.strip().lower()
    prereq_terms = {
        "financial statement analysis", "financial statements", "time value of money",
        "basic algebra", "probability concepts", "core financial terminology",
        "assets", "liabilities", "equity", "balance sheet"
    }
    if val in prereq_terms:
        return True
    return False

def is_chunk_relevant(objective_text: str, chunk_text: str, chunk_title: str) -> bool:
    objective_lower = objective_text.lower()
    chunk_text_lower = chunk_text.lower()
    chunk_title_lower = chunk_title.lower()
    
    # Clean stop words from objective to find key search terms
    stopwords = {
        "describe", "compare", "interpret", "calculate", "explain", "identify",
        "evaluate", "define", "demonstrate", "and", "the", "for", "with", "from",
        "into", "their", "under", "about", "of", "in", "to", "a", "an", "is", "are"
    }
    words = re.findall(r'\b[a-zA-Z]{3,}\b', objective_lower)
    key_terms = [w for w in words if w not in stopwords]
    
    # Special case: returns objective versus financial statement/accounting chunks
    if "return" in key_terms and not any(term in chunk_text_lower or term in chunk_title_lower for term in ["return", "mean", "compound", "hpr", "yield"]):
        if any(fsa_term in chunk_text_lower or fsa_term in chunk_title_lower for fsa_term in ["asset", "liability", "equity", "financial statement", "balance sheet"]):
            return False
            
    if not key_terms:
        return True
        
    has_term_overlap = any(term in chunk_text_lower or term in chunk_title_lower for term in key_terms)
    
    if "returns" in key_terms or "return" in key_terms:
        if any(term in chunk_text_lower or term in chunk_title_lower for term in ["return", "hpr", "mean", "rate of return"]):
            has_term_overlap = True
            
    return has_term_overlap

def extract_evidence_concept_phrases(text: str) -> List[str]:
    """Extract concise concept labels explicitly present in plain-text evidence."""
    concepts: List[str] = []

    ignored_headings = {
        "introduction",
        "learning module",
        "module quiz",
        "appropriate uses",
        "summary",
        "conclusion",
        "references",
        "index",
        "glossary",
    }

    # Prepositions and conjunctions that indicate a fragment rather than a complete concept
    FRAGMENT_MARKERS = {"their", "of", "and", "the", "for", "with", "from", "into", "under", "about", "in", "to", "a", "an", "is", "are", "various", "more", "specific"}

    # Pattern for Multiple Choice Options (e.g., "A. 3.74", "B. 25%", "C 1.0")
    MCQ_PATTERN = re.compile(r"^[A-D][\.\s]\s*\d+", re.IGNORECASE)

    for raw_line in text.splitlines():
        line = " ".join(raw_line.strip().split())
        if not line or len(line) < 4 or len(line) > 80:
            continue

        # Reject lines that look like Multiple Choice Options
        if MCQ_PATTERN.match(line):
            continue

        normalized = line.lower().strip(" .:")
        
        # Reject assessment labels and generic navigational text
        if any(label in normalized for label in ["module quiz", "check your understanding", "question", "assessment", "quiz"]):
            continue
            
        if normalized in ignored_headings:
            continue
        if "© cfa institute" in normalized or "for candidate use only" in normalized:
            continue

        words = line.split()
        if not words:
            continue
            
        # Reject fragments starting or ending with prepositions/conjunctions
        if words[0].lower() in FRAGMENT_MARKERS or words[-1].lower() in FRAGMENT_MARKERS:
            continue

        # Plain-text PDF section headings are often uppercase rather than Markdown.
        if (
            2 <= len(words) <= 8
            and line.upper() == line
            and any(ch.isalpha() for ch in line)
        ):
            concepts.append(line.title())
            continue

        # Short labeled terms such as "Arithmetic mean." or "Geometric mean."
        labeled_term = re.match(
            r"^([A-Za-z][A-Za-z\- ]{2,50}?"
            r"(?:mean|return|returns|rate|yield|gain|loss|measures))\s*[\.:]",
            line,
            flags=re.IGNORECASE,
        )
        if labeled_term:
            concepts.append(labeled_term.group(1).strip().title())

    # Explicit comparison concepts supported by the evidence text.
    comparison_phrases = [
        "gross versus net returns",
        "pre-tax and after-tax returns",
        "nominal and real returns",
        "capital gain or loss",
        "cash dividends or interest payments",
        "holding period returns",
        "continuously compounded returns",
    ]

    lowered = text.lower()
    for phrase in comparison_phrases:
        if phrase in lowered:
            concepts.append(phrase.title())

    return concepts


def extract_concepts(context: PipelineContext, chunk_details: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Extract concepts and map them to their supporting chunk IDs."""
    concept_to_chunks = {}
    
    # Prepositions and conjunctions that indicate a fragment
    FRAGMENT_MARKERS = {"their", "of", "and", "the", "for", "with", "from", "into", "under", "about", "in", "to", "a", "an", "is", "are", "various", "more", "specific"}

    # helper to add concepts with evidence
    def add_concept(name, chunk_id):
        # Strip common Markdown/PDF markers including #
        c_clean = name.strip().strip(".*_()[]{}#").strip()
        if not c_clean or len(c_clean) < 4:
            return
            
        if is_taxonomy_metadata(c_clean) or is_source_or_prerequisite_document(c_clean) or is_prerequisite_concept(c_clean):
            return

        words = c_clean.split()
        if not words:
            return
            
        # Reject MCQ options and purely numeric concepts
        if re.match(r"^[A-D][\.\s]\s*\d+", c_clean, re.IGNORECASE):
            return
        if not any(ch.isalpha() for ch in c_clean):
            return

        # Reject fragments starting or ending with prepositions/conjunctions
        if words[0].lower() in FRAGMENT_MARKERS or words[-1].lower() in FRAGMENT_MARKERS:
            return
            
        if any(label in c_clean.lower() for label in ["module quiz", "check your understanding", "question", "assessment", "quiz"]):
            return

        # Normalize to Title Case for consistent mapping
        c_norm = c_clean.title()

        if c_norm not in concept_to_chunks:
            concept_to_chunks[c_norm] = []
        if chunk_id:
            concept_to_chunks[c_norm].append(chunk_id)

    # 1. Start with curriculum node concepts (if they exist)
    node = context.curriculum_node or {}
    target_node_concepts = []
    if "concepts" in node and isinstance(node["concepts"], list):
        for c in node["concepts"]:
            target_node_concepts.append(c.strip())
            
    # 2. Extract from evidence chunks
    for detail in chunk_details:
        chunk_id = detail.get("chunk_id")
        detail_text = detail.get("text", "")
        detail_text_lower = detail_text.lower()
        
        # Skip chunks that look like quiz questions
        if any(q_marker in detail_text.lower() for q_marker in ["which of the following", "correct answer:", "explanation:"]):
            continue
            
        # Ground node concepts if present in this chunk
        for target in target_node_concepts:
            if target.lower() in detail_text_lower:
                add_concept(target, chunk_id)

        # Document titles as concepts
        doc_title = detail.get("title", "")
        if doc_title:
            add_concept(doc_title, chunk_id)
            
        # Extracted phrases from text
        for phrase in extract_evidence_concept_phrases(detail_text):
            add_concept(phrase, chunk_id)

        # Markdown headings as concepts
        for line in detail_text.split("\n"):
            line = line.strip()
            if line.startswith("#"):
                hdr = line.lstrip("#").strip()
                add_concept(hdr, chunk_id)
                    
    # Filter: concepts must have at least one substantive claim with direct evidence support
    supported_concepts = {name: sorted(list(set(chunks))) for name, chunks in concept_to_chunks.items() if chunks}
    
    # Fallback for when we don't have chunk text (e.g. legacy tests without DB)
    # OR if everything was filtered out but we have evidence metadata
    if not supported_concepts:
        fallback_name = node.get("learning_module_title") or node.get("subject_title") or "Financial Concepts"
        
        # Assign all approved chunks from metadata to the fallback or node concepts
        all_approved_chunks = []
        for m in (context.evidence_metadata or []):
            all_approved_chunks.extend(m.get("evidence_chunk_ids", []))
        all_approved_chunks = sorted(list(set(all_approved_chunks)))
        
        if all_approved_chunks:
            # If node had concepts, use them
            if "concepts" in node and isinstance(node["concepts"], list) and node["concepts"]:
                for c in node["concepts"]:
                    c_clean = c.strip().strip(".*_()[]{}").strip()
                    words = c_clean.split()
                    if c_clean and len(c_clean) > 3 and words and words[0].lower() not in FRAGMENT_MARKERS and words[-1].lower() not in FRAGMENT_MARKERS:
                         supported_concepts[c_clean] = all_approved_chunks
            else:
                supported_concepts[fallback_name] = all_approved_chunks
                
    return supported_concepts


def compute_input_hash(context: PipelineContext) -> str:
    state_desc = {
        "course_id": context.course_config.course_id,
        "curriculum_version": context.course_config.curriculum_version,
        "curriculum_path": context.course_config.curriculum_path,
        "evidence_map_path": context.course_config.evidence_map_path,
        "lesson_model": context.course_config.lesson_model,
        "question_model": context.course_config.question_model,
        "provider": context.course_config.provider_config.get("provider", "ollama_local"),
        "profile_hashes": getattr(context.course_config, "profile_hashes", {}),
        "previous_hashes": {k: v for k, v in context.input_hashes.items()}
    }
    s = json.dumps(state_desc, sort_keys=True)
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


@register_stage(StageName.BUILD_BLUEPRINT)
class BuildBlueprintStage:
    name = StageName.BUILD_BLUEPRINT

    def execute(
        self,
        context: PipelineContext,
        dependencies: StageDependencies,
    ) -> StageResult:
        # Validate required inputs from preceding stages
        node = context.curriculum_node
        if not node:
            return StageResult(
                stage=self.name,
                status=StageStatus.UNRESOLVED,
                success=False,
                failure_category=FailureCategory.INVALID_INPUT,
                safe_message="Missing curriculum node in pipeline context."
            )
            
        objective_text = node.get("statement", "")
        if not objective_text:
            return StageResult(
                stage=self.name,
                status=StageStatus.UNRESOLVED,
                success=False,
                failure_category=FailureCategory.INVALID_INPUT,
                safe_message="Missing or empty objective statement in curriculum node."
            )
            
        evidence_strength = context.evidence_strength
        if not evidence_strength:
            return StageResult(
                stage=self.name,
                status=StageStatus.UNRESOLVED,
                success=False,
                failure_category=FailureCategory.MISSING_EVIDENCE,
                safe_message="Missing evidence strength classification in pipeline context."
            )
            
        if context.evidence_metadata is None:
            return StageResult(
                stage=self.name,
                status=StageStatus.UNRESOLVED,
                success=False,
                failure_category=FailureCategory.MISSING_EVIDENCE,
                safe_message="Missing evidence metadata mappings in pipeline context."
            )
            
        # Hard check for unsupported evidence strength
        if evidence_strength == "unsupported":
            return StageResult(
                stage=self.name,
                status=StageStatus.UNRESOLVED,
                success=False,
                failure_category=FailureCategory.INSUFFICIENT_EVIDENCE,
                unresolved_reason="UNSUPPORTED_EVIDENCE",
                safe_message="Evidence is unsupported. Cannot proceed."
            )
            
        # Hard check for weak evidence strength when not allowed
        if evidence_strength == "weak" and not context.course_config.weak_evidence_allowed:
            return StageResult(
                stage=self.name,
                status=StageStatus.UNRESOLVED,
                success=False,
                failure_category=FailureCategory.INSUFFICIENT_EVIDENCE,
                unresolved_reason="WEAK_EVIDENCE_BLOCKED",
                safe_message="Weak evidence is blocked by default configuration."
            )

        # Parse objective verb and determine skill type
        primary_verb, skill_type = parse_objective_verb_and_skill(objective_text)
        
        # Load evidence chunk details
        raw_chunk_details = fetch_evidence_chunk_details(context)
        
        # Apply evidence relevance checks
        if raw_chunk_details:
            chunk_details = [detail for detail in raw_chunk_details if is_chunk_relevant(objective_text, detail.get("text", ""), detail.get("title", ""))]
            evidence_chunk_ids = sorted(list(set(detail["chunk_id"] for detail in chunk_details)))
            evidence_source_ids = sorted(list(set(str(detail["doc_id"]) for detail in chunk_details)))
        else:
            chunk_details = []
            chunk_ids = []
            doc_ids = []
            for m in context.evidence_metadata:
                chunk_ids.extend(m.get("evidence_chunk_ids", []))
                doc_ids.extend([str(i) for i in m.get("evidence_document_ids", [])])
            evidence_chunk_ids = sorted(list(set(chunk_ids)))
            evidence_source_ids = sorted(list(set(doc_ids)))
        
        # Extract core instructional concepts and their evidence mappings
        # core_concepts is now List[EvidencedConcept]
        from ..models import EvidencedConcept
        concept_to_chunks = extract_concepts(context, chunk_details)
        core_concepts = sorted([
            EvidencedConcept(
                concept_name=name,
                source_chunk_ids=chunks,
                derivation="evidence_entity" # Default for extracted
            )
            for name, chunks in concept_to_chunks.items()
        ], key=lambda x: x.concept_name)
        supporting_concepts = []
        
        # Extract prerequisite concepts dynamically
        prereqs = []
        for detail in raw_chunk_details:
            doc_title = detail.get("title", "")
            if is_prerequisite_concept(doc_title):
                prereqs.append(doc_title)
            for line in detail.get("text", "").split("\n"):
                line = line.strip()
                if line.startswith("#"):
                    hdr = line.lstrip("#").strip()
                    if is_prerequisite_concept(hdr):
                        prereqs.append(hdr)
        prerequisite_concepts = sorted(list(set(prereqs)))
        
        # Build an approved local evidence view without mutating upstream evidence state.
        approved_chunks = set(evidence_chunk_ids)
        approved_sources = set(evidence_source_ids)
        filtered_metadata = []
        for m in context.evidence_metadata:
            m_copy = dict(m)
            m_copy["evidence_chunk_ids"] = [
                cid for cid in m.get("evidence_chunk_ids", []) if cid in approved_chunks
            ]
            m_copy["evidence_document_ids"] = [
                sid for sid in m.get("evidence_document_ids", []) if str(sid) in approved_sources
            ]
            m_copy["evidence_source_ids"] = list(m_copy["evidence_document_ids"])
            if m_copy["evidence_chunk_ids"]:
                filtered_metadata.append(m_copy)
        
        # Check evidence references present if required
        if evidence_strength in ["strong", "moderate", "weak"] and not evidence_chunk_ids:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.PROVENANCE_FAILURE,
                safe_message="No evidence chunk references found for supported evidence strength."
            )
            
        # Formula detection
        has_formula_notation = False
        formula_names = []
        FORMULA_PATTERNS = {
            "holding period return": ["hpr", "holding period return"],
            "arithmetic mean": ["arithmetic mean", "mean return"],
            "geometric mean": ["geometric mean", "geometric return"],
            "variance": ["variance", "deviation"],
            "standard deviation": ["standard deviation", "σ"],
            "covariance": ["covariance"],
            "correlation": ["correlation", "ρ"],
            "expected return": ["expected return", "e(r)"],
            "present value": ["present value", "pv ="],
            "future value": ["future value", "fv ="],
            "capm": ["capm", "capital asset pricing model"],
            "gordon growth": ["gordon growth", "dividend discount model"],
        }
        
        all_chunk_text = " ".join([d["text"] for d in chunk_details]).lower()

        for name, keywords in FORMULA_PATTERNS.items():
            if any(kw in all_chunk_text for kw in keywords):
                formula_names.append(name)

        # Formula instruction is activated only by a named, evidence-backed formula.
        has_formula_notation = bool(formula_names)
            
        formula_names = sorted(list(set(formula_names)))
        
        # Calculation validation
        is_calculation_objective = (skill_type == SkillType.CALCULATION.value or "calculate" in primary_verb.split("/"))
        
        # --- DERIVATION CONSISTENCY RULE ---
        # Formula section is required if we have named formulas OR it's a calculation objective with notation,
        # but only if evidence is not weak.
        formula_section_required = (len(formula_names) > 0 or (is_calculation_objective and has_formula_notation)) and evidence_strength != "weak"
        
        # Resolve formula consistency deterministically (Part 6)
        from ..enums import FormulaDecision
        if formula_section_required:
            # If formulas are required and evidence exists, decision must NOT be NOT_RELEVANT
            formula_decision = FormulaDecision.REQUIRED_AND_SUPPORTED
        else:
            # If no formula evidence, requirements must block rather than contradict
            formula_decision = FormulaDecision.NOT_RELEVANT
            formula_names = []
        # -----------------------------------

        unresolved_items = []
        must_not_claim_list = []
        
        if is_calculation_objective and not has_formula_notation:
            unresolved_msg = "Calculation objective lacks supported formula evidence."
            unresolved_items.append(unresolved_msg)
            
            # If weak evidence is NOT allowed, we block
            if not context.course_config.weak_evidence_allowed:
                return StageResult(
                    stage=self.name,
                    status=StageStatus.UNRESOLVED,
                    success=False,
                    failure_category=FailureCategory.INSUFFICIENT_EVIDENCE,
                    unresolved_reason="MISSING_FORMULA_EVIDENCE",
                    safe_message=unresolved_msg
                )
            else:
                # If weak evidence IS allowed, we proceed with restricted claims
                must_not_claim_list.append("do not claim any specific mathematical formula since formula evidence is missing")
        
        # Deterministic sequence mapping
        if skill_type == SkillType.CALCULATION.value:
            sequence = [
                "define variables",
                "explain formula meaning",
                "state assumptions",
                "show substitution",
                "calculate step by step",
                "interpret result",
                "identify common calculation errors"
            ]
        elif skill_type == SkillType.CONCEPTUAL_EXPLANATION.value:
            sequence = [
                "define the concept",
                "explain intuition",
                "explain mechanism",
                "provide grounded example",
                "contrast with related concepts",
                "address misconceptions",
                "summarize decision relevance"
            ]
        elif skill_type == SkillType.COMPARISON.value:
            sequence = [
                "define both concepts",
                "establish comparison dimensions",
                "compare similarities",
                "compare differences",
                "explain when each applies",
                "provide a decision-oriented example",
                "address common confusion"
            ]
        elif skill_type == SkillType.INTERPRETATION.value:
            sequence = [
                "define the metric or context",
                "explain significance of levels/thresholds",
                "analyze specific cases",
                "provide grounded example",
                "explain decision implications"
            ]
        elif skill_type == SkillType.EVALUATION.value:
            sequence = [
                "state criteria or framework",
                "assess inputs or situation",
                "apply evaluation criteria",
                "compare alternatives",
                "draw grounded conclusion"
            ]
        elif skill_type == SkillType.IDENTIFICATION.value:
            sequence = [
                "define target category",
                "recognize characteristic features",
                "distinguish from non-examples",
                "confirm categorization"
            ]
        elif skill_type == SkillType.MIXED.value:
            sequence = [
                "introduce combined objectives",
                "address conceptual foundation",
                "apply relevant methods or calculations",
                "compare and contrast aspects",
                "synthesize results"
            ]
        else:
            sequence = [
                "introduce objective topic",
                "explain primary elements",
                "provide grounded explanation",
                "summarize key takeaways"
            ]
            
        # Handle weak or moderate evidence limitations
        must_include_list = []
        if evidence_strength == "weak":
            unresolved_items.append("Evidence is weak; restricting blueprint detail.")
            must_not_claim_list.append("do not claim details, formulas, or conclusions not explicitly grounded in weak evidence")
            worked_example_count = 0
            conceptual_example_count = 0
            misconception_section_required = False
        else:
            if formula_section_required:
                must_include_list.append("Formula definition and equation")
                if is_calculation_objective:
                    must_include_list.append("Walkthrough step-by-step substitution")
            if any(v in objective_text.lower() for v in ["compare", "contrast", "distinguish"]):
                must_include_list.append("Comparison dimensions or matrix table")
            if any(v in objective_text.lower() for v in ["interpret", "evaluate"]):
                must_include_list.append("Contextual interpretation or application guidelines")
            if any(v in objective_text.lower() for v in ["describe", "explain", "define"]):
                must_include_list.append("Conceptual definitions of core elements")
                
            if evidence_strength == "moderate":
                unresolved_items.append("Evidence is moderate; restricts unsupported details.")
                must_not_claim_list.append("do not claim advanced portfolio implications beyond provided scope")
                worked_example_count = 1 if formula_section_required else 0
                conceptual_example_count = 1
                misconception_section_required = True
            else: # strong
                worked_example_count = 2 if formula_section_required else 0
                conceptual_example_count = 2
                misconception_section_required = True

        # Misconceptions (stable sorting)
        common_misconceptions = []
        if skill_type == SkillType.CALCULATION.value:
            common_misconceptions = ["Confusing annual vs period returns", "Incorrect order of operations in formulas"]
        elif skill_type == SkillType.COMPARISON.value:
            common_misconceptions = ["Treating distinct metrics as identical", "Ignoring boundary conditions of models"]
        else:
            common_misconceptions = ["Misinterpreting core definitions"]
            if "correlation" in objective_text.lower() or "causation" in objective_text.lower():
                common_misconceptions.append("Confusing correlation with causation")
        common_misconceptions = sorted(list(set(common_misconceptions)))
        
        # Build blueprints
        q_count = context.course_config.questions_per_objective
        qbp = QuestionBlueprint(
            required_question_count=q_count,
            allowed_question_types=["multiple_choice"],
            required_skill_coverage=[skill_type],
            misconception_targets=common_misconceptions,
            calculation_required=is_calculation_objective and has_formula_notation,
            explanation_required=not is_calculation_objective,
            evidence_citation_required=True,
            prohibited_question_patterns=sorted(["all of the above", "none of the above", "four options"])
        )
        
        req_sections = ["Introduction", "Core Concepts", "Examples", "Summary"]
        lbp = LessonBlueprint(
            required_sections=sorted(req_sections),
            optional_sections=sorted(["Advanced Topics"]),
            worked_example_count=worked_example_count,
            conceptual_example_count=conceptual_example_count,
            formula_section_required=formula_section_required,
            misconception_section_required=misconception_section_required,
            summary_required=True,
            assessment_bridge_required=True
        )
        
        # claim_boundaries is now mapped from EvidencedConcept
        claim_boundaries = {
            c.concept_name: c.source_chunk_ids
            for c in core_concepts
        }
        
        # Build raw blueprint model
        learning_goal = f"Understand how to {objective_text}"
        blueprint_version = "1.0.0"
        deterministic_builder_version = "1.0.0"
        
        stage_input_hash = compute_input_hash(context)
        
        blueprint = InstructionalBlueprint(
            course_id=context.course_config.course_id,
            curriculum_version=context.course_config.curriculum_version,
            subject_id=context.subject_id,
            module_id=context.module_id,
            objective_id=context.objective_id,
            objective_text=objective_text,
            learning_goal=learning_goal,
            objective_action_verb=primary_verb,
            objective_skill_type=skill_type,
            recommended_instruction_sequence=sequence,
            prerequisite_concepts=prerequisite_concepts,
            core_concepts=core_concepts,
            supporting_concepts=supporting_concepts,
            common_misconceptions=common_misconceptions,
            formula_requirements=formula_names,
            worked_example_requirements=sorted(["Provide steps for calculations"]) if is_calculation_objective else sorted(["Provide contextual application example"]),
            conceptual_example_requirements=sorted(["Apply concept in professional context"]),
            assessment_requirements=sorted(["Require evidence citations in answer keys"]),
            evidence_strength=evidence_strength,
            evidence_chunk_ids=evidence_chunk_ids,
            evidence_source_ids=evidence_source_ids,
            claim_boundaries=claim_boundaries,
            unsupported_or_unresolved_items=sorted(unresolved_items),
            evidence_notes=f"Evidence strength is {evidence_strength}.",
            must_include=sorted(must_include_list),
            must_not_claim=sorted(must_not_claim_list),
            terminology_constraints=sorted(["Follow standard curriculum terminology"]),
            notation_constraints=sorted(["Use standard algebraic notation"]),
            scope_constraints=sorted(["Focus only on elements supported by the evidence"]),
            question_blueprint=dataclasses.asdict(qbp),
            lesson_blueprint=dataclasses.asdict(lbp),
            input_hash=stage_input_hash,
            blueprint_version=blueprint_version,
            created_by_stage=self.name.value,
            deterministic_builder_version=deterministic_builder_version,
            formula_decision=formula_decision
        )
        
        # Deterministic consistency checks (Part 6)
        # 1. BLUEPRINT_FORMULA_CONTRADICTION
        # - formula requirement exists but formula section is disabled
        if blueprint.formula_requirements and not lbp.formula_section_required:
            return StageResult(
                stage=self.name,
                status=StageStatus.UNRESOLVED,
                success=False,
                failure_category=FailureCategory.BLUEPRINT_FORMULA_CONTRADICTION,
                unresolved_reason="BLUEPRINT_FORMULA_CONTRADICTION",
                safe_message="Formula requirements exist but formula section is disabled in lesson blueprint."
            )
        # - question requirements inconsistent with lesson requirements
        if qbp.calculation_required and not lbp.formula_section_required:
            return StageResult(
                stage=self.name,
                status=StageStatus.UNRESOLVED,
                success=False,
                failure_category=FailureCategory.BLUEPRINT_FORMULA_CONTRADICTION,
                unresolved_reason="BLUEPRINT_FORMULA_CONTRADICTION",
                safe_message="Question requires calculation but lesson formula section is disabled."
            )
        # - worked examples requested without formula section enabled
        if lbp.worked_example_count > 0 and not lbp.formula_section_required:
            return StageResult(
                stage=self.name,
                status=StageStatus.UNRESOLVED,
                success=False,
                failure_category=FailureCategory.BLUEPRINT_FORMULA_CONTRADICTION,
                unresolved_reason="BLUEPRINT_FORMULA_CONTRADICTION",
                safe_message="Worked examples requested but lesson formula section is disabled."
            )

        # 2. BLUEPRINT_MISCONCEPTION_MISALIGNED
        # - misconception unrelated to the objective
        for misc in blueprint.common_misconceptions:
            misc_lower = misc.lower()
            if ("correlation" in misc_lower or "causation" in misc_lower) and not ("correlation" in objective_text.lower() or "causation" in objective_text.lower()):
                return StageResult(
                    stage=self.name,
                    status=StageStatus.UNRESOLVED,
                    success=False,
                    failure_category=FailureCategory.BLUEPRINT_MISCONCEPTION_MISALIGNED,
                    unresolved_reason="BLUEPRINT_MISCONCEPTION_MISALIGNED",
                    safe_message=f"Misconception '{misc}' is unrelated to objective '{objective_text}'."
                )

        # 3. BLUEPRINT_TOO_GENERIC
        # - empty must_include for a multi-verb objective
        verbs = [v for v in VERB_TO_SKILL.keys() if v in objective_text.lower()]
        if len(verbs) > 1 and not blueprint.must_include and evidence_strength != "weak":
            return StageResult(
                stage=self.name,
                status=StageStatus.UNRESOLVED,
                success=False,
                failure_category=FailureCategory.BLUEPRINT_TOO_GENERIC,
                unresolved_reason="BLUEPRINT_TOO_GENERIC",
                safe_message="Multi-verb objective has an empty must_include list."
            )
        # - generic placeholder concepts
        for c in blueprint.core_concepts:
            name = c.concept_name.lower()
            if any(p in name for p in ["apply concept", "placeholder", "tbd", "todo", "generic"]):
                return StageResult(
                    stage=self.name,
                    status=StageStatus.UNRESOLVED,
                    success=False,
                    failure_category=FailureCategory.BLUEPRINT_TOO_GENERIC,
                    unresolved_reason="BLUEPRINT_TOO_GENERIC",
                    safe_message=f"Core concept contains generic placeholder: '{c.concept_name}'."
                )
        # - unsupported prerequisite concepts
        for prereq in blueprint.prerequisite_concepts:
            if "cfa-program" in prereq.lower() or prereq.endswith(".pdf") or prereq.endswith(".epub"):
                return StageResult(
                    stage=self.name,
                    status=StageStatus.UNRESOLVED,
                    success=False,
                    failure_category=FailureCategory.BLUEPRINT_TOO_GENERIC,
                    unresolved_reason="BLUEPRINT_TOO_GENERIC",
                    safe_message=f"Prerequisite concept contains unsupported document reference: '{prereq}'."
                )

        # 4. BLUEPRINT_REQUIRED_CONCEPTS_EMPTY
        # - only broad module title used as the sole core concept
        module_title = node.get("learning_module_title")
        if len(blueprint.core_concepts) == 1 and module_title and blueprint.core_concepts[0].concept_name.lower().strip() == module_title.lower().strip() and chunk_details:
            return StageResult(
                stage=self.name,
                status=StageStatus.UNRESOLVED,
                success=False,
                failure_category=FailureCategory.BLUEPRINT_REQUIRED_CONCEPTS_EMPTY,
                unresolved_reason="BLUEPRINT_REQUIRED_CONCEPTS_EMPTY",
                safe_message="Only the broad module title is used as the sole core concept."
            )

        # 5. BLUEPRINT_COMPARISON_DIMENSIONS_MISSING
        # - required comparison objective without comparison dimensions
        is_comparison_objective = any(v in objective_text.lower() for v in ["compare", "contrast", "distinguish"])
        if is_comparison_objective and evidence_strength != "weak":
            has_comparison_dim = any("comparison" in item.lower() or "matrix" in item.lower() or "dimension" in item.lower() for item in blueprint.must_include)
            if not has_comparison_dim:
                return StageResult(
                    stage=self.name,
                    status=StageStatus.UNRESOLVED,
                    success=False,
                    failure_category=FailureCategory.BLUEPRINT_COMPARISON_DIMENSIONS_MISSING,
                    unresolved_reason="BLUEPRINT_COMPARISON_DIMENSIONS_MISSING",
                    safe_message="Comparison objective is missing comparison dimensions or matrix in must_include."
                )

        # Validations before writing / returning success
        validation_errors = []
        if not blueprint.course_id:
            validation_errors.append("Missing course_id")
        if not blueprint.curriculum_version:
            validation_errors.append("Missing curriculum_version")
        if not blueprint.subject_id:
            validation_errors.append("Missing subject_id")
        if not blueprint.module_id:
            validation_errors.append("Missing module_id")
        if not blueprint.objective_id:
            validation_errors.append("Missing objective_id")
        if not blueprint.objective_text:
            validation_errors.append("Missing objective_text")
        if not blueprint.evidence_strength in ["strong", "moderate", "weak", "unsupported"]:
            validation_errors.append(f"Unrecognized evidence strength: {blueprint.evidence_strength}")
        if blueprint.evidence_strength != "unsupported" and not blueprint.evidence_chunk_ids:
            validation_errors.append("Missing evidence references when evidence strength is supported")
        if not blueprint.core_concepts:
            validation_errors.append("Missing core_concepts")
        if not blueprint.recommended_instruction_sequence:
            validation_errors.append("Missing recommended_instruction_sequence")
        if blueprint.question_blueprint.get("required_question_count") != q_count:
            validation_errors.append("Question blueprint count does not match config questions_per_objective")
        if not blueprint.input_hash:
            validation_errors.append("Missing input_hash")
            
        if validation_errors:
            raise StageExecutionError(f"Blueprint validation failed: {', '.join(validation_errors)}")

            
        # Serialize blueprint safely to JSON
        blueprint_dict = to_json_safe(dataclasses.asdict(blueprint))
        
        # Write stage artifact
        try:
            artifact_path, artifact_hash = dependencies.artifact_store.write_artifact(
                run_id=context.course_config.run_id,
                course_id=context.course_config.course_id,
                module_id=context.module_id,
                objective_id=context.objective_id,
                filename="build_blueprint.json",
                content=blueprint_dict,
                approved_output_protection=context.course_config.approved_output_protection
            )
        except Exception as e:
            return StageResult(
                stage=self.name,
                status=StageStatus.FAILED,
                success=False,
                failure_category=FailureCategory.INTERNAL_ERROR,
                safe_message=f"Failed to write build_blueprint artifact: {str(e)}"
            )
            
        context.blueprint = blueprint
        context.artifact_paths[self.name.value] = artifact_path
        context.input_hashes[self.name.value] = artifact_hash
        
        return StageResult(
            stage=self.name,
            status=StageStatus.VALIDATED,
            success=True,
            artifact_type="instructional_blueprint",
            artifact_path=artifact_path,
            artifact_hash=artifact_hash,
            metrics={
                "objective_id": context.objective_id,
                "evidence_strength": evidence_strength,
                "skill_type": skill_type,
                "blueprint_hash": artifact_hash
            }
        )
