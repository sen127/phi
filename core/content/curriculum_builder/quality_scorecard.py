from typing import Dict, Any
from .models import PipelineContext

def compute_quality_scorecard(context: PipelineContext) -> Dict[str, Any]:
    scorecard = {
        "factual_correctness": 1.0,
        "objective_alignment": 1.0,
        "evidence_coverage": 1.0,
        "pedagogical_structure": 1.0,
        "clarity": 1.0,
        "completeness": 1.0,
        "example_quality": 1.0,
        "formula_correctness": 1.0,
        "interpretation_quality": 1.0,
        "question_quality": 1.0,
        "has_critical_failure": False
    }
    
    val_res = context.validation_results or {}
    lesson_issues = val_res.get("lesson_issues", [])
    question_issues = val_res.get("question_issues", [])
    errors = val_res.get("errors", [])
    
    all_issues = []
    if isinstance(lesson_issues, list):
        all_issues.extend(lesson_issues)
    if isinstance(question_issues, list):
        all_issues.extend(question_issues)
        
    for issue in all_issues:
        code = str(issue.get("code", "")).upper()
        severity = str(issue.get("severity", "WARNING")).upper()
        
        if severity == "ERROR":
            scorecard["has_critical_failure"] = True
            
        if "ALIGN" in code or "OBJECTIVE" in code:
            scorecard["objective_alignment"] = max(0.0, scorecard["objective_alignment"] - 0.2)
        elif "EVIDENCE" in code or "TRACEABILITY" in code or "PROVENANCE" in code:
            scorecard["evidence_coverage"] = max(0.0, scorecard["evidence_coverage"] - 0.2)
        elif "PEDAGOGY" in code or "SEQUENCE" in code:
            scorecard["pedagogical_structure"] = max(0.0, scorecard["pedagogical_structure"] - 0.2)
        elif "CLARITY" in code or "JARGON" in code:
            scorecard["clarity"] = max(0.0, scorecard["clarity"] - 0.2)
        elif "CONCEPT_MISSING" in code or "COMPLETE" in code:
            scorecard["completeness"] = max(0.0, scorecard["completeness"] - 0.2)
        elif "EXAMPLE" in code:
            scorecard["example_quality"] = max(0.0, scorecard["example_quality"] - 0.2)
        elif "FORMULA" in code or "MATH" in code or "NUMERICAL" in code:
            scorecard["formula_correctness"] = max(0.0, scorecard["formula_correctness"] - 0.2)
        elif "INTERPRETATION" in code:
            scorecard["interpretation_quality"] = max(0.0, scorecard["interpretation_quality"] - 0.2)
        elif "QUESTION" in code or "OPTION" in code or "ANSWER" in code:
            scorecard["question_quality"] = max(0.0, scorecard["question_quality"] - 0.2)
            
    if errors:
        scorecard["has_critical_failure"] = True
        scorecard["question_quality"] = max(0.0, scorecard["question_quality"] - 0.3)
        scorecard["factual_correctness"] = max(0.0, scorecard["factual_correctness"] - 0.3)
        
    scores = [
        scorecard["factual_correctness"], scorecard["objective_alignment"], scorecard["evidence_coverage"],
        scorecard["pedagogical_structure"], scorecard["clarity"], scorecard["completeness"],
        scorecard["example_quality"], scorecard["formula_correctness"], scorecard["interpretation_quality"],
        scorecard["question_quality"]
    ]
    scorecard["average_score"] = sum(scores) / len(scores)
    
    return scorecard
