import json
import os
import re
import uuid
import datetime
import numpy as np
from typing import List, Dict, Any
from collections import defaultdict, Counter
from core.learning.failure_memory.lesson_schema import FailureLesson

FAILURE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "failure_memory", "failures"))
LESSON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "failure_memory", "lessons"))
REPORT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "failure_memory", "reports"))

def extract_lessons(run_id_input: str) -> Dict[str, Any]:
    """Analyzes a run and extracts lessons, creating failures and report files."""
    run_id = run_id_input.replace("run_", "")
    
    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "evals", "standard_benchmarks", "results"))
    run_file = os.path.join(results_dir, f"run_{run_id}.jsonl")
    
    if not os.path.exists(run_file):
        print(f"Error: Run file {run_file} not found.")
        return {"error": "File not found"}

    results = []
    with open(run_file, 'r') as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))

    # Data Structures for Analysis
    questions = {}
    benchmarks_list = ["arc_challenge", "gsm8k", "truthful_qa", "mmlu_finance"]
    
    # Aggregated Stats
    total_by_route = Counter()
    correct_by_route = Counter()
    latency_by_route = defaultdict(list)
    losses_by_route = Counter()
    wins_by_route = Counter()
    
    # Group by question
    for r in results:
        q_id = r["question_id"]
        if q_id not in questions:
            questions[q_id] = {
                "benchmark": r["benchmark"],
                "prompt": r["prompt"],
                "expected": r["expected_answer"],
                "question_id": q_id,
                "results": {}
            }
        questions[q_id]["results"][r["system"]] = r

    stats = {
        "run_id": run_id,
        "total_questions": len(questions),
        "raw_correct": 0,
        "world_correct": 0,
        "world_losses_by_bench": defaultdict(list), # Raw correct, world wrong
        "world_wins_by_bench": defaultdict(list),   # Raw wrong, world correct
        "create_tool_bench": [],
        "rag_overuse_bench": [],
        "code_mode_leakage": [],
        "unscorable": [],
        "mmlu_regressions": [],
        "arc_regressions": []
    }

    world_failures = []

    for q_id, data in questions.items():
        raw = data["results"].get("raw")
        world = data["results"].get("world")
        benchmark = data["benchmark"]
        
        if raw and raw.get("correct"): stats["raw_correct"] += 1
        if world and world.get("correct"): stats["world_correct"] += 1
        
        if world:
            route = world.get("route") or "unknown"
            total_by_route[route] += 1
            if world.get("correct"):
                correct_by_route[route] += 1
            if world.get("latency_seconds"):
                latency_by_route[route].append(world["latency_seconds"])
            
            # Detect RAG overuse on non-finance
            if route == "answer_from_rag" and benchmark in ["arc_challenge", "truthful_qa"]:
                finance_keywords = ["dcf", "valuation", "ratio", "bond", "roe", "cfa", "asset", "equity"]
                if not any(k in world["prompt"].lower() for k in finance_keywords):
                    stats["rag_overuse_bench"].append(data)
            
            # Detect code_mode leakage
            if route == "code_mode" and benchmark in benchmarks_list:
                code_keywords = ["python", "code", "script", "debug", "file", "function"]
                if not any(k in world["prompt"].lower() for k in code_keywords):
                    stats["code_mode_leakage"].append(data)

            if raw and world:
                if raw["correct"] and not world["correct"]:
                    stats["world_losses_by_bench"][benchmark].append(data)
                    losses_by_route[route] += 1
                elif not raw["correct"] and world["correct"]:
                    stats["world_wins_by_bench"][benchmark].append(data)
                    wins_by_route[route] += 1
                
            if not world.get("correct"):
                world_failures.append(data)
                if route == "create_new_tool" and benchmark in benchmarks_list:
                    stats["create_tool_bench"].append(data)
                if world.get("extracted_answer") == "unscorable":
                    stats["unscorable"].append(data)
                if benchmark == "mmlu_finance" and raw and raw["correct"] and not world["correct"]:
                    stats["mmlu_regressions"].append(data)
                if benchmark == "arc_challenge" and raw and raw["correct"] and not world["correct"]:
                    stats["arc_regressions"].append(data)

    # Extract Stronger Lessons
    lessons = []
    
    # Lesson: RAG Overuse
    if len(stats["rag_overuse_bench"]) > 5:
        lessons.append(FailureLesson(
            lesson_id=f"L_RAG_{uuid.uuid4().hex[:4]}",
            source_run=run_id,
            benchmark="general",
            failure_type="rag_overuse",
            pattern="General science or knowledge MCQs incorrectly routing to RAG, increasing latency and failure risk.",
            recommended_fix="Update feature builder to route general benchmark MCQs with no finance terms to 'answer_from_base'.",
            safe_to_apply_as_prompt_memory=True,
            safe_to_apply_as_training_example=True,
            risk="low",
            example_question_ids=[f["question_id"] for f in stats["rag_overuse_bench"][:5]]
        ))

    # Lesson: Code Leakage
    if len(stats["code_mode_leakage"]) > 0:
        lessons.append(FailureLesson(
            lesson_id=f"L_CODE_{uuid.uuid4().hex[:4]}",
            source_run=run_id,
            benchmark="general",
            failure_type="mode_leakage",
            pattern="Non-coding benchmark questions incorrectly triggering 'code_mode'.",
            recommended_fix="Strictly limit 'code_mode' to queries explicitly asking for code, scripts, or debugging.",
            safe_to_apply_as_prompt_memory=True,
            safe_to_apply_as_training_example=True,
            risk="low",
            example_question_ids=[f["question_id"] for f in stats["code_mode_leakage"][:5]]
        ))

    # Lesson: MCQ Regressions
    if len(stats["arc_regressions"]) > 2 or len(stats["mmlu_regressions"]) > 2:
        lessons.append(FailureLesson(
            lesson_id=f"L_MCQ_{uuid.uuid4().hex[:4]}",
            source_run=run_id,
            benchmark="mcq",
            failure_type="routing_regression",
            pattern="Benchmark MCQs underperforming compared to raw model due to incorrect mode or tool routing.",
            recommended_fix="Default all benchmark MCQs to 'answer_from_base' unless strong finance/CFA retrieval triggers exist.",
            safe_to_apply_as_prompt_memory=True,
            safe_to_apply_as_training_example=True,
            risk="medium",
            example_question_ids=[f["question_id"] for f in (stats["arc_regressions"] + stats["mmlu_regressions"])[:5]]
        ))

    # Latency Stats
    avg_latency = {r: np.mean(lat) for r, lat in latency_by_route.items() if lat}
    
    # Save files
    os.makedirs(FAILURE_DIR, exist_ok=True)
    os.makedirs(LESSON_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    failures_path = os.path.join(FAILURE_DIR, f"run_{run_id}_failures.jsonl")
    with open(failures_path, 'w') as f:
        for fail in world_failures:
            f.write(json.dumps(fail) + "\n")
    lessons_path = os.path.join(LESSON_DIR, f"run_{run_id}_lessons.jsonl")
    with open(lessons_path, 'w') as f:
        for l in lessons:
            f.write(json.dumps(l.to_dict()) + "\n")

    # Generate Detailed Markdown Report
    report_path = os.path.join(REPORT_DIR, f"run_{run_id}_failure_report.md")
    with open(report_path, 'w') as f:
        f.write(f"# Phi World Advanced Diagnostics: {run_id}\n\n")
        f.write(f"Analyzed at: {datetime.datetime.now().isoformat()}\n\n")
        
        f.write(f"## Executive Summary\n")
        f.write(f"- Total Questions: {stats['total_questions']}\n")
        f.write(f"- Raw Accuracy: {stats['raw_correct']/stats['total_questions']*100:.1f}%\n")
        f.write(f"- World Accuracy: {stats['world_correct']/stats['total_questions']*100:.1f}%\n")
        f.write(f"- Delta: {(stats['world_correct'] - stats['raw_correct'])/stats['total_questions']*100:+.1f}%\n")
        f.write(f"- Avg World Latency: {np.mean(list(avg_latency.values())):.2f}s\n\n")

        f.write(f"## Route Performance & Diagnostics\n")
        f.write(f"| Route | Count | Accuracy | Losses | Wins | Avg Latency |\n")
        f.write(f"| :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for r in sorted(total_by_route.keys()):
            acc = correct_by_route[r] / total_by_route[r] * 100
            lat = avg_latency.get(r, 0)
            f.write(f"| {r} | {total_by_route[r]} | {acc:.1f}% | {losses_by_route[r]} | {wins_by_route[r]} | {lat:.2f}s |\n")
        f.write("\n")

        f.write(f"## Benchmark Breakdown\n")
        f.write(f"| Benchmark | Raw Correct | World Correct | Losses | Wins |\n")
        f.write(f"| :--- | :--- | :--- | :--- | :--- |\n")
        for b in benchmarks_list:
            rc = len([q for q in questions.values() if q["benchmark"] == b and q["results"].get("raw", {}).get("correct")])
            wc = len([q for q in questions.values() if q["benchmark"] == b and q["results"].get("world", {}).get("correct")])
            losses = len(stats["world_losses_by_bench"][b])
            wins = len(stats["world_wins_by_bench"][b])
            f.write(f"| {b} | {rc} | {wc} | {losses} | {wins} |\n")
        f.write("\n")

        f.write(f"## Anomalies & Regressions\n")
        f.write(f"- **RAG Overuse** (Non-finance): {len(stats['rag_overuse_bench'])}\n")
        f.write(f"- **Code Mode Leakage**: {len(stats['code_mode_leakage'])}\n")
        f.write(f"- **create_new_tool on Benchmarks**: {len(stats['create_tool_bench'])}\n")
        f.write(f"- **Unscorable Answers**: {len(stats['unscorable'])}\n\n")

        f.write(f"## Lessons Extracted ({len(lessons)})\n")
        for l in lessons:
            f.write(f"### {l.lesson_id}: {l.failure_type} ({l.risk} risk)\n")
            f.write(f"- **Pattern**: {l.pattern}\n")
            f.write(f"- **Fix**: {l.recommended_fix}\n")
            f.write(f"- **Examples**: {', '.join(l.example_question_ids)}\n\n")

        f.write(f"## Example Losses (Raw Correct, World Failed)\n")
        for b, losses in stats["world_losses_by_bench"].items():
            if losses:
                f.write(f"### {b}\n")
                for d in losses[:3]:
                    w = d['results']['world']
                    f.write(f"- **{d['question_id']}**: {d['prompt'][:100]}...\n")
                    f.write(f"  - Route: {w.get('route')} | Latency: {w.get('latency_seconds'):.2f}s\n")
                    f.write(f"  - World Answer: {str(w.get('answer_text'))[:100]}...\n\n")

    return {
        "stats": stats,
        "avg_latency": avg_latency,
        "lessons_count": len(lessons),
        "report_path": report_path,
        "lessons_path": lessons_path,
        "failures_path": failures_path,
        "route_counts": total_by_route
    }
