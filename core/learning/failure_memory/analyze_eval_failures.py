import json
import os
import argparse
import sys
import re
import uuid
from collections import Counter, defaultdict

# Add project root to path
root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.append(root_path)

from core.learning.failure_memory.lesson_schema import FailureLesson

def analyze(input_file):
    run_id = os.path.basename(input_file).replace('.jsonl', '').replace('run_', '')
    
    results = []
    with open(input_file, 'r') as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))
    
    # Group by question
    questions = defaultdict(dict)
    for r in results:
        q_id = r["question_id"]
        questions[q_id][r["system"]] = r
        questions[q_id]["benchmark"] = r["benchmark"]
        questions[q_id]["prompt"] = r["prompt"]
        questions[q_id]["expected"] = r["expected_answer"]
        questions[q_id]["question_id"] = q_id

    stats = {
        "total": len(questions),
        "raw_correct": 0,
        "world_correct": 0,
        "world_losses": [], 
        "world_wins": [],   
        "shared_failures": [],
        "route_issues": [],
        "gsm8k_failures": [],
        "mmlu_failures": [],
        "unscorable": []
    }

    for q_id, data in questions.items():
        raw = data.get("raw")
        world = data.get("world")
        benchmark = data["benchmark"]
        
        if raw and raw.get("correct"): stats["raw_correct"] += 1
        if world and world.get("correct"): stats["world_correct"] += 1
        
        # Categorize
        if raw and world:
            if raw["correct"] and not world["correct"]:
                stats["world_losses"].append(data)
            elif not raw["correct"] and world["correct"]:
                stats["world_wins"].append(data)
            elif not raw["correct"] and not world["correct"]:
                stats["shared_failures"].append(data)
                
        # Analyze WORLD specifically
        if world:
            if not world["correct"]:
                if benchmark == "gsm8k":
                    fail_type = "unknown"
                    if world.get("extracted_answer") == "unscorable":
                        fail_type = "bad_formatting"
                    elif world.get("route") in ["create_new_tool", "use_existing_tool"]:
                        fail_type = "unnecessary_tool_route"
                    else:
                        fail_type = "wrong_arithmetic"
                    stats["gsm8k_failures"].append({"q_id": q_id, "type": fail_type, "data": data})
                
                if benchmark == "mmlu_finance":
                    fail_type = "unknown"
                    if world.get("route") == "create_new_tool":
                        fail_type = "wrong_route_tool"
                    elif world.get("extracted_answer") == "unscorable":
                        fail_type = "bad_formatting"
                    else:
                        fail_type = "wrong_concept"
                    stats["mmlu_failures"].append({"q_id": q_id, "type": fail_type, "data": data})

                if world.get("route") == "use_existing_tool" and not world.get("tool_used"):
                    stats["route_issues"].append({"q_id": q_id, "type": "empty_tool_usage", "data": data})
                
                if world.get("extracted_answer") == "unscorable":
                    stats["unscorable"].append(data)

    lessons = []
    
    gsm_tool_fails = [f for f in stats["gsm8k_failures"] if f["type"] == "unnecessary_tool_route"]
    if gsm_tool_fails:
        lessons.append(FailureLesson(
            lesson_id=f"L_{uuid.uuid4().hex[:4]}",
            source_run=run_id,
            benchmark="gsm8k",
            failure_type="routing",
            pattern="Simple arithmetic or word problems triggering tool creation",
            recommended_fix="Update feature builder to detect generic math keywords and route to answer_from_base.",
            safe_to_apply_as_prompt_memory=True,
            safe_to_apply_as_training_example=True,
            risk="low",
            example_question_ids=[f["q_id"] for f in gsm_tool_fails[:5]]
        ))

    mmlu_tool_fails = [f for f in stats["mmlu_failures"] if f["type"] == "wrong_route_tool"]
    if mmlu_tool_fails:
        lessons.append(FailureLesson(
            lesson_id=f"L_{uuid.uuid4().hex[:4]}",
            source_run=run_id,
            benchmark="mmlu_finance",
            failure_type="routing",
            pattern="Multiple choice questions triggering create_new_tool",
            recommended_fix="Detect MCQ format (A,B,C,D) and discourage create_new_tool route.",
            safe_to_apply_as_prompt_memory=True,
            safe_to_apply_as_training_example=True,
            risk="low",
            example_question_ids=[f["q_id"] for f in mmlu_tool_fails[:5]]
        ))

    base_dir = os.path.join(root_path, "core", "learning", "failure_memory")
    report_path = os.path.join(base_dir, "reports", f"run_{run_id}_failure_report.md")
    lessons_path = os.path.join(base_dir, "lessons", f"run_{run_id}_lessons.jsonl")
    failures_path = os.path.join(base_dir, "failures", f"run_{run_id}_failures.jsonl")

    with open(lessons_path, 'w') as f:
        for l in lessons:
            f.write(json.dumps(l.to_dict()) + "\n")

    with open(failures_path, 'w') as f:
        for q_id, data in questions.items():
            if not data.get("world", {}).get("correct"):
                f.write(json.dumps(data) + "\n")

    with open(report_path, 'w') as f:
        f.write(f"# Phi Failure Analysis Report: {run_id}\n\n")
        f.write(f"- Total Questions: {stats['total']}\n")
        f.write(f"- Raw Accuracy: {stats['raw_correct']/stats['total']*100:.1f}% if stats['total'] > 0 else 0\n")
        f.write(f"- World Accuracy: {stats['world_correct']/stats['total']*100:.1f}% if stats['total'] > 0 else 0\n")
        f.write(f"- Delta: {(stats['world_correct'] - stats['raw_correct'])/stats['total']*100:+.1f}% if stats['total'] > 0 else 0\n\n")
        
        f.write("## Top World Losses (Raw OK, World Fail)\n")
        for d in stats["world_losses"][:10]:
            f.write(f"- **{d['question_id']}** ({d['benchmark']}): {d['prompt'][:100]}...\n")
            f.write(f"  - Expected: {d['expected']}\n")
            f.write(f"  - World Route: {d['world'].get('route')}\n")
            f.write(f"  - World Answer: {str(d['world'].get('answer_text'))[:100]}...\n\n")

        f.write("## Failure Categories\n")
        f.write(f"- GSM8K Tool Over-routing: {len(gsm_tool_fails)}\n")
        f.write(f"- MMLU Tool Over-routing: {len(mmlu_tool_fails)}\n")
        f.write(f"- Unscorable Answers: {len(stats['unscorable'])}\n\n")
        
        f.write("## Lessons Extracted\n")
        for l in lessons:
            f.write(f"- **{l.benchmark}**: {l.pattern}\n")
            f.write(f"  - Fix: {l.recommended_fix}\n")

    print(f"Analysis complete.\nReport: {report_path}\nLessons: {lessons_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    args = parser.parse_args()
    analyze(args.input)
