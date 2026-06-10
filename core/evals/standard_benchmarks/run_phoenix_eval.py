import json
import os
import sys

# Add core/src and project root to path
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
if src_path not in sys.path:
    sys.path.append(src_path)
if root_path not in sys.path:
    sys.path.append(root_path)

from ask_phi import query_phi
from benchmark_data import get_benchmarks

def run_eval(mode="auto", limit=None, output_path=None):
    if output_path is None:
        output_path = f"core/evals/standard_benchmarks/results/phoenix_{mode}_results.jsonl"
    
    benchmarks = get_benchmarks(limit)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w') as f:
        for b_name, questions in benchmarks.items():
            print(f"Running Phoenix mode={mode} eval on {b_name}...")
            for q in questions:
                # Add MCQ instruction if needed
                query = q["query"]
                if "(A)" in query:
                    query += "\nProvide ONLY the letter of the correct answer in parentheses, e.g. (A)."
                
                result_data = query_phi(query, answer_mode=mode)
                
                # Strip traces from the final answer text for the benchmark contract
                raw_ans = result_data.get("answer", "")
                if "--- WORLD CONTROLLER TRACE ---" in raw_ans:
                    parts = raw_ans.split("------------------\n\n")
                    if len(parts) > 1:
                        raw_ans = parts[-1].strip()
                if "--- PLAN TRACE ---" in raw_ans:
                    parts = raw_ans.split("------------------\n\n")
                    if len(parts) > 1:
                        raw_ans = parts[-1].strip()
                if "--- TOOL TRACE ---" in raw_ans:
                    parts = raw_ans.split("------------------\n\n")
                    if len(parts) > 1:
                        raw_ans = parts[-1].strip()
                
                result = {
                    "benchmark": b_name,
                    "question_id": q["id"],
                    "prompt": query,
                    "expected_answer": q["expected_answer"],
                    f"phoenix_{mode}_answer": raw_ans,
                    f"phoenix_{mode}_trace": {
                        "route_decision": result_data.get("route_decision"),
                        "tool_used": result_data.get("tool_used"),
                        "sources": result_data.get("sources"),
                        "world_controller_trace": result_data.get("world_controller_trace") if mode == "world" else None,
                        "planner_trace": result_data.get("planner_trace") if mode == "auto" else None
                    }
                }
                f.write(json.dumps(result) + "\n")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["auto", "world"], required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run_eval(mode=args.mode, limit=args.limit)
