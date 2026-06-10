import json
import subprocess
import os
import sys
import re

# Add standard_benchmarks to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from benchmark_data import get_benchmarks

def get_raw_phi_answer(query: str, model: str = "phi") -> str:
    # Prompt for MCQ or Short Answer
    if "(A)" in query:
        prompt = f"Question: {query}\nProvide ONLY the letter of the correct answer in parentheses, e.g. (A)."
    else:
        prompt = f"Question: {query}\nProvide a concise answer."
        
    try:
        process = subprocess.run(["ollama", "run", model, prompt], capture_output=True, text=True, check=True)
        response = process.stdout.strip()
        # Sanitize
        ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
        response = ansi_escape.sub('', response)
        response = response.replace('\x08', '')
        return response
    except Exception as e:
        return f"Error: {str(e)}"

def run_eval(limit=None, output_path="core/evals/standard_benchmarks/results/raw_phi_results.jsonl"):
    benchmarks = get_benchmarks(limit)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w') as f:
        for b_name, questions in benchmarks.items():
            print(f"Running raw phi eval on {b_name}...")
            for q in questions:
                answer = get_raw_phi_answer(q["query"])
                result = {
                    "benchmark": b_name,
                    "question_id": q["id"],
                    "prompt": q["query"],
                    "expected_answer": q["expected_answer"],
                    "raw_phi_answer": answer
                }
                f.write(json.dumps(result) + "\n")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run_eval(limit=args.limit)
