import subprocess
import os
import argparse
import sys
import json
import time
import datetime
import re

from score_eval import score_answer
# Assuming benchmark_data is in the same dir
import benchmark_data

PHI_CMD = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'ask_phi.py'))
RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')

def split_traces(text):
    clean_text = text
    route = None
    tool_used = None
    
    # 1. Extract metadata across the whole raw text
    m_route_wc = re.search(r"final_action:\s*(\w+)", text)
    if m_route_wc: route = m_route_wc.group(1)
    
    m_route_we = re.search(r"predicted_action:\s*(\w+)", text)
    if not route and m_route_we: route = m_route_we.group(1)
    
    m_route_pl = re.search(r"route:\s*(\w+)", text)
    if not route and m_route_pl: route = m_route_pl.group(1)
    
    m_tool_wc = re.search(r"tool_used:\s*(\w+)", text)
    if m_tool_wc and m_tool_wc.group(1) != "None": tool_used = m_tool_wc.group(1)
    
    if not tool_used:
        m_tool_pl = re.search(r"tool_name:\s*(\w+)", text)
        if m_tool_pl and m_tool_pl.group(1) != "None": tool_used = m_tool_pl.group(1)

    # 2. Aggressive stripping
    # Split by the last occurrence of the dashed separator if it exists
    if "------------------" in clean_text:
        parts = clean_text.split("------------------")
        clean_text = parts[-1].strip()

    # 3. Targeted cleanup for cases without separators or if separators were in the middle
    if "WORLD EMBEDDING TRACE:" in clean_text:
        clean_text = re.sub(r'WORLD EMBEDDING TRACE:.*?- confidence:\s*\d+\.\d+\s*', '', clean_text, flags=re.DOTALL)
        
    clean_text = re.sub(r'^(?:--- .*? ---\s*)+', '', clean_text, flags=re.DOTALL)
    
    return clean_text.strip(), route, tool_used

def get_latest_run_file():
    if not os.path.exists(RESULTS_DIR):
        return None
    files = [f for f in os.listdir(RESULTS_DIR) if f.startswith("run_") and f.endswith(".jsonl")]
    if not files: return None
    files.sort(reverse=True)
    return os.path.join(RESULTS_DIR, files[0])

def load_completed(run_file):
    completed = set()
    if os.path.exists(run_file):
        with open(run_file, 'r') as f:
            for line in f:
                if line.strip():
                    try:
                        d = json.loads(line)
                        completed.add((d["benchmark"], d["question_id"], d["system"]))
                    except:
                        pass
    return completed

def run_eval(systems, benchmarks_str, limit, resume):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Report Availability
    print("=== BENCHMARK DATA AVAILABILITY ===")
    avail = benchmark_data.get_availability()
    for b, info in avail.items():
        status = "FOUND" if info["exists"] else "MISSING (Using fallback smoke set)"
        count = info["local_count"] if info["exists"] else info["fallback_count"]
        print(f"  {b:<15}: {status:<30} | count={count}")
    print("-" * 60)

    run_file = None
    completed = set()
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if resume:
        run_file = get_latest_run_file()
        if run_file:
            print(f"Resuming run from {run_file}")
            completed = load_completed(run_file)
            m = re.search(r"run_(.*?)\.jsonl", os.path.basename(run_file))
            if m: run_id = m.group(1)
        else:
            print("No previous run found to resume. Starting new.")
            run_file = os.path.join(RESULTS_DIR, f"run_{run_id}.jsonl")
    else:
        run_file = os.path.join(RESULTS_DIR, f"run_{run_id}.jsonl")
        
    print(f"Results will be saved to: {run_file}")
    
    all_benchmarks = benchmark_data.get_benchmarks(limit=limit)
    target_benches = list(all_benchmarks.keys()) if benchmarks_str == "all" else [b.strip() for b in benchmarks_str.split(',')]
    
    for b_name in target_benches:
        if b_name not in all_benchmarks:
            print(f"Warning: Benchmark '{b_name}' not found. Skipping.")
            continue
            
        questions = all_benchmarks[b_name]
        print(f"\n--- Running benchmark: {b_name} ({len(questions)} items) ---")
        
        for q in questions:
            q_id = q["id"]
            prompt = q["query"]
            expected = q["expected_answer"]
            
            eval_prompt = prompt
            if "(A)" in eval_prompt:
                eval_prompt += "\nProvide ONLY the letter of the correct answer in parentheses, e.g. (A)."

            for sys_name in systems:
                if (b_name, q_id, sys_name) in completed:
                    print(f"[{sys_name}] Skipping {q_id} (already completed)")
                    continue
                    
                print(f"[{sys_name}] Eval {q_id}...")
                
                ans_text = ""
                route = None
                tool = None
                err = None
                
                t0 = time.time()
                try:
                    if sys_name == "raw":
                        cmd = ["ollama", "run", "qwen2.5-coder:7b", eval_prompt]
                        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
                        ans_text = proc.stdout.strip()
                        ans_text = re.sub(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])', '', ans_text).replace('\x08', '')
                        
                    elif sys_name in ["world", "auto"]:
                        cmd = [
                            "python3", PHI_CMD, 
                            "--mode", sys_name, 
                            "--copilot", "fin", 
                            "--retrieval", "hybrid", 
                            "--query", eval_prompt
                        ]
                        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
                        ans_raw = proc.stdout.strip()
                        ans_text, route, tool = split_traces(ans_raw)
                        
                    else:
                        err = f"Unknown system {sys_name}"
                        
                except Exception as e:
                    err = str(e)
                    
                t1 = time.time()
                latency = t1 - t0
                
                is_correct, ext_ans = False, None
                if not err:
                    is_correct, ext_ans = score_answer(b_name, expected, ans_text)
                    
                row = {
                    "run_id": run_id,
                    "timestamp": datetime.datetime.now().isoformat(),
                    "benchmark": b_name,
                    "question_id": q_id,
                    "system": sys_name,
                    "prompt": prompt,
                    "expected_answer": expected,
                    "answer_text": ans_text,
                    "extracted_answer": ext_ans,
                    "correct": is_correct,
                    "route": route,
                    "tool_used": tool,
                    "latency_seconds": latency,
                    "error": err
                }
                
                with open(run_file, 'a') as f:
                    f.write(json.dumps(row) + "\n")
                completed.add((b_name, q_id, sys_name))

    print(f"\nEvaluation complete. Results saved to {run_file}")
    print("\nExecuting comparison script...")
    compare_cmd = ["python3", os.path.join(os.path.dirname(__file__), "compare_results.py"), "--input", run_file]
    subprocess.run(compare_cmd)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", type=str, default="all", help="all or comma-separated list")
    parser.add_argument("--limit", type=str, default="all", help="number or 'all'")
    parser.add_argument("--systems", type=str, default="raw,world", help="comma-separated: raw,world,auto")
    parser.add_argument("--resume", action="store_true", help="Resume latest incomplete run")
    args = parser.parse_args()
    
    sys_list = [s.strip() for s in args.systems.split(',')]
    run_eval(sys_list, args.benchmarks, args.limit, args.resume)
