import subprocess
import os
import argparse

def run_standard(limit=50):
    eval_dir = "core/evals/standard_benchmarks"
    
    print(f"=== PHI STANDARD BENCHMARK (limit={limit}) ===")
    
    # 1. Raw Phi
    print("\n[1/3] Running Raw Phi Eval...")
    subprocess.run(["python3", os.path.join(eval_dir, "run_raw_phi_eval.py"), "--limit", str(limit)])
    
    # 2. Phi Auto
    print("\n[2/3] Running Phi Auto Eval...")
    subprocess.run(["python3", os.path.join(eval_dir, "run_phi_eval.py"), "--mode", "auto", "--limit", str(limit)])
    
    # 3. Phi World
    print("\n[3/3] Running Phi World Eval...")
    subprocess.run(["python3", os.path.join(eval_dir, "run_phi_eval.py"), "--mode", "world", "--limit", str(limit)])
    
    # 4. Compare
    print("\n=== COMPARISON RESULTS ===")
    subprocess.run(["python3", os.path.join(eval_dir, "compare_results.py")])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()
    run_standard(limit=args.limit)
