import json
import os
import re

def is_correct(predicted, expected):
    if expected is None or predicted is None: return False
    
    p = str(predicted).strip()
    e = str(expected).strip()
    
    # MCQ match: expected is a single letter A-Z
    if len(e) == 1 and e.isalpha():
        # Look for explicit patterns
        patterns = [
            rf"\({e}\)",           # (A)
            rf"\b{e}\.",           # A.
            rf"Answer:\s*{e}\b",   # Answer: A
            rf"Final answer:\s*{e}\b" # Final answer: A
        ]
        
        # We also want to allow just a lone "A" on the last line or similar,
        # but let's check the explicit patterns first (case insensitive)
        for pat in patterns:
            if re.search(pat, p, re.IGNORECASE):
                return True
                
        # Also check if the very last non-empty line is exactly the letter or (letter)
        lines = [line.strip() for line in p.split('\n') if line.strip()]
        if lines:
            last_line = lines[-1].upper()
            if last_line == e.upper() or last_line == f"({e.upper()})" or last_line == f"{e.upper()}.":
                return True
                
        return False
    
    # GSM8K / Numeric match
    e_nums = re.findall(r'-?\d+(?:\.\d+)?', e)
    if e_nums:
        # We assume the expected answer is just the final number
        e_num_float = float(e_nums[-1])
        
        # Extract all numbers from prediction
        p_nums = re.findall(r'-?\d+(?:\.\d+)?', p.replace(',', ''))
        if p_nums:
            # Check if any number matches exactly
            for num_str in p_nums:
                try:
                    if abs(float(num_str) - e_num_float) < 1e-5:
                        return True
                except ValueError:
                    pass
        return False
        
    # Exact or substring match for short string answers
    if e.lower() in p.lower():
        return True
            
    return False

def compare(raw_phi_path, phoenix_auto_path, phoenix_world_path):
    results = {} # (benchmark, question_id) -> data
    
    def load_file(path, key_suffix):
        if not os.path.exists(path):
            print(f"Warning: {path} not found.")
            return
        with open(path, 'r') as f:
            for line in f:
                data = json.loads(line)
                b_q = (data["benchmark"], data["question_id"])
                if b_q not in results:
                    results[b_q] = {"benchmark": data["benchmark"], "question_id": data["question_id"], "expected": data["expected_answer"]}
                results[b_q].update(data)

    load_file(raw_phi_path, "raw_phi")
    load_file(phoenix_auto_path, "phoenix_auto")
    load_file(phoenix_world_path, "phoenix_world")

    summary = {}
    
    for b_q, data in results.items():
        b_name = data["benchmark"]
        if b_name not in summary:
            summary[b_name] = {
                "count": 0,
                "raw_phi_correct": 0,
                "phoenix_auto_correct": 0,
                "phoenix_world_correct": 0
            }
        
        summary[b_name]["count"] += 1
        
        expected = data.get("expected")
        if is_correct(data.get("raw_phi_answer"), expected):
            summary[b_name]["raw_phi_correct"] += 1
        if is_correct(data.get("phoenix_auto_answer"), expected):
            summary[b_name]["phoenix_auto_correct"] += 1
        if is_correct(data.get("phoenix_world_answer"), expected):
            summary[b_name]["phoenix_world_correct"] += 1

    print(f"\n{'BENCHMARK':<20} | {'COUNT':<6} | {'RAW PHI':<8} | {'P-AUTO':<8} | {'P-WORLD':<8}")
    print("-" * 60)
    for b_name, stats in summary.items():
        c = stats["count"]
        rp = stats["raw_phi_correct"] / c * 100
        pa = stats["phoenix_auto_correct"] / c * 100
        pw = stats["phoenix_world_correct"] / c * 100
        print(f"{b_name:<20} | {c:<6} | {rp:>6.1f}% | {pa:>6.1f}% | {pw:>6.1f}%")

    # Overall
    total_c = sum(s["count"] for s in summary.values())
    total_rp = sum(s["raw_phi_correct"] for s in summary.values())
    total_pa = sum(s["phoenix_auto_correct"] for s in summary.values())
    total_pw = sum(s["phoenix_world_correct"] for s in summary.values())
    
    if total_c > 0:
        print("-" * 60)
        print(f"{'OVERALL':<20} | {total_c:<6} | {total_rp/total_c*100:>6.1f}% | {total_pa/total_c*100:>6.1f}% | {total_pw/total_c*100:>6.1f}%")

if __name__ == "__main__":
    RESULTS_DIR = "core/evals/standard_benchmarks/results"
    compare(
        os.path.join(RESULTS_DIR, "raw_phi_results.jsonl"),
        os.path.join(RESULTS_DIR, "phoenix_auto_results.jsonl"),
        os.path.join(RESULTS_DIR, "phoenix_world_results.jsonl")
    )
