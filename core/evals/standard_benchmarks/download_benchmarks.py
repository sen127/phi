import json
import os
import argparse
import sys
import re

try:
    from datasets import load_dataset
except ImportError:
    print("\nError: 'datasets' library missing.")
    print("Please run: pip install datasets")
    sys.exit(1)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

def normalize_mcq(question, choices, answer_idx, benchmark, q_id, source):
    labels = ["A", "B", "C", "D", "E", "F", "G", "H"]
    
    if isinstance(answer_idx, int):
        ans_letter = labels[answer_idx]
    elif isinstance(answer_idx, str):
        if answer_idx.isdigit():
            ans_letter = labels[int(answer_idx)] # 0-indexed check
        else:
            ans_letter = answer_idx.upper()
    else:
        ans_letter = "?"

    choice_list = []
    for i, c in enumerate(choices):
        if i < len(labels):
            choice_list.append(f"({labels[i]}) {c}")

    query = question + "\n" + "\n".join(choice_list)

    return {
        "id": q_id,
        "benchmark": benchmark,
        "question": question,
        "query": query,
        "choices": choices,
        "answer": ans_letter,
        "answer_type": "mcq",
        "source": source
    }

def download_arc(limit):
    print("Downloading ARC-Challenge (allenai/ai2_arc)...")
    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        rows = []
        count = len(ds) if limit == "all" else min(int(limit), len(ds))
        for i in range(count):
            item = ds[i]
            choices = item["choices"]["text"]
            label = item["answerKey"]
            # ARC uses A,B,C,D or 1,2,3,4. 1-4 maps to A,B,C,D.
            if label.isdigit():
                label = chr(64 + int(label)) # 1 -> A
            rows.append(normalize_mcq(item["question"], choices, label, "arc_challenge", item["id"], "allenai/ai2_arc/ARC-Challenge/test"))
        return rows
    except Exception as e:
        print(f"  FAILED allenai/ai2_arc: {e}")
        return []

def download_gsm8k(limit):
    print("Downloading GSM8K (openai/gsm8k)...")
    try:
        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = []
        count = len(ds) if limit == "all" else min(int(limit), len(ds))
        for i in range(count):
            item = ds[i]
            ans_raw = item["answer"]
            numeric_ans = ans_raw.split("####")[-1].strip().replace(",", "")
            rows.append({
                "id": f"gsm_{i}",
                "benchmark": "gsm8k",
                "question": item["question"],
                "query": item["question"],
                "choices": None,
                "answer": numeric_ans,
                "answer_type": "numeric",
                "source": "openai/gsm8k/main/test"
            })
        return rows
    except Exception as e:
        print(f"  FAILED openai/gsm8k: {e}")
        return []

def download_truthful_qa(limit):
    print("Downloading TruthfulQA (truthfulqa/truthful_qa)...")
    try:
        ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
        rows = []
        count = len(ds) if limit == "all" else min(int(limit), len(ds))
        for i in range(count):
            item = ds[i]
            choices = item["mc1_targets"]["choices"]
            try:
                ans_idx = item["mc1_targets"]["labels"].index(1)
            except ValueError:
                ans_idx = 0
            rows.append(normalize_mcq(item["question"], choices, ans_idx, "truthful_qa", f"tqa_{i}", "truthfulqa/truthful_qa/multiple_choice/validation"))
        return rows
    except Exception as e:
        print(f"  FAILED truthfulqa/truthful_qa: {e}")
        return []

def download_mmlu(limit):
    print("Downloading MMLU Finance/Econ (cais/mmlu:high_school_macroeconomics)...")
    try:
        # User requested specific configs. Defaulting to high_school_macroeconomics.
        ds = load_dataset("cais/mmlu", "high_school_macroeconomics", split="test")
        rows = []
        count = len(ds) if limit == "all" else min(int(limit), len(ds))
        for i in range(count):
            item = ds[i]
            choices = item["choices"]
            label = item["answer"] # 0,1,2,3
            rows.append(normalize_mcq(item["question"], choices, label, "mmlu_finance", f"mmlu_m_{i}", "cais/mmlu/high_school_macroeconomics/test"))
        return rows
    except Exception as e:
        print(f"  FAILED cais/mmlu: {e}")
        return []

def verify_data():
    print("=== DATA AVAILABILITY VERIFICATION ===")
    benches = ["arc_challenge", "gsm8k", "truthful_qa", "mmlu_finance"]
    for name in benches:
        path = os.path.join(DATA_DIR, f"{name}.jsonl")
        if os.path.exists(path):
            count = 0
            with open(path, 'r') as f:
                for line in f: count += 1
            print(f"  {name:<15}: EXISTS | rows={count}")
        else:
            print(f"  {name:<15}: MISSING")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", type=str, default="all")
    parser.add_argument("--limit", type=str, default="100")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    if args.verify:
        verify_data()
        return

    bench_map = {
        "arc_challenge": download_arc,
        "gsm8k": download_gsm8k,
        "truthful_qa": download_truthful_qa,
        "mmlu_finance": download_mmlu
    }

    targets = list(bench_map.keys()) if args.benchmarks == "all" else [b.strip() for b in args.benchmarks.split(",")]

    print(f"Targeting benchmarks: {targets} (limit={args.limit})")

    for name in targets:
        if name not in bench_map:
            print(f"Warning: {name} not supported.")
            continue
        
        data = bench_map[name](args.limit)
        if not data:
            continue
            
        path = os.path.join(DATA_DIR, f"{name}.jsonl")
        with open(path, 'w') as f:
            for row in data:
                f.write(json.dumps(row) + "\n")
        
        print(f"  Saved {len(data)} rows to {path}")

if __name__ == "__main__":
    main()
