import json
import os
import argparse

from score_eval import score_answer

def compare(input_file):
    if not os.path.exists(input_file):
        print(f"Error: Results file not found at {input_file}")
        return

    results = []
    with open(input_file, 'r') as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))

    if not results:
        print("No results to compare.")
        return

    # summary[benchmark][system] = {"correct": 0, "total": 0, "unscorable": 0, "latency": 0.0}
    summary = {}
    systems_found = set()
    
    # Store wins/losses
    wins_world = [] # world correct, raw wrong
    wins_raw = []   # raw correct, world wrong
    
    # Tools and routes
    route_dist = {}
    tool_usage = {}
    
    # Reorganize by question to find win/loss
    questions = {}

    for r in results:
        b = r["benchmark"]
        s = r["system"]
        q_id = r["question_id"]
        
        if b not in summary:
            summary[b] = {}
        if s not in summary[b]:
            summary[b][s] = {"correct": 0, "total": 0, "unscorable": 0, "latency": 0.0}
            
        systems_found.add(s)
        
        summary[b][s]["total"] += 1
        if r.get("extracted_answer") == "unscorable":
            summary[b][s]["unscorable"] += 1
            
        if r.get("correct"):
            summary[b][s]["correct"] += 1
            
        if r.get("latency_seconds"):
            summary[b][s]["latency"] += r["latency_seconds"]
            
        if s == "world":
            route = r.get("route", "N/A")
            route_dist[route] = route_dist.get(route, 0) + 1
            
            tool = r.get("tool_used")
            if tool and tool != "None":
                tool_usage[tool] = tool_usage.get(tool, 0) + 1
                
        # For win/loss tracking
        if q_id not in questions:
            questions[q_id] = {"prompt": r["prompt"], "expected": r["expected_answer"], "results": {}}
        questions[q_id]["results"][s] = r

    # Compute win/loss
    if "raw" in systems_found and "world" in systems_found:
        for q_id, qdata in questions.items():
            res = qdata["results"]
            if "raw" in res and "world" in res:
                r_corr = res["raw"].get("correct", False)
                w_corr = res["world"].get("correct", False)
                if w_corr and not r_corr:
                    wins_world.append(qdata)
                elif r_corr and not w_corr:
                    wins_raw.append(qdata)

    sys_list = sorted(list(systems_found))
    
    print("\n=== BENCHMARK ACCURACY ===")
    header = f"{'BENCHMARK':<15} | " + " | ".join([f"{s.upper():<10}" for s in sys_list])
    print(header)
    print("-" * len(header))
    
    overall = {s: {"correct": 0, "total": 0} for s in sys_list}
    
    for b in sorted(summary.keys()):
        row_str = f"{b:<15} | "
        for s in sys_list:
            stats = summary[b].get(s, {"correct": 0, "total": 0})
            c = stats["correct"]
            t = stats["total"]
            overall[s]["correct"] += c
            overall[s]["total"] += t
            acc = f"{c/t*100:.1f}%" if t > 0 else "N/A"
            row_str += f"{acc:<10} | "
        print(row_str[:-3])
        
    print("-" * len(header))
    row_str = f"{'OVERALL':<15} | "
    for s in sys_list:
        c = overall[s]["correct"]
        t = overall[s]["total"]
        acc = f"{c/t*100:.1f}%" if t > 0 else "N/A"
        row_str += f"{acc:<10} | "
    print(row_str[:-3])

    if "raw" in sys_list and "world" in sys_list:
        raw_t = overall["raw"]["total"]
        world_t = overall["world"]["total"]
        raw_acc = overall["raw"]["correct"] / raw_t if raw_t > 0 else 0
        world_acc = overall["world"]["correct"] / world_t if world_t > 0 else 0
        print(f"\nDelta (World - Raw): {(world_acc - raw_acc)*100:+.1f}%")

    print("\n=== LATENCY & UNSCORABLE ===")
    for s in sys_list:
        tot_time = sum(summary[b].get(s, {}).get("latency", 0) for b in summary)
        tot_q = overall[s]["total"]
        tot_unsc = sum(summary[b].get(s, {}).get("unscorable", 0) for b in summary)
        avg_lat = tot_time / tot_q if tot_q > 0 else 0
        print(f"{s.upper()}: Avg Latency = {avg_lat:.2f}s | Unscorable = {tot_unsc}/{tot_q}")
        
    if "world" in sys_list:
        print("\n=== WORLD ROUTE DISTRIBUTION ===")
        for route, count in sorted(route_dist.items(), key=lambda x: -x[1]):
            r_str = str(route) if route is not None else "None"
            print(f"{r_str:<20}: {count}")
            
        print("\n=== TOOL USAGE ===")
        if not tool_usage:
            print("No tools used.")
        for tool, count in sorted(tool_usage.items(), key=lambda x: -x[1]):
            t_str = str(tool) if tool is not None else "None"
            print(f"{t_str:<20}: {count}")
            
    if wins_world:
        print("\n=== EXAMPLE: WORLD WIN (Raw Failed, World Correct) ===")
        ex = wins_world[0]
        print(f"Q: {ex['prompt'][:100]}...")
        print(f"Expected: {ex['expected']}")
        print(f"Raw Ans: {ex['results']['raw']['answer_text'][:50]}...")
        print(f"World Route: {ex['results']['world']['route']}")
        print(f"World Ans: {ex['results']['world']['answer_text'][:50]}...")
        
    if wins_raw:
        print("\n=== EXAMPLE: RAW WIN (Raw Correct, World Failed) ===")
        ex = wins_raw[0]
        print(f"Q: {ex['prompt'][:100]}...")
        print(f"Expected: {ex['expected']}")
        print(f"Raw Ans: {ex['results']['raw']['answer_text'][:50]}...")
        print(f"World Route: {ex['results']['world']['route']}")
        print(f"World Ans: {ex['results']['world']['answer_text'][:50]}...")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to results jsonl file")
    args = parser.parse_args()
    compare(args.input)
