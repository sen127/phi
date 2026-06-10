import json
import os
from collections import Counter

BENCHMARK_PATH = "core/learning/world_embedding/benchmarks/world_routing_benchmark.jsonl"
VALID_ACTIONS = [
    "answer_from_rag",
    "answer_from_base",
    "use_existing_tool",
    "create_new_tool",
    "ask_clarification",
    "code_mode",
    "refuse_or_warn"
]

def validate():
    if not os.path.exists(BENCHMARK_PATH):
        print(f"Error: Benchmark file not found at {BENCHMARK_PATH}")
        return

    queries = set()
    rows = []
    with open(BENCHMARK_PATH, 'r') as f:
        for line in f:
            rows.append(json.loads(line))

    errors = []
    actions = []
    
    for i, row in enumerate(rows):
        # 1. Missing fields
        required = ["query", "expected_action", "domain", "risk_level"]
        for field in required:
            if field not in row:
                errors.append(f"Row {i}: Missing field '{field}'")
        
        query = row.get("query", "")
        # 2. Duplicate queries
        if query in queries:
            errors.append(f"Row {i}: Duplicate query detected")
        queries.add(query)
        
        # 3. No "Variation" in query
        if "Variation" in query:
            errors.append(f"Row {i}: Query contains forbidden word 'Variation'")
            
        # 4. Valid action
        action = row.get("expected_action")
        if action not in VALID_ACTIONS:
            errors.append(f"Row {i}: Invalid action '{action}'")
        else:
            actions.append(action)

    print(f"--- Benchmark Validation Report ---")
    print(f"Total Rows: {len(rows)}")
    
    if errors:
        print(f"Errors found ({len(errors)}):")
        for e in errors[:10]:
            print(f"  - {e}")
        if len(errors) > 10:
            print(f"  ... and {len(errors)-10} more")
    else:
        print("No structural errors found.")

    print("\nAction Distribution:")
    counts = Counter(actions)
    for action in VALID_ACTIONS:
        count = counts.get(action, 0)
        print(f"  {action:<20}: {count} ({count/len(rows)*100:.1f}%)")
        if count < 10:
            print(f"    WARNING: Action '{action}' has fewer than 10 examples.")

    if not errors:
        print("\nVALIDATION PASSED")
    else:
        print("\nVALIDATION FAILED")

if __name__ == "__main__":
    validate()
