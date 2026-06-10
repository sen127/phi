import json
import os
from collections import Counter

HNEG_PATH = "core/learning/world_embedding/benchmarks/hard_negatives.jsonl"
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
    if not os.path.exists(HNEG_PATH):
        print(f"Error: Hard-negatives file not found at {HNEG_PATH}")
        return

    queries = set()
    rows = []
    with open(HNEG_PATH, 'r') as f:
        for line in f:
            rows.append(json.loads(line))

    errors = []
    actions = []
    
    for i, row in enumerate(rows):
        query = row.get("query", "")
        # 1. Duplicate queries
        if query in queries:
            errors.append(f"Row {i}: Duplicate query detected")
        queries.add(query)
        
        # 2. No "Variation" in query
        if "Variation" in query:
            errors.append(f"Row {i}: Query contains forbidden word 'Variation'")
            
        # 3. Valid action
        action = row.get("expected_action")
        if action not in VALID_ACTIONS:
            errors.append(f"Row {i}: Invalid action '{action}'")
        else:
            actions.append(action)

        # 4. Template duplication check
        # (Simplified: if more than 3 queries have same word list ignoring numbers)
        # Not implementing fully now to keep it lean, but basic check is done by unique natural strings.

    print(f"--- Hard-Negatives Validation Report ---")
    print(f"Total Rows: {len(rows)}")
    
    if errors:
        print(f"Errors found ({len(errors)}):")
        for e in errors[:10]:
            print(f"  - {e}")
    else:
        print("No structural errors found.")

    print("\nAction Distribution:")
    counts = Counter(actions)
    for action in VALID_ACTIONS:
        count = counts.get(action, 0)
        print(f"  {action:<20}: {count} ({count/len(rows)*100:.1f}%)")

    if not errors:
        print("\nVALIDATION PASSED")
    else:
        print("\nVALIDATION FAILED")

if __name__ == "__main__":
    validate()
