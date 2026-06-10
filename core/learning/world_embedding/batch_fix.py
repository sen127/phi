import json
import os
import sys

# Add project root to path
root_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if root_path not in sys.path:
    sys.path.append(root_path)

from core.learning.world_embedding.experience_log import label_experience

FAILURES_PATH = "core/learning/world_embedding/failures/latest_failures.jsonl"

def fix_all():
    if not os.path.exists(FAILURES_PATH):
        print("No failures to fix.")
        return

    count = 0
    with open(FAILURES_PATH, 'r') as f:
        for line in f:
            fail = json.loads(line)
            exp_id = fail.get("experience_id")
            expected = fail.get("expected")
            if exp_id and exp_id != "N/A":
                success = label_experience(exp_id, "bad", correct_action=expected)
                if success:
                    count += 1
    print(f"Labeled {count} failures with correct actions.")

if __name__ == "__main__":
    fix_all()
