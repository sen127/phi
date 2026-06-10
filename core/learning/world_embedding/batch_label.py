import json
import subprocess

FAILURES_PATH = "core/learning/world_embedding/failures/latest_failures.jsonl"

def batch_label():
    with open(FAILURES_PATH, 'r') as f:
        for line in f:
            fail = json.loads(line)
            exp_id = fail.get("id") # Wait, this is the benchmark ID, not experience ID
            # In the evaluation loop, I should have logged these as experiences if I wanted to label them
            # OR I can just add them to the experience log manually or as seeds.
            # But the task says "label failures".
            
            # Since evaluate.py doesn't currently log experiences (it just predicts),
            # I can't use label_experience by ID.
            # I will modify evaluate.py to log experiences first.
            pass

if __name__ == "__main__":
    batch_label()
