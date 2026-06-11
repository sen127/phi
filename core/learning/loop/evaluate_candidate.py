import json
import os
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import core.learning.world_embedding.evaluate as world_eval

LATEST_JSON = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "learning", "world_embedding", "models", "latest.json"))

def evaluate_candidate(candidate_path: str) -> dict:
    """Evaluates candidate against the current promoted model."""
    print(f"Evaluating candidate: {candidate_path}")
    
    # 1. Run evaluation with candidate
    # Temporarily point latest.json to candidate
    temp_latest = LATEST_JSON + ".eval_tmp"
    if os.path.exists(LATEST_JSON):
        os.rename(LATEST_JSON, temp_latest)
        
    try:
        with open(LATEST_JSON, 'w') as f:
            json.dump({
                "version": "candidate_eval",
                "model_path": os.path.relpath(candidate_path, os.path.dirname(LATEST_JSON))
            }, f)
            
        report = world_eval.evaluate(model_version="candidate_eval")
        
    finally:
        # Restore latest.json
        if os.path.exists(temp_latest):
            if os.path.exists(LATEST_JSON): os.remove(LATEST_JSON)
            os.rename(temp_latest, LATEST_JSON)
            
    return report

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()
    evaluate_candidate(args.candidate)
