import os
import json
import numpy as np
from core.learning.world_embedding.schemas import ACTIONS, action_to_idx, WorldFeatures
from core.learning.world_embedding.seed_data import get_seed_data
from core.learning.world_embedding.world_vector_model import WorldVectorModel
import core.learning.world_embedding.experience_log as experience_log

import datetime
from .evaluate import evaluate

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
LATEST_JSON = os.path.join(MODEL_DIR, "latest.json")

def get_next_version():
    if not os.path.exists(LATEST_JSON):
        return "v001"
    with open(LATEST_JSON, 'r') as f:
        latest = json.load(f)
        v_num = int(latest["version"][1:])
        return f"v{v_num + 1:03d}"

def train(epochs: int = 500, lr: float = 0.05, force_promote: bool = False):
    seeds = get_seed_data()
    labeled_exps = experience_log.load_experiences()
    labeled_exps = [e for e in labeled_exps if e.get("outcome_label") is not None]
    
    input_dim = len(WorldFeatures().to_vector())
    action_dim = len(ACTIONS)
    
    model = None
    if os.path.exists(LATEST_JSON):
        with open(LATEST_JSON, 'r') as f:
            latest = json.load(f)
            model_path = os.path.join(MODEL_DIR, latest["model_path"])
            if os.path.exists(model_path):
                try:
                    loaded_model = WorldVectorModel.load(model_path)
                    if loaded_model.input_dim == input_dim:
                        model = loaded_model
                    else:
                        print(f"DEBUG: Input dimension mismatch ({loaded_model.input_dim} vs {input_dim}). Starting fresh.")
                except:
                    print("DEBUG: Failed to load model. Starting fresh.")
                
    if not model:
        model = WorldVectorModel(input_dim, action_dim)
    
    # Check if we need to establish a baseline v000
    if not os.path.exists(LATEST_JSON):
        print("Establishing initial baseline v000...")
        baseline_path = os.path.join(MODEL_DIR, "world_policy_v000.json")
        model.save(baseline_path)
        with open(LATEST_JSON, 'w') as f:
            json.dump({"version": "v000", "model_path": "world_policy_v000.json"}, f)
        metadata = {
            "version": "v000",
            "created_at": datetime.datetime.now().isoformat(),
            "training_examples_count": 0,
            "benchmark_accuracy": 0.0,
            "notes": "Empty baseline"
        }
        with open(os.path.join(MODEL_DIR, f"metadata_v000.json"), 'w') as f:
            json.dump(metadata, f, indent=2)
    
    print(f"Training candidate model...")
    for epoch in range(epochs):
        # Weight seeds more (e.g. 5x)
        for _ in range(5):
            for s in seeds:
                X = np.array(s.features.to_vector())
                y_action = action_to_idx(s.action_taken)
                y_reward = (s.reward + 1.0) / 2.0
                model.train_step(X, y_action, y_reward, lr=lr)
        
        for e in labeled_exps:
            X = np.array(list(e["features"].values()))
            target_action = e.get("correct_action") or (e.get("predicted_action") if e.get("reward", 0) > 0 else None)
            if target_action:
                y_action = action_to_idx(target_action)
                y_reward = (e.get("reward", 0.0) + 1.0) / 2.0
                model.train_step(X, y_action, y_reward, lr=lr)

    new_v = get_next_version()
    candidate_model_path = os.path.join(MODEL_DIR, f"world_policy_{new_v}.json")
    model.save(candidate_model_path)
    
    # Evaluate candidate
    print(f"Evaluating candidate {new_v}...")
    # Temporarily point latest.json to candidate for evaluation?
    # Or update evaluate to take model_path
    
    # Save current latest to compare
    current_acc = 0.0
    if os.path.exists(LATEST_JSON):
        with open(LATEST_JSON, 'r') as f:
            latest = json.load(f)
            meta_path = os.path.join(MODEL_DIR, f"metadata_{latest['version']}.json")
            if os.path.exists(meta_path):
                with open(meta_path, 'r') as f_m:
                    meta = json.load(f_m)
                    current_acc = meta.get("benchmark_accuracy", 0.0)

    # We need evaluate to be able to use the candidate model
    # I'll create a temp latest.json
    temp_latest = LATEST_JSON + ".tmp"
    if os.path.exists(LATEST_JSON):
        os.rename(LATEST_JSON, temp_latest)
    
    with open(LATEST_JSON, 'w') as f:
        json.dump({"version": new_v, "model_path": os.path.basename(candidate_model_path)}, f)
    
    report = evaluate(model_version=new_v)
    new_acc = report["accuracy"]
    
    # Save metadata
    metadata = {
        "version": new_v,
        "created_at": datetime.datetime.now().isoformat(),
        "training_examples_count": len(seeds) + len(labeled_exps),
        "benchmark_accuracy": new_acc,
        "per_action_accuracy": report["per_action_accuracy"],
        "seed_data_count": len(seeds),
        "labeled_experience_count": len(labeled_exps),
        "notes": "Candidate model"
    }
    with open(os.path.join(MODEL_DIR, f"metadata_{new_v}.json"), 'w') as f:
        json.dump(metadata, f, indent=2)

    promote = force_promote or (new_acc > current_acc)
    
    if promote:
        print(f"PROMOTING {new_v}: Accuracy improved from {current_acc*100:.2f}% to {new_acc*100:.2f}%")
        if os.path.exists(temp_latest):
            os.remove(temp_latest)
    else:
        print(f"REJECTING {new_v}: Accuracy {new_acc*100:.2f}% <= current {current_acc*100:.2f}%")
        # Rollback latest.json
        if os.path.exists(temp_latest):
            os.rename(temp_latest, LATEST_JSON)
        else:
            # If no previous, well we keep it? 
            pass
            
    return promote

if __name__ == "__main__":
    train()
