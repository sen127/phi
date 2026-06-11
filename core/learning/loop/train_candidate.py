import json
import os
import datetime
import numpy as np
import random
from collections import Counter
from core.learning.world_embedding.schemas import ACTIONS, action_to_idx, WorldFeatures
from core.learning.world_embedding.world_vector_model import WorldVectorModel
from core.learning.world_embedding.feature_builder import build_features

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "learning", "world_embedding", "models"))
CANDIDATE_DIR = os.path.join(MODEL_DIR, "candidates")
TRAIN_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "learning", "world_embedding", "benchmarks", "train_pool.jsonl"))

def train_candidate(epochs=800, lr=0.03, allow_small_dataset=False) -> str:
    """Trains a new candidate world model with class balancing."""
    if not os.path.exists(TRAIN_FILE):
        print("Error: No training pool found. Run dataset_builder first.")
        return None
        
    pool = []
    with open(TRAIN_FILE, 'r') as f:
        for line in f:
            if line.strip():
                pool.append(json.loads(line))
            
    total = len(pool)
    if total < 300 and not allow_small_dataset:
        print(f"REJECTED: Dataset size {total} < 300. Use --allow-small-dataset to bypass.")
        return None

    # Class balancing / weighting
    counts = Counter(item["target_route"] for item in pool)
    weights = {action: total / (len(ACTIONS) * count) for action, count in counts.items()}
    
    # Normalize weights to avoid extreme learning rates
    max_w = max(weights.values())
    weights = {a: w / max_w for a, w in weights.items()}

    input_dim = len(WorldFeatures().to_vector())
    action_dim = len(ACTIONS)
    
    model = WorldVectorModel(input_dim, action_dim)
    print(f"Training candidate on {total} examples for {epochs} epochs...")

    for epoch in range(epochs):
        random.shuffle(pool)
        for item in pool:
            feat = build_features(item["query"])
            X = np.array(feat.to_vector())
            y_action = action_to_idx(item["target_route"])
            y_reward = (item.get("reward", 1.0) + 1.0) / 2.0
            
            # Apply class weight to learning rate
            step_lr = lr * weights.get(item["target_route"], 1.0)
            model.train_step(X, y_action, y_reward, lr=step_lr)

    os.makedirs(CANDIDATE_DIR, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate_path = os.path.join(CANDIDATE_DIR, f"world_model_{timestamp}.json")
    model.save(candidate_path)
    
    meta = {
        "timestamp": timestamp,
        "epochs": epochs,
        "lr": lr,
        "example_count": total,
        "route_distribution": counts,
        "status": "candidate"
    }
    with open(candidate_path.replace(".json", ".meta"), 'w') as f:
        json.dump(meta, f, indent=2)
        
    print(f"Candidate trained and saved to {candidate_path}")
    return candidate_path

if __name__ == "__main__":
    train_candidate()
