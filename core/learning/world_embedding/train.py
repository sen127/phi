import os
import json
import numpy as np
import random
import datetime
from core.learning.world_embedding.schemas import ACTIONS, action_to_idx, WorldFeatures
from core.learning.world_embedding.seed_data import get_seed_data
from core.learning.world_embedding.world_vector_model import WorldVectorModel
import core.learning.world_embedding.experience_log as experience_log
from .feature_builder import build_features
from .evaluate import evaluate

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
LATEST_JSON = os.path.join(MODEL_DIR, "latest.json")
HNEG_PATH = os.path.join(os.path.dirname(__file__), "benchmarks", "hard_negatives.jsonl")

def load_jsonl(path):
    if not os.path.exists(path):
        return []
    data = []
    with open(path, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    return data

def get_next_version():
    if not os.path.exists(LATEST_JSON):
        return "v001"
    with open(LATEST_JSON, 'r') as f:
        latest = json.load(f)
        v_num = int(latest["version"][1:])
        return f"v{v_num + 1:03d}"

def train(epochs: int = 1000, lr: float = 0.05, force_promote: bool = False):
    # 1. Load Data
    seeds = get_seed_data()
    labeled_exps = experience_log.load_experiences()
    labeled_exps = [e for e in labeled_exps if e.get("outcome_label") is not None]
    hnegs = load_jsonl(HNEG_PATH)
    
    input_dim = len(WorldFeatures().to_vector())
    action_dim = len(ACTIONS)
    
    # 2. Combine and Split for Training
    train_pool = []
    
    # Seeds (Weight x5)
    for _ in range(5):
        for s in seeds:
            train_pool.append({"X": np.array(s.features.to_vector()), "y": action_to_idx(s.action_taken), "r": (s.reward + 1.0) / 2.0})
        
    # Labeled Exps
    for e in labeled_exps:
        target = e.get("correct_action") or (e.get("predicted_action") if e.get("reward", 0) > 0 else None)
        if target:
            # We assume features were already extracted with current schema if logged recently,
            # but to be safe we should re-extract from query if possible, or skip if dim mismatch.
            try:
                feat_vec = list(e["features"].values())
                if len(feat_vec) == input_dim:
                    train_pool.append({"X": np.array(feat_vec), "y": action_to_idx(target), "r": (e.get("reward", 0.0) + 1.0) / 2.0})
                else:
                    # Re-extract
                    new_feat = build_features(e["query"])
                    train_pool.append({"X": np.array(new_feat.to_vector()), "y": action_to_idx(target), "r": (e.get("reward", 0.0) + 1.0) / 2.0})
            except:
                pass
            
    # Hard Negatives (Weight x10)
    for _ in range(10):
        for h in hnegs:
            feat = build_features(h["query"])
            train_pool.append({"X": np.array(feat.to_vector()), "y": action_to_idx(h["expected_action"]), "r": 1.0})
        
    random.shuffle(train_pool)
    split_idx = int(len(train_pool) * 0.8)
    train_set = train_pool[:split_idx]
    val_set = train_pool[split_idx:]
    
    print(f"Dataset: {len(train_set)} train, {len(val_set)} val (seeds + labeled + hnegs). Benchmark is held-out.")
    
    # 3. Model Init/Load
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
                except:
                    pass
                
    if not model:
        model = WorldVectorModel(input_dim, action_dim)
    
    # Baseline check
    if not os.path.exists(LATEST_JSON):
        print("Establishing baseline v000...")
        model.save(os.path.join(MODEL_DIR, "world_policy_v000.json"))
        with open(LATEST_JSON, 'w') as f:
            json.dump({"version": "v000", "model_path": "world_policy_v000.json"}, f)
        with open(os.path.join(MODEL_DIR, "metadata_v000.json"), 'w') as f:
            json.dump({"version": "v000", "benchmark_accuracy": 0.0}, f)

    # 4. Training Loop
    print(f"Training candidate model...")
    for epoch in range(epochs):
        for item in train_set:
            model.train_step(item["X"], item["y"], item["r"], lr=lr)
            
        if epoch % 100 == 0:
            val_correct = 0
            for item in val_set:
                probs, scores, h = model.forward(item["X"])
                if np.argmax(probs[0]) == item["y"]: val_correct += 1
            val_acc = val_correct / len(val_set) if val_set else 1.0
            print(f"Epoch {epoch}/{epochs} | Val Acc: {val_acc*100:.1f}%")

    # 5. Promotion Gate
    new_v = get_next_version()
    candidate_model_path = os.path.join(MODEL_DIR, f"world_policy_{new_v}.json")
    model.save(candidate_model_path)
    
    print(f"Evaluating candidate {new_v}...")
    temp_latest = LATEST_JSON + ".tmp"
    if os.path.exists(LATEST_JSON): os.rename(LATEST_JSON, temp_latest)
    
    with open(LATEST_JSON, 'w') as f:
        json.dump({"version": new_v, "model_path": os.path.basename(candidate_model_path)}, f)
    
    report = evaluate(model_version=new_v)
    new_acc = report["accuracy"]
    
    current_acc = 0.0
    if os.path.exists(temp_latest):
        with open(temp_latest, 'r') as f:
            prev_v = json.load(f)["version"]
            meta_path = os.path.join(MODEL_DIR, f"metadata_{prev_v}.json")
            if os.path.exists(meta_path):
                with open(meta_path, 'r') as f_m:
                    current_acc = json.load(f_m).get("benchmark_accuracy", 0.0)

    metadata = {
        "version": new_v,
        "created_at": datetime.datetime.now().isoformat(),
        "training_examples_count": len(train_set),
        "benchmark_accuracy": new_acc,
        "per_action_accuracy": report["per_action_accuracy"],
        "notes": "Hard-negative augmented"
    }
    with open(os.path.join(MODEL_DIR, f"metadata_{new_v}.json"), 'w') as f:
        json.dump(metadata, f, indent=2)

    promote = force_promote or (new_acc > current_acc)
    if promote:
        print(f"PROMOTING {new_v}: {current_acc*100:.2f}% -> {new_acc*100:.2f}%")
        if os.path.exists(temp_latest): os.remove(temp_latest)
    else:
        print(f"REJECTING {new_v}: {new_acc*100:.2f}% <= {current_acc*100:.2f}%")
        if os.path.exists(temp_latest): os.rename(temp_latest, LATEST_JSON)
            
    return promote

if __name__ == "__main__":
    train()
