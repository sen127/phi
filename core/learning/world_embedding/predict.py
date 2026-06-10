import os
import argparse
import json
import numpy as np
from core.learning.world_embedding.schemas import ACTIONS, idx_to_action, WorldFeatures
from core.learning.world_embedding.feature_builder import build_features
from core.learning.world_embedding.world_vector_model import WorldVectorModel

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
LATEST_PATH = os.path.join(MODEL_DIR, "latest.json")

def predict(query: str):
    # Load model if exists, else init new
    input_dim = len(WorldFeatures().to_vector())
    action_dim = len(ACTIONS)
    
    model_path = None
    if os.path.exists(LATEST_PATH):
        with open(LATEST_PATH, 'r') as f:
            latest = json.load(f)
            model_path = os.path.join(MODEL_DIR, latest["model_path"])
            
    if model_path and os.path.exists(model_path):
        model = WorldVectorModel.load(model_path)
    else:
        model = WorldVectorModel(input_dim, action_dim)
        
    feat = build_features(query)
    X = np.array(feat.to_vector())
    
    probs, scores, h = model.forward(X)
    
    action_idx = np.argmax(probs[0])
    action = idx_to_action(action_idx)
    
    # scores: [risk, reward, impact]
    risk_score = float(scores[0, 0])
    reward_score = float(scores[0, 1]) * 2.0 - 1.0 # Scale back to -1,1
    impact_score = float(scores[0, 2])
    confidence = float(probs[0, action_idx])
    
    print("\nWORLD EMBEDDING TRACE:")
    print(f"- 100d vector shape: {h.shape}")
    print(f"- predicted_action: {action}")
    print(f"- risk_score: {risk_score:.4f}")
    print(f"- expected_reward: {reward_score:.4f}")
    print(f"- impact_score: {impact_score:.4f}")
    print(f"- confidence: {confidence:.4f}")
    
    return {
        "world_vector": h.tolist()[0],
        "action": action,
        "risk": risk_score,
        "reward": reward_score,
        "impact": impact_score,
        "confidence": confidence
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    args = parser.parse_args()
    predict(args.query)
