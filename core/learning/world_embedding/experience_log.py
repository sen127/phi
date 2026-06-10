import json
import os
import datetime
import uuid
from typing import List, Dict, Any, Optional
from core.learning.world_embedding.schemas import Experience, WorldFeatures

LOG_PATH = os.path.join(os.path.dirname(__file__), "experience_log.jsonl")

def log_experience(
    query: str, 
    features: WorldFeatures, 
    predicted_action: str, 
    reward: Optional[float] = None, 
    consequence: str = "",
    confidence: float = 0.0,
    risk_score: float = 0.0,
    expected_reward: float = 0.0,
    final_action: str = "",
    route_result: str = "",
    tool_used: Optional[str] = None,
    answer_summary: str = "",
    world_vector: Optional[List[float]] = None
) -> str:
    experience_id = str(uuid.uuid4())
    exp = {
        "experience_id": experience_id,
        "timestamp": datetime.datetime.now().isoformat(),
        "query": query,
        "features": features.__dict__,
        "predicted_action": predicted_action,
        "confidence": confidence,
        "risk_score": risk_score,
        "expected_reward": expected_reward,
        "final_action": final_action,
        "route_result": route_result,
        "tool_used": tool_used,
        "answer_summary": answer_summary[:200], # Truncate for log
        "reward": reward,
        "consequence": consequence,
        "outcome_label": None,
        "correct_action": None,
        "world_vector_summary": f"dim_{len(world_vector)}" if world_vector else None
    }
    with open(LOG_PATH, 'a') as f:
        f.write(json.dumps(exp) + "\n")
    return experience_id

def label_experience(experience_id: str, label: str, correct_action: Optional[str] = None) -> bool:
    if not os.path.exists(LOG_PATH):
        return False
    
    label_to_reward = {
        "good": 1.0,
        "partial": 0.2,
        "bad": -1.0
    }
    
    updated = False
    temp_path = LOG_PATH + ".tmp"
    with open(LOG_PATH, 'r') as f_in, open(temp_path, 'w') as f_out:
        for line in f_in:
            data = json.loads(line)
            if data.get("experience_id") == experience_id:
                data["outcome_label"] = label
                data["reward"] = label_to_reward.get(label, 0.0)
                if correct_action:
                    data["correct_action"] = correct_action
                updated = True
            f_out.write(json.dumps(data) + "\n")
    
    if updated:
        os.replace(temp_path, LOG_PATH)
    else:
        os.remove(temp_path)
    return updated

def load_experiences() -> List[Dict[str, Any]]:
    if not os.path.exists(LOG_PATH):
        return []
    exps = []
    with open(LOG_PATH, 'r') as f:
        for line in f:
            exps.append(json.loads(line))
    return exps
