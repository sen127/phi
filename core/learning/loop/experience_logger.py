import json
import os
import datetime
import uuid
from typing import Optional, Dict, Any

LOG_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "logs", "experience_log.jsonl"))

def log_experience(
    source: str,
    query: str,
    route: str,
    confidence: float,
    answer: str,
    tool_used: Optional[str] = None,
    success_signal: Optional[float] = None,
    benchmark: Optional[str] = None,
    expected_answer: Optional[str] = None,
    correct: Optional[bool] = None,
    failure_type: Optional[str] = None,
    world_vector: Optional[list] = None
) -> str:
    experience_id = str(uuid.uuid4())
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    
    entry = {
        "id": experience_id,
        "timestamp": datetime.datetime.now().isoformat(),
        "source": source,
        "query": query,
        "route": route,
        "confidence": confidence,
        "answer": answer[:1000], # Truncate very long answers
        "tool_used": tool_used,
        "success_signal": success_signal,
        "benchmark": benchmark,
        "expected_answer": expected_answer,
        "correct": correct,
        "failure_type": failure_type,
        "world_vector_summary": f"dim_{len(world_vector)}" if world_vector else None
    }
    
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")
        
    return experience_id
