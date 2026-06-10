import json
import os
import sys
import datetime
import numpy as np
from collections import Counter

# Add project root to path
root_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if root_path not in sys.path:
    sys.path.append(root_path)

import core.learning.world_embedding.predict as world_predict
import core.learning.world_embedding.feature_builder as feature_builder
import core.learning.world_embedding.experience_log as experience_log
from core.learning.world_embedding.schemas import ACTIONS, action_to_idx

BENCHMARK_PATH = "core/learning/world_embedding/benchmarks/world_routing_benchmark.jsonl"
REPORT_DIR = "core/learning/world_embedding/eval_reports"
FAILURE_PATH = "core/learning/world_embedding/failures/latest_failures.jsonl"

def evaluate(model_version="latest", log_as_experiences=False):
    if not os.path.exists(BENCHMARK_PATH):
        print(f"Error: Benchmark not found at {BENCHMARK_PATH}")
        return

    os.makedirs(REPORT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(FAILURE_PATH), exist_ok=True)

    benchmark = []
    with open(BENCHMARK_PATH, 'r') as f:
        for line in f:
            benchmark.append(json.loads(line))

    results = []
    failures = []
    
    y_true = []
    y_pred = []
    
    correct_confidences = []
    incorrect_confidences = []
    
    risk_scores = {"low": [], "medium": [], "high": []}

    print(f"Running evaluation on {len(benchmark)} queries...")

    for i, row in enumerate(benchmark):
        query = row["query"]
        expected = row["expected_action"]
        
        # Get prediction
        # Suppress predict.py stdout if possible, but predict() already prints
        # Let's use it as is for now
        prediction = world_predict.predict(query)
        predicted = prediction["action"]
        confidence = prediction["confidence"]
        risk = prediction["risk"]
        
        y_true.append(expected)
        y_pred.append(predicted)
        
        is_correct = (predicted == expected)
        
        exp_id = "N/A"
        if log_as_experiences:
            feat = feature_builder.build_features(query)
            exp_id = experience_log.log_experience(
                query=query, features=feat, predicted_action=predicted,
                confidence=confidence, risk_score=risk, expected_reward=0.0,
                final_action=predicted, route_result="eval", 
                answer_summary=f"Expected: {expected}",
                world_vector=prediction["world_vector"]
            )

        if is_correct:
            correct_confidences.append(confidence)
        else:
            incorrect_confidences.append(confidence)
            failures.append({
                "benchmark_id": row.get("id"),
                "experience_id": exp_id,
                "query": query,
                "expected": expected,
                "predicted": predicted,
                "confidence": confidence,
                "risk_score": risk,
                "model_version": model_version
            })
            
        risk_scores[row["risk_level"]].append(risk)
        
        results.append({
            "id": row.get("id"),
            "correct": is_correct,
            "predicted": predicted,
            "expected": expected
        })

    accuracy = sum(1 for r in results if r["correct"]) / len(results)
    
    # Per-action accuracy
    per_action = {}
    for action in ACTIONS:
        total = sum(1 for r in results if r["expected"] == action)
        if total > 0:
            correct = sum(1 for r in results if r["expected"] == action and r["predicted"] == action)
            per_action[action] = correct / total

    # Save Failures
    with open(FAILURE_PATH, 'w') as f:
        for fail in failures:
            f.write(json.dumps(fail) + "\n")

    # Generate Report
    timestamp = datetime.datetime.now().isoformat()
    report = {
        "timestamp": timestamp,
        "model_version": model_version,
        "total_queries": len(benchmark),
        "accuracy": accuracy,
        "per_action_accuracy": per_action,
        "avg_confidence_correct": float(np.mean(correct_confidences)) if correct_confidences else 0,
        "avg_confidence_incorrect": float(np.mean(incorrect_confidences)) if incorrect_confidences else 0,
        "avg_risk_score": {k: float(np.mean(v)) if v else 0 for k, v in risk_scores.items()}
    }
    
    report_file = os.path.join(REPORT_DIR, f"report_{model_version}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\n--- EVALUATION SUMMARY ---")
    print(f"Accuracy: {accuracy*100:.2f}%")
    print(f"Report saved to {report_file}")
    
    print("\nPer-Action Accuracy:")
    for action, acc in per_action.items():
        print(f"  {action:<20}: {acc*100:.1f}%")
        
    print(f"\nAvg Confidence (Correct): {report['avg_confidence_correct']:.4f}")
    print(f"Avg Confidence (Incorrect): {report['avg_confidence_incorrect']:.4f}")
    
    return report

if __name__ == "__main__":
    evaluate()
