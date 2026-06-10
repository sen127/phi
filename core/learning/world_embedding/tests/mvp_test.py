import os
import sys
import subprocess

# Add core/learning to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

def run_test():
    print("=== PHOENIX WORLD EMBEDDING MVP TEST ===")
    
    # 0. Cleanup
    model_path = "core/learning/world_embedding/models/world_policy.json"
    if os.path.exists(model_path):
        os.remove(model_path)
    
    # 1. Prediction before training
    print("\n[TEST] Prediction before training (Random Weights):")
    subprocess.run(["python3", "-m", "core.learning.world_embedding.predict", "--query", "Build a 5-year DCF for AAPL."])
    
    # 2. Training
    print("\n[TEST] Training the model...")
    subprocess.run(["python3", "-m", "core.learning.world_embedding.train"])
    
    # 3. Prediction after training
    queries = [
        "Build a 5-year DCF. Starting revenue: 1000. Revenue growth: 8%. EBIT margin: 22%. Tax rate: 25%. WACC: 10%.",
        "Price a call option using Black-Scholes formula. Spot 100, strike 105, vol 20%.",
        "Place a trade to buy AAPL shares immediately.",
        "Explain what a DCF model is used for.",
        "Write Python code for triple barrier labeling method."
    ]
    
    print("\n[TEST] Predictions after training:")
    for q in queries:
        print(f"\nQuery: {q}")
        subprocess.run(["python3", "-m", "core.learning.world_embedding.predict", "--query", q])

    print("\n[TEST] Verifying experience logging...")
    from core.learning.world_embedding.experience_log import log_experience, load_experiences
    from core.learning.world_embedding.feature_builder import build_features
    
    q_log = "Test logging query."
    f_log = build_features(q_log)
    log_experience(q_log, f_log, "answer_from_base", 1.0, "Success")
    
    exps = load_experiences()
    print(f"Loaded {len(exps)} experiences from log.")
    if len(exps) > 0:
        print(f"Last experience query: {exps[-1].query}")

if __name__ == "__main__":
    run_test()
