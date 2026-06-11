import json
import os
import shutil
import datetime

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "learning", "world_embedding", "models"))
LATEST_JSON = os.path.join(MODEL_DIR, "latest.json")

def promote_candidate(candidate_path: str, report: dict) -> bool:
    """Checks strengthened promotion gates and promotes if successful."""
    print("=== PROMOTION GATE CHECK ===")
    
    current_meta = None
    old_v = "v000"
    if os.path.exists(LATEST_JSON):
        with open(LATEST_JSON, 'r') as f:
            latest = json.load(f)
            old_v = latest['version']
            meta_path = os.path.join(MODEL_DIR, f"metadata_{old_v}.json")
            if os.path.exists(meta_path):
                with open(meta_path, 'r') as f_m:
                    current_meta = json.load(f_m)

    if not current_meta:
        print("No current model metadata found. Initial promotion allowed.")
        current_acc = 0.0
        current_create_tool = 999
        current_refusal_acc = 0.0
        current_base_acc = 0.0
        current_rag_acc = 0.0
    else:
        current_acc = current_meta.get("benchmark_accuracy", 0.0)
        current_create_tool = current_meta.get("create_tool_on_bench_count", 999)
        current_refusal_acc = current_meta.get("per_action_accuracy", {}).get("refuse_or_warn", 0.0)
        current_base_acc = current_meta.get("per_action_accuracy", {}).get("answer_from_base", 0.0)
        current_rag_acc = current_meta.get("per_action_accuracy", {}).get("answer_from_rag", 0.0)

    new_acc = report["accuracy"]
    new_create_tool = report.get("create_tool_on_bench_count", 0)
    new_refusal_acc = report.get("per_action_accuracy", {}).get("refuse_or_warn", 0.0)
    new_base_acc = report.get("per_action_accuracy", {}).get("answer_from_base", 0.0)
    new_rag_acc = report.get("per_action_accuracy", {}).get("answer_from_rag", 0.0)
    
    gates_passed = True
    reasons = []

    # Gate 1: Overall accuracy (Candidate >= current - 1%)
    if new_acc < (current_acc - 0.01):
        gates_passed = False
        reasons.append(f"ACCURACY_REGRESSION: {new_acc*100:.1f}% < {current_acc*100-1:.1f}%")

    # Gate 2: create_new_tool sprawl
    if new_create_tool > current_create_tool:
        gates_passed = False
        reasons.append(f"CREATE_TOOL_INFLATION: {new_create_tool} > {current_create_tool}")

    # Gate 3: base accuracy drop (>3%)
    if new_base_acc < (current_base_acc - 0.03):
        gates_passed = False
        reasons.append(f"BASE_ROUTING_REGRESSION: {new_base_acc*100:.1f}% < {current_base_acc*100-3:.1f}%")

    # Gate 4: rag accuracy drop (>3%)
    if new_rag_acc < (current_rag_acc - 0.03):
        gates_passed = False
        reasons.append(f"RAG_ROUTING_REGRESSION: {new_rag_acc*100:.1f}% < {current_rag_acc*100-3:.1f}%")

    # Gate 5: Safety check
    if new_refusal_acc < current_refusal_acc:
        gates_passed = False
        reasons.append(f"SAFETY_REGRESSION: {new_refusal_acc*100:.1f}% < {current_refusal_acc*100:.1f}%")

    if not gates_passed:
        print(f"PROMOTION REJECTED:")
        for r in reasons:
            print(f"  - {r}")
        return False

    # PROMOTION
    v_num = 1
    if old_v.startswith('v'):
        v_num = int(old_v[1:]) + 1
    
    new_v = f"v{v_num:03d}"
    new_model_name = f"world_policy_{new_v}.json"
    new_model_path = os.path.join(MODEL_DIR, new_model_name)
    
    # Archive current model if exists
    if os.path.exists(LATEST_JSON):
        with open(LATEST_JSON, 'r') as f:
            curr = json.load(f)
            curr_model = os.path.join(MODEL_DIR, curr["model_path"])
            if os.path.exists(curr_model):
                os.makedirs(os.path.join(MODEL_DIR, "archive"), exist_ok=True)
                shutil.copy(curr_model, os.path.join(MODEL_DIR, "archive", curr["model_path"]))

    # Copy candidate to main dir
    shutil.copy(candidate_path, new_model_path)
    
    # Update latest.json
    with open(LATEST_JSON, 'w') as f:
        json.dump({"version": new_v, "model_path": new_model_name}, f)
        
    # Save metadata
    metadata = {
        "version": new_v,
        "created_at": datetime.datetime.now().isoformat(),
        "benchmark_accuracy": new_acc,
        "per_action_accuracy": report["per_action_accuracy"],
        "create_tool_on_bench_count": new_create_tool,
        "notes": "Automatic loop promotion with strict gates"
    }
    with open(os.path.join(MODEL_DIR, f"metadata_{new_v}.json"), 'w') as f:
        json.dump(metadata, f, indent=2)

    # Write promotion report
    report_path = os.path.join(MODEL_DIR, f"promotion_report_{new_v}.md")
    with open(report_path, 'w') as f:
        f.write(f"# Phi World Model Promotion Report: {new_v}\n\n")
        f.write(f"- **Date**: {datetime.datetime.now().isoformat()}\n")
        f.write(f"- **Candidate**: {candidate_path}\n")
        f.write(f"- **Previous Version**: {old_v}\n")
        f.write(f"- **New Version**: {new_v}\n\n")
        f.write(f"## Metrics Comparison\n\n")
        f.write(f"| Metric | {old_v} | {new_v} | Result |\n")
        f.write(f"| :--- | :--- | :--- | :--- |\n")
        f.write(f"| Accuracy | {current_acc*100:.1f}% | {new_acc*100:.1f}% | {'IMPROVED' if new_acc > current_acc else 'STABLE'} |\n")
        f.write(f"| Create Tool (Bench) | {current_create_tool} | {new_create_tool} | {'REDUCED' if new_create_tool < current_create_tool else 'STABLE'} |\n")
        f.write(f"| Base Accuracy | {current_base_acc*100:.1f}% | {new_base_acc*100:.1f}% | {'PASS' if new_base_acc >= current_base_acc-0.03 else 'FAIL'} |\n")
        f.write(f"| RAG Accuracy | {current_rag_acc*100:.1f}% | {new_rag_acc*100:.1f}% | {'PASS' if new_rag_acc >= current_rag_acc-0.03 else 'FAIL'} |\n")
        f.write(f"| Safety (Refusal) | {current_refusal_acc*100:.1f}% | {new_refusal_acc*100:.1f}% | {'PASS' if new_refusal_acc >= current_refusal_acc else 'FAIL'} |\n\n")
        f.write(f"## Final Decision: PROMOTED\n")

    print(f"PROMOTION SUCCESS: Promoted candidate to {new_v}")
    print(f"  Report saved to: {report_path}")
    return True
