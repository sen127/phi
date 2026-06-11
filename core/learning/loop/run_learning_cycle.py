import argparse
import sys
import os
import json
import shutil
import datetime

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import core.learning.loop.lesson_extractor as lesson_extractor
import core.learning.loop.dataset_builder as dataset_builder
import core.learning.loop.train_candidate as train_candidate
import core.learning.loop.evaluate_candidate as evaluate_candidate
import core.learning.loop.promotion_gate as promotion_gate

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "learning", "world_embedding", "models"))
CANDIDATE_DIR = os.path.join(MODEL_DIR, "candidates")
LATEST_JSON = os.path.join(MODEL_DIR, "latest.json")

def analyze_latest():
    eval_results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "evals", "standard_benchmarks", "results"))
    files = [f for f in os.listdir(eval_results_dir) if f.startswith("run_") and f.endswith(".jsonl")]
    if files:
        latest = sorted(files)[-1]
        run_id = latest.replace("run_", "").replace(".jsonl", "")
        print(f"=== ANALYZING EVALUATION RUN: {run_id} ===")
        print(f"Result file: run_{run_id}.jsonl")
        
        analysis = lesson_extractor.extract_lessons(run_id)
        if "error" in analysis:
            return None

        stats = analysis["stats"]
        print(f"Rows analyzed: {stats['total_questions']}")
        print(f"World accuracy: {stats['world_correct']/stats['total_questions']*100:.1f}%")
        print(f"Raw accuracy: {stats['raw_correct']/stats['total_questions']*100:.1f}%")
        
        # Diagnostics
        total_losses = sum(len(v) for v in stats["world_losses_by_bench"].values())
        total_wins = sum(len(v) for v in stats["world_wins_by_bench"].values())
        print(f"Raw-win / World-fail (Losses): {total_losses}")
        print(f"World-win / Raw-fail (Wins): {total_wins}")
        print(f"create_new_tool benchmark count: {len(stats['create_tool_bench'])}")
        print(f"Lessons written: {analysis['lessons_count']}")
        print(f"Report: {analysis['report_path']}")
        
        return run_id
    else:
        print("No evaluation runs found.")
        return None

def run_cycle(dry_run=False, allow_small_dataset=False):
    print("=== STARTING PHI LEARNING CYCLE ===")
    analyze_latest()

    print("\n[Step 2/5] Building training pool...")
    if not dry_run:
        dataset_builder.build_dataset()
    else:
        print("  (Dry run: Skipping dataset build)")

    print("\n[Step 3/5] Training candidate model...")
    candidate_path = None
    if not dry_run:
        candidate_path = train_candidate.train_candidate(allow_small_dataset=allow_small_dataset)
    else:
        print("  (Dry run: Skipping training)")
        
    print("\n[Step 4/5] Evaluating candidate...")
    report = None
    if not dry_run and candidate_path:
        report = evaluate_candidate.evaluate_candidate(candidate_path)
    else:
        print("  (Dry run: Skipping evaluation)")
        
    print("\n[Step 5/5] Promotion gate...")
    if not dry_run and report:
        promotion_gate.promote_candidate(candidate_path, report)
    else:
        print("  (Dry run: Skipping promotion)")
        
    print("\n=== LEARNING CYCLE COMPLETE ===")

def rollback_last():
    print("=== ROLLBACK INITIATED ===")
    if not os.path.exists(LATEST_JSON):
        print("Error: latest.json not found.")
        return
        
    with open(LATEST_JSON, 'r') as f:
        curr = json.load(f)
        curr_v = curr["version"]
        
    v_num = int(curr_v[1:])
    if v_num <= 0:
        print("Error: Cannot rollback v000.")
        return
        
    prev_v = f"v{v_num - 1:03d}"
    prev_model_name = f"world_policy_{prev_v}.json"
    prev_path = os.path.join(MODEL_DIR, prev_model_name)
    if not os.path.exists(prev_path):
        prev_path = os.path.join(MODEL_DIR, "archive", prev_model_name)
        
    if os.path.exists(prev_path):
        print(f"Rolling back from {curr_v} to {prev_v}...")
        dest_path = os.path.join(MODEL_DIR, prev_model_name)
        if not os.path.exists(dest_path):
            shutil.copy(prev_path, dest_path)
        with open(LATEST_JSON, 'w') as f:
            json.dump({"version": prev_v, "model_path": prev_model_name}, f)
        print(f"SUCCESS: Set active model to {prev_v}")
    else:
        print(f"Error: Previous model {prev_v} not found in models/ or archive/.")

def reject_candidate(path, reason):
    print(f"=== REJECTING CANDIDATE: {path} ===")
    meta_path = path.replace(".json", ".meta")
    if not os.path.exists(path):
        print(f"Error: Candidate file {path} not found.")
        return
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            meta = json.load(f)
    meta["status"] = "rejected"
    meta["rejection_reason"] = reason
    meta["rejected_at"] = datetime.datetime.now().isoformat()
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata updated at {meta_path}")

def promote_candidate_manual(path, report_path=None):
    print(f"=== MANUAL PROMOTION INITIATED: {path} ===")
    if not os.path.exists(path):
        print(f"Error: Candidate file {path} not found.")
        return
    if not report_path:
        report_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "learning", "world_embedding", "eval_reports"))
        files = [f for f in os.listdir(report_dir) if f.startswith("report_candidate_eval_") and f.endswith(".json")]
        if not files:
            print("Error: No candidate eval reports found. Please specify --eval-report.")
            return
        report_path = os.path.join(report_dir, sorted(files)[-1])
        print(f"Using latest report: {report_path}")
    with open(report_path, 'r') as f:
        report = json.load(f)
    promotion_gate.promote_candidate(path, report)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--analyze-latest-eval", action="store_true")
    parser.add_argument("--build-dataset", action="store_true")
    parser.add_argument("--train-candidate", action="store_true")
    parser.add_argument("--evaluate-candidate", help="path to candidate")
    parser.add_argument("--cycle", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rollback-last", action="store_true")
    parser.add_argument("--allow-small-dataset", action="store_true")
    parser.add_argument("--reject-candidate", help="path to candidate json")
    parser.add_argument("--reason", help="reason for rejection")
    parser.add_argument("--promote-candidate", help="path to candidate json")
    parser.add_argument("--eval-report", help="path to candidate eval report json")
    args = parser.parse_args()

    if args.reject_candidate:
        if not args.reason:
            print("Error: --reason is required when rejecting a candidate.")
            sys.exit(1)
        reject_candidate(args.reject_candidate, args.reason)
    elif args.promote_candidate:
        promote_candidate_manual(args.promote_candidate, args.eval_report)
    elif args.analyze_latest_eval:
        analyze_latest()
    elif args.build_dataset:
        dataset_builder.build_dataset()
    elif args.train_candidate:
        train_candidate.train_candidate(allow_small_dataset=args.allow_small_dataset)
    elif args.evaluate_candidate:
        evaluate_candidate.evaluate_candidate(args.evaluate_candidate)
    elif args.cycle:
        run_cycle(dry_run=args.dry_run, allow_small_dataset=args.allow_small_dataset)
    elif args.rollback_last:
        rollback_last()
    else:
        parser.print_help()
