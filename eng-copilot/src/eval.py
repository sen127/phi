import requests
import json
import os
from datetime import datetime

EVAL_FILE = os.path.expanduser('~/code_with_bhim/eng-copilot/eval/core.jsonl')
RESULTS_DIR = os.path.expanduser('~/code_with_bhim/eng-copilot/eval')
MODEL = "phi"

def run_eval():
    url = "http://localhost:11434/api/generate"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = os.path.join(RESULTS_DIR, f"results_{timestamp}.jsonl")
    
    if not os.path.exists(EVAL_FILE):
        print(f"Error: {EVAL_FILE} not found.")
        return

    with open(EVAL_FILE, 'r') as f:
        prompts = [json.loads(line) for line in f]

    print(f"Running evaluation for {len(prompts)} prompts...")

    for i, entry in enumerate(prompts):
        prompt = entry['prompt']
        print(f"[{i+1}/{len(prompts)}] Processing...")
        
        data = {
            "model": MODEL,
            "prompt": prompt,
            "stream": False
        }
        
        try:
            response = requests.post(url, json=data)
            response.raise_for_status()
            reply = response.json().get('response', '')
            
            result_entry = {
                "prompt": prompt,
                "response": reply,
                "timestamp": datetime.now().isoformat()
            }
            
            with open(results_file, 'a') as rf:
                rf.write(json.dumps(result_entry) + "\n")
                
        except Exception as e:
            print(f"Error evaluating prompt {i+1}: {e}")

    print(f"Evaluation complete. Results saved to {results_file}")

if __name__ == "__main__":
    run_eval()
