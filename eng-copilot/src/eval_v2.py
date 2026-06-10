import requests
import json
import os
from datetime import datetime
import time

EVAL_FILE = os.path.expanduser('~/code_with_bhim/eng-copilot/eval/core.jsonl')
RESULTS_DIR = os.path.expanduser('~/code_with_bhim/eng-copilot/eval')
LOG_FILE = os.path.expanduser('~/code_with_bhim/eng-copilot/logs/eval_v2.log')
MODEL = "phi"

def log(msg):
    timestamp = datetime.now().isoformat()
    with open(LOG_FILE, 'a') as f:
        f.write(f"[{timestamp}] {msg}\n")
    print(msg)

def run_eval(limit_prompts=None):
    url = "http://localhost:11434/api/generate"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = os.path.join(RESULTS_DIR, f"results_{timestamp}.jsonl")
    
    if not os.path.exists(EVAL_FILE):
        log(f"Error: {EVAL_FILE} not found.")
        return

    with open(EVAL_FILE, 'r') as f:
        prompts = [json.loads(line) for line in f]

    if limit_prompts:
        prompts = prompts[:limit_prompts]

    log(f"Running evaluation for {len(prompts)} prompts...")

    for i, entry in enumerate(prompts):
        prompt = entry['prompt']
        log(f"[{i+1}/{len(prompts)}] Processing: {prompt[:50]}...")
        
        data = {
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": 1000,
                "temperature": 0
            }
        }
        
        start_time = time.time()
        try:
            response = requests.post(url, json=data, timeout=120)
            response.raise_for_status()
            reply = response.json().get('response', '')
            duration = time.time() - start_time
            
            result_entry = {
                "prompt": prompt,
                "response": reply,
                "timestamp": datetime.now().isoformat(),
                "duration": duration
            }
            
            with open(results_file, 'a') as rf:
                rf.write(json.dumps(result_entry) + "\n")
            
            log(f"[{i+1}/{len(prompts)}] Success in {duration:.2f}s")
                
        except Exception as e:
            log(f"[{i+1}/{len(prompts)}] Error: {e}")

    log(f"Evaluation complete. Results saved to {results_file}")

if __name__ == "__main__":
    run_eval(limit_prompts=5)
