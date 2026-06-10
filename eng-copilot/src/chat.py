import requests
import json
import sys
import os
from datetime import datetime

LOG_DIR = os.path.expanduser('~/code_with_bhim/eng-copilot/logs')
MODEL = "phi"

def chat(prompt):
    url = "http://localhost:11434/api/generate"
    data = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False
    }

    try:
        response = requests.post(url, json=data)
        response.raise_for_status()
        reply = response.json().get('response', '')

        # Logging
        date_str = datetime.now().strftime("%Y%m%d")
        log_file = os.path.join(LOG_DIR, f"chat_{date_str}.jsonl")
        
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "prompt": prompt,
            "response": reply
        }
        
        with open(log_file, 'a') as f:
            f.write(json.dumps(log_entry) + "\n")

        print(reply)

    except Exception as e:
        print(f"Error communicating with Ollama: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 chat.py \"your prompt\"")
    else:
        user_prompt = sys.argv[1]
        chat(user_prompt)
