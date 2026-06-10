import subprocess
import json

def test_query(query):
    print(f"Testing: {query}")
    prompt = f"Answer this question in 10 words: {query}"
    try:
        # Use simple string prompt to avoid complex shell escaping
        result = subprocess.run(["ollama", "run", "phi", prompt], 
                               capture_output=True, text=True, check=True)
        print(f"Response: {result.stdout.strip()}")
    except Exception as e:
        print(f"Error: {e}")

test_query("What is 1+1?")
test_query("What is capital of France?")
