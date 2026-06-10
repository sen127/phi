import subprocess
import json
import re
from typing import Dict, Any

def generate_test_code(proposed_tool: Dict[str, Any], tool_code: str, model: str = "phi") -> str:
    """
    Generates Python test code for a newly generated tool.
    """
    prompt = f"""You are a Python QA.
Write a script to test the tool code below.

TOOL NAME: {proposed_tool.get('name')}
TOOL CODE:
{tool_code}

USE THIS TEMPLATE:
import unittest
from {proposed_tool.get('name').lower()} import run_{proposed_tool.get('name').lower()}

class TestTool(unittest.TestCase):
    def test_run(self):
        # Call the function and assert it returns a dict
        res = run_{proposed_tool.get('name').lower()}() # fill with example args
        self.assertIsInstance(res, dict)

if __name__ == '__main__':
    unittest.main()

RULES:
- NO TALK.
- NO COMMENTS.
"""

    try:
        process = subprocess.run(["ollama", "run", model, prompt], capture_output=True, text=True, check=True)
        response = process.stdout.strip()
        
        # Sanitize
        ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
        response = ansi_escape.sub('', response)
        
        # Robust extraction
        if "```python" in response:
            response = response.split("```python")[1]
            if "```" in response:
                response = response.split("```")[0]
        elif "```" in response:
            response = response.split("```")[1]
            if "```" in response:
                response = response.split("```")[0]
        
        response = response.strip()
        
        if "unittest" in response or "assert " in response or "def test_" in response:
            return response
        
        return f"# Error: Generated response does not look like a test script. Raw: {response[:100]}"
    except Exception as e:
        return f"# Error generating tests: {str(e)}"
