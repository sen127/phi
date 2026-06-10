import subprocess
import json
import re
from typing import Dict, Any

def repair_tool_code(proposed_tool: Dict[str, Any], tool_code: str, test_output: str, model: str = "phi") -> str:
    """
    Attempts to repair tool code based on failing test output.
    """
    prompt = f"""You are a senior quantitative finance developer.
The tool code you generated for '{proposed_tool.get('name')}' failed its tests.

TOOL CODE:
{tool_code}

TEST FAILURE OUTPUT:
{test_output}

REQUIRED THEORY:
{json.dumps(proposed_tool.get('required_theory'), indent=2)}

STRICT CONSTRAINTS:
- Fix the logic errors in the code.
- Maintain all previous constraints (standard library ONLY, NO side effects).
- Output ONLY the full corrected Python code block. NO explanation.

FIXED PYTHON CODE:"""

    try:
        process = subprocess.run(["ollama", "run", model, prompt], capture_output=True, text=True, check=True)
        response = process.stdout.strip()
        
        # Sanitize
        ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
        response = ansi_escape.sub('', response)
        
        # Extract code block
        match = re.search(r'```python\n(.*?)\n```', response, re.DOTALL)
        if match:
            return match.group(1)
        match = re.search(r'```\n(.*?)\n```', response, re.DOTALL)
        if match:
            return match.group(1)
        
        return response
    except Exception as e:
        return f"# Error repairing code: {str(e)}"
