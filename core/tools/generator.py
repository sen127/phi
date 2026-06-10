import subprocess
import json
import re
from typing import Dict, Any

def generate_tool_code(proposed_tool: Dict[str, Any], model: str = "phi") -> str:
    """
    Generates Python code for a new tool based on its description and required theory.
    """
    prompt = f"""You are a Python quant developer.
Write a script for tool '{proposed_tool.get('name')}'.

DESCRIPTION:
{proposed_tool.get('description')}

REQUIRED THEORY:
{json.dumps(proposed_tool.get('required_theory'), indent=2)}

RULES:
- Standard library ONLY. NO scipy, NO numpy, NO pandas.
- For normal CDF, use this snippet:
  def cdf(x):
      return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0
- Define function 'run_{proposed_tool.get('name').lower()}' taking arguments.
- Return a dict with results.
- Pure code only, no talk.

PYTHON CODE:"""

    try:
        process = subprocess.run(["ollama", "run", model, prompt], capture_output=True, text=True, check=True)
        response = process.stdout.strip()
        
        # Sanitize ANSI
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
        
        # Final sanity check
        if "def " in response or "import " in response:
            return response
        
        return f"# Error: Generated response does not appear to be code. Raw: {response[:100]}"
    except Exception as e:
        return f"# Error generating code: {str(e)}"
