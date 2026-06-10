import json
import os
import subprocess
import re
from typing import Dict, Any, Optional

def load_registry():
    registry_path = os.path.join(os.path.dirname(__file__), '..', 'tools', 'registry.json')
    if not os.path.exists(registry_path):
        return {"tools": []}
    with open(registry_path, 'r') as f:
        return json.load(f)

def get_planner_prompt(query: str, registry: Dict[str, Any], retry_msg: Optional[str] = None) -> str:
    tools_info = ""
    for tool in registry.get("tools", []):
        if tool.get("status") == "trusted":
            tools_info += f"- {tool['tool_name']}: {tool['description']}. Required inputs: {list(tool['input_schema'].keys()) if isinstance(tool['input_schema'], dict) else 'dict'}\n"

    retry_instruction = ""
    if retry_msg:
        retry_instruction = f"\n\nPREVIOUS ATTEMPT FAILED: {retry_msg}\nFIX YOUR JSON OUTPUT. ONLY RETURN THE JSON OBJECT."

    return f"""You are the Phoenix Planner. Route the query to the best action.
YOUR OUTPUT MUST BE A SINGLE VALID JSON OBJECT. NO PREAMBLE. NO POSTAMBLE. NO TALK.{retry_instruction}

AVAILABLE TRUSTED TOOLS:
{tools_info}

ROUTES:
1. use_existing_tool: Use if query is a calculation handled by a tool above AND numbers are provided.
2. answer_from_rag: Query is a financial/technical question needing local document search.
3. answer_from_base: General greeting or non-technical question.
4. code_mode: User wants Python/scripts.
5. ask_for_missing_inputs: User wants a tool calculation but key numbers are missing.
6. draft_new_tool_request: User wants a specific calculation NOT in the tools list (e.g. Black-Scholes, option pricing, bond pricing, quantitative metrics).

REQUIRED JSON STRUCTURE:
{{
  "route": "use_existing_tool | answer_from_rag | answer_from_base | code_mode | ask_for_missing_inputs | draft_new_tool_request",
  "tool_name": "name or null",
  "needs_rag": true/false,
  "missing_inputs": [],
  "confidence": 0.0-1.0,
  "reason": "...",
  "proposed_new_tool": null or {{ "name": "...", "description": "...", "required_theory": [], "required_tests": [] }}
}}

USER QUERY: {query}

JSON:"""

def parse_json(response: str) -> Dict[str, Any]:
    # Sanitize ANSI control codes
    ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
    response = ansi_escape.sub('', response)
    
    # Strip markdown code blocks if present
    if "```" in response:
        response = re.sub(r'```[a-z]*', '', response)
        response = response.replace('```', '')
        response = response.strip()

    # Robust JSON extraction
    json_match = re.search(r'\{.*\}', response, re.DOTALL)
    if json_match:
        json_str = json_match.group(0)
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            # Try to fix common issues like trailing commas
            fixed = re.sub(r',\s*\}', '}', json_str)
            fixed = re.sub(r',\s*\]', ']', fixed)
            return json.loads(fixed)
    raise ValueError("No valid JSON found in response")

def plan_query(query: str, model: str = "phi") -> Dict[str, Any]:
    registry = load_registry()
    
    # Attempt 1
    prompt = get_planner_prompt(query, registry)
    try:
        process = subprocess.run(["ollama", "run", model, prompt], capture_output=True, text=True, check=True)
        return parse_json(process.stdout)
    except Exception as e1:
        # Attempt 2: Strict Retry
        prompt_retry = get_planner_prompt(query, registry, retry_msg=str(e1))
        try:
            process = subprocess.run(["ollama", "run", model, prompt_retry], capture_output=True, text=True, check=True)
            return parse_json(process.stdout)
        except Exception as e2:
            return {"error": f"Planner failed twice. Last error: {str(e2)}", "route": "planner_error"}
