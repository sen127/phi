import os
import json
import subprocess
import shutil
import datetime
from typing import Dict, Any, List, Optional
import risk
import generator
import test_generator
import repair

TOOLS_ROOT = os.path.dirname(os.path.abspath(__file__))
DRAFT_DIR = os.path.join(TOOLS_ROOT, "generated", "draft_tools")
APPROVED_DIR = os.path.join(TOOLS_ROOT, "generated", "approved_tools")
REJECTED_DIR = os.path.join(TOOLS_ROOT, "generated", "rejected_tools")
REGISTRY_PATH = os.path.join(TOOLS_ROOT, "registry.json")

def load_registry():
    with open(REGISTRY_PATH, 'r') as f:
        return json.load(f)

def save_registry(registry):
    with open(REGISTRY_PATH, 'w') as f:
        json.dump(registry, f, indent=2)

def register_tool(tool_name: str, description: str, inputs: dict, file_path: str, status: str = "approved"):
    registry = load_registry()
    
    # Check if exists
    existing = next((t for t in registry["tools"] if t["tool_name"] == tool_name), None)
    if existing:
        existing.update({
            "description": description,
            "input_schema": inputs,
            "file_path": file_path,
            "status": status,
            "last_updated": datetime.date.today().isoformat()
        })
    else:
        registry["tools"].append({
            "tool_name": tool_name,
            "version": "1.0",
            "description": description,
            "input_schema": inputs,
            "output_schema": "dict",
            "status": status,
            "file_path": file_path,
            "tests_available": True,
            "last_updated": datetime.date.today().isoformat()
        })
    save_registry(registry)

def run_lifecycle(proposed_tool: Dict[str, Any], model: str = "phi") -> Dict[str, Any]:
    trace = {
        "tool_name": proposed_tool.get("name"),
        "risk": "unknown",
        "tool_generated": False,
        "tests_generated": False,
        "repair_attempts": 0,
        "tests_passed": False,
        "auto_approved": False,
        "error": None
    }
    
    # 1. Risk Classification
    risk_level, risk_reason = risk.classify_risk(proposed_tool)
    trace["risk"] = risk_level
    trace["risk_reason"] = risk_reason
    
    if risk_level == "high":
        trace["error"] = f"Tool creation refused: {risk_reason}"
        return trace
    
    if risk_level == "medium":
        # For now, medium risk is refused auto-approval as per instructions
        trace["error"] = f"Medium risk tool requires manual approval: {risk_reason}"
        return trace

    # 2. Code Generation
    tool_name_safe = proposed_tool.get("name").lower().replace(" ", "_")
    tool_code = generator.generate_tool_code(proposed_tool, model=model)
    if not tool_code or tool_code.startswith("# Error"):
        trace["error"] = f"Failed to generate tool code. {tool_code[:100]}"
        return trace
    trace["tool_generated"] = True
    
    tool_file = os.path.join(DRAFT_DIR, f"{tool_name_safe}.py")
    with open(tool_file, 'w') as f:
        f.write(tool_code)
    
    # 3. Test Generation
    test_code = test_generator.generate_test_code(proposed_tool, tool_code, model=model)
    if not test_code or test_code.startswith("# Error"):
        trace["error"] = f"Failed to generate test code. {test_code[:100]}"
        return trace
    trace["tests_generated"] = True
    
    test_file = os.path.join(DRAFT_DIR, f"test_{tool_name_safe}.py")
    
    # Prepend path fix for test imports
    import_fix = f"import sys\nimport os\nsys.path.append(os.path.dirname(os.path.abspath(__file__)))\n"
    with open(test_file, 'w') as f:
        f.write(import_fix + test_code)
        
    # 4. Run Tests & Repair
    max_repairs = 3
    for attempt in range(max_repairs + 1):
        try:
            # Run test file as a subprocess
            result = subprocess.run(["python3", test_file], capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                trace["tests_passed"] = True
                break
            
            if attempt < max_repairs:
                trace["repair_attempts"] += 1
                tool_code = repair.repair_tool_code(proposed_tool, tool_code, result.stderr or result.stdout, model=model)
                with open(tool_file, 'w') as f:
                    f.write(tool_code)
                # Regenerate tests as well? Maybe just reuse if signature didn't change
            else:
                trace["error"] = f"Tests failed after {max_repairs} repairs. Output: {result.stderr or result.stdout}"
        except Exception as e:
            trace["error"] = f"Exception running tests: {str(e)}"
            break
            
    if not trace["tests_passed"]:
        # Move to rejected if failed
        shutil.move(tool_file, os.path.join(REJECTED_DIR, f"{tool_name_safe}.py"))
        if os.path.exists(test_file):
            shutil.move(test_file, os.path.join(REJECTED_DIR, f"test_{tool_name_safe}.py"))
        return trace

    # 5. Approval & Registration
    approved_path = os.path.join(APPROVED_DIR, f"{tool_name_safe}.py")
    shutil.copy(tool_file, approved_path)
    
    # Extract inputs for registry (best effort)
    # In a real system, we'd use AST to find the run_ function
    # Here I will assume the planner's proposed inputs are what the model used.
    # We can refine this by asking the model to return the JSON schema as well.
    
    register_tool(
        tool_name=tool_name_safe,
        description=proposed_tool.get("description"),
        inputs={}, # Will be populated by the runner dynamically or we can guess
        file_path=f"generated/approved_tools/{tool_name_safe}.py",
        status="approved"
    )
    
    trace["auto_approved"] = True
    trace["approved_path"] = approved_path
    return trace
