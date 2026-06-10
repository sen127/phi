import json
import os
from trusted.dcf import run_dcf
from trusted.ratios import (
    current_ratio, quick_ratio, gross_margin, operating_margin,
    net_margin, debt_to_equity, roe, roa, dupont_roe
)

REGISTRY_PATH = os.path.join(os.path.dirname(__file__), 'registry.json')

def load_registry():
    if not os.path.exists(REGISTRY_PATH):
        return {"tools": []}
    with open(REGISTRY_PATH, 'r') as f:
        return json.load(f)

def list_tools():
    registry = load_registry()
    return [t["tool_name"] for t in registry.get("tools", [])]

def run_tool(tool_name: str, inputs: dict):
    # Retrieve tool metadata
    registry = load_registry()
    tool_meta = next((t for t in registry.get("tools", []) if t["tool_name"] == tool_name), None)
    
    if not tool_meta:
        raise ValueError(f"Tool '{tool_name}' not found in registry.")
    
    status = tool_meta.get("status")
    
    # We strictly only execute trusted or approved tools right now
    if status not in ["trusted", "approved"]:
        raise ValueError(f"Tool '{tool_name}' has status '{status}' and cannot be executed autonomously yet.")

    try:
        if status == "trusted":
            if tool_name == 'dcf':
                return run_dcf(**inputs)
            elif tool_name == 'ratios':
                func_name = inputs.pop('function', None)
                res = {"function_used": func_name}
                if func_name == 'current_ratio':
                    res["result"] = current_ratio(**inputs)
                elif func_name == 'quick_ratio':
                    res["result"] = quick_ratio(**inputs)
                elif func_name == 'gross_margin':
                    res["result"] = gross_margin(**inputs)
                elif func_name == 'operating_margin':
                    res["result"] = operating_margin(**inputs)
                elif func_name == 'net_margin':
                    res["result"] = net_margin(**inputs)
                elif func_name == 'debt_to_equity':
                    res["result"] = debt_to_equity(**inputs)
                elif func_name == 'roe':
                    res["result"] = roe(**inputs)
                elif func_name == 'roa':
                    res["result"] = roa(**inputs)
                elif func_name == 'dupont_roe':
                    res["result"] = dupont_roe(**inputs)
                else:
                    return {"error": f"Ratio function '{func_name}' not supported."}
                return res
            else:
                raise ValueError(f"Tool handler for '{tool_name}' not implemented.")
        
        elif status == "approved":
            # Dynamic import for approved tools
            import importlib.util
            file_path = os.path.join(os.path.dirname(__file__), tool_meta["file_path"])
            spec = importlib.util.spec_from_file_location(tool_name, file_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            
            # Look for run_<name> or run
            func = getattr(module, f"run_{tool_name}", None) or getattr(module, "run", None)
            if not func:
                raise ValueError(f"Approved tool '{tool_name}' does not have a run function.")
            return func(**inputs)

    except TypeError as e:
        return {"error": f"Invalid inputs for tool '{tool_name}': {str(e)}"}
    except Exception as e:
        return {"error": f"Execution failed for tool '{tool_name}': {str(e)}"}
