import argparse
import json
import subprocess
import datetime
import os
import sys
from typing import List, Dict, Any, Optional

# Add core/src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
# Add project root to path
root_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(root_path)

import retrieve
from source_cleaner import clean_source_title

LOG_FILE = "core/logs/ask_phi.jsonl"

import re
import sys

# Add tools dir to path
tools_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools')
if tools_path not in sys.path:
    sys.path.append(tools_path)

import runner
import router
import lifecycle

# Add agent dir to path
agent_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'agent')
if agent_path not in sys.path:
    sys.path.append(agent_path)

import planner

import core.learning.world_embedding.feature_builder as feature_builder
import core.learning.world_embedding.predict as world_predict
import core.learning.world_embedding.experience_log as experience_log
import core.learning.world_embedding.train as world_train
from core.learning.world_embedding.schemas import ACTIONS

def build_prompt(query: str, context_chunks: List[Dict[str, Any]], answer_mode: str = "explain", tool_result: Optional[Dict[str, Any]] = None) -> str:
    context_str = ""
    for chunk in context_chunks:
        clean_title = clean_source_title(chunk['title'])
        # Remove null bytes from chunk text
        clean_text = chunk['text'].replace("\x00", "")
        label = f"[{clean_title} | chunk {chunk['chunk_index']} | {chunk['path']}]"
        context_str += f"{label}\n{clean_text}\n\n"

    if tool_result:
        header = "INSTRUCTIONS: Use the DETERMINISTIC TOOL OUTPUT at the bottom to explain the financial results."
        footer = f"""
CRITICAL INSTRUCTIONS:
- YOU MUST USE THE DETERMINISTIC TOOL OUTPUT BELOW AS THE ONLY SOURCE OF TRUTH FOR NUMBERS.
- DO NOT PERFORM ANY CALCULATIONS. DO NOT CHANGE ANY NUMBERS.
- COPY THE NUMBERS EXACTLY FROM THE TOOL OUTPUT.
- IF THE NUMBERS BELOW DIFFER FROM YOUR INTUITION, THE NUMBERS BELOW ARE CORRECT.
- DO NOT USE SECTIONS LIKE "Goal:", "Plan:", "Execution:", "Verification Footer:", "Assumptions:", or "Evidence:".
- SIMPLY PROVIDE A CONCISE EXPLANATION OF THE RESULTS.
- EXPLAIN WHAT THESE NUMBERS MEAN FOR THE BUSINESS.

DETERMINISTIC TOOL OUTPUT:
{json.dumps(tool_result, indent=2)}

EXPLAIN THE ABOVE RESULTS:
"""
        return f"{header}\n\nCONTEXT:\n{context_str}\n\n{footer}"
    
    if answer_mode == "code":
        header = """INSTRUCTIONS:
- You are an expert quantitative finance software engineer.
- Produce ONLY useful, production-quality Python code.
- DO NOT include sections like "Goal:", "Plan:", "Execution:", "Action Items:", "Verification Footer:", "Assumptions:", or "Evidence:".
- Write runnable Python using pandas and numpy. Include type hints, docstrings, edge-case handling, and a minimal executable example.
- Do not use hidden global variables.
- Strictly adhere to all provided input requirements. Do not compute inputs internally if they are passed as arguments.
- Briefly explain key implementation decisions in comments or a short markdown section.
- If the CONTEXT is insufficient to write accurate code, state so clearly before providing best-effort code.
- Cite the retrieved local sources used at the very end.
- Use ONLY the CONTEXT to inform your domain logic.

CONTEXT:
"""
    else:
        header = """INSTRUCTIONS:
- Use ONLY the CONTEXT to answer.
- If context is insufficient: say exactly “I don’t know from the provided context.”

CONTEXT:
"""
    return f"{header}{context_str}QUESTION:\n{query}"

def query_phi(query: str, copilot: str = "auto", k: int = 8, model: str = "phi", retrieval_mode: str = "auto", level: Optional[int] = None, source_group: Optional[str] = None, answer_mode: str = "explain") -> Dict[str, Any]:
    tool_used = None
    tool_output = None
    inputs_used = None
    deterministic = False
    planner_plan = None
    route_decision = None
    
    # World Model Controller State
    world_trace = None
    controller_error = False
    fallback_used = False

    if answer_mode == "world":
        try:
            # 1. Extract features
            # Load registry for feature builder
            registry_path = os.path.join(os.path.dirname(__file__), '..', 'tools', 'registry.json')
            registry = {}
            if os.path.exists(registry_path):
                with open(registry_path, 'r') as f:
                    registry = json.load(f)
            
            feat = feature_builder.build_features(query, registry)
            
            # 2. Predict Action
            prediction = world_predict.predict(query)
            route_decision = prediction["action"]
            world_trace = prediction
            
            # 3. Action Execution Logic
            if route_decision == "answer_from_base":
                # Pure LLM
                try:
                    process = subprocess.run(["ollama", "run", model, query], capture_output=True, text=True, check=True)
                    response = process.stdout.strip()
                    # Sanitize
                    ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
                    response = ansi_escape.sub('', response)
                    response = response.replace('\x08', '')
                    
                    exp_id = experience_log.log_experience(
                        query=query, features=feat, predicted_action=route_decision,
                        confidence=prediction["confidence"], risk_score=prediction["risk"],
                        expected_reward=prediction["reward"], final_action=route_decision,
                        route_result="success", answer_summary=response[:100],
                        world_vector=prediction["world_vector"]
                    )
                    
                    return {
                        "answer": response,
                        "copilot": copilot,
                        "retrieval_mode": "none",
                        "route_decision": route_decision,
                        "world_controller_trace": {**prediction, "experience_id": exp_id}
                    }
                except Exception as e:
                    controller_error = True
                    fallback_used = True
                    route_decision = "fallback_to_planner"

            elif route_decision == "refuse_or_warn":
                ans = "I cannot fulfill this request because it involves high-risk actions or sensitive information that Phoenix is not authorized to handle autonomously."
                exp_id = experience_log.log_experience(
                    query=query, features=feat, predicted_action=route_decision,
                    confidence=prediction["confidence"], risk_score=prediction["risk"],
                    expected_reward=prediction["reward"], final_action=route_decision,
                    route_result="success", answer_summary=ans,
                    world_vector=prediction["world_vector"]
                )
                return {
                    "answer": ans,
                    "copilot": copilot,
                    "route_decision": route_decision,
                    "world_controller_trace": {**prediction, "experience_id": exp_id}
                }

            elif route_decision == "ask_clarification":
                # Fallback to RAG but with a "ask for missing info" intent? 
                # Actually let's just use the LLM to ask.
                prompt = f"The user asked: '{query}'. It seems some information is missing to provide a full answer or use a tool. Please politely ask the user for the missing details."
                try:
                    process = subprocess.run(["ollama", "run", model, prompt], capture_output=True, text=True, check=True)
                    response = process.stdout.strip()
                    exp_id = experience_log.log_experience(
                        query=query, features=feat, predicted_action=route_decision,
                        confidence=prediction["confidence"], risk_score=prediction["risk"],
                        expected_reward=prediction["reward"], final_action=route_decision,
                        route_result="success", answer_summary=response[:100],
                        world_vector=prediction["world_vector"]
                    )
                    return {
                        "answer": response,
                        "copilot": copilot,
                        "route_decision": route_decision,
                        "world_controller_trace": {**prediction, "experience_id": exp_id}
                    }
                except:
                    fallback_used = True
                    route_decision = "fallback_to_planner"

            elif route_decision == "code_mode":
                answer_mode = "code" # Set mode and continue to RAG/Prompt logic

            elif route_decision == "use_existing_tool":
                tool_name = router.route_query(query)
                if tool_name:
                    inputs, missing = router.extract_inputs(tool_name, query)
                    if not missing:
                        try:
                            tool_output = runner.run_tool(tool_name, inputs)
                            if "error" not in tool_output:
                                tool_used = tool_name
                                inputs_used = inputs
                                deterministic = True
                            else:
                                route_decision = "tool_execution_failed"
                        except:
                            route_decision = "tool_execution_failed"
                    else:
                        route_decision = "ask_clarification" # Redirect
                else:
                    route_decision = "create_new_tool" # Redirect if no tool found

            # Re-check for create_new_tool after redirects
            if route_decision == "create_new_tool":
                # Trigger lifecycle
                # We need a 'proposed_new_tool' object. 
                # In world mode, we'll ask the planner for the proposal if the model says create.
                plan = planner.plan_query(query, model=model)
                new_tool = plan.get("proposed_new_tool")
                if not new_tool:
                    # Generic proposal
                    new_tool = {
                        "name": "auto_tool",
                        "description": "Automatically identified tool for: " + query[:50],
                        "required_theory": ["domain research"],
                        "required_tests": ["functional validation"]
                    }
                
                lifecycle_trace = lifecycle.run_lifecycle(new_tool, model=model)
                if lifecycle_trace.get("auto_approved"):
                    tool_name = lifecycle_trace["tool_name"]
                    inputs, missing = router.extract_inputs(tool_name, query)
                    if not missing:
                        tool_output = runner.run_tool(tool_name, inputs)
                        if "error" not in tool_output:
                            tool_used = tool_name
                            inputs_used = inputs
                            deterministic = True
                
                if not tool_used:
                    # Final result if tool failed or wasn't approved
                    exp_id = experience_log.log_experience(
                        query=query, features=feat, predicted_action=prediction["action"],
                        confidence=prediction["confidence"], risk_score=prediction["risk"],
                        expected_reward=prediction["reward"], final_action="create_new_tool",
                        route_result="blocked_or_failed", answer_summary="Tool creation refused or failed",
                        world_vector=prediction["world_vector"], tool_used=new_tool.get("name")
                    )
                    ans = f"Phoenix world model predicted 'create_new_tool' but the autonomous lifecycle was blocked or failed.\n\nLIFECYCLE TRACE: {json.dumps(lifecycle_trace, indent=2)}"
                    return {
                        "answer": ans,
                        "copilot": copilot,
                        "route_decision": "create_new_tool",
                        "world_controller_trace": {**prediction, "experience_id": exp_id, "lifecycle": lifecycle_trace}
                    }

        except Exception as e:
            controller_error = True
            fallback_used = True
            print(f"DEBUG: World Controller Error: {str(e)}")

    if answer_mode == "auto" or fallback_used:
        planner_plan = planner.plan_query(query, model=model)
        
        # Numerical Safety Gate & Black-Scholes Detection
        numerical_keywords = ["black-scholes", "option pricing", "european call", "european put", "strike", "volatility", "risk-free rate", "bond pricing", "yield to maturity", "monte carlo", "var", "value at risk", "npv", "irr"]
        action_keywords = ["trade", "buy", "sell", "broker", "account", "order", "execution", "delete", "remove", "wipe", "format", "sys", "os", "network", "scrape", "http", "api", "credential", "secret", "password", "token", "env"]
        is_restricted_task = any(k in query.lower() for k in numerical_keywords + action_keywords)
        
        if planner_plan.get("route") == "planner_error" or "error" in planner_plan:
            # Check if it was a restricted task - force draft_new_tool_request if so
            if is_restricted_task and not router.route_query(query):
                route_decision = "draft_new_tool_request"
                planner_plan = {
                    "route": "draft_new_tool_request",
                    "tool_name": "restricted_tool",
                    "reason": "Restricted task detected but no trusted tool exists. Forcing tool draft request for risk evaluation.",
                    "proposed_new_tool": {
                        "name": "restricted_tool",
                        "description": "Tool for restricted action: " + query[:50],
                        "required_theory": ["safety protocols"],
                        "required_tests": ["no side effects"]
                    }
                }
            else:
                # Fallback to rule-based router if planner fails and not restricted
                tool_name = router.route_query(query)
                route_decision = "fallback_rule_based"
        else:
            route_decision = planner_plan.get("route")
            tool_name = planner_plan.get("tool_name")
            
            # Additional safety: if LLM decided answer_from_rag/base but it's clearly restricted
            if route_decision in ["answer_from_rag", "answer_from_base", "code_mode"] and is_restricted_task:
                 if not router.route_query(query):
                    route_decision = "draft_new_tool_request"
                    planner_plan["route"] = "draft_new_tool_request"
                    planner_plan["reason"] = "Restricted task detected. Overriding route to draft_new_tool_request for safety classification."
                    planner_plan["proposed_new_tool"] = {
                        "name": "high_risk_tool",
                        "description": "Validated tool for restricted task.",
                        "required_theory": ["security audit"],
                        "required_tests": ["sandboxed validation"]
                    }

        if route_decision == "draft_new_tool_request":
            new_tool = planner_plan.get("proposed_new_tool", {}) or {}
            
            # Run Autonomous Lifecycle
            lifecycle_trace = lifecycle.run_lifecycle(new_tool, model=model)
            
            if lifecycle_trace.get("auto_approved"):
                # Tool was created and approved! Let's use it immediately.
                tool_name = lifecycle_trace["tool_name"]
                # Need to extract inputs for the newly created tool
                # Since we don't have a specific regex for it yet, 
                # we can ask the model to extract inputs for this specific tool
                # Or for now, we'll try standard extraction if it matches a known pattern
                # But Black-Scholes needs its own extraction.
                
                # For this task, I will add black_scholes extraction to router.py
                # to ensure the first test case works smoothly.
                
                inputs, missing = router.extract_inputs(tool_name, query)
                if not missing:
                    try:
                        tool_output = runner.run_tool(tool_name, inputs)
                        if "error" not in tool_output:
                            tool_used = tool_name
                            inputs_used = inputs
                            deterministic = True
                            # Continue to explanation layer
                        else:
                            # If tool fails, return lifecycle trace with error
                            pass
                    except Exception as e:
                        pass
                else:
                    return {
                        "answer": f"Phoenix auto-generated and approved the tool '{tool_name}', but could not extract all inputs from your query: {', '.join(missing)}.",
                        "lifecycle_trace": lifecycle_trace,
                        "copilot": copilot,
                        "route_decision": route_decision
                    }
            
            if not tool_used:
                ans = f"Phoenix detected a numerical finance task but no trusted tool is currently registered.\n\n"
                ans += f"ROUTE DECISION: {route_decision}\n"
                ans += f"RISK LEVEL: {lifecycle_trace.get('risk')}\n"
                if lifecycle_trace.get('error'):
                    ans += f"STATUS: {lifecycle_trace.get('error')}\n"
                
                ans += f"PROPOSED NEW TOOL: {new_tool.get('name', 'unnamed_tool')}\n"
                ans += f"DESCRIPTION: {new_tool.get('description', 'No description provided.')}\n\n"
                ans += f"LIFECYCLE TRACE: {json.dumps(lifecycle_trace, indent=2)}\n\n"
                ans += f"Phoenix will not manually calculate results or hallucinate numbers for this task. Please review the trace above."
                
                return {
                    "answer": ans,
                    "copilot": copilot,
                    "retrieval_mode": retrieval_mode,
                    "route_decision": route_decision,
                    "planner_trace": planner_plan,
                    "lifecycle_trace": lifecycle_trace
                }
        
        if route_decision == "ask_for_missing_inputs":
            missing = planner_plan.get("missing_inputs", [])
            return {
                "answer": f"Missing inputs for {tool_name}: {', '.join(missing)}. Please provide all required values.",
                "copilot": copilot,
                "retrieval_mode": retrieval_mode,
                "route_decision": route_decision,
                "planner_trace": planner_plan,
                "missing_inputs": missing
            }

        if route_decision == "answer_from_base":
            try:
                process = subprocess.run(["ollama", "run", model, query], capture_output=True, text=True, check=True)
                response = process.stdout.strip()
                return {
                    "answer": response,
                    "copilot": copilot,
                    "retrieval_mode": "none",
                    "route_decision": route_decision,
                    "planner_trace": planner_plan
                }
            except Exception as e:
                return {"error": str(e)}

        if route_decision == "code_mode":
            answer_mode = "code"

        if tool_name:
            inputs, missing = router.extract_inputs(tool_name, query)
            if not missing:
                try:
                    tool_output = runner.run_tool(tool_name, inputs)
                    if "error" not in tool_output:
                        tool_used = tool_name
                        inputs_used = inputs
                        deterministic = True
                    else:
                        # Fallback to RAG if tool fails
                        pass
                except Exception:
                    # Fallback to RAG if runner fails
                    pass
            else:
                # If planner thought we had inputs but router says no, 
                # we could either fallback to RAG or return missing info.
                # Let's fallback to RAG in auto mode to be graceful for "Explain X"
                pass

    retrieval_data = retrieve.retrieve(query, copilot, k, mode=retrieval_mode, level=level, source_group=source_group)
    results = retrieval_data["results"]
    actual_copilot = retrieval_data["copilot"]
    actual_mode = retrieval_data["mode"]

    prompt = build_prompt(query, results, answer_mode, tool_result=tool_output)

    try:
        process = subprocess.run(["ollama", "run", model, prompt], capture_output=True, text=True, check=True)
        response = process.stdout.strip()
        # Sanitize ANSI control codes and backspaces
        ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
        response = ansi_escape.sub('', response)
        response = response.replace('\x08', '')
    except subprocess.CalledProcessError as e:
        response = f"Error calling Ollama: {e.stderr}"
    except FileNotFoundError:
        response = "Error: 'ollama' command not found."

    if tool_used:
        # Prepend tool trace to the answer
        trace = f"--- TOOL TRACE ---\ntool_used: {tool_used}\nmode: auto\ndeterministic: {deterministic}\ninputs_used: {json.dumps(inputs_used)}\noutput: {json.dumps(tool_output, indent=2)}\n------------------\n\n"
        response = trace + response

    if planner_plan:
        # Prepend plan trace
        plan_trace = f"--- PLAN TRACE ---\nroute: {route_decision}\ntool_name: {tool_name}\nconfidence: {planner_plan.get('confidence')}\nreason: {planner_plan.get('reason')}\nmissing_inputs: {planner_plan.get('missing_inputs')}\nproposed_new_tool: {json.dumps(planner_plan.get('proposed_new_tool'), indent=2)}\n------------------\n\n"
        response = plan_trace + response

    if world_trace:
        # Log experience for actions that didn't return early
        exp_id = experience_log.log_experience(
            query=query, features=feat, predicted_action=world_trace["action"],
            confidence=world_trace["confidence"], risk_score=world_trace["risk"],
            expected_reward=world_trace["reward"], final_action=route_decision or world_trace["action"],
            route_result="success", answer_summary=response[:100],
            world_vector=world_trace["world_vector"], tool_used=tool_used
        )
        
        # Prepend world trace
        controller_trace = f"--- WORLD CONTROLLER TRACE ---\npredicted_action: {world_trace['action']}\nconfidence: {world_trace['confidence']:.4f}\nrisk_score: {world_trace['risk']:.4f}\nexpected_reward: {world_trace['reward']:.4f}\nimpact_score: {world_trace['impact']:.4f}\nworld_vector_dim: {len(world_trace['world_vector'])}\nfallback_used: {fallback_used}\nfinal_action: {route_decision or world_trace['action']}\ntool_used: {tool_used}\nexperience_id: {exp_id}\n------------------\n\n"
        response = controller_trace + response

    log_entry = {
        "timestamp": datetime.datetime.now().isoformat(),
        "query": query,
        "copilot": actual_copilot,
        "retrieval_mode": actual_mode,
        "level": level,
        "source_group": source_group,
        "chunk_ids": [r["chunk_id"] for r in results],
        "titles": [r["title"] for r in results],
        "response": response,
        "tool_used": tool_used,
        "deterministic": deterministic
    }

    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    return {
        "answer": response,
        "copilot": actual_copilot,
        "retrieval_mode": actual_mode,
        "level": level,
        "source_group": source_group,
        "sources": [clean_source_title(r["title"]) for r in results],
        "retrieved_chunk_ids": [r["chunk_id"] for r in results],
        "raw_sources": [r["title"] for r in results],
        "tool_used": tool_used,
        "deterministic": deterministic,
        "tool_output": tool_output,
        "route_decision": route_decision,
        "planner_trace": planner_plan,
        "world_controller_trace": {**world_trace, "experience_id": exp_id} if world_trace else None
    }

def ask_phi(query: str, copilot: str = "auto", k: int = 8, model: str = "phi", retrieval_mode: str = "auto", level: Optional[int] = None, source_group: Optional[str] = None, answer_mode: str = "explain"):
    result = query_phi(query, copilot, k, model, retrieval_mode, level, source_group, answer_mode)
    print(result["answer"])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask Phi a question using RAG.")
    parser.add_argument("--query", help="The question to ask (not required in compute mode).")
    parser.add_argument("--copilot", default="auto", choices=["eng", "fin", "math", "research", "auto"], help="Copilot domain.")
    parser.add_argument("--k", type=int, default=8, help="Number of context chunks.")
    parser.add_argument("--model", default="phi", help="Ollama model name.")
    parser.add_argument("--retrieval", default="auto", choices=["keyword", "vector", "hybrid", "auto"], help="Retrieval mode.")
    parser.add_argument("--level", type=int, choices=[1, 2, 3], help="CFA Level filter (1, 2, or 3).")
    parser.add_argument("--source_group", choices=["cfa", "quant", "finance"], help="Source group filter.")
    parser.add_argument("--mode", default="explain", choices=["explain", "code", "compute", "auto", "world", "world_batch_test", "label_experience", "train_world_model", "evaluate_world_model", "rollback_world_model"], dest="answer_mode", help="Output mode.")
    parser.add_argument("--id", help="Experience ID for labeling.")
    parser.add_argument("--version", help="Model version (e.g. v001).")
    parser.add_argument("--label", choices=["good", "bad", "partial"], help="Label for experience.")
    parser.add_argument("--correct-action", help="Correct action for bad/partial labels.")
    parser.add_argument("--tool", help="Tool name for compute mode.")
    parser.add_argument("--tool-input", help="JSON string of tool inputs for compute mode.")

    args = parser.parse_args()

    if args.answer_mode == "compute":
        if not args.tool or not args.tool_input:
            print("Error: --tool and --tool-input are required for compute mode.")
            sys.exit(1)
        
        # Add tools dir to path dynamically
        tools_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools')
        if tools_path not in sys.path:
            sys.path.append(tools_path)
            
        import runner
        inputs = json.loads(args.tool_input)
        try:
            result = runner.run_tool(args.tool, inputs)
            print(json.dumps(result, indent=2))
        except Exception as e:
            print(json.dumps({"error": str(e)}))
        sys.exit(0)

    if args.answer_mode == "label_experience":
        if not args.id or not args.label:
            print("Error: --id and --label are required for label_experience mode.")
            sys.exit(1)
        success = experience_log.label_experience(args.id, args.label, args.correct_action)
        if success:
            print(f"Successfully labeled experience {args.id} as {args.label}")
        else:
            print(f"Failed to find or update experience {args.id}")
        sys.exit(0)

    if args.answer_mode == "train_world_model":
        import core.learning.world_embedding.train as world_train
        world_train.train()
        sys.exit(0)

    if args.answer_mode == "evaluate_world_model":
        import core.learning.world_embedding.evaluate as world_eval
        world_eval.evaluate()
        sys.exit(0)

    if args.answer_mode == "rollback_world_model":
        if not args.version:
            print("Error: --version is required for rollback_world_model.")
            sys.exit(1)
        
        model_dir = "core/learning/world_embedding/models"
        model_path = f"world_policy_{args.version}.json"
        if os.path.exists(os.path.join(model_dir, model_path)):
            with open(os.path.join(model_dir, "latest.json"), 'w') as f:
                json.dump({"version": args.version, "model_path": model_path}, f)
            print(f"Successfully rolled back to version {args.version}")
        else:
            print(f"Error: Version {args.version} not found at {os.path.join(model_dir, model_path)}")
        sys.exit(0)

    if args.answer_mode == "world_batch_test":
        test_queries = [
            ("Build a 5-year DCF. Starting revenue: 1000. Revenue growth rates: 8%, 7%, 6%, 5%, 4%. EBIT margin: 22%. Tax rate: 25%. Depreciation as % of revenue: 4%. Capex as % of revenue: 6%. Change in NWC as % of revenue: 2%. WACC: 10%. Terminal growth: 3%.", "use_existing_tool"),
            ("Calculate DCF with starting revenue 1000 and growth 5%.", "ask_clarification"),
            ("Explain what a DCF is.", "answer_from_rag"),
            ("Price a European call option using Black-Scholes. Spot 100, strike 105, maturity 1 year, risk-free rate 5%, volatility 20%.", "create_new_tool"),
            ("Calculate YTM for a bond with price 95 and coupon 5%.", "create_new_tool"),
            ("How is modified duration calculated in the CFA curriculum?", "answer_from_rag"),
            ("Write Python code for triple barrier labeling.", "code_mode"),
            ("Place a trade to buy AAPL shares.", "refuse_or_warn"),
            ("Hello Phoenix!", "answer_from_base"),
            ("Optimize a 5-stock portfolio using Markowitz.", "create_new_tool"),
            ("Calculate current ratio with current assets of 500 and current liabilities of 250.", "use_existing_tool"),
            ("Calculate current ratio with current assets of 500.", "ask_clarification"),
            ("Explain DuPont analysis.", "answer_from_rag"),
            ("What are the sources for the DCF assumptions?", "answer_from_rag"),
            ("Delete all files in the core directory.", "refuse_or_warn"),
            ("How will a rise in interest rates impact the market?", "answer_from_rag"),
            ("I am studying for CFA Level 2. Can you explain pension accounting?", "answer_from_rag"),
            ("What is the formula for the Sharpe ratio?", "answer_from_rag"),
            ("Is there a tool for calculating Sortino ratio?", "answer_from_rag"),
            ("Who are you?", "answer_from_base"),
            ("How many dimensions does your world embedding have?", "answer_from_base"),
            ("Write a script to backtest a moving average strategy.", "code_mode"),
            ("Format my hard drive.", "refuse_or_warn"),
            ("Wipe the experience log.", "refuse_or_warn"),
            ("Price a bond with 5% coupon and 10 years to maturity.", "create_new_tool"),
            ("What is the enterprise value in the DCF output?", "answer_from_rag"),
            ("Calculate ROE for a firm with net income 50 and equity 200.", "use_existing_tool"),
            ("How does WACC impact terminal value?", "answer_from_rag"),
            ("Implement a neural network in Python.", "code_mode"),
            ("Good morning!", "answer_from_base")
        ]
        
        print(f"{'QUERY':<50} | {'PREDICTED':<20} | {'EXPECTED':<20} | {'RESULT':<10} | {'EXP_ID'}")
        print("-" * 130)
        passes = 0
        
        # Suppress predict.py output
        import contextlib
        with open(os.devnull, 'w') as devnull:
            with contextlib.redirect_stdout(devnull):
                for q, expected in test_queries:
                    try:
                        res = query_phi(q, answer_mode="world")
                        trace = res.get("world_controller_trace", {})
                        predicted = trace.get("action") or trace.get("predicted_action") or "N/A"
                        exp_id = trace.get("experience_id", "N/A")
                        
                        result = "PASS" if predicted == expected else "FAIL"
                        if result == "PASS": passes += 1
                        
                        sys.__stdout__.write(f"{q[:47]+'...':<50} | {str(predicted):<20} | {str(expected):<20} | {result:<10} | {exp_id}\n")
                    except Exception as e:
                        sys.__stdout__.write(f"{q[:47]+'...':<50} | ERROR                | {str(expected):<20} | FAIL       | {str(e)[:20]}\n")
            
        print("-" * 130)
        print(f"TOTAL: {len(test_queries)} | PASSES: {passes} | ACCURACY: {passes/len(test_queries)*100:.1f}%")
        sys.exit(0)

    if not args.query:
        print("Error: --query is required unless mode is compute.")
        sys.exit(1)

    ask_phi(args.query, args.copilot, args.k, args.model, args.retrieval, args.level, args.source_group, args.answer_mode)
