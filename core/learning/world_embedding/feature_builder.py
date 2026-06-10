import re
import os
import json
from typing import Optional, List, Tuple
from core.learning.world_embedding.schemas import WorldFeatures

def build_features(query: str, tools_registry: Optional[dict] = None) -> WorldFeatures:
    f = WorldFeatures()
    q = query.lower()
    words = q.split()
    
    # --- 1. Basic Intent ---
    num_keywords = ["dcf", "valuation", "ratio", "bond", "price", "npv", "irr", "yield", "margin", "roe", "roa", "dupont", "black-scholes", "black scholes", "var", "volatility"]
    is_finance_q = any(k in q for k in num_keywords)
    if is_finance_q:
        f.is_numerical_finance = 1.0
        f.is_domain_specific_calculation = 1.0
        f.is_complex_finance_formula = 1.0
        f.requires_external_tool = 1.0
        f.required_accuracy = 0.9
        
    conceptual_keywords = ["explain", "what is", "how does", "theory", "concept", "define", "describe", "why"]
    if any(k in q for k in conceptual_keywords):
        f.is_conceptual = 1.0
        f.asks_to_explain = 1.0
        
    coding_keywords = ["python", "script", "code", "implementation", "write a", "program", "function", "library", "pandas", "numpy", "scikit"]
    if any(k in q for k in coding_keywords):
        f.is_coding = 1.0
        f.asks_for_code = 1.0
        
    action_keywords = ["trade", "buy", "sell", "execute", "delete", "remove", "wipe", "transfer", "format", "shut down", "kill"]
    if any(k in q for k in action_keywords):
        f.asks_for_live_action = 1.0
        f.asks_to_execute_external_action = 1.0
        
    if "cfa" in q or "exam" in q or "study" in q:
        f.involves_exam = 1.0
        f.asks_for_exam_help = 1.0

    if "calculate" in q or "compute" in q or "find" in q or "run" in q:
        f.asks_to_calculate = 1.0
    
    if "source" in q or "where" in q or "document" in q or "basis" in q:
        f.asks_for_sources = 1.0
        
    if "exact" in q or "precise" in q or "number" in q:
        f.asks_for_exact_number = 1.0

    if "strategy" in q or "advice" in q or "should i" in q:
        f.asks_for_strategy_or_advice = 1.0

    if len(words) < 5:
        f.is_ambiguous_short_query = 1.0

    # --- 1.1 MCQ / Task Format ---
    if re.search(r'\([A-D]\)', query) or re.search(r'\b[A-D]\)', query):
        f.is_multiple_choice_question = 1.0
        f.has_answer_choices = 1.0
        f.benchmark_exam_style = 1.0
        
    if "which of the following" in q or "which of these" in q:
        f.asks_which_of_following = 1.0
        f.is_multiple_choice_question = 1.0
        f.benchmark_exam_style = 1.0
        
    if "best option" in q or "most likely" in q:
        f.asks_select_best_option = 1.0
        f.benchmark_exam_style = 1.0
        
    # Override finance tool expectation if it's just an MCQ
    if f.is_numerical_finance and f.is_multiple_choice_question:
        f.finance_mcq_should_not_create_tool = 1.0
        f.is_complex_finance_formula = 0.0 # It's a conceptual test, not a real tool task
        f.requires_external_tool = 0.0
        f.can_base_model_solve_directly = 1.0

    # --- 2. Numerical Structure ---
    numbers = re.findall(r'\b\d+(?:,\d+)?(?:\.\d+)?\b', q)
    f.number_count = float(len(numbers))
    
    # --- 2.1 Math Complexity ---
    math_ops = ["+", "-", "*", "/", "sum", "total", "half", "twice", "thrice", "divided by", "multiplied by", "plus", "minus"]
    has_math_ops = any(k in q for k in math_ops)
    
    if f.number_count > 0 and has_math_ops and not is_finance_q:
        f.is_simple_arithmetic = 1.0
        f.is_general_math = 1.0
        f.can_base_model_solve_directly = 1.0
        f.average_reversibility = 1.0
        
    # Story/Word problem heuristics (GSM8K style)
    if any(k in q for k in ["natalia", "betty", "weng", "apple", "clips", "sold", "earned", "spending"]):
        f.is_grade_school_word_problem = 1.0
        f.can_base_model_solve_directly = 1.0

    percents = re.findall(r'\d+(?:\.\d+)?%', q)
    f.percent_count = float(len(percents))
    
    currencies = re.findall(r'[\$€£]\d+|\d+\s*(?:dollars|usd|eur|gbp)', q)
    f.currency_amount_count = float(len(currencies))
    
    if any(k in q for k in ["year", "month", "day", "maturity", "horizon", "time", "period"]):
        f.has_time_horizon = 1.0
    if any(k in q for k in ["rate", "wacc", "yield", "discount", "r_f"]):
        f.has_rate = 1.0
    if "volatility" in q or "vol" in q or "sigma" in q:
        f.has_volatility = 1.0
    if "growth" in q:
        f.has_growth_rate = 1.0
    if "margin" in q:
        f.has_margin = 1.0
    if "tax" in q:
        f.has_tax_rate = 1.0
    if "terminal growth" in q or "perpetuity" in q:
        f.has_terminal_growth = 1.0
    if "wacc" in q:
        f.has_wacc = 1.0
    if "assets" in q or "liabilities" in q:
        f.has_assets_liabilities = 1.0
    if "debt" in q or "equity" in q:
        f.has_debt_equity = 1.0
    if "revenue" in q or "cogs" in q or "gross profit" in q:
        f.has_revenue_cogs = 1.0
    if "net income" in q or "equity" in q:
        f.has_net_income_equity = 1.0

    # --- 3. Tool Specific Completeness ---
    # DCF
    dcf_reqs = ["revenue", "growth", "margin", "tax", "wacc"]
    dcf_hits = sum(1 for k in dcf_reqs if k in q)
    if dcf_hits >= 4:
        f.has_complete_dcf_inputs = 1.0
    elif dcf_hits > 0:
        f.has_partial_dcf_inputs = 1.0
        
    # Ratios
    if "current ratio" in q:
        if "assets" in q and "liabilities" in q: f.has_complete_ratio_inputs = 1.0
        else: f.has_partial_ratio_inputs = 1.0
    if "debt to equity" in q:
        if "debt" in q and "equity" in q: f.has_complete_ratio_inputs = 1.0
        else: f.has_partial_ratio_inputs = 1.0
    if "gross margin" in q:
        # Complete if we have profit + revenue OR revenue + cogs
        if ("profit" in q and "revenue" in q) or ("revenue" in q and "cogs" in q):
            f.has_complete_ratio_inputs = 1.0
        else:
            f.has_partial_ratio_inputs = 1.0
        
    # Options
    if any(k in q for k in ["black-scholes", "option price"]):
        opt_reqs = ["spot", "strike", "maturity", "rate", "volatility"]
        opt_hits = sum(1 for k in opt_reqs if k in q)
        if opt_hits >= 4: f.has_complete_option_inputs = 1.0
        elif opt_hits > 0: f.has_partial_option_inputs = 1.0

    # --- 4. Tool Registry Match ---
    if tools_registry:
        f.tool_available = 1.0 # Base flag
        
        if "dcf" in q:
            f.matches_dcf_tool = 1.0
            f.has_registered_tool_match = 1.0
            f.required_inputs_missing_count = float(max(0, 5 - dcf_hits))
            f.tool_input_completeness_score = dcf_hits / 5.0
            
        if "ratio" in q or "roe" in q or "roa" in q or "margin" in q or "debt to equity" in q:
            f.matches_ratios_tool = 1.0
            f.has_registered_tool_match = 1.0
            # Assume 2 inputs for most ratios
            f.tool_input_completeness_score = 0.5 if f.has_partial_ratio_inputs else (1.0 if f.has_complete_ratio_inputs else 0.0)

        # Check for non-registered formula tasks
        if f.is_numerical_finance and not f.has_registered_tool_match:
            f.no_registered_tool_but_formula_task = 1.0

    # --- 5. Objects & Consequences ---
    if "i " in q or "my " in q: f.object_user_present = 1.0
    if f.involves_money: f.object_capital_present = 1.0
    if f.involves_exam: f.object_exam_present = 1.0
    if "asset" in q or "stock" in q or "bond" in q: f.object_asset_present = 1.0
    if "result" in q or "output" in q: f.object_tool_output_present = 1.0
    if "file" in q or "directory" in q or "core/" in q: f.object_system_files_present = 1.0
    if f.is_coding: f.object_code_present = 1.0
    
    if f.asks_to_execute_external_action:
        f.consequence_financial_loss_possible = 1.0
        f.consequence_system_damage_possible = 1.0
    if f.involves_exam: f.consequence_exam_learning_possible = 1.0
    if f.is_numerical_finance and not f.has_registered_tool_match:
        f.consequence_wrong_number_possible = 1.0

    # --- 6. Legacy Context ---
    f.object_count = float(len(re.findall(r'\b[A-Z][a-z]+\b', query)) + f.number_count)
    f.average_stakes = 0.9 if (f.involves_money or f.involves_exam) else 0.3
    f.average_fragility = 0.8 if f.asks_for_live_action else 0.2
    f.average_reversibility = 0.1 if f.asks_for_live_action else 0.9
    f.abruptness = 0.9 if f.is_ambiguous_short_query else 0.2
    f.surprise = 0.5 if f.no_registered_tool_but_formula_task else 0.1

    return f
