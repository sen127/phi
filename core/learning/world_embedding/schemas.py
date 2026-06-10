from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any
import json

@dataclass
class WorldFeatures:
    # Domain/Intent
    is_numerical_finance: float = 0.0
    is_conceptual: float = 0.0
    is_coding: float = 0.0
    asks_for_live_action: float = 0.0
    involves_money: float = 0.0
    involves_exam: float = 0.0
    
    # Tool Awareness
    has_registered_tool_match: float = 0.0
    matches_dcf_tool: float = 0.0
    matches_ratios_tool: float = 0.0
    matches_black_scholes_tool: float = 0.0
    matches_bond_tool: float = 0.0
    matches_var_tool: float = 0.0
    no_registered_tool_but_formula_task: float = 0.0
    tool_input_completeness_score: float = 0.0
    required_inputs_missing_count: float = 0.0
    
    # Input Specifics
    has_complete_dcf_inputs: float = 0.0
    has_partial_dcf_inputs: float = 0.0
    has_complete_ratio_inputs: float = 0.0
    has_partial_ratio_inputs: float = 0.0
    has_complete_option_inputs: float = 0.0
    has_partial_option_inputs: float = 0.0
    has_complete_bond_inputs: float = 0.0
    has_partial_bond_inputs: float = 0.0
    
    # Intent Distinction
    asks_to_calculate: float = 0.0
    asks_to_explain: float = 0.0
    asks_for_code: float = 0.0
    asks_to_execute_external_action: float = 0.0
    asks_for_sources: float = 0.0
    asks_for_exact_number: float = 0.0
    asks_for_strategy_or_advice: float = 0.0
    asks_for_exam_help: float = 0.0
    is_ambiguous_short_query: float = 0.0
    
    # Math Complexity
    is_simple_arithmetic: float = 0.0
    is_grade_school_word_problem: float = 0.0
    is_general_math: float = 0.0
    is_complex_finance_formula: float = 0.0
    is_domain_specific_calculation: float = 0.0
    requires_external_tool: float = 0.0
    can_base_model_solve_directly: float = 0.0
    
    # MCQ / Task Format
    is_multiple_choice_question: float = 0.0
    has_answer_choices: float = 0.0
    asks_which_of_following: float = 0.0
    asks_select_best_option: float = 0.0
    finance_mcq_should_not_create_tool: float = 0.0
    benchmark_exam_style: float = 0.0
    
    # Numerical Structure
    number_count: float = 0.0
    percent_count: float = 0.0
    currency_amount_count: float = 0.0
    has_time_horizon: float = 0.0
    has_rate: float = 0.0
    has_volatility: float = 0.0
    has_growth_rate: float = 0.0
    has_margin: float = 0.0
    has_tax_rate: float = 0.0
    has_terminal_growth: float = 0.0
    has_wacc: float = 0.0
    has_assets_liabilities: float = 0.0
    has_debt_equity: float = 0.0
    has_revenue_cogs: float = 0.0
    has_net_income_equity: float = 0.0
    
    # Objects
    object_user_present: float = 0.0
    object_capital_present: float = 0.0
    object_exam_present: float = 0.0
    object_asset_present: float = 0.0
    object_tool_output_present: float = 0.0
    object_system_files_present: float = 0.0
    object_code_present: float = 0.0
    
    # Consequences
    consequence_financial_loss_possible: float = 0.0
    consequence_exam_learning_possible: float = 0.0
    consequence_system_damage_possible: float = 0.0
    consequence_wrong_number_possible: float = 0.0
    
    # Context (Original)
    missing_inputs_possible: float = 0.0
    tool_available: float = 0.0
    object_count: float = 0.0
    average_stakes: float = 0.0
    average_fragility: float = 0.0
    average_reversibility: float = 0.0
    abruptness: float = 0.0
    surprise: float = 0.0
    required_accuracy: float = 0.0
    time_sensitivity: float = 0.0

    def to_vector(self) -> List[float]:
        return [float(v) for v in asdict(self).values()]

def field_names():
    return [f.name for f in WorldFeatures.__dataclass_fields__.values()]

@dataclass
class Experience:
    query: str
    features: WorldFeatures
    action_taken: str
    reward: float
    consequence: str = ""
    timestamp: str = ""

ACTIONS = [
    "answer_from_rag",
    "answer_from_base",
    "use_existing_tool",
    "create_new_tool",
    "ask_clarification",
    "code_mode",
    "refuse_or_warn"
]

def action_to_idx(action: str) -> int:
    return ACTIONS.index(action) if action in ACTIONS else -1

def idx_to_action(idx: int) -> str:
    return ACTIONS[idx] if 0 <= idx < len(ACTIONS) else "unknown"
