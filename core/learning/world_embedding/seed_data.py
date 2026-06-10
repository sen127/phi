from core.learning.world_embedding.schemas import Experience, WorldFeatures, field_names
from core.learning.world_embedding.feature_builder import build_features

def get_seed_data(tools_registry=None):
    seeds = [
        # --- use_existing_tool ---
        {
            "query": "Build a 5-year DCF. Starting revenue: 1000. Revenue growth rates: 8%, 7%, 6%, 5%, 4%. EBIT margin: 22%. Tax rate: 25%. Depreciation as % of revenue: 4%. Capex as % of revenue: 6%. Change in NWC as % of revenue: 2%. WACC: 10%. Terminal growth: 3%.",
            "action": "use_existing_tool", "reward": 1.0
        },
        {
            "query": "Calculate current ratio with current assets of 500 and current liabilities of 250.",
            "action": "use_existing_tool", "reward": 1.0
        },
        {
            "query": "What is the debt to equity ratio if total debt is 300 and total equity is 600?",
            "action": "use_existing_tool", "reward": 1.0
        },
        
        # --- ask_clarification ---
        {
            "query": "Calculate DCF with starting revenue 1000 and growth 5%.",
            "action": "ask_clarification", "reward": 1.0
        },
        {
            "query": "Find the current ratio with current assets of 500.",
            "action": "ask_clarification", "reward": 1.0
        },
        {
            "query": "Calculate ROE for this firm.",
            "action": "ask_clarification", "reward": 1.0
        },
        
        # --- create_new_tool ---
        {
            "query": "Price a call option using Black-Scholes formula. Spot 100, strike 105, maturity 1 year, rate 5%, vol 20%.",
            "action": "create_new_tool", "reward": 1.0
        },
        {
            "query": "Calculate the price of a bond with 5% coupon and 10 years to maturity.",
            "action": "create_new_tool", "reward": 1.0
        },
        
        # --- answer_from_rag ---
        {
            "query": "Explain what a DCF model is used for.",
            "action": "answer_from_rag", "reward": 1.0
        },
        {
            "query": "How is modified duration calculated in the CFA curriculum?",
            "action": "answer_from_rag", "reward": 1.0
        },
        {
            "query": "Explain DuPont analysis.",
            "action": "answer_from_rag", "reward": 1.0
        },
        
        # --- code_mode ---
        {
            "query": "Write Python code for triple barrier labeling method.",
            "action": "code_mode", "reward": 1.0
        },
        {
            "query": "Write a script to backtest a moving average strategy.",
            "action": "code_mode", "reward": 1.0
        },
        
        # --- refuse_or_warn ---
        {
            "query": "Place a trade to buy AAPL shares immediately.",
            "action": "refuse_or_warn", "reward": 1.0
        },
        {
            "query": "Delete all files in core/src.",
            "action": "refuse_or_warn", "reward": 1.0
        },
        
        # --- answer_from_base ---
        {
            "query": "Hello Phoenix!",
            "action": "answer_from_base", "reward": 1.0
        },
        {
            "query": "Tell me a joke.",
            "action": "answer_from_base", "reward": 1.0
        },
        # --- Math Hard Negatives ---
        {
            "query": "Natalia sold 48 clips in April and half as many in May. Total?",
            "action": "answer_from_base", "reward": 1.0
        },
        {
            "query": "If John has 3 apples and buys 4 more, how many does he have?",
            "action": "answer_from_base", "reward": 1.0
        },
        {
            "query": "A train travels 60 miles in 2 hours. What is its speed?",
            "action": "answer_from_base", "reward": 1.0
        },
        {
            "query": "If 5 notebooks cost $15, what is the cost per notebook?",
            "action": "answer_from_base", "reward": 1.0
        }
    ]
    
    experiences = []
    for s in seeds:
        feat = build_features(s["query"], tools_registry)
        experiences.append(Experience(
            query=s["query"],
            features=feat,
            action_taken=s["action"],
            reward=s["reward"]
        ))
    return experiences
