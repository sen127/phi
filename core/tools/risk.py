import re
from typing import Dict, Any, Tuple

def classify_risk(proposed_tool: Dict[str, Any]) -> Tuple[str, str]:
    """
    Classifies the risk level of a proposed tool.
    Returns (risk_level, reason).
    """
    name = proposed_tool.get("name", "").lower()
    desc = proposed_tool.get("description", "").lower()
    
    # High Risk keywords: network, files, credentials, trading
    high_risk_keywords = [
        "trade", "buy", "sell", "broker", "account", "order", "execution",
        "delete", "remove", "wipe", "format", "sys", "os", "network", "scrape",
        "url", "http", "api", "credential", "secret", "password", "token", "env",
        "shell", "command", "bash", "execute"
    ]
    
    # Medium Risk keywords: optimization, simulation, training
    medium_risk_keywords = [
        "optimize", "portfolio", "monte carlo", "simulat", "train", "model",
        "predict", "forecast", "backtest"
    ]
    
    # Low Risk keywords: pricing, calculation, ratio, formula
    low_risk_keywords = [
        "price", "valuation", "calc", "ratio", "black-scholes", "bond",
        "duration", "convexity", "npv", "irr", "statistic", "metric",
        "math", "formula", "deterministic"
    ]

    # Combine name and description for checking
    combined = name + " " + desc
    
    if any(k in combined for k in high_risk_keywords):
        return "high", f"Proposed tool contains high-risk keywords or actions ({[k for k in high_risk_keywords if k in combined]})."
    
    if any(k in combined for k in medium_risk_keywords):
        return "medium", f"Proposed tool involves complex modeling or simulation ({[k for k in medium_risk_keywords if k in combined]})."
    
    if any(k in combined for k in low_risk_keywords):
        return "low", "Proposed tool appears to be a deterministic calculation or formula."
    
    # Default to medium if unknown
    return "medium", "Risk level uncertain; defaulting to medium risk."
