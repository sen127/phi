import re
import json
import os
from typing import Optional, Dict, Any, Tuple, List

def route_query(query: str) -> Optional[str]:
    query_lower = query.lower()
    dcf_keywords = ["dcf", "discounted cash flow", "enterprise value", "terminal value"]
    ratio_keywords = [
        "current ratio", "quick ratio", "debt to equity", "debt-to-equity",
        "roe", "roa", "dupont", "gross margin", "operating margin", "net margin"
    ]
    if any(k in query_lower for k in dcf_keywords):
        return "dcf"
    if any(k in query_lower for k in ratio_keywords):
        return "ratios"
    registry_path = os.path.join(os.path.dirname(__file__), 'registry.json')
    if os.path.exists(registry_path):
        with open(registry_path, 'r') as f:
            registry = json.load(f)
            for t in registry.get("tools", []):
                if t["tool_name"] == "black_scholes":
                    if any(k in query_lower for k in ["black-scholes", "black scholes", "option pricing"]):
                        return "black_scholes"
    return None

def get_val(pattern, text):
    # Flexible pattern for values
    full_pattern = r"(?:" + pattern + r")(?:\s+(?:of|is|at|:|))?\s*([0-9,.]+)\s*(%?)"
    match = re.search(full_pattern, text, re.IGNORECASE)
    if match:
        val_str = match.group(1)
        if not val_str: return None
        val_str = val_str.replace(",", "")
        is_pct = match.group(2) == "%"
        try:
            val = float(val_str)
            if is_pct: return val / 100.0
            return val
        except ValueError: return None
    return None

def extract_dcf_inputs(query: str) -> Tuple[Dict[str, Any], List[str]]:
    inputs = {}
    missing = []
    
    rev = get_val(r"starting revenue|revenue|rev", query)
    if rev is not None: inputs["starting_revenue"] = rev
    else: missing.append("starting_revenue")
    
    # Growth rates
    match = re.search(r"(?:revenue growth rates|growth rates|growth)(?:\s+(?:of|is|at|:|))?\s*([\d.%, ]+)", query, re.IGNORECASE)
    if match:
        rates_str = match.group(1)
        rates = re.findall(r"(\d+(?:\.\d+)?)(?:%)?", rates_str)
        inputs["growth_rates"] = [float(r) / 100.0 for r in rates]
        if len(inputs["growth_rates"]) == 1:
            inputs["growth_rates"] = inputs["growth_rates"] * 5
        elif len(inputs["growth_rates"]) < 5:
            last = inputs["growth_rates"][-1]
            while len(inputs["growth_rates"]) < 5:
                inputs["growth_rates"].append(last)
    else:
        missing.append("growth_rates")
        
    margin = get_val(r"ebit margin|margin", query)
    if margin is not None: inputs["ebit_margin"] = margin if margin < 1.0 else margin / 100.0
    else: missing.append("ebit_margin")
    
    tax = get_val(r"tax rate|tax", query)
    if tax is not None: inputs["tax_rate"] = tax if tax < 1.0 else tax / 100.0
    else: missing.append("tax_rate")
    
    depr = get_val(r"depreciation as % of revenue|depreciation", query)
    inputs["depreciation_pct_revenue"] = depr if depr is not None else 0.04
    
    capex = get_val(r"capex as % of revenue|capex", query)
    inputs["capex_pct_revenue"] = capex if capex is not None else 0.06
    
    nwc = get_val(r"change in nwc as % of revenue|nwc", query)
    inputs["nwc_pct_revenue"] = nwc if nwc is not None else 0.02
    
    wacc = get_val(r"wacc", query)
    if wacc is not None: inputs["wacc"] = wacc if wacc < 1.0 else wacc / 100.0
    else: missing.append("wacc")
    
    tg = get_val(r"terminal growth", query)
    inputs["terminal_growth"] = tg if tg is not None else 0.03
    
    return inputs, missing

def extract_ratio_inputs(query: str) -> Tuple[Dict[str, Any], List[str]]:
    query_lower = query.lower()
    inputs = {}
    missing = []
    if "current ratio" in query_lower:
        inputs["function"] = "current_ratio"
        assets, liabs = get_val(r"current assets|assets", query), get_val(r"current liabilities|liabilities", query)
        if assets is not None: inputs["current_assets"] = assets
        else: missing.append("current_assets")
        if liabs is not None: inputs["current_liabilities"] = liabs
        else: missing.append("current_liabilities")
    elif "quick ratio" in query_lower:
        inputs["function"] = "quick_ratio"
        cash, secs, recs, liabs = get_val(r"cash", query), get_val(r"marketable securities", query), get_val(r"receivables|accounts receivable", query), get_val(r"current liabilities|liabilities", query)
        if cash is not None: inputs["cash"] = cash
        else: missing.append("cash")
        if secs is not None: inputs["marketable_securities"] = secs
        else: missing.append("marketable_securities")
        if recs is not None: inputs["receivables"] = recs
        else: missing.append("receivables")
        if liabs is not None: inputs["current_liabilities"] = liabs
        else: missing.append("current_liabilities")
    elif "debt to equity" in query_lower or "debt-to-equity" in query_lower:
        inputs["function"] = "debt_to_equity"
        debt, equity = get_val(r"total debt|debt", query), get_val(r"total equity|equity", query)
        if debt is not None: inputs["total_debt"] = debt
        else: missing.append("total_debt")
        if equity is not None: inputs["total_equity"] = equity
        else: missing.append("total_equity")
    elif "gross margin" in query_lower:
        inputs["function"] = "gross_margin"
        profit, rev, cogs = get_val(r"gross profit|profit", query), get_val(r"revenue|rev", query), get_val(r"cogs", query)
        if profit is None and rev is not None and cogs is not None: profit = rev - cogs
        if profit is not None: inputs["gross_profit"] = profit
        else: missing.append("gross_profit")
        if rev is not None: inputs["revenue"] = rev
        else: missing.append("revenue")
    elif "operating margin" in query_lower:
        inputs["function"] = "operating_margin"
        income, rev = get_val(r"operating income|income", query), get_val(r"revenue|rev", query)
        if income is not None: inputs["operating_income"] = income
        else: missing.append("operating_income")
        if rev is not None: inputs["revenue"] = rev
        else: missing.append("revenue")
    elif "net margin" in query_lower:
        inputs["function"] = "net_margin"
        income, rev = get_val(r"net income|income", query), get_val(r"revenue|rev", query)
        if income is not None: inputs["net_income"] = income
        else: missing.append("net_income")
        if rev is not None: inputs["revenue"] = rev
        else: missing.append("revenue")
    elif "roe" in query_lower and "dupont" not in query_lower:
        inputs["function"] = "roe"
        income, equity = get_val(r"net income|income", query), get_val(r"average equity|total equity|equity", query)
        if income is not None: inputs["net_income"] = income
        else: missing.append("net_income")
        if equity is not None: inputs["average_equity"] = equity
        else: missing.append("average_equity")
    elif "roa" in query_lower:
        inputs["function"] = "roa"
        income, assets = get_val(r"net income|income", query), get_val(r"average assets|total assets|assets", query)
        if income is not None: inputs["net_income"] = income
        else: missing.append("net_income")
        if assets is not None: inputs["average_assets"] = assets
        else: missing.append("average_assets")
    elif "dupont" in query_lower:
        inputs["function"] = "dupont_roe"
        npm, at, em = get_val(r"net profit margin", query), get_val(r"asset turnover", query), get_val(r"equity multiplier", query)
        if npm is not None: inputs["net_profit_margin"] = npm
        else: missing.append("net_profit_margin")
        if at is not None: inputs["asset_turnover"] = at
        else: missing.append("asset_turnover")
        if em is not None: inputs["equity_multiplier"] = em
        else: missing.append("equity_multiplier")
    else: missing.append("unrecognized_ratio_function")
    return inputs, missing

def extract_black_scholes_inputs(query: str) -> Tuple[Dict[str, Any], List[str]]:
    inputs = {}
    missing = []
    s = get_val(r"spot|price|current price|s_0", query)
    if s is not None: inputs["spot"] = s
    else: missing.append("spot")
    k = get_val(r"strike|k", query)
    if k is not None: inputs["strike"] = k
    else: missing.append("strike")
    t = get_val(r"maturity|time|t", query)
    if t is not None: inputs["maturity"] = t
    else: missing.append("maturity")
    r = get_val(r"risk-free rate|risk free rate|rate|r", query)
    if r is not None: inputs["risk_free_rate"] = r
    else: missing.append("risk_free_rate")
    sigma = get_val(r"volatility|vol|sigma", query)
    if sigma is not None: inputs["volatility"] = sigma
    else: missing.append("volatility")
    return inputs, missing

def extract_inputs(tool_name: str, query: str) -> Tuple[Dict[str, Any], List[str]]:
    if tool_name == "dcf": return extract_dcf_inputs(query)
    if tool_name == "ratios": return extract_ratio_inputs(query)
    if tool_name == "black_scholes": return extract_black_scholes_inputs(query)
    return {}, ["tool_extraction_not_implemented"]
