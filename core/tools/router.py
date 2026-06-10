import re
import json
import os
from typing import Optional, Dict, Any, Tuple, List

def route_query(query: str) -> Optional[str]:
    """
    Determines which tool (if any) should handle the query.
    Rules:
    - if query contains DCF, discounted cash flow, enterprise value, terminal value -> dcf
    - if query contains current ratio, quick ratio, debt to equity, ROE, ROA, DuPont -> ratios
    """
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
    
    # Check if a tool named 'black_scholes' is in the registry
    registry_path = os.path.join(os.path.dirname(__file__), 'registry.json')
    if os.path.exists(registry_path):
        with open(registry_path, 'r') as f:
            registry = json.load(f)
            if any(t["tool_name"] == "black_scholes" for t in registry["tools"]):
                if any(k in query_lower for k in ["black-scholes", "black scholes", "option pricing"]):
                    return "black_scholes"
    
    return None

def extract_dcf_inputs(query: str) -> Tuple[Dict[str, Any], List[str]]:
    """
    Extracts DCF inputs from natural language using regex.
    Returns (inputs, missing_fields).
    """
    inputs = {}
    missing = []
    
    # Starting revenue
    match = re.search(r"starting revenue:\s*([\d,.]+)", query, re.IGNORECASE)
    if match:
        inputs["starting_revenue"] = float(match.group(1).replace(",", ""))
    else:
        missing.append("starting_revenue")
        
    # Growth rates (expecting 5 values)
    match = re.search(r"revenue growth rates:\s*([\d.%, ]+)", query, re.IGNORECASE)
    if match:
        rates_str = match.group(1)
        rates = re.findall(r"(\d+(?:\.\d+)?)(?:%)?", rates_str)
        inputs["growth_rates"] = [float(r) / 100.0 for r in rates]
        if len(inputs["growth_rates"]) < 5:
             # If we have at least one, maybe we can pad it? 
             # But the tool expects exactly what it needs. 
             # Let's see if we should strictly require 5 as per "5-year DCF"
             pass
    else:
        missing.append("growth_rates")
        
    # EBIT margin
    match = re.search(r"ebit margin:\s*([\d.]+)%?", query, re.IGNORECASE)
    if match:
        inputs["ebit_margin"] = float(match.group(1)) / 100.0
    else:
        missing.append("ebit_margin")
        
    # Tax rate
    match = re.search(r"tax rate:\s*([\d.]+)%?", query, re.IGNORECASE)
    if match:
        inputs["tax_rate"] = float(match.group(1)) / 100.0
    else:
        missing.append("tax_rate")
        
    # Depreciation as % of revenue
    match = re.search(r"depreciation as % of revenue:\s*([\d.]+)%?", query, re.IGNORECASE)
    if match:
        inputs["depreciation_pct_revenue"] = float(match.group(1)) / 100.0
    else:
        missing.append("depreciation_pct_revenue")
        
    # Capex as % of revenue
    match = re.search(r"capex as % of revenue:\s*([\d.]+)%?", query, re.IGNORECASE)
    if match:
        inputs["capex_pct_revenue"] = float(match.group(1)) / 100.0
    else:
        missing.append("capex_pct_revenue")
        
    # Change in NWC as % of revenue
    match = re.search(r"change in nwc as % of revenue:\s*([\d.]+)%?", query, re.IGNORECASE)
    if match:
        inputs["nwc_pct_revenue"] = float(match.group(1)) / 100.0
    else:
        missing.append("nwc_pct_revenue")
        
    # WACC
    match = re.search(r"wacc:\s*([\d.]+)%?", query, re.IGNORECASE)
    if match:
        inputs["wacc"] = float(match.group(1)) / 100.0
    else:
        missing.append("wacc")
        
    # Terminal growth
    match = re.search(r"terminal growth:\s*([\d.]+)%?", query, re.IGNORECASE)
    if match:
        inputs["terminal_growth"] = float(match.group(1)) / 100.0
    else:
        missing.append("terminal_growth")
        
    return inputs, missing

def extract_ratio_inputs(query: str) -> Tuple[Dict[str, Any], List[str]]:
    """
    Extracts ratio inputs from natural language using regex.
    Returns (inputs, missing_fields).
    """
    query_lower = query.lower()
    inputs = {}
    missing = []

    def get_val(pattern, text):
        # Look for the pattern followed by optional 'of', 'is', 'at', or ':' and then the value
        # Using a more precise numeric regex to avoid trailing punctuation
        # Also capture optional percentage sign
        match = re.search(pattern + r"(?:\s+(?:of|is|at|:))?\s*(\d+(?:[\d,.]*\d)?)\s*(%?)", text, re.IGNORECASE)
        if match:
            # Strip commas and return float
            val_str = match.group(1).replace(",", "")
            is_pct = match.group(2) == "%"
            try:
                val = float(val_str)
                if is_pct:
                    return val / 100.0
                return val
            except ValueError:
                return None
        return None

    if "current ratio" in query_lower:
        inputs["function"] = "current_ratio"
        assets = get_val(r"current assets", query)
        liabs = get_val(r"current liabilities", query)
        if assets is not None: inputs["current_assets"] = assets
        else: missing.append("current_assets")
        if liabs is not None: inputs["current_liabilities"] = liabs
        else: missing.append("current_liabilities")

    elif "quick ratio" in query_lower:
        inputs["function"] = "quick_ratio"
        cash = get_val(r"cash", query)
        securities = get_val(r"marketable securities", query)
        receivables = get_val(r"receivables|accounts receivable", query)
        liabs = get_val(r"current liabilities", query)
        
        # Quick ratio can sometimes be simplified to (current assets - inventory) / current liabilities
        # but our tool uses the granular inputs. I will default missing granulars to 0 if at least one is present?
        # No, let's be strict for now as per instructions "do not assume values".
        
        if cash is not None: inputs["cash"] = cash
        else: missing.append("cash")
        if securities is not None: inputs["marketable_securities"] = securities
        else: missing.append("marketable_securities")
        if receivables is not None: inputs["receivables"] = receivables
        else: missing.append("receivables")
        if liabs is not None: inputs["current_liabilities"] = liabs
        else: missing.append("current_liabilities")

    elif "debt to equity" in query_lower or "debt-to-equity" in query_lower:
        inputs["function"] = "debt_to_equity"
        debt = get_val(r"total debt", query)
        equity = get_val(r"total equity", query)
        if debt is not None: inputs["total_debt"] = debt
        else: missing.append("total_debt")
        if equity is not None: inputs["total_equity"] = equity
        else: missing.append("total_equity")

    elif "gross margin" in query_lower:
        inputs["function"] = "gross_margin"
        profit = get_val(r"gross profit", query)
        revenue = get_val(r"revenue", query)
        cogs = get_val(r"cogs", query)
        
        if profit is None and revenue is not None and cogs is not None:
            profit = revenue - cogs
            
        if profit is not None: inputs["gross_profit"] = profit
        else: missing.append("gross_profit (or revenue and cogs)")
        if revenue is not None: inputs["revenue"] = revenue
        else: missing.append("revenue")

    elif "operating margin" in query_lower:
        inputs["function"] = "operating_margin"
        income = get_val(r"operating income", query)
        revenue = get_val(r"revenue", query)
        if income is not None: inputs["operating_income"] = income
        else: missing.append("operating_income")
        if revenue is not None: inputs["revenue"] = revenue
        else: missing.append("revenue")

    elif "net margin" in query_lower:
        inputs["function"] = "net_margin"
        income = get_val(r"net income", query)
        revenue = get_val(r"revenue", query)
        if income is not None: inputs["net_income"] = income
        else: missing.append("net_income")
        if revenue is not None: inputs["revenue"] = revenue
        else: missing.append("revenue")

    elif "roe" in query_lower and "dupont" not in query_lower:
        inputs["function"] = "roe"
        income = get_val(r"net income", query)
        equity = get_val(r"average equity|total equity", query)
        if income is not None: inputs["net_income"] = income
        else: missing.append("net_income")
        if equity is not None: inputs["average_equity"] = equity
        else: missing.append("average_equity")

    elif "roa" in query_lower:
        inputs["function"] = "roa"
        income = get_val(r"net income", query)
        assets = get_val(r"average assets|total assets", query)
        if income is not None: inputs["net_income"] = income
        else: missing.append("net_income")
        if assets is not None: inputs["average_assets"] = assets
        else: missing.append("average_assets")

    elif "dupont" in query_lower:
        inputs["function"] = "dupont_roe"
        npm = get_val(r"net profit margin", query)
        at = get_val(r"asset turnover", query)
        em = get_val(r"equity multiplier", query)
        
        if npm is not None: inputs["net_profit_margin"] = npm
        else: missing.append("net_profit_margin")
        if at is not None: inputs["asset_turnover"] = at
        else: missing.append("asset_turnover")
        if em is not None: inputs["equity_multiplier"] = em
        else: missing.append("equity_multiplier")
    
    else:
        missing.append("unrecognized_ratio_function")

    return inputs, missing

def extract_black_scholes_inputs(query: str) -> Tuple[Dict[str, Any], List[str]]:
    """
    Extracts Black-Scholes inputs from natural language.
    """
    inputs = {}
    missing = []
    
    def get_val(pattern, text):
        # Look for the pattern followed by optional 'of', 'is', 'at', or ':' and then the value
        # Using a more precise numeric regex to avoid trailing punctuation
        # Also capture optional percentage sign
        match = re.search(pattern + r"(?:\s+(?:of|is|at|:))?\s*(\d+(?:[\d,.]*\d)?)\s*(%?)", text, re.IGNORECASE)
        if match:
            # Strip commas and return float
            val_str = match.group(1).replace(",", "")
            is_pct = match.group(2) == "%"
            try:
                val = float(val_str)
                if is_pct:
                    return val / 100.0
                return val
            except ValueError:
                return None
        return None

    # Spot Price
    s = get_val(r"spot|price|current price|s_0", query)
    if s is not None: inputs["spot"] = s
    else: missing.append("spot")
    
    # Strike Price
    k = get_val(r"strike|k", query)
    if k is not None: inputs["strike"] = k
    else: missing.append("strike")
    
    # Maturity
    t = get_val(r"maturity|time|t", query)
    if t is not None: inputs["maturity"] = t
    else: missing.append("maturity")
    
    # Risk-free rate
    r = get_val(r"risk-free rate|risk free rate|rate|r", query)
    if r is not None: inputs["risk_free_rate"] = r
    else: missing.append("risk_free_rate")
    
    # Volatility
    sigma = get_val(r"volatility|vol|sigma", query)
    if sigma is not None: inputs["volatility"] = sigma
    else: missing.append("volatility")
    
    return inputs, missing

def extract_inputs(tool_name: str, query: str) -> Tuple[Dict[str, Any], List[str]]:
    if tool_name == "dcf":
        return extract_dcf_inputs(query)
    if tool_name == "ratios":
        return extract_ratio_inputs(query)
    if tool_name == "black_scholes":
        return extract_black_scholes_inputs(query)
    return {}, ["tool_extraction_not_implemented"]
