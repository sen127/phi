import math

def cdf(x):
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

def run_auto_tool(current_ratio):
    # Calculate other relevant financial ratios based on the current ratio
    quick_ratio = current_ratio - 0.25
    debt_to_equity_ratio = (1 / current_ratio) * 1.5
    interest_coverage_ratio = 3 * current_ratio
    
    # Return a dictionary containing the calculated ratios
    results = {
        "Quick Ratio": quick_ratio,
        "Debt to Equity Ratio": debt_to_equity_ratio,
        "Interest Coverage Ratio": interest_coverage_ratio
    }
    
    return results

# Example usage:
current_ratio = 2.0
result = run_auto_tool(current_ratio)
print(result)