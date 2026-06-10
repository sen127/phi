import math

def cdf(x):
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

def run_auto_tool(current_assets, liabilities):
    if current_assets <= 0:
        raise ValueError("Current assets must be greater than zero.")
    if liabilities < 0:
        raise ValueError("Liabilities cannot be negative.")
    
    current_ratio = current_assets / (liabilities + 1e-6)
    
    result = {
        "current_assets": current_assets,
        "liabilities": liabilities,
        "current_ratio": current_ratio
    }
    
    return result

# Example usage:
# result = run_auto_tool(500, 200)
# print(result)