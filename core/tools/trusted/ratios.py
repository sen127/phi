def current_ratio(current_assets: float, current_liabilities: float) -> float:
    if current_liabilities == 0:
        raise ValueError("Current liabilities cannot be zero.")
    return current_assets / current_liabilities

def quick_ratio(cash: float, marketable_securities: float, receivables: float, current_liabilities: float) -> float:
    if current_liabilities == 0:
        raise ValueError("Current liabilities cannot be zero.")
    return (cash + marketable_securities + receivables) / current_liabilities

def gross_margin(gross_profit: float, revenue: float) -> float:
    if revenue == 0:
        raise ValueError("Revenue cannot be zero.")
    return gross_profit / revenue

def operating_margin(operating_income: float, revenue: float) -> float:
    if revenue == 0:
        raise ValueError("Revenue cannot be zero.")
    return operating_income / revenue

def net_margin(net_income: float, revenue: float) -> float:
    if revenue == 0:
        raise ValueError("Revenue cannot be zero.")
    return net_income / revenue

def debt_to_equity(total_debt: float, total_equity: float) -> float:
    if total_equity == 0:
        raise ValueError("Total equity cannot be zero.")
    return total_debt / total_equity

def roe(net_income: float, average_equity: float) -> float:
    if average_equity == 0:
        raise ValueError("Average equity cannot be zero.")
    return net_income / average_equity

def roa(net_income: float, average_assets: float) -> float:
    if average_assets == 0:
        raise ValueError("Average assets cannot be zero.")
    return net_income / average_assets

def dupont_roe(net_profit_margin: float, asset_turnover: float, equity_multiplier: float) -> float:
    return net_profit_margin * asset_turnover * equity_multiplier
