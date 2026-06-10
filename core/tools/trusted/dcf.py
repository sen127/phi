def run_dcf(
    starting_revenue: float,
    growth_rates: list[float],
    ebit_margin: float,
    tax_rate: float,
    depreciation_pct_revenue: float,
    capex_pct_revenue: float,
    nwc_pct_revenue: float,
    wacc: float,
    terminal_growth: float
) -> dict:
    """Calculates a deterministic DCF model."""
    if wacc <= terminal_growth:
        raise ValueError("WACC must be greater than terminal growth.")
    if not growth_rates:
        raise ValueError("Growth rates must not be empty.")

    years = []
    prev_rev = starting_revenue
    sum_pv_fcf = 0.0

    for t, g in enumerate(growth_rates, start=1):
        rev = prev_rev * (1 + g)
        ebit = rev * ebit_margin
        nopat = ebit * (1 - tax_rate)
        depr = rev * depreciation_pct_revenue
        capex = rev * capex_pct_revenue
        nwc = rev * nwc_pct_revenue
        fcf = nopat + depr - capex - nwc
        df = 1 / ((1 + wacc) ** t)
        pv_fcf = fcf * df

        sum_pv_fcf += pv_fcf

        years.append({
            "year": t,
            "revenue": round(rev, 2),
            "ebit": round(ebit, 2),
            "nopat": round(nopat, 2),
            "depreciation": round(depr, 2),
            "capex": round(capex, 2),
            "change_nwc": round(nwc, 2),
            "free_cash_flow": round(fcf, 2),
            "discount_factor": round(df, 4),
            "pv_fcf": round(pv_fcf, 2)
        })
        prev_rev = rev

    final_fcf = years[-1]['free_cash_flow']
    final_df = years[-1]['discount_factor']

    tv = final_fcf * (1 + terminal_growth) / (wacc - terminal_growth)
    pv_tv = tv * final_df
    ev = sum_pv_fcf + pv_tv

    return {
        "years": years,
        "terminal_value": round(tv, 2),
        "pv_terminal_value": round(pv_tv, 2),
        "enterprise_value": round(ev, 2),
        "sum_pv_fcf": round(sum_pv_fcf, 2)
    }
