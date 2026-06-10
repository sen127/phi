import math

def cdf(x):
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

def black_scholes_call(S, K, T, r, sigma):
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqr
math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * cdf(d1) - K * math.exp(-r * T) * cdf(d2)

def run_auto_tool(S, K, T, r, sigma):
    result = {
        'option_type': 'call',
        'S': S,
        'K': K,
        'T': T,
        'r': r,
        'sigma': sigma,
        'price': black_scholes_call(S, K, T, r, sigma)
    }
    return result