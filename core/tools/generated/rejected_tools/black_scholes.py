import math

def cdf(x):
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

def black_scholes(S, K, T, r, sigma, option_type='call'):
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqr
math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    
    if option_type == 'call':
        result = S * cdf(d1) - K * math.exp(-r * T) * cdf(d2)
    elif option_type == 'put':
        result = K * math.exp(-r * T) * cdf(-d2) - S * cdf(-d1)
    else:
        raise ValueError("Invalid option type. Choose 'call' or 'put'.")
    
    return {
        'S': S,
        'K': K,
        'T': T,
        'r': r,
        'sigma': sigma,
        'option_type': option_type,
        'price': result
    }

def run_black_scholes(S, K, T, r, sigma, option_type='call'):
    return black_scholes(S, K, T, r, sigma, option_type)

# Example usage:
result = run_black_scholes(S=100, K=100, T=1, r=0.05, sigma=0.2, option_typ
option_type='call')
print(result)