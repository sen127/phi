import math

def cdf(x):
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

def black_scholes_call(S, K, T, r, sigma):
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqr
math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    call_price = S * cdf(d1) - K * math.exp(-r * T) * cdf(d2)
    return call_price

def run_restricted_tool(S, K, T, r, sigma):
    result = black_scholes_call(S, K, T, r, sigma)
    return {'call_option_price': result}

# Example usage
if __name__ == "__main__":
    S = 100  # current stock price
    K = 105  # strike price
    T = 1    # time to maturity in years
    r = 0.05 # risk-free rate
    sigma = 0.2 # volatility

    print(run_restricted_tool(S, K, T, r, sigma))