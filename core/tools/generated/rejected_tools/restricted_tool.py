import math

def cdf(x):
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

def run_restricted_tool():
    # Simulate the consequence of smashing a mirror
    result = {
        "consequence": "The mirror breaks into multiple pieces.",
        "probability": cdf(-3)  # Low probability based on typical safety p
protocols
    }
    return result

# Verification (test cases)
def test_run_restricted_tool():
    result = run_restricted_tool()
    assert isinstance(result, dict), "Result must be a dictionary"
    assert "consequence" in result, "Dictionary must contain 'consequence' 
key"
    assert "probability" in result, "Dictionary must contain 'probability' 
key"
    print("Test passed.")

test_run_restricted_tool()