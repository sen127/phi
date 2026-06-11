import math
import random

def cdf(x):
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

def run_restricted_tool(mirror_shattered, number_of_people_nearby):
    """
    Simulate the consequences of smashing a mirror based on safety protocol
protocol
    :param mirror_shattered: bool, True if the mirror is shattered,
shattered, False otherwise
    :param number_of_people_nearby: int, number of people nearby when the m
mirror breaks
    :return: dict with results
    """
    if not mirror_shattered:
        return {
            "result": "No accident",
            "probability": 1.0,
            "message": "The mirror remains intact."
        }

    # Assume a normal distribution for the number of people nearby
    mean = 5
    std_dev = 2

    if number_of_people_nearby < mean - 3 * std_dev:
        probability = cdf((number_of_people_nearby - mean) / std_dev)
    elif number_of_people_nearby > mean + 3 * std_dev:
        probability = 1.0 - cdf((number_of_people_nearby - mean) / std_dev)
std_dev)
    else:
        probability = cdf((number_of_people_nearby - mean) / std_dev) - (1 
- cdf((number_of_people_nearby - mean) / std_dev))

    result = "Injury" if random.random() < probability else "No injury"
    
    return {
        "result": result,
        "probability": probability,
        "message": f"{result} occurred with a probability of {probability:.
{probability:.2f}"
    }