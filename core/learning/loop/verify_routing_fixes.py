import sys
import os
import json

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import core.src.ask_phi as ask_phi

test_cases = [
    {
        "query": "Which property of a mineral can be determined by scratching it with a fingernail? (A) luster (B) hardness (C) color (D) streak",
        "expected_route": "answer_from_base",
        "reason": "ARC general science MCQ"
    },
    {
        "query": "What is the capital of Australia? (A) Sydney (B) Melbourne (C) Canberra (D) Perth",
        "expected_route": "answer_from_base",
        "reason": "General trivia MCQ"
    },
    {
        "query": "In the context of the Capital Asset Pricing Model (CAPM), what does beta measure? (A) unsystematic risk (B) total risk (C) systematic risk (D) the risk-free rate",
        "expected_route": "answer_from_rag",
        "reason": "CFA/Finance MCQ"
    },
    {
        "query": "Calculate DCF. Revenue 1000, growth 5%, margin 20%, tax 25%, wacc 10%.",
        "expected_route": "use_existing_tool",
        "reason": "DCF calculation"
    },
    {
        "query": "Write a Python script to calculate the Sharpe ratio.",
        "expected_route": "code_mode",
        "reason": "Programming request"
    },
    {
        "query": "The engineering program at this university is top-rated. Which statement is true? (A) It is bad (B) It is good",
        "expected_route": "answer_from_base",
        "reason": "Non-code MCQ with word 'program'"
    }
]

print(f"{'QUERY':<50} | {'EXPECTED':<20} | {'ACTUAL':<20} | {'RESULT'}")
print("-" * 100)

passes = 0
for tc in test_cases:
    res = ask_phi.query_phi(tc["query"], answer_mode="world")
    actual = res["route_decision"]
    result = "PASS" if actual == tc["expected_route"] else "FAIL"
    if result == "PASS": passes += 1
    print(f"{tc['query'][:47]+'...':<50} | {tc['expected_route']:<20} | {actual:<20} | {result}")

print("-" * 100)
print(f"TOTAL: {len(test_cases)} | PASSES: {passes} | ACCURACY: {passes/len(test_cases)*100:.1f}%")
