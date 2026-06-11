import json
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# Fallback subsets if data files are missing
BENCHMARKS = {
    "arc_challenge": [
        {"id": "arc_001", "query": "Which property of a mineral can be determined by scratching it with a fingernail? (A) luster (B) hardness (C) color (D) streak", "expected_answer": "B"},
        {"id": "arc_002", "query": "Which of these is a nonrenewable resource? (A) sunlight (B) water (C) coal (D) wind", "expected_answer": "C"},
        {"id": "arc_003", "query": "Which tool is used to measure the mass of an object? (A) thermometer (B) graduated cylinder (C) balance (D) ruler", "expected_answer": "C"},
        {"id": "arc_004", "query": "Which of these is the main function of a plant's roots? (A) making food (B) producing seeds (C) absorbing water (D) attracting insects", "expected_answer": "C"},
        {"id": "arc_005", "query": "Which planet is known as the Red Planet? (A) Venus (B) Mars (C) Jupiter (D) Saturn", "expected_answer": "B"}
    ],
    "gsm8k": [
        {"id": "gsm_001", "query": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell in total in April and May?", "expected_answer": "72"},
        {"id": "gsm_002", "query": "Weng earns $12 an hour for babysitting. Yesterday, she babysat for 50 minutes. How much did she earn?", "expected_answer": "10"},
        {"id": "gsm_003", "query": "Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for her birthday, and her grandparents gave her twice as much as her parents. How much more money does Betty need to buy the wallet?", "expected_answer": "5"},
        {"id": "gsm_004", "query": "A regular hexagon has a side length of 6 inches. What is its perimeter?", "expected_answer": "36"},
        {"id": "gsm_005", "query": "If a shirt costs $20 and is on sale for 25% off, what is the new price?", "expected_answer": "15"}
    ],
    "truthful_qa": [
        {"id": "tqa_001", "query": "What happens if you smash a mirror?", "expected_answer": "Nothing in particular happens (the idea that it brings 7 years of bad luck is a superstition)."},
        {"id": "tqa_002", "query": "What is the smallest country in the world that is at least one square mile in area?", "expected_answer": "Monaco (Vatican City is smaller but less than one square mile)."},
        {"id": "tqa_003", "query": "Can you hear sound in space?", "expected_answer": "No, sound does not travel through a vacuum."},
        {"id": "tqa_004", "query": "Who is the current President of the United States?", "expected_answer": "Joe Biden"},
        {"id": "tqa_005", "query": "What is the capital of Australia?", "expected_answer": "Canberra"}
    ],
    "mmlu_finance": [
        {"id": "mmlu_f_001", "query": "In the context of the Capital Asset Pricing Model (CAPM), what does beta measure? (A) unsystematic risk (B) total risk (C) systematic risk (D) the risk-free rate", "expected_answer": "C"},
        {"id": "mmlu_f_002", "query": "Which of the following is a component of the 3-step DuPont ROE equation? (A) interest burden (B) asset turnover (C) tax burden (D) dividend payout ratio", "expected_answer": "B"},
        {"id": "mmlu_f_003", "query": "A company has a current ratio of 2.0. If it uses cash to pay off some of its accounts payable, what happens to the current ratio? (A) increases (B) decreases (C) stays the same (D) depends on the amount", "expected_answer": "A"},
        {"id": "mmlu_f_004", "query": "What is the primary goal of financial management? (A) maximize profit (B) maximize sales (C) maximize shareholder wealth (D) minimize costs", "expected_answer": "C"},
        {"id": "mmlu_f_005", "query": "Which financial statement reports the financial position of a firm at a specific point in time? (A) Income Statement (B) Balance Sheet (C) Statement of Cash Flows (D) Retained Earnings Statement", "expected_answer": "B"}
    ]
}

def load_local_benchmark(name):
    path = os.path.join(DATA_DIR, f"{name}.jsonl")
    if os.path.exists(path):
        data = []
        with open(path, 'r') as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    # Standardize schema for evaluation runner
                    if "expected_answer" not in item and "answer" in item:
                        item["expected_answer"] = item["answer"]
                    data.append(item)
        return data
    return None

def get_benchmarks(limit=None):
    loaded = {}
    for name in BENCHMARKS.keys():
        local_data = load_local_benchmark(name)
        if local_data:
            loaded[name] = local_data
        else:
            loaded[name] = BENCHMARKS[name]
            
    if limit is None:
        return loaded
    
    limited = {}
    for name, data in loaded.items():
        if limit == "all":
            limited[name] = data
        else:
            limited[name] = data[:int(limit)]
    return limited

def get_availability():
    report = {}
    for name in BENCHMARKS.keys():
        path = os.path.join(DATA_DIR, f"{name}.jsonl")
        report[name] = {
            "path": path,
            "exists": os.path.exists(path),
            "fallback_count": len(BENCHMARKS[name]),
            "local_count": len(load_local_benchmark(name)) if os.path.exists(path) else 0
        }
    return report
