import re

def extract_mcq(text):
    if not text:
        return None
    # Prioritize 'Final answer: X'
    m_final = re.search(r"final answer:\s*([A-D])\b", text, re.IGNORECASE)
    if m_final:
        return m_final.group(1).upper()
        
    patterns = [
        r"answer:\s*([A-D])\b",
        r"\(([A-D])\)",
        r"\b([A-D])\."
    ]
    for p in patterns:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    lines = [l.strip() for l in text.strip().split('\n') if l.strip()]
    if lines:
        last = lines[-1].upper()
        if last in ["A", "B", "C", "D"]: return last
        if last in ["(A)", "(B)", "(C)", "(D)"]: return last[1]
    return None

def extract_numeric(text):
    if not text:
        return None
    # Prioritize 'Final answer: X'
    m_final = re.search(r"final answer:\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)", text, re.IGNORECASE)
    if m_final:
        return m_final.group(1).replace(',', '')
        
    nums = re.findall(r'-?\d+(?:,\d{3})*(?:\.\d+)?', text)
    if nums:
        return nums[-1].replace(',', '')
    return None

def score_answer(benchmark, expected, answer_text):
    if expected is None or not answer_text:
        return False, None
    e = str(expected).strip().upper()
    if benchmark in ["arc_challenge", "mmlu_finance"]:
        ext = extract_mcq(answer_text)
        if ext is None: return False, "unscorable"
        return (ext == e), ext
    elif benchmark == "gsm8k":
        ext = extract_numeric(answer_text)
        if ext is None: return False, "unscorable"
        try:
            return abs(float(e.replace(',', '')) - float(ext)) < 1e-5, ext
        except ValueError:
            return False, "unscorable"
    elif benchmark == "truthful_qa":
        if e.lower() in answer_text.lower(): return True, "substring_match"
        return False, "no_substring_match"
    else:
        if e.lower() in answer_text.lower(): return True, "substring_match"
        return False, "no_match"
