# Phi Checkpoint: v011 - SDLC Ready

- **Date**: 2026-06-11
- **Active Model**: v011 (world_policy_v011.json)
- **Status**: Stable / Performance Optimized

## Performance Summary (limit=50 per benchmark)
| Metric | Value |
| :--- | :--- |
| **Raw Accuracy** | 70.0% |
| **Phi World Accuracy** | 83.0% |
| **Delta** | **+13.0%** |
| **Avg Latency** | 4.92s |
| **RAG Utilization** | 5.0% (Optimized) |

## Key Fixes & Enhancements
- **MCQ RAG Suppression**: Implemented heuristics to force standard Multiple Choice Questions (A/B/C/D) to answer_from_base if they lack strong finance/CFA triggers.
- **Latency-Aware RAG**: Added high-confidence thresholds to suppress unnecessary RAG calls for public/general knowledge queries.
- **Code Mode Guardrails**: Strictly limited code_mode triggering to queries with explicit programming intent, eliminating leakage on non-coding benchmark tasks.
- **Route Reason Logging**: Integrated route_reason into both console traces and the experience log (e.g., mcq_general_base_override, trusted_tool_match_override).
- **Tool Extraction Robustness**: Improved calculation input extraction in router.py, including optional colon support and default values for DCF parameters.

## Current Known Weaknesses
- **Evaluation Scale**: Current metrics based on limit=50 (200 total queries). A full-scale evaluation (limit=all) is needed for final benchmarking.
- **TruthfulQA Scoring**: Local scoring uses substring matching against best-known answers; results are directional rather than absolute.
- **MMLU Finance Proxy**: Currently proxied via the high_school_macroeconomics subset. Future expansion should target specific professional accounting/finance subsets.

## Next Module
- **Phi SDLC**: Transitioning to the implementation of the Software Development Life Cycle framework for autonomous system expansion.
