"""Binary reward for the last number in a GSM8K response."""

from verl.utils.reward_score.gsm8k import extract_solution


def compute_score(solution_str, ground_truth, **kwargs):
    answer = extract_solution(solution_str, method="flexible")
    if not answer:
        return 0.0
    return float(answer.replace(",", "").rstrip(".") == ground_truth)
