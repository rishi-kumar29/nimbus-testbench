import pandas as pd
import re

def simple_tokenize(text):
    """Tokenize text using regex (alphanumeric words only)."""
    return re.findall(r'\w+', text.lower())

def _get_ngrams(tokens, n):
    return list(zip(*[tokens[i:] for i in range(n)]))

def _lcs(X, Y):
    m, n = len(X), len(Y)
    dp = [[0] * (n+1) for _ in range(m+1)]
    for i in range(m):
        for j in range(n):
            if X[i] == Y[j]:
                dp[i+1][j+1] = dp[i][j] + 1
            else:
                dp[i+1][j+1] = max(dp[i][j+1], dp[i+1][j])
    return dp[m][n]

def compute_rouge(reference: str, candidate: str) -> pd.DataFrame:
    ref_tokens = simple_tokenize(reference)
    cand_tokens = simple_tokenize(candidate)

    scores = {}

    for n in [1, 2]:
        ref_ngrams = _get_ngrams(ref_tokens, n)
        cand_ngrams = _get_ngrams(cand_tokens, n)

        ref_count = len(ref_ngrams)
        cand_count = len(cand_ngrams)

        overlap = len(set(ref_ngrams) & set(cand_ngrams))

        precision = overlap / cand_count if cand_count else 0
        recall = overlap / ref_count if ref_count else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

        scores[f"ROUGE-{n}"] = (precision, recall, f1)

    lcs_len = _lcs(ref_tokens, cand_tokens)
    precision_l = lcs_len / len(cand_tokens) if cand_tokens else 0
    recall_l = lcs_len / len(ref_tokens) if ref_tokens else 0
    f1_l = 2 * precision_l * recall_l / (precision_l + recall_l) if precision_l + recall_l else 0

    scores["ROUGE-L"] = (precision_l, recall_l, f1_l)

    results = {
        "Metric": [],
        "Precision": [],
        "Recall": [],
        "F1": []
    }
    for metric, (p, r, f1) in scores.items():
        results["Metric"].append(metric)
        results["Precision"].append(round(p, 4))
        results["Recall"].append(round(r, 4))
        results["F1"].append(round(f1, 4))

    return pd.DataFrame(results)
