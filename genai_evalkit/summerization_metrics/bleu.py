import pandas as pd
import re
import math

def simple_tokenize(text):
    """Tokenize text into lowercase words (alphanumeric only)."""
    return re.findall(r'\w+', text.lower())

def count_ngrams(tokens, n):
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]

def modified_precision(reference, candidate, n):
    ref_ngrams = count_ngrams(reference, n)
    cand_ngrams = count_ngrams(candidate, n)

    ref_counts = {}
    for ng in ref_ngrams:
        ref_counts[ng] = ref_counts.get(ng, 0) + 1

    cand_counts = {}
    for ng in cand_ngrams:
        cand_counts[ng] = cand_counts.get(ng, 0) + 1

    match_count = 0
    for ng in cand_counts:
        match_count += min(cand_counts[ng], ref_counts.get(ng, 0))

    return match_count, len(cand_ngrams)

def brevity_penalty(ref_len, cand_len):
    if cand_len == 0:
        return 0
    if cand_len > ref_len:
        return 1
    return math.exp(1 - ref_len / cand_len)

def compute_bleu(reference: str, candidate: str) -> pd.DataFrame:
    ref_tokens = simple_tokenize(reference)
    cand_tokens = simple_tokenize(candidate)

    match, total = modified_precision(ref_tokens, cand_tokens, n=1)

    precision = match / total if total else 0
    bp = brevity_penalty(len(ref_tokens), len(cand_tokens))
    bleu = bp * precision

    return pd.DataFrame({
        "Precision": [round(precision, 4)],
        "BrevityPenalty": [round(bp, 4)],
        "Bleu-Score": [round(bleu, 4)]
    })
