import pandas as pd
import re
from nltk.stem import PorterStemmer
from nltk.corpus import wordnet as wn
from nltk import word_tokenize, download, data
from functools import lru_cache
import json

try:
    data.find('tokenizers/punkt')
    data.find('corpora/wordnet')
    data.find('corpora/omw-1.4')
except LookupError:
    download('punkt_tab')
    download('punkt')
    download('wordnet')
    download('omw-1.4')

stemmer = PorterStemmer()

def simple_tokenize(text):
    return [word.lower() for word in word_tokenize(text)]

def get_chunks(matches):
    if not matches:
        return 0
    chunks = 1
    for i in range(1, len(matches)):
        if matches[i] != matches[i - 1] + 1:
            chunks += 1
    return chunks

def get_synonyms(word):
    synonyms = set()
    for syn in wn.synsets(word):
        for lemma in syn.lemmas():
            synonyms.add(lemma.name().lower().replace('_', ' '))
    return synonyms

@lru_cache(maxsize=10000)
def get_paraphrases(word):
    paraphrases = set()
    for synset in wn.synsets(word):
        for lemma in synset.lemmas():
            paraphrases.add(lemma.name().lower().replace('_', ' '))
        for hypernym in synset.hypernyms():
            for lemma in hypernym.lemmas():
                paraphrases.add(lemma.name().lower().replace('_', ' '))
        for hyponym in synset.hyponyms()[:3]:
            for lemma in hyponym.lemmas():
                paraphrases.add(lemma.name().lower().replace('_', ' '))
    return paraphrases

def align_tokens(ref_tokens, cand_tokens):
    ref_used = set()
    matches = []
    matched_indices = []
    match_stages = []

    for c_idx, c in enumerate(cand_tokens):
        matched = False
        for r_idx, r in enumerate(ref_tokens):
            if c == r and r_idx not in ref_used:
                matches.append(c)
                matched_indices.append(r_idx)
                match_stages.append('exact')
                ref_used.add(r_idx)
                matched = True
                break
        if not matched:
            c_stem = stemmer.stem(c)
            for r_idx, r in enumerate(ref_tokens):
                if stemmer.stem(r) == c_stem and r_idx not in ref_used:
                    matches.append(c)
                    matched_indices.append(r_idx)
                    match_stages.append('stem')
                    ref_used.add(r_idx)
                    matched = True
                    break
        if not matched:
            c_paraphrases = get_paraphrases(c)
            for r_idx, r in enumerate(ref_tokens):
                if r in c_paraphrases and r_idx not in ref_used:
                    matches.append(c)
                    matched_indices.append(r_idx)
                    match_stages.append('paraphrase')
                    ref_used.add(r_idx)
                    break

    return matches, matched_indices, match_stages


def compute_meteor_detailed(reference, candidate, alpha=0.9, beta=3.0, gamma=0.5):
    ref_tokens = simple_tokenize(reference)
    cand_tokens = simple_tokenize(candidate)

    matches, match_indices, match_stages = align_tokens(ref_tokens, cand_tokens)
    match_count = len(matches)

    precision = match_count / len(cand_tokens) if cand_tokens else 0
    recall = match_count / len(ref_tokens) if ref_tokens else 0

    if precision + recall == 0:
        fmean = 0
    else:
        fmean = ((1 + beta ** 2) * precision * recall) / (beta ** 2 * precision + recall)

    chunks = get_chunks(sorted(match_indices)) if match_indices else 0
    penalty = gamma * (chunks / match_count) if match_count else 0
    meteor = fmean * (1 - penalty)

    alignments = [{
        'candidate_word': match,
        'reference_word': ref_tokens[ref_idx],
        'reference_position': ref_idx,
        'match_type': stage
    } for match, ref_idx, stage in zip(matches, match_indices, match_stages)]

    return pd.DataFrame([{
        'meteor_score': round(meteor, 4),
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f_score': round(fmean, 4),
        'penalty': round(penalty, 4),
        'chunks': chunks,
        'total_matches': match_count,
        'reference_length': len(ref_tokens),
        'candidate_length': len(cand_tokens),
        'alignments': json.dumps(alignments),
        'parameters': json.dumps({'alpha': alpha, 'beta': beta, 'gamma': gamma})
    }])
