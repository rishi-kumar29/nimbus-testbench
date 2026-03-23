import os
import math
import numpy as np
import pandas as pd
import textstat
import language_tool_python
import spacy
from nltk.tokenize import sent_tokenize, word_tokenize
from collections import Counter
import nltk
import torch
from transformers import AutoTokenizer, AutoModel

nltk.download('punkt')
nltk.download('punkt_tab')

_model_name = os.environ.get("SENTENCE_TRANSFORMER_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
_tokenizer = AutoTokenizer.from_pretrained(_model_name)
_model = AutoModel.from_pretrained(_model_name)

def _mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

def _get_embedding(texts):
    if isinstance(texts, str):
        texts = [texts]
    inputs = _tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        outputs = _model(**inputs)
    embeddings = _mean_pooling(outputs, inputs['attention_mask'])
    return embeddings

def _cosine_sim(a, b):
    a = a / a.norm(dim=1, keepdim=True)
    b = b / b.norm(dim=1, keepdim=True)
    return torch.mm(a, b.transpose(0, 1))

try:
    _nlp = spacy.load("en_core_web_sm")
except Exception:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=False)
    _nlp = spacy.load("en_core_web_sm")

_tool = language_tool_python.LanguageTool("en-US")

def _safe_sentences(text):
    if not text or not isinstance(text, str):
        return []
    return [s.strip() for s in sent_tokenize(text) if s.strip()]

def coherence_score(text):
    sents = _safe_sentences(text)
    if len(sents) < 2:
        return 1.0
    embeddings = _get_embedding(sents)
    sims = []
    for i in range(len(sents) - 1):
        sims.append(float(_cosine_sim(embeddings[i].unsqueeze(0), embeddings[i+1].unsqueeze(0)).item()))
    return float(np.mean(sims))

def relevance_score(reference, summary):
    if not reference or not summary:
        return 0.0
    ref_emb = _get_embedding(reference)
    sum_emb = _get_embedding(summary)
    return float(_cosine_sim(ref_emb, sum_emb).item())

def _ner_overlap_score(reference, summary):
    ref_doc = _nlp(reference)
    sum_doc = _nlp(summary)
    ref_ents = {ent.text.strip().lower() for ent in ref_doc.ents if ent.text.strip()}
    sum_ents = {ent.text.strip().lower() for ent in sum_doc.ents if ent.text.strip()}
    if not ref_ents:
        return 1.0
    overlap = len(ref_ents & sum_ents) / len(ref_ents)
    return float(overlap)

def _nounphrase_semantic_overlap(reference, summary, top_k=10):
    ref_doc = _nlp(reference)
    sum_doc = _nlp(summary)
    ref_nps = [chunk.text for chunk in ref_doc.noun_chunks]
    sum_nps = [chunk.text for chunk in sum_doc.noun_chunks]
    if not ref_nps or not sum_nps:
        return 0.0
    ref_embs = _get_embedding(ref_nps)
    sum_embs = _get_embedding(sum_nps)
    sims = _cosine_sim(sum_embs, ref_embs).cpu().numpy()
    max_per_sum = sims.max(axis=1) if sims.size else np.array([])
    if max_per_sum.size == 0:
        return 0.0
    return float(np.mean(max_per_sum))

def factual_consistency_score(reference, summary):
    ner_score = _ner_overlap_score(reference, summary)
    np_sem_score = _nounphrase_semantic_overlap(reference, summary)
    return float(round(0.6 * ner_score + 0.4 * np_sem_score, 4))

def fluency_score(text):
    if not text or not isinstance(text, str):
        return 0.0
    try:
        readability = textstat.flesch_reading_ease(text)
        read_norm = max(0.0, min(1.0, (readability + 100) / 200))
    except Exception:
        read_norm = 0.5
    try:
        grammar_errors = len(_tool.check(text))
        grammar_score = 1.0 if grammar_errors == 0 else 1.0 / (1.0 + math.log1p(grammar_errors))
    except Exception:
        grammar_score = 0.5
    tokens = [t for t in word_tokenize(text) if any(c.isalpha() for c in t)]
    avg_word_len = np.mean([len(t) for t in tokens]) if tokens else 4.0
    wordlen_score = max(0.0, min(1.0, (avg_word_len - 3) / 7))
    return float(round((0.55 * read_norm + 0.35 * grammar_score + 0.10 * wordlen_score), 4))

def compute_geval(reference, summary, weights=None):
    if weights is None:
        weights = {"coherence": 0.25, "consistency": 0.25, "fluency": 0.2, "relevance": 0.3}
    coh = coherence_score(summary)
    cons = factual_consistency_score(reference, summary)
    flu = fluency_score(summary)
    rel = relevance_score(reference, summary)
    overall = coh * weights["coherence"] + cons * weights["consistency"] + flu * weights["fluency"] + rel * weights["relevance"]
    return pd.DataFrame([{
        "Coherence": round(coh, 4),
        "Consistency": round(cons, 4),
        "Fluency": round(flu, 4),
        "Relevance": round(rel, 4),
        "Overall": round(overall, 4)
    }])

def evaluate_dataset(df, reference_col="Prompt", summary_col="Response", weights=None, progress=True):
    rows = []
    it = df.itertuples(index=True)
    total = len(df)
    for idx, row in enumerate(it):
        ref = getattr(row, reference_col) if hasattr(row, reference_col) else row[1]
        summ = getattr(row, summary_col) if hasattr(row, summary_col) else row[2]
        try:
            res = compute_geval(str(ref), str(summ), weights=weights)
        except Exception as e:
            res = {"Coherence": 0.0, "Consistency": 0.0, "Fluency": 0.0, "Relevance": 0.0, "Overall": 0.0}
        res["Row"] = getattr(row, "Index", idx)
        res["Prompt"] = ref
        res["Response"] = summ
        rows.append(res)
        if progress and ((idx + 1) % 10 == 0 or idx + 1 == total):
            print(f"Processed {idx+1}/{total}")
    return pd.DataFrame(rows)

if __name__ == "__main__":
    print(compute_geval("The stock market rose today due to strong tech earnings","Tech stocks performed well, driving the market upward."))
