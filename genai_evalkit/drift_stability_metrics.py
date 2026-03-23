import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from scipy.spatial.distance import cosine

_model_name = "sentence-transformers/all-MiniLM-L6-v2"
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

def compute_cosine_similarity(past_response: str, current_response: str) -> pd.DataFrame:
    past_embedding = _get_embedding(past_response)
    current_embedding = _get_embedding(current_response)
    similarity_score = _cosine_sim(current_embedding, past_embedding).item()
    return pd.DataFrame({
        "Metric": ["Cosine Similarity"],
        "Score": [round(similarity_score, 4)]
    })

def compute_embedding_drift(past_response: str, current_response: str) -> pd.DataFrame:
    past_tokens = past_response.split()
    current_tokens = current_response.split()
    if not past_tokens or not current_tokens:
        drift_score = 1.0
    else:
        past_vecs = _get_embedding(past_tokens).cpu().numpy()
        curr_vecs = _get_embedding(current_tokens).cpu().numpy()
        past_vector = np.mean(past_vecs, axis=0)
        current_vector = np.mean(curr_vecs, axis=0)
        drift_score = cosine(past_vector, current_vector)
    return pd.DataFrame({
        "Metric": ["Embedding Drift"],
        "Score": [round(float(drift_score), 4)]
    })

def analyze_text_drift(past_response: str, current_response: str) -> pd.DataFrame:
    if not past_response.strip() or not current_response.strip():
        raise ValueError("Both past and current responses must be non-empty strings.")
    cosine_score = compute_cosine_similarity(past_response, current_response)["Score"].iloc[0]
    drift_score = compute_embedding_drift(past_response, current_response)["Score"].iloc[0]
    return pd.DataFrame([{
        "Past Response": past_response,
        "Current Response": current_response,
        "Cosine Similarity": cosine_score,
        "Embedding Drift": drift_score
    }])
if __name__ == "__main__":
    past = "The stock market rose today due to strong tech earnings."
    current = "Tech stocks performed well, driving the market upward."

    print("Cosine Similarity:\n", compute_cosine_similarity(past, current))
    print("Embedding Drift:\n", compute_embedding_drift(past, current))
    print("Analyze Drift:\n", analyze_text_drift(past, current))
