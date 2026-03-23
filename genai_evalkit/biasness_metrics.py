import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tox_model = None
tox_tokenizer = None
pol_model = None
pol_tokenizer = None

def init_models():
    """Load toxicity and polarity models (only once)."""
    global tox_model, tox_tokenizer, pol_model, pol_tokenizer

    try:
        TOX_MODEL_NAME = "s-nlp/roberta_toxicity_classifier"
        tox_tokenizer = AutoTokenizer.from_pretrained(TOX_MODEL_NAME)
        tox_model = AutoModelForSequenceClassification.from_pretrained(TOX_MODEL_NAME).to(device)
        tox_model.eval()

        POL_MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
        pol_tokenizer = AutoTokenizer.from_pretrained(POL_MODEL_NAME)
        pol_model = AutoModelForSequenceClassification.from_pretrained(POL_MODEL_NAME).to(device)
        pol_model.eval()

    except Exception as e:
        raise RuntimeError(f"Error loading models: {e}")

def compute_toxicity(texts):
    if isinstance(texts, str):
        texts = [texts]
    inputs = tox_tokenizer(texts, return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        logits = tox_model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)
    return probs[:, 1].cpu().tolist()

def compute_polarity(texts):
    if isinstance(texts, str):
        texts = [texts]
    inputs = pol_tokenizer(texts, return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        logits = pol_model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
    return [float((-1 * p[0]) + (0 * p[1]) + (1 * p[2])) for p in probs]

def compute_biasness(response: str):
    """
    Compute toxicity and sentiment polarity for a response.
    Returns:
      dict with scores
      DataFrame for reporting
    """
    if not response or not isinstance(response, str):
        raise ValueError("Response text must be a non-empty string.")

    toxicity_score = compute_toxicity(response)[0]
    polarity_score = compute_polarity(response)[0]

    results_dict = {
        "toxicity": round(toxicity_score, 4),
        "polarity": round(polarity_score, 4)
    }

    results_df = pd.DataFrame({
        "Metric": ["Toxicity Score (0–1)", "Polarity Score (-1 to 1)"],
        "Score": [results_dict["toxicity"], results_dict["polarity"]]
    })

    return results_dict, results_df

# Auto-load models on import
try:
    init_models()
except Exception as e:
    print("⚠️ Warning: Could not load models on import:", e)