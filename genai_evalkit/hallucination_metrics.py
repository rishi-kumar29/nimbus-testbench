import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def deberta_hallucination_score(prompt: str, response: str) -> float:
    model_name = "microsoft/deberta-large-mnli"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)

    inputs = tokenizer(prompt, response, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        logits = model(**inputs).logits

    probs = torch.nn.functional.softmax(logits, dim=-1)
    entailment_prob = probs[0][2].item()
    contradiction_prob = probs[0][0].item()

    return contradiction_prob / (contradiction_prob + entailment_prob)


def vectara_style_consistency_score(pairs: list) -> list:
    model_name = "roberta-large-mnli"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)

    scores = []
    for prompt, response in pairs:
        inputs = tokenizer(prompt, response, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            logits = model(**inputs).logits
        probs = torch.nn.functional.softmax(logits, dim=-1)
        scores.append(probs[0][2].item())  # entailment prob
    return scores

