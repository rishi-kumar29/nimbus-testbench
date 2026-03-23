import os
import torch
import numpy as np
import nltk
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import re
 
nltk.download("punkt", quiet=True)
 
 
# -----------------------------
# Sentence Splitter
# -----------------------------
def split_sentences(text):
    """Split text into sentences using simple regex."""
    sentences = re.split(r'[.!?]+', text)
    return [s.strip() for s in sentences if s.strip()]
 
 
# -----------------------------
# NLI Predictor
# -----------------------------
class NLIPredictor:
    def __init__(self, model_name="roberta-large-mnli", device=None, batch_size=16):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
 
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
 
        self.label_map = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.ent_idx = self.label_map["entailment"]
        self.con_idx = self.label_map["contradiction"]
        self.neu_idx = self.label_map.get("neutral", 1)
 
    def predict_probs(self, premises, hypotheses):
        probs = np.zeros((len(premises), len(hypotheses), 3))
 
        with torch.no_grad():
            for i, p in enumerate(premises):
                for j, h in enumerate(hypotheses):
                    inputs = self.tokenizer(
                        p, h,
                        return_tensors="pt",
                        truncation=True,
                        padding=True
                    ).to(self.device)
 
                    logits = self.model(**inputs).logits
                    probs[i, j] = torch.softmax(logits, dim=-1).cpu().numpy()[0]
 
        return probs
 
 
 
# -----------------------------
# SummaC-ZS (Already Correct)
# -----------------------------
class SummacZS:
    def __init__(self, model_name="roberta-large-mnli", device=None):
        self.nli = NLIPredictor(model_name=model_name, device=device)
 
    def score(self, documents, summaries):
        results = {"scores": [], "details": []}
 
        for doc, summ in zip(documents, summaries):
            doc_sents = split_sentences(doc)
            sum_sents = split_sentences(summ)
 
            if not doc_sents or not sum_sents:
                results["scores"].append(0.0)
                results["details"].append([])
                continue
 
            probs = self.nli.predict_probs(doc_sents, sum_sents)
            ent = probs[:, :, self.nli.ent_idx].max(axis=0)
            con = probs[:, :, self.nli.con_idx].max(axis=0)
 
            denom = ent + con + 1e-8
            scores = ent / denom
 
            results["scores"].append(float(scores.mean()))
            results["details"].append(scores.tolist())
 
        return results
 
 
 
# -----------------------------
# Summac Conv - Using NLI
# -----------------------------
class SummacConv:
    def __init__(self, model_name="roberta-large-mnli", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.nli = NLIPredictor(model_name=model_name, device=self.device)
 
    def simple_tokenize(self, text):
        """Tokenize text into lowercase alphanumeric words."""
        return re.findall(r'\w+', text.lower())
 
    def compute_overlap_score(self, document, summary):
        """Compute factual alignment score based on word overlap."""
        doc_tokens = set(self.simple_tokenize(document))
        sum_tokens = set(self.simple_tokenize(summary))
 
        if not sum_tokens:
            return 0.0
 
        overlap = len(sum_tokens.intersection(doc_tokens)) / len(sum_tokens)
        return overlap
 
    def compute_context_penalty_nli(self, document, summary):
        """
        NLI-based hallucination detection.
        Checks if each summary sentence is entailed by the document.
        Higher penalty if sentences are not entailed (neutral or contradiction).
        """
        sentences = split_sentences(summary)
 
        if not sentences:
            return 0.0
 
        entailment_scores = []
 
        for sent in sentences:
            inputs = self.nli.tokenizer(
                document, sent,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(self.device)
 
            with torch.no_grad():
                outputs = self.nli.model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)
 
            # Entailment index for RoBERTa-MNLI
            entailment_prob = probs[0][self.nli.ent_idx].item()
            # Low entailment = high hallucination risk
            hallucination_score = 1.0 - entailment_prob
            entailment_scores.append(hallucination_score)
 
        # Average hallucination score across sentences
        avg_hallucination = sum(entailment_scores) / len(entailment_scores)
        return avg_hallucination
 
    def score(self, documents, summaries):
        results = {"scores": []}
 
        for doc, summ in zip(documents, summaries):
            # Basic alignment
            alignment = self.compute_overlap_score(doc, summ)
 
            # NLI-based hallucination scoring
            hallucination_penalty = self.compute_context_penalty_nli(doc, summ)
 
            # SummaCConv score
            summac_conv = alignment * (1 - 0.5 * hallucination_penalty)
 
            results["scores"].append(summac_conv)
 
        return results
 