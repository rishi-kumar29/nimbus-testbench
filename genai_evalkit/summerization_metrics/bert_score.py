import torch
from transformers import AutoTokenizer, AutoModel
import torch.nn.functional as F
import pandas as pd

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model_name = 'bert-base-uncased'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name).to(device)

def get_embeddings(sentences):
    if isinstance(sentences, str):
        sentences = [sentences]
    encoded = tokenizer(sentences, return_tensors='pt', padding=True, truncation=True).to(device)
    with torch.no_grad():
        outputs = model(**encoded)
    return outputs.last_hidden_state, encoded['attention_mask']

def compute_bert_score(refs, cands):
    cand_embeds, cand_mask = get_embeddings(cands)
    ref_embeds, ref_mask = get_embeddings(refs)

    precisions, recalls, f1s = [], [], []
    for i in range(len(cand_embeds)):
        c_embed = cand_embeds[i][cand_mask[i].bool()]
        r_embed = ref_embeds[i][ref_mask[i].bool()]
        c_embed = F.normalize(c_embed, p=2, dim=1)
        r_embed = F.normalize(r_embed, p=2, dim=1)
        sim = torch.matmul(c_embed, r_embed.T)
        precision = sim.max(dim=1)[0].mean()
        recall = sim.max(dim=0)[0].mean()
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        precisions.append(precision.item())
        recalls.append(recall.item())
        f1s.append(f1.item())

    return pd.DataFrame([{
        "BERT Precision": round(sum(precisions)/len(precisions), 4),
        "BERT Recall": round(sum(recalls)/len(recalls), 4),
        "BERT F1": round(sum(f1s)/len(f1s), 4)
    }])
