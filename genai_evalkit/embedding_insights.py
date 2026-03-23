import pandas as pd
import numpy as np
import plotly.express as px
import plotly.io as pio
import umap.umap_ as umap
from transformers import AutoTokenizer, AutoModel
import torch
from datetime import datetime

class EmbeddingInsights:
    def __init__(self, model_name="distilbert-base-uncased", n_neighbors=15, min_dist=0.1, n_components=3):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.umap_model = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            n_components=n_components,
            random_state=42
        )
        self.embeddings = []
        self.metadata = []

    def _encode(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.last_hidden_state.mean(dim=1).squeeze().numpy()

    def add_entry(self, prompt, response, timestamp=None):
        if timestamp is None:
            timestamp = datetime.now().isoformat()
        self.metadata.append({"prompt": prompt, "response": response, "timestamp": timestamp})
        embedding = self._encode(response)
        self.embeddings.append(embedding)

    def fit_transform(self):
        self.embeddings = np.array(self.embeddings)
        n_neighbors = min(self.umap_model.n_neighbors, len(self.embeddings) - 1)
        self.umap_model = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=self.umap_model.min_dist,
            n_components=self.umap_model.n_components,
            random_state=self.umap_model.random_state
        )
        self.projections = self.umap_model.fit_transform(self.embeddings)
        return self.projections

    def plot_3d(self):
        import plotly.io as pio

        try:
            from IPython import get_ipython
            if get_ipython() is not None:
                pio.renderers.default = "notebook"
            else:
                pio.renderers.default = "browser"
        except ImportError:
            pio.renderers.default = "browser"

        if not hasattr(self, "projections"):
            raise ValueError("Run fit_transform() before plotting.")

        df = pd.DataFrame(self.metadata)
        df["x"] = self.projections[:, 0]
        df["y"] = self.projections[:, 1]
        df["z"] = self.projections[:, 2]

        fig = px.scatter_3d(
            df, x="x", y="y", z="z",
            color="timestamp",
            hover_data=["prompt", "response"]
        )
        return fig


if __name__ == "__main__":
    ei = EmbeddingInsights()

    sample_data = [
        # Technology cluster
        ("What is AI?", "Artificial Intelligence is the simulation of human intelligence by machines."),
        ("Define deep learning.",
         "Deep learning is a subset of machine learning using neural networks with many layers."),
        ("Explain blockchain.", "Blockchain is a distributed ledger technology that secures transactions."),

        # Sports cluster
        ("Who is Lionel Messi?", "Messi is an Argentine footballer widely regarded as one of the best players."),
        ("What is basketball?", "Basketball is a sport played between two teams aiming to shoot a ball into a hoop."),
        ("What are the Olympics?", "The Olympics is an international multi-sport event held every four years."),

        # Food cluster
        ("What is pizza?", "Pizza is an Italian dish made of dough, cheese, and tomato sauce, often baked in an oven."),
        ("Explain sushi.", "Sushi is a Japanese dish consisting of vinegared rice, raw fish, and vegetables."),
        ("What is chocolate?", "Chocolate is a sweet food made from roasted and ground cacao beans."),

        # Jokes cluster (as outliers)
        ("Tell me a joke.", "Why don’t skeletons fight each other? They don’t have the guts."),
        ("Tell me another joke.", "Why did the computer go to the doctor? Because it caught a virus."),
    ]

    for prompt, response in sample_data:
        ei.add_entry(prompt, response)

    ei.fit_transform()
    ei.plot_3d()