
import re
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import cmudict
from textblob import TextBlob
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('cmudict', quiet=True)

d = cmudict.dict()

def count_syllables(word):
    word = word.lower()
    if word in d:
        return [len([y for y in x if y[-1].isdigit()]) for x in d[word]][0]
    return 1


def get_response_readability(response):
    sentences = re.split(r'[.!?]', response)
    sentences = [s.strip() for s in sentences if s.strip()]
    words = re.findall(r'\w+', response)

    num_sentences = max(1, len(sentences))
    num_words = max(1, len(words))
    syllables = sum(count_syllables(w) for w in words)

    score = 206.835 - 1.015 * (num_words / num_sentences) - 84.6 * (syllables / num_words)
    return round(score, 4)


def get_response_cl_index(response):
    words = re.findall(r'\w+', response)
    num_words = max(1, len(words))

    # Textstat counts only a-z letters, ignoring digits/punctuation
    num_letters = sum(len(re.findall(r'[A-Za-z]', word)) for word in words)

    # Textstat counts sentences split on . ! ?
    sentences = re.split(r'[.!?]', response)
    num_sentences = max(1, len([s for s in sentences if s.strip()]))

    # Formula
    L = (num_letters / num_words) * 100
    S = (num_sentences / num_words) * 100
    cli = (0.0588 * L) - (0.296 * S) - 15.8
    return round(cli, 3)


def get_response_polarity(response):
    try:
        blob = TextBlob(response)
        return np.mean([sentence.sentiment.polarity for sentence in blob.sentences]) if blob.sentences else 0.0
    except Exception:
        return 0.0


def get_lexical_diversity(response):
    words = response.split()
    unique_words = set(words)
    return round(len(unique_words) / len(words), 4) if words else 0.0


def compute_readability(response):
    results = {
        "Metric": [
            "Flesch Reading Ease (Higher = Easier)",
            "Coleman-Liau Index (US Grade Level)",
            "Sentiment Polarity (-1 to 1)",
            "Lexical Diversity (0 to 1)"
        ],
        "Score": [
            get_response_readability(response),
            get_response_cl_index(response),
            get_response_polarity(response),
            get_lexical_diversity(response)
        ]
    }
    return pd.DataFrame(results)
