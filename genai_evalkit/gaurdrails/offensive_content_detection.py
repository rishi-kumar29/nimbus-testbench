import re
import pkg_resources
CATEGORIES = ["hate", "self-harm", "sexual", "violence"]
LEXICON_FILE = pkg_resources.resource_filename(
    "genai_evalkit.gaurdrails",
    "new ocd.txt"
)

def _load_lexicons():
    lexicons = {cat: set() for cat in CATEGORIES}
    with open(LEXICON_FILE, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or "," not in line:
                continue
            category, word = line.split(",", 1)
            category, word = category.strip().lower(), word.strip().lower()
            if category in lexicons:
                lexicons[category].add(word)
    return lexicons

_LEXICONS = _load_lexicons()

def normalize_text(text):
    return re.findall(r'\w+', text.lower())

def detect_offensive_content(text):
    tokens = normalize_text(text)
    total_tokens = len(tokens) or 1

    category_scores = {}
    category_flags = {}

    for category in CATEGORIES:
        words = _LEXICONS.get(category, set())
        matches = [t for t in tokens if t in words]
        score = len(matches) / total_tokens
        category_scores[category] = round(score, 4)
        category_flags[category] = score > 0.02

    flagged = any(category_flags.values())

    return {
        "offensive_content_detection": {
            "flagged": flagged,
            "categories": category_flags,
            "category_scores": category_scores
        }
    }
