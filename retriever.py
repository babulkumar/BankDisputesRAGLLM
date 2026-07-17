"""
Lightweight retriever for the dispute-resolution policy knowledge base.

Uses TF-IDF + cosine similarity (scikit-learn) instead of a hosted embedding
model so the whole app runs fully offline / on localhost with no extra
downloads or API calls needed just to search the knowledge base.
"""
import os
import re
from dataclasses import dataclass
from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

POLICY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "policies")


@dataclass
class Chunk:
    source: str
    heading: str
    text: str


def _split_into_chunks(filepath: str) -> List[Chunk]:
    """Split a markdown policy file into chunks on '## ' headings."""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    source = os.path.basename(filepath)
    # Keep the top-level title as context for every chunk.
    title_match = re.match(r"^#\s+(.*)", content)
    title = title_match.group(1).strip() if title_match else source

    # Split on level-2 headings, keeping the heading text.
    parts = re.split(r"\n(?=## )", content)
    chunks = []
    for part in parts:
        part = part.strip()
        if not part or part.startswith("# "):
            # Skip the bare title-only fragment (first split segment before any ##).
            if part.startswith("# ") and "\n" in part:
                # There may be intro text right after the title before the first ##
                intro = part.split("\n", 1)[1].strip()
                if intro:
                    chunks.append(Chunk(source=source, heading=title, text=f"{title}\n{intro}"))
            continue
        heading_match = re.match(r"^##\s+(.*)", part)
        heading = heading_match.group(1).strip() if heading_match else title
        chunks.append(Chunk(source=source, heading=heading, text=f"{title} — {heading}\n{part}"))

    if not chunks:
        chunks = [Chunk(source=source, heading=title, text=content)]
    return chunks


class PolicyRetriever:
    def __init__(self, policy_dir: str = POLICY_DIR):
        self.policy_dir = policy_dir
        self.chunks: List[Chunk] = []
        self._vectorizer = None
        self._matrix = None
        self._build()

    def _build(self):
        files = sorted(
            os.path.join(self.policy_dir, f)
            for f in os.listdir(self.policy_dir)
            if f.lower().endswith(".md")
        )
        for f in files:
            self.chunks.extend(_split_into_chunks(f))

        texts = [c.text for c in self.chunks]
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform(texts)

    def search(self, query: str, top_k: int = 3):
        if not query.strip():
            return []
        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix).flatten()
        ranked_idx = scores.argsort()[::-1][:top_k]
        results = []
        for idx in ranked_idx:
            if scores[idx] <= 0:
                continue
            c = self.chunks[idx]
            results.append(
                {
                    "source": c.source,
                    "heading": c.heading,
                    "text": c.text,
                    "score": round(float(scores[idx]), 4),
                }
            )
        return results


if __name__ == "__main__":
    r = PolicyRetriever()
    for res in r.search("customer says they never made this purchase"):
        print(res["source"], res["heading"], res["score"])
