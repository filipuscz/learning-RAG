"""Step 5 (retrieve): semantic search, keyword search, or a hybrid of both.

- Semantic: vector similarity (cosine). Understands synonyms, but is weak for
  abbreviations, codes, numbers and names, such as "NIK".
- Keyword: BM25, matching exact words. Strong for abbreviations and names, but
  does not understand synonyms ("password" does not match "kata sandi").
- Hybrid: both rankings are merged with Reciprocal Rank Fusion (RRF).
"""

import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

# Indonesian words too common to search for: question words and conjunctions.
STOPWORDS = {
    "apa", "apakah", "berapa", "bagaimana", "kapan", "siapa", "mana", "dimana",
    "ada", "yang", "di", "ke", "dari", "dan", "atau", "untuk", "dengan", "pada",
    "dalam", "oleh", "ini", "itu", "adalah", "saya", "anda", "harus", "bisa",
}
RRF_K = 60  # standard RRF constant; the larger it is, the smaller the gap between ranks
SEARCH_MODES = ("semantic", "keyword", "hybrid")


def tokenize(text: str) -> list[str]:
    """Lowercase words without stopwords. There is no stemming, so "cuti" and
    "cutinya" are different words."""
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


class KeywordIndex:
    """BM25: words that are rare in other chunks weigh more, and short chunks that
    contain the word rank above long ones."""

    def __init__(self, chunks: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.term_counts = {c.id: Counter(tokenize(c.page_content)) for c in chunks}
        self.lengths = {id_: sum(c.values()) for id_, c in self.term_counts.items()}
        self.avg_length = sum(self.lengths.values()) / max(len(self.lengths), 1)
        doc_freq = Counter(w for c in self.term_counts.values() for w in c)
        n = len(self.term_counts)
        self.idf = {w: math.log(1 + (n - df + 0.5) / (df + 0.5)) for w, df in doc_freq.items()}

    def score(self, query: str) -> dict[str, tuple[float, list[str]]]:
        """Score of each chunk and the query words it matches. No match means 0."""
        terms = set(tokenize(query))
        result = {}
        for id_, counts in self.term_counts.items():
            matched = sorted(w for w in terms if w in counts)
            value = 0.0
            for w in matched:
                tf = counts[w]
                value += self.idf[w] * tf * (self.k1 + 1) / (
                    tf + self.k1 * (1 - self.b + self.b * self.lengths[id_] / self.avg_length)
                )
            result[id_] = (value, matched)
        return result


@dataclass
class ScoredChunk:
    """Scores of one chunk for one query, for the terminal and the run log."""

    doc: Document
    semantic: float
    semantic_rank: int
    keyword: float = 0.0
    keyword_rank: int | None = None  # None = no matching word
    matched_terms: list[str] = field(default_factory=list)
    final: float = 0.0  # value used for sorting, depending on the mode


def search(
    store: InMemoryVectorStore,
    keyword_index: KeywordIndex,
    query: str,
    query_vector: list[float],
    mode: str,
    k: int,
    keep: Callable[[Document], bool] | None,
) -> tuple[list[ScoredChunk], list[ScoredChunk]]:
    """Return (the K retrieved chunks, all chunks with their scores).

    Ranks are computed for every chunk. When picking the top K, chunks that fail
    `keep` are skipped, so they do not use up the K slots.
    """
    if mode not in SEARCH_MODES:
        raise SystemExit(f"SEARCH_MODE harus 'semantic', 'keyword', atau 'hybrid', bukan '{mode}'.")
    by_semantic = store.similarity_search_with_score_by_vector(query_vector, k=len(store.store))
    scored = {d.id: ScoredChunk(doc=d, semantic=s, semantic_rank=i) for i, (d, s) in enumerate(by_semantic, 1)}
    keyword_scores = keyword_index.score(query)
    by_keyword = sorted((id_ for id_, (v, _) in keyword_scores.items() if v > 0), key=lambda i: -keyword_scores[i][0])
    for rank, id_ in enumerate(by_keyword, 1):
        s = scored[id_]
        s.keyword, s.matched_terms = keyword_scores[id_]
        s.keyword_rank = rank

    for s in scored.values():
        if mode == "semantic":
            s.final = s.semantic
        elif mode == "keyword":
            s.final = s.keyword
        else:  # RRF: each ranking contributes 1 / (RRF_K + rank)
            s.final = 1 / (RRF_K + s.semantic_rank)
            if s.keyword_rank:
                s.final += 1 / (RRF_K + s.keyword_rank)

    ranking = sorted(scored.values(), key=lambda s: (-s.final, s.semantic_rank))
    eligible = [s for s in ranking if (keep is None or keep(s.doc)) and s.final > 0]
    return eligible[:k], ranking
