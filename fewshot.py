"""Few-shot example loaders.

Two strategies:
  - sample_examples: deterministic random subset (legacy default).
  - BM25Retriever: per-sentence BM25 retrieval over the training set.
    Use this when test sentences vary in topic/predicates within a domain.
"""

import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List

from rank_bm25 import BM25Okapi


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def load_training_examples(train_file: Path) -> List[Dict[str, Any]]:
    with open(train_file) as f:
        return [json.loads(line) for line in f if line.strip()]


def sample_examples(
    examples: List[Dict[str, Any]],
    k: int = 6,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministic random sample of k examples (or all, if fewer exist)."""
    rng = random.Random(seed)
    return rng.sample(examples, min(k, len(examples)))


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class BM25Retriever:
    """Per-domain BM25 index over training sentences, optionally with MMR.

    Built once per domain; queried per test sentence to pull the k most
    lexically similar training examples for use as few-shot.

    `mmr_lambda` blends relevance vs diversity (Maximal Marginal Relevance):
      1.0 = pure BM25 ranking (default; no diversity)
      0.0 = pure diversity (ignores query relevance)
      0.5 = balanced
    """

    def __init__(self, examples: List[Dict[str, Any]], mmr_lambda: float = 1.0):
        self.examples = examples
        self._tokens = [_tokenize(e["sent"]) for e in examples]
        self._token_sets = [set(t) for t in self._tokens]
        self._bm25 = BM25Okapi(self._tokens)
        self.mmr_lambda = mmr_lambda

    def retrieve(self, query: str, k: int = 6) -> List[Dict[str, Any]]:
        if not self.examples:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        if self.mmr_lambda >= 1.0:
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            return [self.examples[i] for i in ranked[:k]]

        # MMR: normalize BM25 to [0,1] so it lives in the same range as Jaccard.
        max_rel = max(scores) or 1.0
        rel_norm = [s / max_rel for s in scores]

        selected: List[int] = []
        for _ in range(min(k, len(self.examples))):
            best_i = -1
            best_mmr = -float("inf")
            for i in range(len(self.examples)):
                if i in selected:
                    continue
                rel = rel_norm[i]
                div = max((self._jaccard(i, j) for j in selected), default=0.0)
                mmr = self.mmr_lambda * rel - (1.0 - self.mmr_lambda) * div
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_i = i
            selected.append(best_i)
        return [self.examples[i] for i in selected]

    def _jaccard(self, i: int, j: int) -> float:
        a, b = self._token_sets[i], self._token_sets[j]
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)
