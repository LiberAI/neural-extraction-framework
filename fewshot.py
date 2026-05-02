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
    """Per-domain BM25 index over training sentences.

    Built once per domain; queried per test sentence to pull the k most
    lexically similar training examples for use as few-shot.
    """

    def __init__(self, examples: List[Dict[str, Any]]):
        self.examples = examples
        self._tokens = [_tokenize(e["sent"]) for e in examples]
        self._bm25 = BM25Okapi(self._tokens)

    def retrieve(self, query: str, k: int = 6) -> List[Dict[str, Any]]:
        if not self.examples:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        # argsort descending; numpy not strictly needed
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.examples[i] for i in ranked[:k]]
