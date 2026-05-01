"""Few-shot example loader / sampler from Text2KGBench train splits."""

import json
import random
from pathlib import Path
from typing import Any, Dict, List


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
