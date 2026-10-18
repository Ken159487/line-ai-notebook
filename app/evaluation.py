from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    recall_at_k: float
    precision_at_k: float
    ndcg_at_k: float


def retrieval_metrics(
    expected_ids: set[int],
    ranked_ids: list[int],
    *,
    k: int = 5,
) -> RetrievalMetrics:
    """Compute stable search metrics used by regression and shadow evaluations."""
    if k <= 0:
        raise ValueError("k must be positive")
    top = ranked_ids[:k]
    relevant = sum(1 for note_id in top if note_id in expected_ids)
    recall = relevant / len(expected_ids) if expected_ids else 1.0
    precision = relevant / len(top) if top else (1.0 if not expected_ids else 0.0)
    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, note_id in enumerate(top, start=1)
        if note_id in expected_ids
    )
    ideal_count = min(len(expected_ids), k)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    ndcg = dcg / ideal if ideal else 1.0
    return RetrievalMetrics(recall, precision, ndcg)
