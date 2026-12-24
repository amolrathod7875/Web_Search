"""Optional local BGE cross-encoder. No vector database or embedding index."""
import math
import os
import threading
from functools import lru_cache

_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _load_model():
    from FlagEmbedding import FlagReranker
    device = os.getenv('WEB_RERANKER_DEVICE', 'cpu')
    model = os.getenv('WEB_RERANKER_MODEL', 'BAAI/bge-reranker-v2-m3')
    return FlagReranker(model, devices=[device], use_fp16=device.startswith('cuda'))


def validate_scores(scores, count):
    if isinstance(scores, (float, int)):
        scores = [scores]
    scores = [float(s) for s in scores]
    if len(scores) != count or any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError('Invalid reranker scores')
    return scores


def score_pairs(pairs):
    """Normalized relevance scores, not calibrated factual probabilities."""
    if not pairs:
        return []
    with _LOCK:
        result = _load_model().compute_score(
            [list(pair) for pair in pairs], normalize=True,
            batch_size=8, max_length=768,
        )
    return validate_scores(result, len(pairs))
