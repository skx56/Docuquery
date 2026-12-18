import numpy as np


def late_pool(token_vectors, spans):
    """Pool contextual token states after encoding a complete document."""
    vectors = np.asarray(token_vectors)
    if vectors.ndim != 2 or any(not 0 <= a < b <= len(vectors) for a, b in spans):
        raise ValueError("Expected valid half-open token ranges")
    return np.array([vectors[a:b].mean(axis=0) for a, b in spans])
