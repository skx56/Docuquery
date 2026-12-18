import numpy as np


def page_score(query_tokens, page_patches):
    """Late interaction on supplied normalized token and image patch vectors."""
    similarities = np.asarray(query_tokens) @ np.asarray(page_patches).T
    return float(similarities.max(axis=1).sum())
