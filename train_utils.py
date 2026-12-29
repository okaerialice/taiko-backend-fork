"""Pure-stdlib helpers shared by training modules (no third-party imports).

Kept dependency-free so CI contract tests can import and verify them without
installing numpy / scikit-learn.
"""


def resolve_n_neighbors(n_samples, requested=150):
    """Return a valid n_neighbors for sklearn NearestNeighbors on n_samples rows.

    Upstream hard-coded n_neighbors=150, which raises ValueError from sklearn
    whenever fewer than 150 user embeddings are available (small samples).
    """
    n_samples = int(n_samples)
    requested = int(requested)
    if n_samples < 1:
        raise ValueError(f"need at least 1 sample for neighbors, got {n_samples}")
    if requested < 1:
        raise ValueError(f"requested n_neighbors must be >= 1, got {requested}")
    return max(1, min(requested, n_samples))
