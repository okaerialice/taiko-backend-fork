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


def mod_sampling_clause(total_count, epoch, embedding_size=20, stride=30, column="score_id"):
    """SQL fragment + params for sampling scores during mod embedding training.

    Upstream uses a fixed `score_id % 30 == epoch` (1/30 subsample). For rare mod
    combinations (e.g. HD+HR+DT in taiko with ~250 total scores), 1/30 leaves only
    ~5 rows — below embedding_size — so mod training never runs. When the pool is
    smaller than stride * embedding_size we skip modulo subsampling and train on
    all scores of that mod. Returns (sql_fragment_with_leading_space_or_AND, params).
    """
    stride = int(stride)
    total_count = int(total_count)
    if stride <= 1 or total_count < stride * int(embedding_size):
        return "", []
    return f"AND {column} % {stride} == ?", [int(epoch)]
