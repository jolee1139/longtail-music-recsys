"""Re-ranking to trade relevance for discovery (steps 4 to 6).

Every function works on a batch of users at once, so the same code serves the
evaluation notebooks (20,000 users) and the Streamlit app (one user at a time).

Artist groups are coded as numbers: 0 = head, 1 = mid, 2 = tail.
"""
import numpy as np

HEAD, MID, TAIL = 0, 1, 2
GROUP_NAMES = np.array(["head", "mid", "tail"])


def top_n_sorted(S, n):
    """Column indices and values of the n highest entries in each row, best first."""
    idx = np.argpartition(-S, n, axis=1)[:, :n]
    vals = np.take_along_axis(S, idx, axis=1)
    order = np.argsort(-vals, axis=1)
    return np.take_along_axis(idx, order, axis=1), np.take_along_axis(vals, order, axis=1)


def build_pool(U, V, X_train, user_ids, g_id, n_cand=100, n_tail=20, batch=1000):
    """Candidate pool per user: ALS top-n_cand plus the n_tail best tail artists.

    Returns (pool_items, pool_scores), each of shape (len(user_ids), n_cand + n_tail),
    in ALS order inside each block. Artists the user already plays are never included.
    """
    user_ids = np.asarray(user_ids)
    n = len(user_ids)
    non_tail = np.where(g_id != TAIL)[0]
    pool_items = np.zeros((n, n_cand + n_tail), dtype=np.int64)
    pool_scores = np.zeros((n, n_cand + n_tail), dtype=np.float32)

    for start in range(0, n, batch):
        uids = user_ids[start:start + batch]
        b = len(uids)

        S = U[uids] @ V.T                           # (b, n_items) ALS scores
        rows, cols = X_train[uids].nonzero()
        S[rows, cols] = -np.inf                     # skip artists they already play

        top, top_s = top_n_sorted(S, n_cand)        # ALS top-n_cand
        np.put_along_axis(S, top, -np.inf, axis=1)  # no artist twice
        S[:, non_tail] = -np.inf                    # only tail artists are left
        tl, tl_s = top_n_sorted(S, n_tail)          # best n_tail tail artists

        pool_items[start:start + b] = np.hstack([top, tl])
        pool_scores[start:start + b] = np.hstack([top_s, tl_s])

    return pool_items, pool_scores


def scale_relevance(pool_scores):
    """Rescale each user's pool scores to 0-1 (best candidate = 1, worst = 0)."""
    lo = pool_scores.min(axis=1, keepdims=True)
    hi = pool_scores.max(axis=1, keepdims=True)
    return (pool_scores - lo) / (hi - lo + 1e-12)


def scale_popularity(listeners):
    """log(1 + listeners), rescaled to 0-1 across the whole catalog."""
    logpop = np.log1p(listeners)
    return (logpop - logpop.min()) / (logpop.max() - logpop.min())


def user_mix(X_rows, g_id):
    """Each user's head/mid/tail share of the artists they play, shape (n_users, 3)."""
    onehot = np.eye(3, dtype=np.float32)[g_id]
    counts = np.asarray((X_rows > 0).astype(np.float32) @ onehot)
    return counts / counts.sum(axis=1, keepdims=True)


def kl(p, q):
    """KL divergence sum(p * log(p / q)) along the last axis; terms with p = 0 count as 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(p > 0, p * np.log(p / q), 0.0)
    return t.sum(axis=-1)


def global_rerank(pool_items, rel, pop, lam, k=10):
    """Score = (1 - lam) * relevance + lam * (1 - popularity); return the top-k artists."""
    final = (1 - lam) * rel + lam * (1 - pop[pool_items])
    order = np.argsort(-final, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(pool_items, order, axis=1)


def calibrated_rerank(pool_items, rel, g_id, p_target, lam, k=10, alpha=0.01):
    """Steck (2018) calibrated re-ranking.

    Fills k slots greedily. Each slot takes the candidate with the best
    (1 - lam) * relevance - lam * KL(user's mix || list's mix if it were added).
    alpha blends a little of the user's mix into the list's mix so KL stays finite.
    Returns the chosen artists, shape (n_users, k).
    """
    n = len(pool_items)
    pool_g = g_id[pool_items]                    # group of every candidate
    rows = np.arange(n)
    taken = np.zeros(pool_items.shape, dtype=bool)
    counts = np.zeros((n, 3))                    # head/mid/tail picked so far
    chosen = np.zeros((n, k), dtype=np.int64)    # pool positions picked

    for slot in range(k):
        kl_by_g = np.empty((n, 3))
        for g in range(3):                       # "what if the next pick is group g?"
            q = counts.copy()
            q[:, g] += 1
            q /= slot + 1
            q = (1 - alpha) * q + alpha * p_target
            kl_by_g[:, g] = kl(p_target, q)
        score = (1 - lam) * rel - lam * np.take_along_axis(kl_by_g, pool_g, axis=1)
        score[taken] = -np.inf
        pick = np.argmax(score, axis=1)
        chosen[:, slot] = pick
        taken[rows, pick] = True
        counts[rows, pool_g[rows, pick]] += 1

    return np.take_along_axis(pool_items, chosen, axis=1)