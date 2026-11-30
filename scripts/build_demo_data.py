"""Build the small data file the Streamlit demo loads.

Picks a sample of evaluation users from each user group, builds their candidate
pools (ALS top-100 + 20 best tail artists), and saves only what the app needs.
The full matrices stay out of the app, so it starts in a second or two.

Run from the project root:  python scripts/build_demo_data.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recsys.rerank import build_pool, user_mix  # noqa: E402

DATA = ROOT / "data" / "processed"
N_PER_GROUP = 100   # demo users per user group
N_HISTORY = 10      # top artists shown as "what this user listens to"
SEED = 42

# ---------- Load what steps 1-2 saved ----------
X_train = sp.load_npz(DATA / "X_train.npz").tocsr()
X_test = sp.load_npz(DATA / "X_test.npz").tocsr()
eval_users = np.load(DATA / "eval_users.npy")
als = np.load(DATA / "als_baseline.npz")
U, V = als["user_factors"], als["item_factors"]
artists = pd.read_parquet(DATA / "artists_model.parquet")
users = pd.read_parquet(DATA / "users_model.parquet")

g_id = artists["group"].map({"head": 0, "mid": 1, "tail": 2}).to_numpy()
user_group_all = users["user_group"].to_numpy()

# ---------- Sample demo users, the same number from each group ----------
rng = np.random.default_rng(SEED)
groups = ["mainstream", "diverse", "niche"]
demo_users = np.concatenate([
    rng.choice(eval_users[user_group_all[eval_users] == g], N_PER_GROUP, replace=False)
    for g in groups
])
demo_group = user_group_all[demo_users].astype(str)   # plain strings, so np.load works without pickle

# ---------- Candidate pools and taste profiles ----------
pool_items, pool_scores = build_pool(U, V, X_train, demo_users, g_id)
p_target = user_mix(X_train[demo_users], g_id)

# Which pool artists did the user really play in the held-out 20%?
Xt = X_test[demo_users]
pool_hit = np.asarray(Xt[np.arange(len(demo_users))[:, None], pool_items].todense()) > 0

# ---------- Listening history: each user's top artists by plays ----------
hist_items = np.full((len(demo_users), N_HISTORY), -1, dtype=np.int64)
hist_plays = np.zeros((len(demo_users), N_HISTORY), dtype=np.float32)
Xd = X_train[demo_users]
for r in range(len(demo_users)):
    row = Xd.getrow(r)
    top = np.argsort(-row.data)[:N_HISTORY]
    hist_items[r, :len(top)] = row.indices[top]
    hist_plays[r, :len(top)] = row.data[top]

# ---------- Save ----------
np.savez_compressed(
    DATA / "demo_bundle.npz",
    user_ids=demo_users, user_group=demo_group,
    pool_items=pool_items, pool_scores=pool_scores, pool_hit=pool_hit,
    p_target=p_target, hist_items=hist_items, hist_plays=hist_plays,
)
name_col = "name" if "name" in artists.columns else "artist_name"
artists_small = pd.DataFrame({
    "name": artists[name_col].to_numpy(),
    "listeners": artists["listeners"].to_numpy(),
    "group": artists["group"].to_numpy(),
})
artists_small.to_parquet(DATA / "demo_artists.parquet", index=False)

# ---------- Report ----------
size_mb = (DATA / "demo_bundle.npz").stat().st_size / 1e6
print(f"demo users: {len(demo_users)} ({N_PER_GROUP} per group), pool {pool_items.shape}")
print(f"held-out hits inside the pool: {pool_hit.sum():,} "
      f"(users with at least one: {(pool_hit.sum(axis=1) > 0).sum()})")
print("mean taste mix head/mid/tail by group:")
for g in groups:
    print(f"  {g:<10}", np.round(p_target[demo_group == g].mean(axis=0) * 100, 1))
print(f"history plays example: {hist_plays[0, :5]}")
print(f"saved demo_bundle.npz ({size_mb:.1f} MB) and demo_artists.parquet ({len(artists_small):,} artists)")