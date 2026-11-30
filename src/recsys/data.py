"""Load and clean Last.fm 360K, then build the user x artist matrix (step 1).

This is the cleaning code from notebooks/01_eda.ipynb, moved into functions so
the notebook (and any later script) can rebuild data/processed/ in a few lines.
"""
import csv
import os

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz

# ---------------------------------------------------------------- piece 1: load + clean

# MusicBrainz id of the "Various Artists" placeholder (compilations, not a real artist).
VA_MBID = "89ad4ac3-39f7-470e-963a-56509c546377"

# Lowercased names that are placeholders, not artists. Only used for rows with no MBID.
BLOCK_NAMES = [
    "various artists", "various composers", "soundtracks", "theme songs",
    "[unknown]", "unknown", "artista desconhecido", "artista sconosciuto",
    "vários", "aa.vv.", "verschiedene", "artisti vari", "artistes divers",
    "vari", "diverse artister", "blandat", "diverse kunstnere",
    "artistas varios", "オムニバス", "さまざまなアーティスト",
]
BLOCK_PATTERN = r"soundtrack|\bradio\b|\(cd series\)"


def load_raw(path):
    """Read the raw TSV (user, artist_mbid, artist_name, plays) with memory-light dtypes."""
    return pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["user", "artist_mbid", "artist_name", "plays"],
        quoting=csv.QUOTE_NONE,
        encoding="utf-8",
        dtype={"user": "category", "artist_mbid": "category",
               "artist_name": "category", "plays": "int32"},
    )


def clean(df):
    """Drop rows with no name, build one artist_id per artist, remove placeholder artists.

    Adds two columns:
      name_clean: lowercased, trimmed name
      artist_id:  the MBID when there is one, otherwise name_clean
    """
    df = df.dropna(subset=["artist_name"]).copy()
    df["name_clean"] = df["artist_name"].astype(str).str.lower().str.strip()
    df["artist_id"] = df["artist_mbid"].astype("object").fillna(df["name_clean"])

    no_id = df["artist_mbid"].isna()
    is_va = df["artist_id"] == VA_MBID
    bad_name = (df["name_clean"].isin(BLOCK_NAMES)
                | df["name_clean"].str.contains(BLOCK_PATTERN, regex=True))
    return df[~(is_va | (no_id & bad_name))]

# ---------------------------------------------------------------- piece 2: artist + user groups

# Rank cut-offs found in the EDA: the top 162 artists hold 20% of listens, the top 8,009 hold 80%.
HEAD_MAX_RANK = 162
MID_MAX_RANK = 8009


def artist_popularity(df, head_max_rank=HEAD_MAX_RANK, mid_max_rank=MID_MAX_RANK):
    """One row per artist: listeners, rank (1 = most listeners), group (head/mid/tail), name."""
    pop = df.groupby("artist_id")["user"].nunique().sort_values(ascending=False)
    names = df.drop_duplicates("artist_id").set_index("artist_id")["name_clean"]

    artist_pop = pop.rename("listeners").to_frame()
    artist_pop["rank"] = range(1, len(artist_pop) + 1)
    artist_pop["group"] = "tail"
    artist_pop.loc[artist_pop["rank"] <= mid_max_rank, "group"] = "mid"
    artist_pop.loc[artist_pop["rank"] <= head_max_rank, "group"] = "head"
    artist_pop["name"] = names[artist_pop.index].values
    return artist_pop


def user_profiles(df, artist_pop, lo_q=0.2, hi_q=0.8):
    """One row per user: how mainstream their listening is, and their user_group.

    user_group is "mainstream" for the bottom 20% of tail_share, "niche" for the
    top 20%, and "diverse" for everyone in between.
    """
    group = df["artist_id"].map(artist_pop["group"])
    tmp = pd.DataFrame({
        "user": df["user"],
        "artist_id": df["artist_id"],
        "is_head": group == "head",
        "is_tail": group == "tail",
        "artist_listeners": df["artist_id"].map(artist_pop["listeners"]).astype("int32"),
    })
    users = tmp.groupby("user", observed=True).agg(
        n_artists=("artist_id", "size"),
        head_share=("is_head", "mean"),
        tail_share=("is_tail", "mean"),
        median_pop=("artist_listeners", "median"),
    )

    lo, hi = users["tail_share"].quantile([lo_q, hi_q])
    users["user_group"] = "diverse"
    users.loc[users["tail_share"] <= lo, "user_group"] = "mainstream"
    users.loc[users["tail_share"] >= hi, "user_group"] = "niche"
    return users

# ---------------------------------------------------------------- piece 3: interactions + matrix

MIN_LISTENERS = 5   # an artist needs at least this many users to stay
MIN_ARTISTS = 10    # a user needs at least this many artists to stay


def aggregate_plays(df):
    """One row per (user, artist_id), summing plays; rows with 0 plays are dropped."""
    inter = df.groupby(["user", "artist_id"], observed=True, as_index=False)["plays"].sum()
    inter["artist_id"] = inter["artist_id"].astype("category")
    return inter[inter["plays"] > 0]


def k_core(inter, min_listeners=MIN_LISTENERS, min_artists=MIN_ARTISTS, max_rounds=10, verbose=True):
    """Repeatedly drop sparse artists and users until every one passes both thresholds."""
    for i in range(max_rounds):
        a_cnt = inter.groupby("artist_id", observed=True)["user"].transform("size")
        u_cnt = inter.groupby("user", observed=True)["artist_id"].transform("size")
        keep = (a_cnt >= min_listeners) & (u_cnt >= min_artists)
        if verbose:
            print(f"round {i+1}: dropping {(~keep).sum():,} rows")
        if keep.all():
            break
        inter = inter[keep]

    inter = inter.copy()
    inter["user"] = inter["user"].cat.remove_unused_categories()
    inter["artist_id"] = inter["artist_id"].cat.remove_unused_categories()
    return inter


def to_matrix(inter):
    """Sparse users x artists matrix of log1p(plays). Row/column order = category order."""
    u_idx = inter["user"].cat.codes.values
    a_idx = inter["artist_id"].cat.codes.values
    weights = np.log1p(inter["plays"].values).astype("float32")
    shape = (len(inter["user"].cat.categories), len(inter["artist_id"].cat.categories))
    return csr_matrix((weights, (u_idx, a_idx)), shape=shape)


def save_processed(out_dir, inter, artist_pop, users, X):
    """Write the four step 1 outputs that 02_baseline.ipynb reads."""
    os.makedirs(out_dir, exist_ok=True)
    inter.to_parquet(os.path.join(out_dir, "interactions.parquet"), index=False)
    artist_pop.to_parquet(os.path.join(out_dir, "artists.parquet"))
    users.to_parquet(os.path.join(out_dir, "users.parquet"))
    save_npz(os.path.join(out_dir, "X_user_artist.npz"), X)