"""Discovery slider demo: pick a listener, move the slider, watch the picks change.

Run from the project root:  streamlit run app/streamlit_app.py
Needs data/processed/demo_bundle.npz and demo_artists.parquet
(make them with: python scripts/build_demo_data.py).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recsys.rerank import (  # noqa: E402
    GROUP_NAMES, calibrated_rerank, global_rerank, kl, scale_popularity, scale_relevance,
)

DATA = ROOT / "data" / "processed"
K = 10
LAM_MAX = {"Calibrated": 0.99, "Global": 0.70}

st.set_page_config(page_title="Long-tail music recommender", page_icon="🎧", layout="wide")


# ---------- Load the demo data once, then reuse it on every slider move ----------
@st.cache_data
def load_demo():
    b = dict(np.load(DATA / "demo_bundle.npz"))
    artists = pd.read_parquet(DATA / "demo_artists.parquet")
    return b, artists


b, artists = load_demo()
g_id = artists["group"].map({"head": 0, "mid": 1, "tail": 2}).to_numpy()
pop01 = scale_popularity(artists["listeners"].to_numpy())
names = artists["name"].to_numpy()
listeners = artists["listeners"].to_numpy()

# ---------- Sidebar: who, which method, how much discovery ----------
st.sidebar.header("Controls")
group = st.sidebar.selectbox("Listener type", ["mainstream", "diverse", "niche"], index=2)
in_group = np.where(b["user_group"] == group)[0]
labels = [f"Listener {j + 1}  (tail {b['p_target'][r, 2] * 100:.0f}%)"
          for j, r in enumerate(in_group)]
choice = st.sidebar.selectbox("Listener", range(len(in_group)), format_func=lambda j: labels[j])
r = in_group[choice]                     # row of this user in the demo bundle

method = st.sidebar.radio(
    "Re-ranking method", ["Calibrated", "Global"],
    help="Calibrated matches the listener's own head/mid/tail mix. "
         "Global pushes every listener toward obscure artists.",
)
discovery = st.sidebar.slider("Discovery", 0, 100, 0, step=5,
                              help="0 = plain ALS. 100 = strongest re-ranking.")
lam = discovery / 100 * LAM_MAX[method]
st.sidebar.caption(f"λ = {lam:.3f}")

# ---------- Recommend for this one user ----------
items = b["pool_items"][[r]]             # shape (1, 120): keep 2-D for the rerank functions
rel = scale_relevance(b["pool_scores"][[r]])
p_user = b["p_target"][[r]]

if method == "Calibrated":
    picks = calibrated_rerank(items, rel, g_id, p_user, lam, k=K)[0]
else:
    picks = global_rerank(items, rel, pop01, lam, k=K)[0]

als_top = items[0, :K]
pos = np.array([np.flatnonzero(items[0] == a)[0] for a in picks])   # pool position of each pick
hit = b["pool_hit"][r, pos]

# ---------- Header and summary numbers ----------
st.title("🎧 Discovery slider")
st.write(
    "An ALS model recommends 10 artists. Moving the slider re-ranks a pool of 120 "
    "candidates (ALS top-100 plus the 20 best tail artists) to trade some relevance "
    "for less-known artists. ✓ marks artists this listener really played in the held-out 20%."
)

mix_list = np.bincount(g_id[picks], minlength=3) / K
mix_alpha = 0.99 * mix_list + 0.01 * p_user[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Tail artists in list", f"{mix_list[2] * 100:.0f}%",
          f"listener's own: {p_user[0, 2] * 100:.0f}%", delta_color="off")
c2.metric("New vs plain ALS", f"{np.setdiff1d(picks, als_top).size} of {K}")
c3.metric("Held-out hits ✓", f"{hit.sum()}", f"ALS alone: {b['pool_hit'][r, :K].sum()}",
          delta_color="off")
c4.metric("Calibration gap (KL)", f"{kl(p_user[0], mix_alpha):.3f}", "0 = perfect match",
          delta_color="off")

# ---------- Recommendations and listening history side by side ----------
left, right = st.columns([3, 2])

with left:
    st.subheader("Recommendations")
    recs = pd.DataFrame({
        "#": np.arange(1, K + 1),
        "Artist": names[picks],
        "Group": GROUP_NAMES[g_id[picks]],
        "Listeners": listeners[picks],
        "ALS rank": np.where(pos < 100, pos + 1, -1),
        "New": np.where(np.isin(picks, als_top), "", "new"),
        "Played later": np.where(hit, "✓", ""),
    })
    recs["ALS rank"] = recs["ALS rank"].map(lambda x: "tail add-on" if x < 0 else str(x))
    st.dataframe(recs, hide_index=True)

with right:
    st.subheader("What this listener plays")
    h = b["hist_items"][r]
    h = h[h >= 0]
    hist = pd.DataFrame({
        "Artist": names[h],
        "Group": GROUP_NAMES[g_id[h]],
        "Plays": np.expm1(b["hist_plays"][r, : len(h)]).round().astype(int),
    })
    st.dataframe(hist, hide_index=True)

    st.subheader("Head / mid / tail mix")
    mix = pd.DataFrame(
        {"Listener": p_user[0] * 100, "Recommendations": mix_list * 100},
        index=["head", "mid", "tail"],
    )
    st.bar_chart(mix, stack=False, y_label="% of artists")

with st.expander("How it works"):
    st.markdown(
        "- **Calibrated** (Steck 2018) fills the list one slot at a time, scoring each "
        "candidate by `(1 − λ)·relevance − λ·KL(listener mix ‖ list mix)`. It gives niche "
        "listeners lots of tail artists and mainstream listeners few, which is what they "
        "actually play.\n"
        "- **Global** scores `(1 − λ)·relevance + λ·(1 − popularity)` for everyone, so it "
        "pushes the tail even on listeners who never play it. Past λ ≈ 0.65 relevance "
        "collapses.\n"
        "- On 20,000 test users, calibrated at λ = 0.99 found 3.54 correct tail picks per "
        "1,000 recommendations vs 1.28 for global (9.9 vs 1.9 for niche listeners)."
    )