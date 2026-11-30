# Long-Tail Music Recommender

A music recommender that reduces popularity bias and helps listeners discover lesser-known artists that match their taste.

## The problem

Recommender systems learn from past listening, and past listening is dominated by a small set of popular artists. Models trained on it recommend those artists even more, which earns them more listens and more training data. This feedback loop keeps lesser-known artists out of view, even when a listener would like them.

This project measures that popularity bias and tests ways to reduce it. It also measures the trade-off between **relevance** (recommending what a user will like) and **discovery** (recommending artists they wouldn't otherwise find).

## Approach

| Step | What                                                                             | Status |
| ---- | -------------------------------------------------------------------------------- | ------ |
| 1    | Data: load, clean, and explore Last.fm 360K                                      | Done   |
| 2    | Collaborative filtering baseline (ALS on implicit feedback)                      | Done   |
| 3    | Show popularity bias in the baseline's recommendations                           | Done   |
| 4    | Reduce bias with popularity-penalty re-ranking                                   | Done   |
| 5    | Evaluate accuracy (NDCG@k, Recall@k) vs. discovery (novelty, long-tail coverage) | Done   |
| 6    | App with a "discovery slider" to trade relevance for discovery                   | Done   |

## Data

[Last.fm 360K](https://zenodo.org/records/6090214) (Celma, 2010): each user's top-50 artists with play counts, for non-commercial research use.

After cleaning: **17.5M user–artist pairs, 359K users, 268K artists.**

Cleaning decisions:

- **Artist key:** MusicBrainz ID (MBID) when present, otherwise the lowercased, trimmed name. This merges spelling variants. For example, Tchaikovsky appears under about 15 spellings but has one MBID.
- **Kept artists with no MBID.** They make up only 1.3% of rows but 37% of artists, almost all in the long tail. Dropping them would have quietly removed a third of the catalog this project is about.
- **Removed placeholders and non-music:** "Various Artists" (in many languages), "unknown artist", soundtracks, and radio stations (12,214 rows, 0.07%).

**Limitation:** the dataset includes only each user's top 50 artists, so users' rarest listens are missing. The true long tail is likely even longer than shown here. The data is also from around 2008 Last.fm users, so "popular" means popular among that group (mostly Western, rock- and indie-leaning).

## Key finding: listening is extremely concentrated

![Cumulative share of listening by artist popularity](reports/figures/long_tail_cumulative.png)

Popularity is measured as the number of distinct listeners per artist.

| Share of all listening | Artists needed | Share of artists |
| ---------------------- | -------------- | ---------------- |
| 20%                    | 162            | 0.06%            |
| 50%                    | 1,212          | 0.45%            |
| 80%                    | 8,009          | 2.99%            |

- Half of all listening goes to just **1,212 artists (0.45%)**.
- 97% of artists share only 20% of listening.
- **44% of artists have a single listener.** The median artist has 2 listeners, while the mean is 65.5 and the top artist (Radiohead) has 77,348.

![Artist popularity by rank, log-log](reports/figures/long_tail_loglog.png)

A model trained on this data sees the top artists thousands of times and most artists once, so it is pushed toward the head. For evaluation, artists are split into three popularity groups:

| Group | Artists      | Definition              |
| ----- | ------------ | ----------------------- |
| Head  | top 162      | first 20% of listening  |
| Mid   | 163 – 8,009 | 20% to 80% of listening |
| Tail  | ~260K        | last 20% of listening   |

## Baseline: collaborative filtering

Each user's artists are split at random, 80% for training and 20% held out for testing (Last.fm 360K has no timestamps). Two models are compared on the same 20,000 test users, recommending 10 artists each and excluding artists the user already played:

- **Most popular:** recommends every user the most-listened artists they haven't heard.
- **ALS:** matrix factorization on implicit feedback (`implicit`, 64 factors), with confidence from log(1 + plays).

| Model        | NDCG@10         | Recall@10       | NDCG@10 mainstream users | NDCG@10 niche users | Tail share of recs | Catalog coverage     |
| ------------ | --------------- | --------------- | ------------------------ | ------------------- | ------------------ | -------------------- |
| Most popular | 0.039           | 0.035           | 0.070                    | 0.011               | 0%                 | 0.03% (24 artists)   |
| ALS          | **0.174** | **0.153** | 0.244                    | 0.097               | **0%**       | 1.8% (1,730 artists) |

ALS is about 4.5× more accurate than recommending what's popular, but it inherits the bias:

- **It never recommends a tail artist**, even though tail artists are 92% of the modeled catalog.
- The top 162 artists (0.17% of the catalog) fill 48% of all recommendation slots.
- Niche listeners get 2.5× lower NDCG than mainstream listeners.

Step 3 measures this bias in detail, and step 4 tries to reduce it without giving up too much accuracy.

## Popularity bias in ALS recommendations

To measure bias, the 200,000 ALS recommendation slots (20,000 test users × 10) are compared with what the same users actually listen to: their training artists (their taste) and their held-out artists (what a perfect recommender would surface).

![Share of head, mid and tail artists](reports/figures/step3_group_shares.png)

| Metric                                    | Users' held-out listens | ALS top-10    |
| ----------------------------------------- | ----------------------- | ------------- |
| Head share (top 162 artists)              | 20%                     | **48%** |
| Tail share                                | 19%                     | **0%**  |
| Distinct artists reached                  | 30,311                  | 1,730         |
| Share of slots taken by top 1% of artists | 47%                     | 96%           |
| Gini of artist exposure (0 = equal)       | 0.912                   | 0.994         |
| Median listeners per artist               | 2,546                   | 11,752        |

- ALS fills **2.4× more slots with head artists** than users' own listening contains, and it never recommends a tail artist.
- It reaches 17× fewer artists than the listens it is trying to predict. Real listening is already unequal (Gini 0.91), and ALS pushes it close to the maximum.
- A typical recommended artist has **4.6× more listeners** than a typical artist in users' profiles.

### Who is hurt most: the popularity gap by user group

For each user, the popularity gap compares the mean popularity of their recommendations with the mean popularity of the artists they already listen to (ΔGAP, Abdollahpouri et al., 2021).

![Popularity gap by user group](reports/figures/step3_calibration_gap.png)

| User group | Profile popularity | Rec popularity | Gap             | Median user's lift | NDCG@10 |
| ---------- | ------------------ | -------------- | --------------- | ------------------ | ------- |
| Mainstream | 11.6k              | 18.7k          | +61%            | 1.6×              | 0.244   |
| Diverse    | 7.7k               | 16.2k          | +109%           | 2.1×              | 0.177   |
| Niche      | 3.2k               | 12.3k          | **+280%** | 3.9×              | 0.097   |

ALS gives niche listeners somewhat less popular recommendations, but not nearly enough to match their taste. Their recommendations are 3.9× more mainstream for the median niche user, and head artists rise from 8% of their profile to 33% of their recommendations. The same users also get the lowest accuracy. **The model serves niche listeners worst on both accuracy and taste match**, which is what step 4 sets out to fix.

## Reducing popularity bias with re-ranking

ALS stays as the model. A second stage re-orders its output, so the same scores can serve anyone from "just the hits" to "show me something new" with one knob, λ.

### Method

1. **Candidates.** For each of the 20,000 test users, take ALS's top 100 artists.
2. **Tail candidates.** In ALS's top 100, only 0.01% of slots were tail artists. A long-tail artist has few listeners, so its learned vector stays small and scores low for everyone. Re-ordering the top 100 alone could never reach the tail. So each user also gets their **20 best-scoring tail artists**, still chosen by ALS for that user, which makes 120 candidates. The best tail artist scores 0.12 for the median user, versus 0.32 for ALS's 100th pick.
3. **Re-rank.** Every candidate gets the score

   `final = (1 − λ) · relevance + λ · (1 − popularity)`

   where relevance is the ALS score rescaled to 0–1 within the user's candidates, and popularity is log(listeners) rescaled to 0–1 over the catalog. The top 10 by `final` are recommended. At λ = 0 this reproduces ALS exactly (NDCG@10 0.1744).
4. **Sweep** λ from 0 to 1 (finer steps between 0.5 and 0.75) and measure accuracy and discovery with the same held-out split as the baseline.

![Relevance vs. discovery as λ grows, and accuracy by user group](reports/figures/step4_tradeoff.png)

| λ            | NDCG@10         | Head / mid / tail share | Artists reached | Median listeners | NDCG mainstream | NDCG niche      |
| ------------- | --------------- | ----------------------- | --------------- | ---------------- | --------------- | --------------- |
| 0 (plain ALS) | 0.174           | 48 / 52 / 0%            | 1,730           | 11,752           | 0.244           | 0.097           |
| 0.4           | **0.177** | 36 / 64 / 0%            | 2,157           | 8,687            | 0.243           | 0.102           |
| 0.6           | 0.166           | 19 / 73 / 8%            | 5,351           | 4,837            | 0.218           | **0.105** |
| 0.625         | 0.156           | 14 / 68 / **18%** | 5,949           | 3,523            | 0.197           | 0.104           |
| 0.7           | 0.071           | 0 / 30 / 70%            | 6,384           | 239              | 0.055           | 0.077           |
| 1.0           | 0.010           | 0 / 0 / 100%            | 3,368           | 224              | 0.003           | 0.022           |

For reference, users' real listening is 20 / 61 / 19% head / mid / tail.

### Findings

- **Some popularity bias is pure waste.** Accuracy *rises* until λ = 0.4 (NDCG 0.1744 → 0.1766), while head share falls from 48% to 36%. ALS recommends famous artists that users weren't going to play, so a moderate penalty is better than none.
- **λ = 0.625 matches real listening.** Its mix of 14 / 68 / 18% head / mid / tail is close to what users actually listen to (20 / 61 / 19%). It reaches 3.4× as many artists for an 11% drop in NDCG.
- **Niche listeners gain, mainstream listeners pay.** Up to λ ≈ 0.6, niche users' NDCG *improves* (0.097 → 0.105) because they were being pushed hits they didn't want. Mainstream users' NDCG falls (0.244 → 0.218 at λ = 0.6) because they do want the hits.
- **Past λ ≈ 0.65, accuracy collapses.** All 20 tail candidates have uniformly low relevance, so once the popularity penalty outweighs that gap they take over the list together. Coverage peaks at λ = 0.675 (6,527 artists) and then *falls*: a tail-only list reuses the same 3,711 tail artists.

### Calibrated re-ranking: discovery for the users who want it

One λ for everyone gives discovery to the wrong people. At λ = 0.6, mainstream listeners (3.6% tail in their profiles) get 12% tail recommendations, while niche listeners (44% tail) get only 5%.

Calibrated re-ranking (Steck, 2018) instead matches each user's own head/mid/tail mix, measured from their training artists. The 10 slots are filled one at a time, and each pick maximizes

`(1 − λ) · relevance − λ · KL(user's profile mix ‖ list's mix)`

where the KL divergence (smoothed with α = 0.01) is 0 when the list's mix matches the user's profile.

![Calibrated vs. global re-ranking: accuracy vs. calibration, and who gets the tail](reports/figures/step4_calibration.png)

|                                  | Plain ALS     | Global λ = 0.6 | Calibrated λ = 0.5 | Calibrated λ = 0.99 |
| -------------------------------- | ------------- | --------------- | ------------------- | -------------------- |
| NDCG@10                          | 0.174         | 0.166           | 0.163               | 0.146                |
| Miscalibration (KL, 0 = perfect) | 1.00          | 0.84            | 0.35                | **0.01**       |
| Tail share, all users            | 0%            | 8%              | 5%                  | 19%                  |
| Tail share, mainstream / niche   | 0 / 0%        | 12 / 5%         | 0 / 10%             | **8 / 42%**    |
| NDCG, mainstream / niche         | 0.244 / 0.097 | 0.218 / 0.105   | 0.231 / 0.089       | 0.211 / 0.076        |
| Artists reached                  | 1,730         | 5,351           | 2,485               | 3,235                |

Profiles for reference: mainstream users' listening is 3.6% tail, niche users' is 44.4%.

- **Discovery now goes to the right users.** At λ = 0.99, niche listeners get 42% tail (their profile: 44%), mainstream listeners 8%. Overall, lists are 19.5% tail, matching real listening (18.7%).
- **No cliff.** As λ goes from 0 to 0.99, tail share rises steadily from 0% to 19.5% and NDCG declines gently from 0.174 to 0.146. Every setting does something, which makes calibrated λ a better base for the app's slider than the global λ.
- **The cost lands on niche accuracy.** Niche NDCG falls to 0.076. Calibration asks ALS for more tail artists than it can predict well (for the median user, the best tail candidate scores 0.12 vs 0.93 for the top pick). Mainstream users keep more accuracy than under the global λ at a similar overall tail share (0.211 vs 0.197 at global λ = 0.625).
- **It reaches fewer artists** (3,235 vs 5,949 for global λ = 0.625), because it keeps hits in the lists of users whose taste includes hits.

### Limitations and next steps

- **Tail quality is now the bottleneck.** Calibration decides *who* gets tail artists, but ALS learns little about artists with few listeners. A model that knows the tail better (content features such as tags or audio, or popularity-debiased training such as IPS-weighted ALS) would raise the accuracy of those picks.
- **Offline accuracy favors popular artists.** Held-out listens come from each user's top-50 artists, which under-represent rare listens, so NDCG likely understates how good tail recommendations are. Only a live test (A/B or user study) can settle that.
- **Ten slots round the mix.** The smallest non-zero share is 10%, so mainstream users with a few tail artists in their profile get one tail slot (8% vs a 3.6% target).
- **For the app:** the slider can control calibrated λ, and beyond that shift each user's target mix toward the tail ("more adventurous than my usual taste").
- Results: `reports/step4_lambda_sweep.csv`, `reports/step4_calibrated_sweep.csv`. Notebook: `notebooks/04_debias.ipynb`.

## Step 5: Final evaluation: relevance vs discovery

Notebook: `notebooks/05_evaluation.ipynb`

Steps 2 to 4 measured accuracy, exposure and calibration. Step 5 puts all four recommenders side by side on the same 20,000 users. It also adds "beyond-accuracy" metrics that ask whether the extra discovery is  *useful* :

| Metric                     | Question                                                            | Definition                                                                                  |
| -------------------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| Novelty                    | How obscure are the picks?                                          | Mean self-information, −log2(listeners / users), in bits. +1 bit ≈ half as many listeners |
| Intra-list diversity (ILD) | Are the 10 picks different from each other?                         | Mean 1 − cosine similarity between the picks' ALS artist vectors                           |
| Serendipity                | Relevant*and*non-obvious?                                         | Share of picks that are held-out listens and not in the user's popularity top-10            |
| **Tail hits / 1k**   | Does the model find lesser-known artists people actually listen to? | Picks that are tail artists*and*held-out listens, per 1,000 recommendations               |

### Final comparison

|                          | Popularity  | ALS             | Global λ = 0.625 | Calibrated λ = 0.99 |
| ------------------------ | ----------- | --------------- | ----------------- | -------------------- |
| NDCG@10                  | 0.039       | **0.174** | 0.156             | 0.146                |
| Recall@10                | 0.035       | **0.153** | 0.131             | 0.134                |
| Head / mid / tail %      | 100 / 0 / 0 | 48 / 52 / 0     | 14 / 68 / 18      | 21 / 60 / 19         |
| Miscalibration (KL)      | 3.40        | 1.00            | 0.90              | **0.01**       |
| Artists reached          | 24          | 1,730           | **5,949**   | 3,235                |
| Gini (exposure)          | 1.000       | 0.994           | 0.979             | 0.990                |
| Novelty (bits)           | 2.90        | 4.99            | **7.02**    | 6.30                 |
| ILD                      | 0.345       | 0.392           | 0.346             | **0.423**      |
| Serendipity              | 0%          | **12.6%** | 11.6%             | 11.3%                |
| **Tail hits / 1k** | 0           | 0               | 1.28              | **3.54**       |

Compared with ALS, calibrated re-ranking gives up 16.5% NDCG. In exchange it reaches 87% more artists, raises novelty by 26% and diversity by 8%, and matches each user's head/mid/tail mix almost exactly. It is also the only model that finds a meaningful number of tail artists users really go on to play: 2.8 times as many as the global penalty, at almost the same tail share.

### Who gets the discovery

| User group (their own tail share) | Tail %: Global / Calibrated | Tail hits / 1k: Global / Calibrated | NDCG: ALS / Global / Calibrated |
| --------------------------------- | --------------------------- | ----------------------------------- | ------------------------------- |
| Mainstream (3.6%)                 | 25.6 /**8.0**         | 0.67 / 0.37                         | 0.244 / 0.197 /**0.211**  |
| Diverse (16.1%)                   | 17.6 /**15.8**        | 1.28 /**2.50**                | 0.177 / 0.159 / 0.147           |
| Niche (44.4%)                     | 11.2 /**42.0**        | 1.93 /**9.89**                | 0.097 / 0.104 / 0.076           |

The global popularity penalty gets it backwards. Mainstream listeners receive 7 times more tail than they listen to, and niche listeners a quarter of what they want. Calibration fixes this. Niche listeners get 5 times more correct tail picks than under the global penalty, and mainstream listeners keep more accuracy. Calibrated lists are also the most diverse in every group.

### Pareto view

![Relevance vs discovery: NDCG against novelty and against correct tail picks, as λ varies](reports/figures/step5_pareto.png)

Each line sweeps one re-ranker's λ from 0 (plain ALS) upward. The two panels tell different stories:

* **Novelty (left):** the global penalty pushes picks further into obscurity for the same NDCG. Small penalties (λ ≤ 0.45) even raise NDCG slightly (0.1767 vs 0.1744), so some popularity correction is a free lunch.
* **Tail hits (right):** once you ask for more than about 0.7 correct tail picks per 1,000, calibrated re-ranking dominates. At 3.5, it keeps NDCG at 0.146, where the global penalty would be near 0.11. Obscurity alone is easy, and **relevant** obscurity is what calibration buys.

Raw numbers: `reports/step5_final_comparison.csv`, `reports/step5_by_user_group.csv`, `reports/step5_pareto_sweep.csv`.

### Limitations

* **Serendipity vs the popularity list is a weak test here.** ALS already avoids the popularity top-10 for 93% of its picks, so serendipity mostly tracks the hit rate. Tail hits is the more informative discovery metric for this data.
* **Re-ranking can't fix the underlying model.** Gini barely moves (0.994 → 0.990) and niche NDCG drops 22% under calibration because ALS scores tail artists weakly. A popularity-debiased model (e.g. IPS-weighted ALS) is the natural next step.
* **Offline evaluation only.** Held-out listens reward picks that users already found on their own. They can't credit good recommendations that users never had a chance to hear, so true discovery value is likely understated.

**Takeaway:** calibrated re-ranking is the best basis for the app's discovery slider. It trades a modest, predictable amount of accuracy for discovery that goes to the listeners who want it and actually lands.

## Step 6: Discovery slider app

Code: `app/streamlit_app.py`, data prep `scripts/build_demo_data.py`, re-ranking `src/recsys/rerank.py`

A small Streamlit app lets you pick a listener, choose a re-ranker, and move a **Discovery** slider from 0 (plain ALS) to 100 (strongest re-ranking). The page updates live and shows:

- the 10 recommended artists with their head / mid / tail group, listener count and original ALS rank
- "new" for artists plain ALS would not have shown, and ✓ for artists the listener really played in the held-out 20%
- the listener's own top artists, and a chart comparing their head / mid / tail mix with the list's mix

![Discovery slider app](reports/figures/step6_app.png)

*Niche listener (64% tail) with calibrated re-ranking at full discovery. This listener plays post-metal and sludge (Intronaut, The Pax Cecilia, Knut). ALS already suggests mid-sized artists from the same scene (Isis, Mastodon, Neurosis). The calibrated re-ranker swaps in six small tail artists that fit the same taste (Amenra, \*Shels, Khoma, Minsk, Steve Von Till, Battle of Mice) and matches the listener's mix almost exactly (60% tail vs 64%, KL 0.003). The cost shows too: ALS's one held-out hit drops out of the list.*

**How it stays fast.** The app never loads the 358K × 95K matrices. `build_demo_data.py` runs once. It samples 100 evaluation users from each user group (mainstream, diverse, niche) and saves their 120-artist candidate pools, taste profiles, held-out hits and top artists in a 0.2 MB file. Re-ranking one user's pool takes about a millisecond, so every slider move re-ranks live with the same `calibrated_rerank` / `global_rerank` functions used in the evaluation.

**Two methods to compare.**

- **Calibrated** (recommended): λ goes from 0 to 0.99. Niche listeners get more tail, and mainstream listeners get almost none, which matches what they play.
- **Global popularity penalty**: λ goes from 0 to 0.70, which stops before the relevance cliff found in step 4. It pushes the tail on everyone, so switching a mainstream listener to Global shows step 5's "backwards" result live.

**Run it locally.** The Last.fm data can't be redistributed, so first build the processed data with the notebooks, then run:

```bash
python scripts/build_demo_data.py
streamlit run app/streamlit_app.py
```

## Repository structure

```
longtail-music-recsys/
├── app/
│   └── streamlit_app.py      # discovery-slider demo
├── data/                     # raw and processed data (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb          # loading, cleaning, long-tail analysis
│   ├── 02_baseline.ipynb     # train/test split, popularity and ALS baselines
│   ├── 03_bias.ipynb         # popularity bias in ALS recommendations
│   ├── 04_debias.ipynb       # global and calibrated re-ranking, lambda sweeps
│   └── 05_evaluation.ipynb   # final comparison, novelty, diversity, Pareto plot
├── reports/                  # result tables (CSV) and figures/
├── scripts/
│   ├── download_data.py
│   └── build_demo_data.py    # small data file for the app
├── src/recsys/
│   └── rerank.py             # candidate pool, global and calibrated re-rankers
└── tests/
```

## Getting started

```bash
git clone https://github.com/jolee1139/longtail-music-recsys.git
cd longtail-music-recsys
pip install -r requirements.txt
python scripts/download_data.py
```

Then run the notebooks in order, from `notebooks/01_eda.ipynb` to `notebooks/05_evaluation.ipynb`. To launch the app:

```bash
python scripts/build_demo_data.py
streamlit run app/streamlit_app.py
```

## License

Code is released under the MIT License. The Last.fm 360K dataset is © its authors and licensed for non-commercial research only.
