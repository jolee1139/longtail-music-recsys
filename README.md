# Long-Tail Music Recommender

A music recommender that reduces popularity bias and helps listeners discover lesser-known artists that match their taste.

## The problem

Recommender systems learn from past listening, and past listening is dominated by a small set of popular artists. Models trained on it recommend those artists even more, which earns them more listens and more training data. This feedback loop keeps lesser-known artists out of view, even when a listener would like them.

This project measures that popularity bias and tests ways to reduce it. It also measures the trade-off between **relevance** (recommending what a user will like) and **discovery** (recommending artists they wouldn't otherwise find).

## Approach

| Step | What                                                                             | Status  |
| ---- | -------------------------------------------------------------------------------- | ------- |
| 1    | Data: load, clean, and explore Last.fm 360K                                      | Done    |
| 2    | Collaborative filtering baseline (ALS / BPR on implicit feedback)                | Next    |
| 3    | Show popularity bias in the baseline's recommendations                           | Planned |
| 4    | Reduce bias with re-ranking and inverse propensity scoring (IPS)                 | Planned |
| 5    | Evaluate accuracy (NDCG@k, Recall@k) vs. discovery (novelty, long-tail coverage) | Planned |
| 6    | App with a "discovery slider" to trade relevance for discovery                   | Planned |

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

## Repository structure

```
longtail-music-recsys/
├── data/               # raw and processed data (gitignored)
├── notebooks/
│   └── 01_eda.ipynb    # loading, cleaning, long-tail analysis
├── reports/figures/    # saved plots
├── scripts/
│   └── download_data.py
├── src/recsys/         # reusable code: data, models, metrics, re-ranking
├── app/                # discovery-slider app (planned)
└── tests/
```

## Getting started

```bash
git clone https://github.com/jolee1139/longtail-music-recsys.git
cd longtail-music-recsys
pip install -r requirements.txt
python scripts/download_data.py
```

Then open `notebooks/01_eda.ipynb`.

## License

Code is released under the MIT License. The Last.fm 360K dataset is © its authors and licensed for non-commercial research only.
