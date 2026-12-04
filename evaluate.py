"""
evaluate.py
-----------
Offline evaluation of BookBot's recommender (leave-one-out hit rate).

For a random sample of readers, one book they rated 5 stars is hidden from
the training data. The recommender sees the reader's other 4- and 5-star
books and recommends 10 books. A "hit" means the hidden favorite is in
those 10. Hit rate @10 = share of readers with a hit. Every method is
compared on exactly the same readers and hidden books.
"""

import time

import numpy as np
import pandas as pd

from recommender import BookRecommender, download_data

N_USERS = 1000        # readers in the test sample
TOP_N = 10            # length of each recommendation list
SEED = 7


def main():
    data_dir = download_data()
    ratings = pd.read_csv(f"{data_dir}/ratings.csv")
    rng = np.random.default_rng(SEED)

    # pick readers with enough history, then hide one 5-star book each
    counts = ratings.groupby("user_id").size()
    candidates = counts[counts >= 20].index.values
    test_users = rng.choice(candidates, size=N_USERS, replace=False)
    fives = ratings[ratings["user_id"].isin(test_users) & (ratings["rating"] == 5)]
    held_out = fives.groupby("user_id").sample(n=1, random_state=SEED)
    train = ratings.drop(held_out.index)

    start = time.time()
    rec = BookRecommender(data_dir=data_dir).fit(ratings=train)
    print(f"Trained on {len(train):,} ratings in {time.time() - start:.1f}s; "
          f"testing {len(held_out):,} readers\n")

    methods = {
        "Popularity only": dict(mode="popular"),
        "Content-based only": dict(alpha=0.0, pop_weight=0.0),
        "Collaborative only": dict(alpha=1.0, pop_weight=0.0),
        "Hybrid (50/50)": dict(alpha=0.5, pop_weight=0.0),
        "Hybrid + popularity boost (0.1)": dict(alpha=0.5, pop_weight=0.1),
        "Tuned hybrid (BookBot default)": dict(alpha=0.3, pop_weight=0.3),
    }
    print(f"{'Random guessing (expected)':34s} hit rate @{TOP_N}: {TOP_N / rec.n_books:.1%}")
    user_train = train[train["user_id"].isin(held_out["user_id"])].groupby("user_id")
    results = {}
    for name, cfg in methods.items():
        hits = 0
        for _, row in held_out.iterrows():
            hist = user_train.get_group(row["user_id"])
            seen = (hist["book_id"] - 1).tolist()
            liked = (hist.loc[hist["rating"] >= 4, "book_id"] - 1).tolist()[-20:]
            if cfg.get("mode") == "popular":
                recs = rec.popular(n=TOP_N, exclude=seen)
            else:
                recs = rec.recommend(liked, n=TOP_N, exclude=seen, variety=False,
                                     alpha=cfg["alpha"], pop_weight=cfg["pop_weight"])
            hits += int((row["book_id"] - 1) in {r["index"] for r in recs})
        results[name] = hits / len(held_out)
        print(f"{name:34s} hit rate @{TOP_N}: {results[name]:.1%}")
    return results


if __name__ == "__main__":
    main()
