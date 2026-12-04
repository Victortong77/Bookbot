"""
recommender.py
--------------
BookBot's recommendation engine: a hybrid book recommender built on the
goodbooks-10k dataset (10,000 popular books, ~6 million ratings from
Goodreads; Zajac, 2017).

It combines three classic techniques:
  1. Popularity (cold start): a weighted rating that balances a book's
     average score with how many people rated it.
  2. Content-based filtering: books are described by their most common
     reader tags (genres such as "fantasy" or "mystery"); books with
     similar tags are similar (TF-IDF + cosine similarity).
  3. Collaborative filtering: matrix factorization (truncated SVD) of the
     user-by-book rating matrix learns hidden "taste" factors, so books
     liked by the same kinds of readers end up close together.

The hybrid score blends (2) and (3), and every recommendation comes with a
plain-language explanation of why it was suggested.
"""

import os
import re
import urllib.request
from difflib import get_close_matches

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DATA_URL = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/"
DATA_FILES = ["books.csv", "ratings.csv", "book_tags.csv", "tags.csv"]

# Reader "shelf" tags that describe reading status, not content.
GENERIC_TAGS = {
    "to-read", "currently-reading", "favorites", "favourites", "owned",
    "books-i-own", "default", "my-books", "owned-books", "my-library",
    "library", "to-buy", "wish-list", "kindle", "ebook", "ebooks",
    "audiobook", "audiobooks", "audio", "i-own", "own", "re-read",
    "read", "books", "book-club", "bookclub", "favorite", "favorite-books",
    "all-time-favorites", "tbr", "abandoned", "did-not-finish", "dnf",
    "maybe", "on-hold", "e-book", "audible", "borrowed", "unfinished",
    "my-favorites", "physical-tbr", "to-read-fiction", "home-library",
    "shelfari-favorites", "ya", "series", "fiction", "novels", "novel",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def download_data(data_dir="data"):
    """Download the goodbooks-10k CSV files once and reuse them afterward."""
    os.makedirs(data_dir, exist_ok=True)
    for name in DATA_FILES:
        path = os.path.join(data_dir, name)
        if not os.path.exists(path):
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(DATA_URL + name, path)
    return data_dir


def clean_tag(tag):
    """Return a tag if it describes content, or None if it is a shelf label."""
    tag = tag.strip().lower()
    if tag in GENERIC_TAGS or len(tag) < 3 or re.search(r"\d", tag):
        return None
    if any(word in tag for word in ("read", "own", "kindle", "favo", "shelf", "wish", "buy",
                                    "library", "audio", "finish", "book-group", "club", "default")):
        return None
    return tag


class BookRecommender:
    """Hybrid content-based + collaborative-filtering book recommender."""

    def __init__(self, data_dir="data", n_factors=64, top_tags=20, random_state=42):
        self.data_dir = data_dir
        self.n_factors = n_factors
        self.top_tags = top_tags
        self.random_state = random_state

    # -------------------------------------------------------------------
    # Training
    # -------------------------------------------------------------------
    def fit(self, ratings=None):
        """Load the data and build all three models.

        `ratings` can be passed in to train on a subset (used by evaluate.py
        to hide test ratings); by default the full ratings file is used.
        """
        books = pd.read_csv(os.path.join(self.data_dir, "books.csv"))
        self.books = books[["book_id", "goodreads_book_id", "title", "authors",
                            "original_publication_year", "average_rating",
                            "ratings_count"]].copy()
        self.books["year"] = self.books["original_publication_year"].fillna(0).astype(int)
        self.books = self.books.sort_values("book_id").reset_index(drop=True)
        self.n_books = len(self.books)
        # book_id runs from 1 to 10,000, so row index = book_id - 1
        self.title_lookup = {t.lower(): i for i, t in enumerate(self.books["title"])}
        # short titles without the series note, e.g. "catching fire"
        self.short_lookup = {}
        for i, t in enumerate(self.books["title"]):
            short = re.sub(r"\s*\(.*?\)\s*$", "", t).lower()
            if short not in self.short_lookup or self.books.at[i, "ratings_count"] > \
                    self.books.at[self.short_lookup[short], "ratings_count"]:
                self.short_lookup[short] = i

        if ratings is None:
            ratings = pd.read_csv(os.path.join(self.data_dir, "ratings.csv"))
        self.ratings = ratings

        self._fit_popularity()
        self._fit_content()
        self._fit_collaborative()
        return self

    def _fit_popularity(self):
        """Weighted rating (IMDb-style): pulls books with few ratings toward the mean."""
        stats = self.ratings.groupby("book_id")["rating"].agg(["mean", "count"])
        stats = stats.reindex(self.books["book_id"]).fillna(0)
        C = self.ratings["rating"].mean()          # overall mean rating
        m = stats["count"].quantile(0.80)           # minimum votes to count fully
        v, R = stats["count"].values, stats["mean"].values
        self.popularity = (v / (v + m)) * R + (m / (v + m)) * C
        # the same score rescaled to 0..1, used as a small boost in recommend()
        p = self.popularity
        self.popularity_scaled = (p - p.min()) / (p.max() - p.min())

    def _fit_content(self):
        """Describe each book by its top reader tags and vectorize with TF-IDF."""
        tags = pd.read_csv(os.path.join(self.data_dir, "tags.csv"))
        book_tags = pd.read_csv(os.path.join(self.data_dir, "book_tags.csv"))
        tags["clean"] = tags["tag_name"].map(clean_tag)
        bt = book_tags.merge(tags[["tag_id", "clean"]], on="tag_id").dropna(subset=["clean"])
        bt = bt[bt["count"] > 0]
        bt = bt.sort_values(["goodreads_book_id", "count"], ascending=[True, False])
        bt = bt.groupby("goodreads_book_id").head(self.top_tags)
        tag_docs = bt.groupby("goodreads_book_id")["clean"].apply(lambda s: " ".join(t.replace("-", "_") for t in s))
        docs = self.books["goodreads_book_id"].map(tag_docs).fillna("")
        self.book_tag_lists = [d.replace("_", "-").split() for d in docs]

        self.tfidf = TfidfVectorizer(token_pattern=r"[^ ]+")
        self.content_matrix = normalize(self.tfidf.fit_transform(docs))   # rows have length 1
        self.known_tags = set(self.tfidf.get_feature_names_out())

    def _fit_collaborative(self):
        """Factorize the mean-centered user x book matrix with truncated SVD."""
        users = self.ratings["user_id"].values
        items = self.ratings["book_id"].values - 1
        user_means = self.ratings.groupby("user_id")["rating"].transform("mean").values
        values = self.ratings["rating"].values - user_means    # remove each user's bias
        n_users = users.max() + 1
        R = csr_matrix((values, (users, items)), shape=(n_users, self.n_books))
        svd = TruncatedSVD(n_components=self.n_factors, random_state=self.random_state)
        svd.fit(R)
        # each book becomes a vector of hidden "taste" factors
        self.item_factors = normalize(svd.components_.T)

    # -------------------------------------------------------------------
    # Looking up books
    # -------------------------------------------------------------------
    def find_book(self, text):
        """Match free text to a book index (exact, partial, then fuzzy match)."""
        q = text.strip().lower().strip("\"'")
        if not q:
            return None
        if q in self.title_lookup:
            return self.title_lookup[q]
        # partial match: prefer the most-rated book whose title contains the text
        hits = [i for t, i in self.title_lookup.items() if q in t]
        if hits:
            return max(hits, key=lambda i: self.books.at[i, "ratings_count"])
        # fuzzy match on short titles catches typos like "harrry poter"
        close = get_close_matches(q, list(self.short_lookup), n=1, cutoff=0.6)
        if close:
            return self.short_lookup[close[0]]
        # last try: fuzzy-match the typed words against the start of each title
        n_words = len(q.split())
        starts = {}
        for t, i in self.short_lookup.items():
            starts.setdefault(" ".join(t.split()[:n_words]), i)
        close = get_close_matches(q, list(starts), n=1, cutoff=0.75)
        return starts[close[0]] if close else None

    def short_title(self, idx):
        """Title without the series note: 'Catching Fire (The Hunger Games, #2)' -> 'catching fire'."""
        return re.sub(r"\s*\(.*?\)\s*$", "", self.books.at[idx, "title"]).lower()

    def series(self, idx):
        """Series name from a title like 'Catching Fire (The Hunger Games, #2)'."""
        m = re.search(r"\(([^()#]+?),?\s*#", self.books.at[idx, "title"])
        return m.group(1).strip().lower() if m else None

    def describe(self, idx):
        b = self.books.iloc[idx]
        author = b["authors"].split(",")[0]
        return f"{b['title']} by {author}"

    # -------------------------------------------------------------------
    # Recommending
    # -------------------------------------------------------------------
    def recommend(self, liked, n=5, alpha=0.3, exclude=None, variety=True, pop_weight=0.3):
        """Recommend n books for a list of liked book indexes.

        alpha = weight on collaborative filtering (0 = content only,
        1 = collaborative only). The defaults (alpha=0.3, pop_weight=0.3)
        scored best in evaluate.py. pop_weight adds a small boost for books many
        readers rated highly, which keeps obscure spin-offs from crowding out
        well-loved books. variety=True allows at most one book per
        series and skips series the user already liked, so results are not
        just sequels. Returns a list of dicts with an explanation.
        """
        if not liked:
            return self.popular(n=n)
        liked = list(dict.fromkeys(liked))
        content_sims = (self.content_matrix @ self.content_matrix[liked].T).toarray()  # books x liked
        collab_sims = self.item_factors @ self.item_factors[liked].T                     # books x liked
        hybrid = alpha * collab_sims.mean(axis=1) + (1 - alpha) * content_sims.mean(axis=1)
        hybrid = hybrid + pop_weight * self.popularity_scaled

        blocked = set(liked) | set(exclude or [])
        seen_series = {self.series(i) for i in liked} - {None} if variety else set()
        # with variety on, no single liked book may "own" more than its share
        per_anchor_cap = -(-n // len(liked)) if variety else n
        anchor_counts = {}
        # spin-offs (guides, companions) usually repeat the liked book's title
        liked_titles = [self.short_title(i) for i in liked if len(self.short_title(i)) >= 6]
        order = []
        for i in np.argsort(-hybrid):
            if i in blocked:
                continue
            if variety:
                s_name = self.series(i)
                if s_name in seen_series:
                    continue
                title_i = self.books.at[i, "title"].lower()
                if any(t in title_i for t in liked_titles):
                    continue
                anchor = liked[int(np.argmax(alpha * collab_sims[i] + (1 - alpha) * content_sims[i]))]
                if anchor_counts.get(anchor, 0) >= per_anchor_cap:
                    continue
                anchor_counts[anchor] = anchor_counts.get(anchor, 0) + 1
                if s_name:
                    seen_series.add(s_name)
            order.append(i)
            if len(order) == n:
                break
        results = []
        for i in order:
            # which liked book is this recommendation closest to?
            per_liked = alpha * collab_sims[i] + (1 - alpha) * content_sims[i]
            anchor = liked[int(np.argmax(per_liked))]
            shared = [t for t in self.book_tag_lists[i] if t in set(self.book_tag_lists[anchor])][:3]
            results.append({
                "index": int(i),
                "book": self.describe(i),
                "score": float(hybrid[i]),
                "because": self.books.at[anchor, "title"],
                "shared_tags": shared,
                "content_score": float(content_sims[i].mean()),
                "collab_score": float(collab_sims[i].mean()),
            })
        return results

    def popular(self, n=5, tag=None, exclude=None):
        """Top books by weighted rating, optionally within one tag/genre."""
        scores = self.popularity.copy()
        if tag:
            tag = tag.strip().lower().replace(" ", "-")
            # count a genre only if it is one of the book's 5 strongest tags
            mask = np.array([tag in tl[:5] for tl in self.book_tag_lists])
            if not mask.any():
                return []
            scores = np.where(mask, scores, -1)
        blocked = set(exclude or [])
        order, seen_series = [], set()
        for i in np.argsort(-scores):
            if i in blocked or scores[i] < 0:
                continue
            s_name = self.series(i)          # one book per series, for variety
            if s_name and s_name in seen_series:
                continue
            seen_series.add(s_name)
            order.append(i)
            if len(order) == n:
                break
        return [{"index": int(i), "book": self.describe(i), "score": float(scores[i]),
                 "because": None, "shared_tags": [], "content_score": 0.0, "collab_score": 0.0}
                for i in order]

    def explain(self, rec):
        """Turn a recommendation into a one-line, human-readable reason."""
        if not rec["because"]:
            return "highly rated by thousands of readers"
        reason = f"because you liked {rec['because']}"
        if rec["shared_tags"]:
            reason += f" (both: {', '.join(rec['shared_tags'])})"
        return reason
