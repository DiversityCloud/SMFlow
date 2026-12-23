#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Universal data processing for Amazon/Yelp review data.

Outputs a single processed.pkl plus text prior files for Review-anchored
Discrete Schrödinger Bridge Flow Matching recommendation.

Expected review input formats:
  - Amazon 5-core JSONL/GZ: reviewerID, asin, overall, unixReviewTime, reviewText, summary
  - Yelp review JSONL/GZ: user_id, business_id, stars, date, text
Optional metadata:
  - Amazon meta JSONL/GZ: asin, title, categories, description, brand
  - Yelp business JSONL/GZ: business_id, name, categories, attributes, city, state

The script builds:
  - user/item id mappings
  - chronological leave-one-out train/val/test split
  - item text embeddings from training reviews + metadata
  - user-level review-prior candidate list q_rev top-M based on training history

Important leakage control:
  - item text embeddings use only training reviews plus item metadata.
  - user prior uses only each user's training interactions.
  - validation/test target reviews are not used in user prior.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import pickle
import html
import random
from datetime import datetime
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple, Any

import numpy as np


def open_maybe_gz(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return open(path, "r", encoding="utf-8", errors="ignore")


def parse_json_line(line: str) -> Dict[str, Any] | None:
    line = line.strip()
    if not line:
        return None
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        # Some Amazon metadata dumps use Python-literal dicts.
        try:
            import ast
            return ast.literal_eval(line)
        except Exception:
            return None


def iter_reviews(path: str) -> Iterable[Dict[str, Any]]:
    with open_maybe_gz(path) as f:
        for line in f:
            obj = parse_json_line(line)
            if obj is not None:
                yield obj


def normalize_text(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, list):
        parts = []
        for v in x:
            if isinstance(v, list):
                parts.extend(map(str, v))
            else:
                parts.append(str(v))
        x = " ".join(parts)
    return re.sub(r"\s+", " ", str(x)).strip()


def normalize_category(x: Any) -> str:
    """Normalize Amazon metadata category fields into a short breadcrumb."""
    if x is None:
        return ""
    if isinstance(x, list):
        # Amazon metadata often stores categories as [[A, B, C]].
        if x and isinstance(x[0], list):
            paths = [" > ".join(normalize_text(v) for v in path if normalize_text(v)) for path in x[:2]]
            return "; ".join(p for p in paths if p)
        return " > ".join(normalize_text(v) for v in x if normalize_text(v))
    return normalize_text(x)


def flatten_attributes(x: Any, max_items: int = 12) -> str:
    """Convert Yelp-style attributes into a compact, useful string."""
    if not isinstance(x, dict):
        return ""
    keep = []
    useful_keys = {
        "RestaurantsPriceRange2", "RestaurantsReservations", "RestaurantsDelivery",
        "RestaurantsTakeOut", "OutdoorSeating", "BikeParking", "BusinessParking",
        "WiFi", "Alcohol", "GoodForKids", "RestaurantsGoodForGroups",
        "Ambience", "NoiseLevel", "GoodForMeal", "WheelchairAccessible",
        "DogsAllowed", "HasTV", "Caters",
    }
    for k, v in x.items():
        if k not in useful_keys:
            continue
        if isinstance(v, str):
            vv = v.strip()
            if vv.lower() in {"false", "none", "no", "null", ""}:
                continue
            vv = vv.replace("u'", "'")
        elif isinstance(v, (bool, int, float)):
            if v is False:
                continue
            vv = str(v)
        elif isinstance(v, dict):
            vals = [kk for kk, vv0 in v.items() if str(vv0).lower() in {"true", "1", "yes"}]
            vv = ", ".join(vals[:4])
        else:
            vv = normalize_text(v)
        if vv:
            keep.append(f"{k}: {vv}")
        if len(keep) >= max_items:
            break
    return "; ".join(keep)


def load_meta(meta_path: str | None) -> Dict[str, Dict[str, str]]:
    """Load structured metadata for Amazon products or Yelp businesses.

    Amazon usually uses asin with title/brand/categories. Yelp uses business_id
    with name/categories/city/state/attributes. Missing fields are kept empty;
    they are not written as ``unknown`` in final text.
    """
    if not meta_path:
        return {}
    meta: Dict[str, Dict[str, str]] = {}
    for obj in iter_reviews(meta_path):
        item_id = (
            obj.get("asin") or obj.get("business_id") or obj.get("gmap_id")
            or obj.get("item_id") or obj.get("item")
        )
        if not item_id:
            continue
        title = normalize_text(obj.get("title") or obj.get("name"))
        brand = normalize_text(obj.get("brand") or obj.get("manufacturer"))
        cat = normalize_category(
            obj.get("categories") or obj.get("category") or obj.get("main_cat")
            or obj.get("business_category")
        )
        desc = normalize_text(obj.get("description") or obj.get("features"))
        city = normalize_text(obj.get("city"))
        state = normalize_text(obj.get("state"))
        location = ", ".join(x for x in [city, state] if x)
        attrs = flatten_attributes(obj.get("attributes"))
        address = normalize_text(obj.get("address"))
        meta[str(item_id)] = {
            "title": title,
            "brand": brand,
            "category": cat,
            "description": desc,
            "location": location,
            "address": address,
            "attributes": attrs,
        }
    return meta

def format_meta_text(meta: Dict[str, str]) -> str:
    """Backward-compatible metadata text used when --text_profile_mode raw."""
    parts = []
    for name, key in [
        ("Title", "title"), ("Category", "category"), ("Brand", "brand"),
        ("Location", "location"), ("Attributes", "attributes"), ("Description", "description"),
    ]:
        v = meta.get(key, "")
        if meta_has_value(v):
            parts.append(f"{name}: {v}.")
    return " ".join(parts)


def parse_timestamp(obj: Dict[str, Any]) -> int:
    """Parse Amazon unixReviewTime/timestamp or Yelp date into integer seconds."""
    for k in ("unixReviewTime", "timestamp", "time"):
        v = obj.get(k)
        if v not in (None, ""):
            try:
                return int(float(v))
            except Exception:
                pass
    date_val = obj.get("date") or obj.get("review_date")
    if date_val:
        text = str(date_val).strip()
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%m/%d/%Y"):
            try:
                return int(datetime.strptime(text[:19] if fmt.endswith('%S') else text[:10], fmt).timestamp())
            except Exception:
                continue
    return 0

def load_interactions(
    review_path: str,
    min_rating: float,
    max_review_chars: int,
) -> List[Tuple[str, str, float, int, str]]:
    """Load Amazon or Yelp reviews into (user,item,rating,timestamp,text)."""
    rows = []
    for obj in iter_reviews(review_path):
        user = (
            obj.get("reviewerID") or obj.get("user_id") or obj.get("user")
            or obj.get("user_id_str")
        )
        item = (
            obj.get("asin") or obj.get("business_id") or obj.get("gmap_id")
            or obj.get("item_id") or obj.get("item")
        )
        if user is None or item is None:
            continue
        try:
            rating = float(obj.get("overall", obj.get("stars", obj.get("rating", 1.0))))
        except Exception:
            rating = 1.0
        if rating < min_rating:
            continue
        ts = parse_timestamp(obj)
        review = (
            normalize_text(obj.get("summary")) + " "
            + normalize_text(obj.get("reviewText") or obj.get("text"))
        )
        review = clean_review_text(review).strip()[:max_review_chars]
        rows.append((str(user), str(item), rating, ts, review))
    return rows

def kcore_filter(
    rows: List[Tuple[str, str, float, int, str]],
    min_user_inter: int,
    min_item_inter: int,
) -> List[Tuple[str, str, float, int, str]]:
    if min_user_inter <= 1 and min_item_inter <= 1:
        return rows
    changed = True
    while changed:
        changed = False
        uc = Counter(r[0] for r in rows)
        ic = Counter(r[1] for r in rows)
        new_rows = [r for r in rows if uc[r[0]] >= min_user_inter and ic[r[1]] >= min_item_inter]
        if len(new_rows) != len(rows):
            changed = True
            rows = new_rows
    return rows


def deduplicate_sort(rows: List[Tuple[str, str, float, int, str]]):
    """Keep multiple interactions if timestamps differ; sort user histories."""
    by_user: Dict[str, List[Tuple[str, float, int, str]]] = defaultdict(list)
    for u, i, r, ts, review in rows:
        by_user[u].append((i, r, ts, review))
    for u in by_user:
        # Stable order by time; tie-broken by item id to be deterministic.
        by_user[u].sort(key=lambda x: (x[2], x[0]))
    return by_user


def build_mappings(by_user: Dict[str, List[Tuple[str, float, int, str]]]):
    users = sorted(by_user.keys())
    items = sorted({i for seq in by_user.values() for i, _, _, _ in seq})
    user2id = {u: idx + 1 for idx, u in enumerate(users)}
    item2id = {i: idx + 1 for idx, i in enumerate(items)}
    id2user = {idx: u for u, idx in user2id.items()}
    id2item = {idx: i for i, idx in item2id.items()}
    return user2id, item2id, id2user, id2item


def make_splits(by_user, user2id, item2id):
    train_seq: Dict[int, List[int]] = {}
    val_item: Dict[int, int] = {}
    test_item: Dict[int, int] = {}
    train_reviews_by_item: Dict[int, List[str]] = defaultdict(list)
    train_review_records_by_item: Dict[int, List[Tuple[str, float]]] = defaultdict(list)
    train_reviews_by_user: Dict[int, List[str]] = defaultdict(list)
    train_ratings_by_item: Dict[int, List[float]] = defaultdict(list)

    for u_raw, seq in by_user.items():
        if len(seq) < 3:
            continue
        uid = user2id[u_raw]
        ids = [item2id[i] for i, _, _, _ in seq]
        train = ids[:-2]
        val = ids[-2]
        test = ids[-1]
        train_seq[uid] = train
        val_item[uid] = val
        test_item[uid] = test
        for i_raw, rating, _, review in seq[:-2]:
            iid = item2id[i_raw]
            if review:
                train_reviews_by_item[iid].append(review)
                train_review_records_by_item[iid].append((review, rating))
                train_reviews_by_user[uid].append(review)
            train_ratings_by_item[iid].append(rating)
    return (
        train_seq, val_item, test_item,
        train_reviews_by_item, train_review_records_by_item,
        train_reviews_by_user, train_ratings_by_item,
    )


def stable_hash(text: str, seed: int = 2025) -> int:
    """Deterministic hash independent of Python hash randomization."""
    import hashlib
    h = hashlib.blake2b(f"{seed}:{text}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, byteorder="little", signed=False)


def simple_hash_embeddings(texts: List[str], dim: int = 256, seed: int = 2025) -> np.ndarray:
    """Lightweight lexical hashing over word unigrams.

    This is only a fallback encoder. It is deterministic and dependency-free,
    but it is mainly lexical rather than semantic.
    """
    out = np.zeros((len(texts), dim), dtype=np.float32)
    token_re = re.compile(r"[A-Za-z0-9_]+")
    for row, text in enumerate(texts):
        toks = token_re.findall(text.lower())
        if not toks:
            continue
        cnt = Counter(toks)
        for tok, c in cnt.items():
            hv = stable_hash(tok, seed)
            h = hv % dim
            sign = 1.0 if ((hv >> 8) & 1) == 0 else -1.0
            out[row, h] += sign * (1.0 + math.log(c))
    norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
    return out / norms


def semantic_hash_embeddings(texts: List[str], dim: int = 256, seed: int = 2025) -> np.ndarray:
    """Stronger hashing-based text encoder.

    It is still not a pretrained semantic model, but it is stronger than the
    simple hash because it uses word n-grams, character n-grams, IDF weighting,
    and signed hashing. It captures phrases, morphology, and surface-level
    semantic similarity more robustly in offline environments.
    """
    token_re = re.compile(r"[A-Za-z0-9_]+")

    def normalize_token(tok: str) -> str:
        # very light suffix stripping to reduce sparse variants; conservative by design
        if len(tok) > 5:
            for suf in ("ingly", "edly", "ing", "ers", "ies", "ied", "ed", "ly", "s"):
                if tok.endswith(suf) and len(tok) - len(suf) >= 4:
                    if suf in ("ies", "ied"):
                        return tok[:-len(suf)] + "y"
                    return tok[:-len(suf)]
        return tok

    def features(text: str):
        toks = [normalize_token(t) for t in token_re.findall(text.lower())]
        feats = []
        # word unigrams / bigrams / trigrams
        for n, w in ((1, 1.0), (2, 1.35), (3, 1.6)):
            if len(toks) >= n:
                for i in range(len(toks) - n + 1):
                    feats.append(("w" + str(n) + ":" + "_".join(toks[i:i+n]), w))
        # character n-grams help with product names, brands, spelling variants
        compact = " ".join(toks)
        compact = f" {compact} "
        for n, w in ((3, 0.18), (4, 0.15), (5, 0.12)):
            if len(compact) >= n:
                step = 1 if len(compact) < 600 else 2
                for i in range(0, len(compact) - n + 1, step):
                    gram = compact[i:i+n]
                    if gram.strip():
                        feats.append(("c" + str(n) + ":" + gram, w))
        return feats

    docs_feats = [features(t) for t in texts]
    df = Counter()
    for feats in docs_feats:
        df.update(set(f for f, _ in feats))
    n_docs = max(1, len(texts))

    out = np.zeros((len(texts), dim), dtype=np.float32)
    for row, feats in enumerate(docs_feats):
        if not feats:
            continue
        tf = Counter()
        weights = {}
        for f, w in feats:
            tf[f] += 1
            weights[f] = max(weights.get(f, 0.0), w)
        for f, c in tf.items():
            idf = math.log((n_docs + 1.0) / (df[f] + 1.0)) + 1.0
            idf = min(idf, 6.0)
            val = weights[f] * (1.0 + math.log(c)) * idf
            hv = stable_hash(f, seed)
            h = hv % dim
            sign = 1.0 if ((hv >> 8) & 1) == 0 else -1.0
            out[row, h] += sign * val
    norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
    return out / norms



def lsh_embeddings(texts: List[str], dim: int = 256, seed: int = 2025) -> np.ndarray:
    """Locality Sensitive Hashing text encoder for cosine similarity.

    This option builds a semantic-ish lexical vector first, then applies random
    hyperplane LSH (SimHash). The returned vector is a normalized signed binary
    code in {-1,+1}^dim, so dot product approximates 1 - 2 * HammingDistance/dim.

    Compared with plain hash:
      - uses word and character n-gram TF-IDF features;
      - compresses them with a latent SVD projection when sklearn is available;
      - applies random hyperplane LSH, which preserves angular/cosine neighbors.

    It is still weaker than a pretrained sentence-transformer, but often more
    robust than unigram hashing when no pretrained text encoder is available.
    """
    rng = np.random.default_rng(seed)
    try:
        from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
        from sklearn.decomposition import TruncatedSVD
        from scipy.sparse import hstack

        # 1) High-dimensional lexical features. HashingVectorizer is stateless,
        # which makes preprocessing stable across large Amazon subsets.
        word_vec = HashingVectorizer(
            n_features=2**18,
            alternate_sign=True,
            norm=None,
            analyzer="word",
            ngram_range=(1, 3),
            stop_words="english",
            lowercase=True,
        )
        char_vec = HashingVectorizer(
            n_features=2**18,
            alternate_sign=True,
            norm=None,
            analyzer="char_wb",
            ngram_range=(3, 5),
            lowercase=True,
        )
        X_word = word_vec.transform(texts)
        X_char = char_vec.transform(texts) * 0.25
        X = hstack([X_word, X_char], format="csr")
        X = TfidfTransformer(norm="l2", sublinear_tf=True).fit_transform(X)

        # 2) Latent projection before LSH. This gives the random hyperplanes a
        # smoother base space than raw sparse tokens.
        base_dim = min(max(dim * 2, 128), 512, max(2, min(X.shape) - 1))
        svd = TruncatedSVD(n_components=base_dim, random_state=seed)
        base = svd.fit_transform(X).astype(np.float32)
        base /= np.linalg.norm(base, axis=1, keepdims=True) + 1e-12

        # 3) Random hyperplane LSH / SimHash.
        planes = rng.normal(0.0, 1.0, size=(base.shape[1], dim)).astype(np.float32)
        proj = base @ planes
        codes = np.where(proj >= 0, 1.0, -1.0).astype(np.float32)
        codes /= np.sqrt(float(dim))
        return codes
    except Exception as e:
        print(f"[WARN] LSH encoder with sklearn unavailable/failed: {e}. Falling back to dependency-free LSH over semantic_hash features.")
        base = semantic_hash_embeddings(texts, dim=max(dim * 2, 128), seed=seed).astype(np.float32)
        planes = rng.normal(0.0, 1.0, size=(base.shape[1], dim)).astype(np.float32)
        proj = base @ planes
        codes = np.where(proj >= 0, 1.0, -1.0).astype(np.float32)
        codes /= np.sqrt(float(dim))
        return codes

GENERIC_REVIEW_WORDS = {
    "product", "item", "thing", "stuff", "one", "use", "used", "using", "buy", "bought",
    "purchase", "purchased", "order", "ordered", "amazon", "seller", "shipping", "arrived",
    "really", "very", "much", "just", "like", "love", "loved", "good", "great", "nice",
    "best", "works", "work", "well", "would", "could", "also", "get", "got", "make",
    "makes", "time", "day", "days", "week", "weeks", "month", "months", "price", "money",
    "recommend", "again", "perfect", "awesome", "excellent", "wonderful", "happy", "sure",
    "all", "some", "many", "more", "most", "every", "always", "never", "still",
    "come", "came", "back", "going", "go", "went", "people", "friends", "family",
    "area", "around", "local", "definitely", "have", "having", "has", "had",
    "can", "will", "don", "doesn", "didn", "ive", "i've", "im", "i'm",
}

STOPWORDS = GENERIC_REVIEW_WORDS | {
    "the", "a", "an", "and", "or", "but", "if", "to", "of", "in", "on", "for", "with",
    "without", "from", "by", "at", "as", "is", "are", "was", "were", "be", "been", "being",
    "it", "its", "this", "that", "these", "those", "i", "me", "my", "we", "our", "you",
    "your", "they", "their", "he", "she", "her", "his", "them", "so", "not", "no", "yes",
    "than", "then", "too", "about", "into", "out", "up", "down", "over", "under", "after",
    "before", "when", "while", "because", "since", "there", "here", "what", "which", "who",
}

POSITIVE_MARKERS = {
    "soft", "smooth", "gentle", "moisturizing", "hydrating", "clean", "fresh", "lightweight",
    "effective", "removes", "remove", "long-lasting", "lasting", "natural", "shine", "shiny",
    "bright", "clear", "covers", "coverage", "pigmented", "easy", "fragrance", "scent",
    "sensitive", "non-greasy", "absorbs", "affordable", "value", "durable", "healthy",
    "tasty", "flavorful", "authentic", "crispy", "spicy", "tender", "portion", "portions",
    "ambiance", "cozy", "quick", "fast", "helpful", "comfortable", "clean", "fresh",
    "friendly", "delicious", "quiet", "convenient", "professional", "knowledgeable",
}

NEGATIVE_MARKERS = {
    "dry", "drying", "greasy", "oily", "sticky", "irritates", "irritation", "breakout",
    "breakouts", "burn", "burns", "stings", "allergic", "smell", "odor", "residue", "heavy",
    "clumpy", "flakes", "smudges", "streaks", "weak", "cheap", "damaged", "broken", "fake",
    "painful", "harsh", "waste", "disappointed", "disappointing", "doesn", "didn", "bad",
    "slow", "rude", "overpriced", "bland", "cold", "salty", "dirty", "crowded", "wait",
    "expensive", "small", "burnt", "stale", "dry", "undercooked", "overcooked",
}

PRODUCT_TYPE_HINTS = [
    # Amazon Beauty / products
    "eye makeup remover", "makeup remover", "waterproof mascara", "mascara", "eyeliner", "concealer", "foundation",
    "makeup primer", "primer", "blush", "lipstick", "lip balm", "lip gloss", "nail polish", "top coat",
    "base coat", "conditioner", "shampoo", "hair treatment", "hair dryer", "curling iron", "flat iron",
    "hair color", "hair dye", "body wash", "body spray", "perfume", "fragrance", "eau de parfum",
    "eau de toilette", "hand cream", "body lotion", "face lotion", "lotion", "moisturizer", "serum",
    "face wash", "facial cleanser", "cleanser", "cleansing bar", "soap", "cream", "acne treatment",
    "sunscreen", "self tanner", "derma roller", "makeup brushes", "brush set", "hair oil", "argan oil",
    "aloe vera gel", "internal deodorant", "deodorant", "fiber supplement", "exfoliant", "sponge",
    # Yelp / businesses
    "restaurant", "bar", "coffee shop", "coffee", "cafe", "bakery", "ice cream shop", "ice cream",
    "dessert", "pizza", "burger", "sushi", "bbq", "tacos", "hotel", "gym", "salon", "nail salon",
    "optometrist", "veterinary clinic", "museum", "park", "skate shop", "deli", "bagel shop",
]

# Terms that are informative for recommendation.  These are not labels; they are
# used only to keep phrases that express concrete product/business attributes.
DOMAIN_TERMS = {
    # Beauty attributes
    "skin", "hair", "scalp", "face", "eye", "eyes", "lash", "lashes", "brow", "brows", "lip", "lips",
    "nail", "nails", "hand", "hands", "feet", "body", "makeup", "mascara", "eyeliner", "concealer",
    "foundation", "primer", "blush", "palette", "powder", "coverage", "pigment", "pigmented", "waterproof",
    "remover", "cleanser", "wash", "soap", "shampoo", "conditioner", "lotion", "moisturizer", "serum",
    "cream", "gel", "oil", "fragrance", "perfume", "scent", "odor", "acne", "breakout", "pores",
    "wrinkles", "dryness", "oily", "greasy", "residue", "irritation", "sensitive", "gentle", "hydrating",
    "moisturizing", "exfoliating", "soft", "smooth", "shine", "shiny", "frizz", "curly", "straight",
    "color", "shade", "black", "brown", "pink", "vanilla", "floral", "citrus", "lavender", "organic",
    "absorbs", "non-greasy", "lasting", "long-lasting", "matte", "glossy", "SPF".lower(), "sunscreen",
    "itch", "itchy", "dandruff", "tar", "aha", "glycolic", "retinol", "biotin", "aloe", "deodorant",
    # Yelp attributes
    "food", "dish", "dishes", "menu", "breakfast", "lunch", "dinner", "brunch", "coffee", "tea", "drink",
    "cocktail", "beer", "wine", "dessert", "ice", "cream", "pizza", "burger", "taco", "tacos", "sushi",
    "bbq", "chicken", "beef", "pork", "seafood", "fish", "noodle", "ramen", "curry", "salad", "sandwich",
    "bagel", "pastry", "croissant", "flavor", "flavors", "spicy", "sweet", "fresh", "crispy", "tender",
    "portion", "portions", "ambience", "atmosphere", "service", "staff", "parking", "wait", "location",
    "patio", "seating", "reservation", "delivery", "takeout", "price", "value", "clean", "quiet", "family",
}

GENERIC_ASPECT_WORDS = STOPWORDS | {
    "type", "give", "fre", "now", "wish", "offered", "subscription", "form", "unnamed", "set",
    "lot", "bit", "little", "few", "same", "different", "another", "something", "anything", "nothing",
    "everything", "everyone", "someone", "anyone", "able", "want", "wanted", "need", "needed", "try",
    "take", "takes", "taking", "include", "includes", "included", "including", "effective", "easy", "off",
    "tried", "looking", "look", "looks", "seems", "seem", "feel", "feels", "felt", "put", "let",
    "tell", "told", "say", "said", "ask", "asked", "thought", "think", "actually", "maybe", "though",
    "however", "overall", "quite", "rather", "pretty", "kind", "sort", "probably", "definitely",
}

LOW_QUALITY_REVIEW_PATTERNS = re.compile(
    r"\b(amazon|seller|shipping|shipped|arrived|delivery|package|packaging|ordered|order|refund|return|returned|"
    r"prime|subscribe|subscription|vendor|customer service|received|came quickly)\b",
    flags=re.IGNORECASE,
)

BAD_PHRASE_BOUNDARY = {
    "all", "any", "some", "many", "more", "most", "have", "having", "had", "has",
    "can", "will", "would", "could", "should", "dont", "don't", "doesnt", "doesn't", "didnt", "didn't",
    "its", "it's", "im", "i'm", "ive", "i've", "they", "them", "there", "here", "now", "then",
    "give", "gave", "make", "made", "gets", "getting", "got", "get", "put", "take", "took",
    "really", "very", "pretty", "quite", "kind", "sort", "thing", "stuff", "product", "item",
}


def limit_tokens(text: str, max_tokens: int) -> str:
    toks = re.findall(r"\S+", text)
    if len(toks) <= max_tokens:
        return text.strip()
    return " ".join(toks[:max_tokens]).strip()


def clean_review_text(text: str) -> str:
    text = html.unescape(normalize_text(text))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&#\d+;", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_sentences(text: str) -> List[str]:
    text = clean_review_text(text)
    parts = re.split(r"(?<=[.!?])\s+|\n+|\s{2,}", text)
    out = []
    for s in parts:
        s = s.strip(" -_*#\t\r\n")
        # Remove very noisy e-commerce sentences for aspect extraction.
        if LOW_QUALITY_REVIEW_PATTERNS.search(s):
            continue
        words = re.findall(r"[A-Za-z][A-Za-z0-9'\-]*", s)
        if 5 <= len(words) <= 36:
            out.append(s)
    return out


def tokenize_words(text: str) -> List[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9'\-]*", text)]


def sentence_quality_score(sentence: str, rating: float, positive: bool) -> float:
    toks = tokenize_words(sentence)
    if not toks:
        return -1e9
    uniq = set(toks)
    content = [t for t in toks if t not in STOPWORDS and len(t) >= 3]
    if len(content) < 2:
        return -1e9
    marker_set = POSITIVE_MARKERS if positive else NEGATIVE_MARKERS
    marker_hits = sum(1 for t in uniq if t in marker_set)
    domain_hits = sum(1 for t in uniq if t in DOMAIN_TERMS)
    product_hits = sum(1 for h in PRODUCT_TYPE_HINTS if h in sentence.lower())
    if domain_hits == 0 and product_hits == 0 and marker_hits == 0:
        return -1e9
    generic_ratio = sum(1 for t in toks if t in GENERIC_ASPECT_WORDS) / max(1, len(toks))
    digit_penalty = 0.10 * sum(ch.isdigit() for ch in sentence)
    rating_bonus = max(0.0, rating - 3.0) if positive else max(0.0, 4.0 - rating)
    length_bonus = min(len(content) / 10.0, 1.2)
    # Penalize user-story sentences.  They may be readable but hurt item profiles.
    first_person_penalty = 0.35 * sum(1 for t in toks if t in {"i", "my", "we", "our", "me"})
    return 1.2 * domain_hits + 0.9 * marker_hits + 0.7 * product_hits + 0.4 * rating_bonus + length_bonus - generic_ratio - digit_penalty - first_person_penalty


def top_quality_sentences(
    review_records: List[Tuple[str, float]],
    top_k: int,
    positive: bool,
    pos_threshold: float = 4.0,
    neg_threshold: float = 3.0,
) -> List[str]:
    if top_k <= 0:
        return []
    scored = []
    seen = set()
    for review, rating in review_records:
        if positive and rating < pos_threshold:
            continue
        if (not positive) and rating > neg_threshold:
            continue
        for sent in split_sentences(review):
            key = re.sub(r"\W+", " ", sent.lower()).strip()[:120]
            if key in seen:
                continue
            seen.add(key)
            score = sentence_quality_score(sent, rating, positive=positive)
            if score > -1e8:
                scored.append((score, sent))
    scored.sort(key=lambda x: -x[0])
    return [s for _, s in scored[:top_k]]


def normalize_aspect_word(w: str) -> str:
    w = w.lower().strip("'\"")
    # Keep surface forms as much as possible. Aggressive suffix stripping caused
    # noisy fragments such as ``includ waterproof``. Only normalize high-value
    # variants that are safe for recommendation aspects.
    repl = {
        "moisturizes": "moisturizing", "hydrated": "hydrating", "hydrates": "hydrating",
        "irritated": "irritation", "irritates": "irritation", "breakouts": "breakout",
        "greasiness": "greasy", "oiliness": "oily", "fragrances": "fragrance", "scents": "scent",
        "flavors": "flavor", "colours": "color", "colors": "color",
    }
    return repl.get(w, w)


def phrase_is_clean(words: List[str], allow_general: bool = False) -> bool:
    if not words or len(words) > 4:
        return False
    words = [normalize_aspect_word(w) for w in words]
    if words[0] in BAD_PHRASE_BOUNDARY or words[-1] in BAD_PHRASE_BOUNDARY:
        return False
    if any(w in {"did", "does", "had", "would", "could", "should", "isn", "wasn", "weren", "aren"} for w in words):
        return False
    if len(words) == 2 and words[0] in {"remove", "removes", "taking", "takes"}:
        return False
    # Drop phrases such as "remover removes" or "skin skin".
    def _root(x: str) -> str:
        for suf in ("ing", "er", "es", "s"):
            if len(x) > 5 and x.endswith(suf):
                return x[:-len(suf)]
        return x
    roots = [_root(w) for w in words if w not in {"waterproof", "sensitive", "gentle"}]
    if len(set(roots)) < len(roots):
        return False
    if sum(1 for w in words if w in GENERIC_ASPECT_WORDS) > 0:
        # A phrase like "dry skin" is fine, but "did kind look" is not.
        informative = [w for w in words if w in DOMAIN_TERMS or w in POSITIVE_MARKERS or w in NEGATIVE_MARKERS]
        if len(informative) < len(words):
            return False
    if any(len(w) <= 2 for w in words):
        return False
    has_domain = any(w in DOMAIN_TERMS for w in words)
    has_marker = any(w in POSITIVE_MARKERS or w in NEGATIVE_MARKERS for w in words)
    # Polarity-only phrases like "easy takes" are not item semantics; require a
    # domain/meta anchor unless explicitly allowed by metadata.
    return allow_general or has_domain or any(w in DOMAIN_TERMS for w in words) or (has_marker and len(words) == 1)


def extract_clean_aspects(
    texts: List[str],
    top_k: int,
    positive: bool = True,
    meta_terms: set[str] | None = None,
) -> List[str]:
    """Extract compact, recommendation-oriented aspects.

    The earlier version kept high-frequency n-grams, which produced fragments
    such as ``skin type give``.  This version keeps only phrases anchored by
    product/business attributes, domain terms, or polarity markers.
    """
    if top_k <= 0:
        return []
    meta_terms = meta_terms or set()
    cnt = Counter()
    marker_set = POSITIVE_MARKERS if positive else NEGATIVE_MARKERS
    for text in texts:
        if not text:
            continue
        if LOW_QUALITY_REVIEW_PATTERNS.search(text):
            # Some useful sentences mention price or seller, but as aspects these
            # often dominate the profile and do not identify preference semantics.
            text = LOW_QUALITY_REVIEW_PATTERNS.sub(" ", text)
        toks_raw = [normalize_aspect_word(t) for t in tokenize_words(text)]
        toks = [t for t in toks_raw if t not in STOPWORDS and t not in GENERIC_ASPECT_WORDS and len(t) >= 3]
        if not toks:
            continue
        # Unigrams: only keep domain or marker words.
        for t in toks:
            if positive and t in NEGATIVE_MARKERS and not t.startswith("non-"):
                continue
            if (not positive) and t in POSITIVE_MARKERS and t not in {"clean", "fresh"}:
                continue
            if t in DOMAIN_TERMS or t in marker_set or t in meta_terms:
                cnt[t] += 0.6
        # Bigrams/trigrams: keep if clean and anchored by domain/marker/meta terms.
        for n, weight in ((2, 2.4), (3, 2.0)):
            if len(toks) < n:
                continue
            for i in range(len(toks) - n + 1):
                ng = toks[i:i+n]
                if len(set(ng)) < len(ng):
                    continue
                if not phrase_is_clean(ng, allow_general=any(w in meta_terms for w in ng)):
                    continue
                if positive and any((w in NEGATIVE_MARKERS and not w.startswith("non-")) for w in ng):
                    continue
                if (not positive) and any((w in POSITIVE_MARKERS and w not in {"clean", "fresh"}) for w in ng):
                    continue
                # Avoid almost meaningless adjective-only fragments.
                if not any((w in DOMAIN_TERMS or w in marker_set or w in meta_terms) for w in ng):
                    continue
                phrase = " ".join(ng)
                if 4 <= len(phrase) <= 52:
                    cnt[phrase] += weight + 0.25 * sum(1 for w in ng if w in marker_set)
    # Prefer phrases over their included unigrams, but keep good unigrams if no phrase covers them.
    candidates = []
    for phrase, score in cnt.items():
        words = phrase.split()
        if len(words) > 3:
            continue
        if all(w in STOPWORDS or w in GENERIC_ASPECT_WORDS for w in words):
            continue
        if any(w.isdigit() for w in words):
            continue
        candidates.append((score, phrase))
    candidates.sort(key=lambda x: (-x[0], -len(x[1].split()), x[1]))
    out: List[str] = []
    for _, phrase in candidates:
        key = phrase.lower()
        # Drop a unigram if a selected phrase already contains it; drop a phrase
        # if it is nearly identical to a selected phrase.
        if any(key == p or (len(key.split()) == 1 and key in p.split()) for p in out):
            continue
        if any(len(key.split()) > 1 and key in p for p in out):
            continue
        out.append(key)
        if len(out) >= top_k:
            break
    return out


def extract_meta_terms(meta: Dict[str, str], product_type: str) -> set[str]:
    base = " ".join([meta.get("title", ""), meta.get("category", ""), meta.get("brand", ""), product_type])
    terms = set()
    for t in tokenize_words(base):
        t = normalize_aspect_word(t)
        if t not in STOPWORDS and t not in GENERIC_ASPECT_WORDS and len(t) >= 3:
            terms.add(t)
    # Only keep a small anchor set; too many title tokens overfit exact item names.
    return set(list(terms)[:30])


def is_amazon_asin(x: str) -> bool:
    return bool(re.match(r"^[A-Z0-9]{10}$", x or ""))


def meta_has_value(v: str) -> bool:
    v = (v or "").strip()
    return bool(v and v.lower() not in {"unknown", "none", "nan", "null", "n/a"})


def infer_product_type(meta: Dict[str, str], review_text: str, allow_review_fallback: bool = False) -> str:
    """Infer product/business type conservatively.

    Priority is title/category phrase matching, then category tail.  This avoids
    cases where category tail says ``Oils`` for non-oil products such as internal
    deodorant, while still using metadata when the title is not informative.
    """
    title = meta.get("title", "")
    cat = meta.get("category", "")
    title_cat = f"{title} {cat}".lower()
    for h in sorted(PRODUCT_TYPE_HINTS, key=len, reverse=True):
        if h in title_cat:
            return h

    if meta_has_value(cat):
        parts = [x.strip() for x in re.split(r">|;|,", cat) if x.strip()]
        # Prefer the most specific non-generic category tail.
        generic_tails = {"oils", "lotions", "fluids", "bars", "washes", "creams", "gels", "products", "tools"}
        for tail in reversed(parts):
            low = tail.lower()
            if low not in generic_tails and len(low) >= 3:
                return tail[:80]
        if parts:
            return parts[-1][:80]

    if allow_review_fallback:
        low = review_text.lower()
        for h in sorted(PRODUCT_TYPE_HINTS, key=len, reverse=True):
            if " " in h and h in low:
                return h
    return ""


def add_field(lines: List[str], name: str, value: str):
    value = (value or "").strip()
    if meta_has_value(value):
        lines.append(f"{name}: {value}.")


def canonical_profile_text(profile: Dict[str, Any], dataset_type: str, max_text_tokens: int) -> str:
    """Convert an LLM-processed profile JSON into a compact text string."""
    lines: List[str] = []
    if dataset_type == "yelp":
        label_pairs = [("Business name", "name"), ("Category", "category"), ("Location", "location"), ("Business type", "business_type")]
    else:
        label_pairs = [("Title", "title"), ("Category", "category"), ("Brand", "brand"), ("Product type", "product_type")]
    for label, key in label_pairs:
        v = profile.get(key, "")
        if isinstance(v, list):
            v = ", ".join(map(str, v[:8]))
        add_field(lines, label, normalize_text(v))
    avg = profile.get("avg_training_rating") or profile.get("average_rating") or profile.get("rating")
    if avg not in (None, ""):
        try:
            lines.append(f"Average rating: {float(avg):.2f}.")
        except Exception:
            lines.append(f"Average rating: {normalize_text(avg)}.")
    for label, key in [("Key attributes", "key_attributes"), ("Positive aspects", "positive_aspects"), ("Negative aspects", "negative_aspects")]:
        v = profile.get(key, [])
        if isinstance(v, str):
            val = v
        else:
            val = ", ".join(normalize_text(x) for x in list(v)[:8] if normalize_text(x))
        if val:
            lines.append(f"{label}: {val}.")
    summary = normalize_text(profile.get("short_summary") or profile.get("summary"))
    if summary:
        lines.append(f"Summary: {summary}.")
    return limit_tokens(" ".join(lines), max_text_tokens)


def build_item_profile_text(
    meta: Dict[str, str],
    review_records: List[Tuple[str, float]],
    avg_rating: float,
    top_review_sentences: int,
    top_keywords: int,
    max_text_tokens: int,
    dataset_type: str = "auto",
    allow_review_product_type: bool = False,
    include_review_sentences: bool = False,
) -> str:
    """Build compact item/business text for Amazon or Yelp.

    Final embedding text is intentionally short and aspect-oriented:
    metadata + key attributes + positive/negative aspects.  Representative raw
    review sentences are excluded by default because they often add user stories
    and hurt dense text retrieval.
    """
    # We still use top-quality sentences internally as evidence even when they
    # are not written into final text.
    internal_pos_k = max(8, top_review_sentences, top_keywords)
    internal_neg_k = max(4, top_review_sentences // 2, top_keywords // 2)
    pos_sents = top_quality_sentences(review_records, top_k=internal_pos_k, positive=True)
    neg_sents = top_quality_sentences(review_records, top_k=internal_neg_k, positive=False)
    all_review_text = " ".join(r for r, _ in review_records)
    product_type = infer_product_type(meta, all_review_text, allow_review_fallback=allow_review_product_type)
    meta_terms = extract_meta_terms(meta, product_type)

    pos_aspects = extract_clean_aspects(pos_sents if pos_sents else [all_review_text], top_k=top_keywords, positive=True, meta_terms=meta_terms)
    neg_aspects = extract_clean_aspects(neg_sents, top_k=max(3, top_keywords // 2), positive=False, meta_terms=meta_terms) if neg_sents else []

    # Key attributes are stable anchors for q_rev.  They should be concrete and short.
    key_attrs: List[str] = []
    for cand in [product_type] + pos_aspects[: min(5, len(pos_aspects))]:
        cand = normalize_text(cand).lower()
        if cand and cand not in key_attrs and cand not in {"unknown", "none"}:
            key_attrs.append(cand)
        if len(key_attrs) >= max(4, min(8, top_keywords)):
            break

    lines: List[str] = []
    if dataset_type == "yelp":
        add_field(lines, "Business name", meta.get("title", ""))
        add_field(lines, "Category", meta.get("category", ""))
        add_field(lines, "Location", meta.get("location", ""))
        add_field(lines, "Business type", product_type)
        add_field(lines, "Attributes", meta.get("attributes", ""))
    else:
        add_field(lines, "Title", meta.get("title", ""))
        add_field(lines, "Category", meta.get("category", ""))
        add_field(lines, "Brand", meta.get("brand", ""))
        add_field(lines, "Product type", product_type)
    lines.append(f"Average rating: {avg_rating:.2f}.")
    if key_attrs:
        lines.append(f"Key attributes: {', '.join(key_attrs)}.")
    if pos_aspects:
        lines.append(f"Positive aspects: {', '.join(pos_aspects[:top_keywords])}.")
    if neg_aspects:
        lines.append(f"Negative aspects: {', '.join(neg_aspects[:max(3, top_keywords // 2)])}.")

    # Optional debugging / ablation only; keep off by default for embeddings.
    if include_review_sentences and top_review_sentences > 0:
        if pos_sents:
            lines.append("Representative positive reviews: " + " | ".join(limit_tokens(s, 18) for s in pos_sents[:top_review_sentences]) + ".")
        if neg_sents:
            lines.append("Representative negative reviews: " + " | ".join(limit_tokens(s, 18) for s in neg_sents[:max(1, top_review_sentences // 2)]) + ".")

    if len(lines) <= 1 and all_review_text:
        fallback = extract_clean_aspects([all_review_text], top_k=top_keywords, positive=True, meta_terms=meta_terms)
        if fallback:
            lines.append("Review-derived aspects: " + ", ".join(fallback) + ".")
    return limit_tokens(" ".join(lines), max_text_tokens)

def load_llm_item_profiles(path: str | None, dataset_type: str, max_text_tokens: int) -> Dict[str, str]:
    """Load LLM-generated JSONL profiles and return raw_item_id -> profile text."""
    if not path:
        return {}
    out: Dict[str, str] = {}
    for obj in iter_reviews(path):
        raw_id = (
            obj.get("asin") or obj.get("business_id") or obj.get("item_id")
            or obj.get("item") or obj.get("id")
        )
        if not raw_id:
            continue
        out[str(raw_id)] = canonical_profile_text(obj, dataset_type, max_text_tokens)
    return out


def export_llm_payload(
    out_path: str,
    id2item: Dict[int, str],
    meta_raw: Dict[str, Dict[str, str]],
    train_review_records_by_item: Dict[int, List[Tuple[str, float]]],
    train_ratings_by_item: Dict[int, List[float]],
    dataset_type: str,
    top_review_sentences: int,
    top_keywords: int,
    max_items: int = 0,
):
    """Export compact evidence for offline LLM review/aspect processing.

    The evidence uses only training reviews after leave-one-out split.
    """
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for iid in sorted(id2item.keys()):
            if iid <= 0:
                continue
            raw_id = id2item[iid]
            records = train_review_records_by_item.get(iid, [])
            if not records:
                continue
            avg_rating = float(np.mean(train_ratings_by_item[iid])) if iid in train_ratings_by_item else 0.0
            meta = meta_raw.get(raw_id, {})
            review_blob = " ".join(r for r, _ in records)
            meta_terms = extract_meta_terms(meta, infer_product_type(meta, review_blob, False))
            export_pos_k = max(6, top_review_sentences)
            export_neg_k = max(3, top_review_sentences // 2)
            pos_sents = top_quality_sentences(records, top_k=export_pos_k, positive=True)
            neg_sents = top_quality_sentences(records, top_k=export_neg_k, positive=False)
            pos_aspects = extract_clean_aspects(pos_sents if pos_sents else [review_blob], top_k=top_keywords, positive=True, meta_terms=meta_terms)
            neg_aspects = extract_clean_aspects(neg_sents, top_k=max(3, top_keywords // 2), positive=False, meta_terms=meta_terms) if neg_sents else []
            obj = {
                "dataset_type": dataset_type,
                "item_id": raw_id,
                "asin": raw_id if dataset_type == "amazon" else None,
                "business_id": raw_id if dataset_type == "yelp" else None,
                "title": meta.get("title", ""),
                "name": meta.get("title", ""),
                "category": meta.get("category", ""),
                "brand": meta.get("brand", ""),
                "location": meta.get("location", ""),
                "attributes": meta.get("attributes", ""),
                "avg_training_rating": avg_rating,
                "candidate_positive_aspects": pos_aspects,
                "candidate_negative_aspects": neg_aspects,
                "positive_review_sentences": pos_sents,
                "negative_review_sentences": neg_sents,
                "instruction": (
                    "Summarize this item/business into a compact recommendation profile. "
                    "Keep product/business type, concrete positive aspects, concrete negative aspects, and one short summary. "
                    "Remove user anecdotes, shipping/order details, generic praise, and duplicate content. "
                    "Return one JSON object with fields: item_id/business_id/asin, title/name, category, brand, "
                    "business_type/product_type, positive_aspects, negative_aspects, short_summary."
                ),
            }
            # Remove None for cleaner JSONL.
            obj = {k: v for k, v in obj.items() if v is not None}
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            n += 1
            if max_items and n >= max_items:
                break
    print(f"Exported LLM payload items: {n:,} -> {out_path}")

def build_text_embeddings(
    item_texts: List[str],
    dim: int,
    encoder: str,
    sentence_model: str | None,
) -> np.ndarray:
    encoder = encoder.lower()
    if encoder == "sentence-transformers":
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(sentence_model or "sentence-transformers/all-MiniLM-L6-v2")
            emb = model.encode(item_texts, batch_size=128, show_progress_bar=True, normalize_embeddings=True)
            emb = np.asarray(emb, dtype=np.float32)
            if emb.shape[1] != dim:
                # Random projection to requested dim for adapter stability.
                rng = np.random.default_rng(2025)
                proj = rng.normal(0, 1.0 / math.sqrt(emb.shape[1]), size=(emb.shape[1], dim)).astype(np.float32)
                emb = emb @ proj
                emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
            return emb.astype(np.float32)
        except Exception as e:
            print(f"[WARN] sentence-transformers unavailable/failed: {e}. Falling back to hashing.")
    if encoder == "semantic_hash":
        try:
            # HashingVectorizer is stateless and memory-friendly; TF-IDF + SVD turns
            # high-dimensional hashed lexical/ngram features into a compact latent space.
            from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
            from sklearn.decomposition import TruncatedSVD
            from scipy.sparse import hstack

            word_vec = HashingVectorizer(
                n_features=2**18,
                alternate_sign=True,
                norm=None,
                analyzer="word",
                ngram_range=(1, 3),
                stop_words="english",
                lowercase=True,
            )
            char_vec = HashingVectorizer(
                n_features=2**18,
                alternate_sign=True,
                norm=None,
                analyzer="char_wb",
                ngram_range=(3, 5),
                lowercase=True,
            )
            X_word = word_vec.transform(item_texts)
            X_char = char_vec.transform(item_texts) * 0.25
            X = hstack([X_word, X_char], format="csr")
            X = TfidfTransformer(norm="l2", sublinear_tf=True).fit_transform(X)
            n_comp = min(dim, max(2, min(X.shape) - 1))
            svd = TruncatedSVD(n_components=n_comp, random_state=2025)
            emb = svd.fit_transform(X).astype(np.float32)
            if n_comp < dim:
                pad = np.zeros((emb.shape[0], dim - n_comp), dtype=np.float32)
                emb = np.concatenate([emb, pad], axis=1)
            emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
            return emb
        except Exception as e:
            print(f"[WARN] semantic_hash with sklearn unavailable/failed: {e}. Falling back to dependency-free semantic hashing.")
            return semantic_hash_embeddings(item_texts, dim=dim)

    if encoder == "lsh":
        return lsh_embeddings(item_texts, dim=dim)

    if encoder == "tfidf":
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.decomposition import TruncatedSVD
            vec = TfidfVectorizer(max_features=50000, min_df=2, stop_words="english")
            X = vec.fit_transform(item_texts)
            n_comp = min(dim, max(2, min(X.shape) - 1))
            svd = TruncatedSVD(n_components=n_comp, random_state=2025)
            emb = svd.fit_transform(X).astype(np.float32)
            if n_comp < dim:
                pad = np.zeros((emb.shape[0], dim - n_comp), dtype=np.float32)
                emb = np.concatenate([emb, pad], axis=1)
            emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
            return emb
        except Exception as e:
            print(f"[WARN] sklearn TF-IDF unavailable/failed: {e}. Falling back to semantic_hash.")
            return semantic_hash_embeddings(item_texts, dim=dim)
    return simple_hash_embeddings(item_texts, dim=dim)


def topm_priors(
    train_seq: Dict[int, List[int]],
    item_emb: np.ndarray,
    top_m: int,
    batch_users: int = 256,
) -> np.ndarray:
    num_users = max(train_seq.keys())
    num_items = item_emb.shape[0] - 2  # 0 pad, 1..num_items, num_items+1 mask maybe zero
    top_m = min(top_m, num_items)
    prior = np.zeros((num_users + 1, top_m), dtype=np.int64)
    valid_item_emb = item_emb[1:num_items + 1]
    users = sorted(train_seq.keys())
    for start in range(0, len(users), batch_users):
        batch = users[start:start + batch_users]
        uvecs = []
        for u in batch:
            hist = [i for i in train_seq[u] if 1 <= i <= num_items]
            if hist:
                v = item_emb[hist].mean(axis=0)
                v = v / (np.linalg.norm(v) + 1e-12)
            else:
                v = np.zeros((item_emb.shape[1],), dtype=np.float32)
            uvecs.append(v)
        U = np.vstack(uvecs).astype(np.float32)
        scores = U @ valid_item_emb.T
        # Avoid recommending already-seen training items in the source prior.
        for row, u in enumerate(batch):
            hist = np.asarray(train_seq[u], dtype=np.int64) - 1
            hist = hist[(hist >= 0) & (hist < num_items)]
            scores[row, hist] = -1e9
        idx = np.argpartition(-scores, kth=top_m - 1, axis=1)[:, :top_m]
        part_scores = np.take_along_axis(scores, idx, axis=1)
        order = np.argsort(-part_scores, axis=1)
        idx = np.take_along_axis(idx, order, axis=1) + 1
        for row, u in enumerate(batch):
            prior[u] = idx[row]
    return prior



def detect_dataset_type(raw_item_ids: List[str], meta_raw: Dict[str, Dict[str, str]], requested: str) -> str:
    if requested in {"amazon", "yelp"}:
        return requested
    sample = raw_item_ids[:min(len(raw_item_ids), 2000)]
    amazon_like_ratio = sum(is_amazon_asin(x) for x in sample) / max(1, len(sample))
    # Yelp business ids are usually longer and often contain -/_; metadata often has location/attributes.
    meta_has_yelp_fields = any((m.get("location") or m.get("attributes")) for m in list(meta_raw.values())[:2000])
    if amazon_like_ratio >= 0.8 and not meta_has_yelp_fields:
        return "amazon"
    return "yelp"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviews_path", required=True, help="Path to Amazon review JSON/JSON.GZ or Yelp review JSON/JSON.GZ")
    ap.add_argument("--meta_path", default=None, help="Optional Amazon meta JSON/JSON.GZ or Yelp business JSON/JSON.GZ")
    ap.add_argument("--dataset_type", choices=["auto", "amazon", "yelp"], default="auto", help="Input data type; auto detects from item ids/metadata")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--min_user_inter", type=int, default=5)
    ap.add_argument("--min_item_inter", type=int, default=5)
    ap.add_argument("--min_rating", type=float, default=0.0, help="Set 4.0 for positive-only implicit data")
    ap.add_argument("--max_review_chars", type=int, default=500)
    ap.add_argument("--max_item_reviews", type=int, default=20)
    ap.add_argument("--text_profile_mode", choices=["raw", "profile"], default="profile",
                    help="raw: metadata + raw training reviews; profile: structured short item profile")
    ap.add_argument("--max_text_tokens", type=int, default=128, help="Max tokens for each structured item text")
    ap.add_argument("--top_review_sentences", type=int, default=0, help="Top review sentences written into final text when --include_review_sentences is set; internal aspect extraction still uses top evidence sentences")
    ap.add_argument("--top_keywords", type=int, default=8, help="Top clean aspect keywords/phrases per item")
    ap.add_argument("--llm_item_profile_path", default=None, help="Optional JSONL profiles produced by LLM; overrides rule-based profile text for matched items")
    ap.add_argument("--export_llm_payload_path", default=None, help="Export compact train-review evidence JSONL for offline LLM profile generation")
    ap.add_argument("--export_only", action="store_true", help="Only export LLM payload and processed split files; skip text embedding/prior construction")
    ap.add_argument("--export_llm_max_items", type=int, default=0, help="Optional max number of items to export for LLM debugging; 0 means all")
    ap.add_argument("--allow_review_product_type", action="store_true",
                    help="Allow product type inference from review text. Default is False to avoid noisy labels such as cream from ice cream/cream cheese.")
    ap.add_argument("--include_review_sentences", action="store_true",
                    help="Include representative raw review sentences in final item text. Default is False; recommended for debugging only.")
    ap.add_argument("--require_amazon_asin", action="store_true",
                    help="Stop if most item ids do not look like Amazon ASINs. Useful when processing Amazon 5-core data.")
    ap.add_argument("--text_encoder", choices=["hash", "semantic_hash", "lsh", "tfidf", "sentence-transformers"], default="tfidf")
    ap.add_argument("--sentence_model", default=None)
    ap.add_argument("--text_dim", type=int, default=256)
    ap.add_argument("--prior_topm", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading reviews...")
    rows = load_interactions(args.reviews_path, args.min_rating, args.max_review_chars)
    print(f"Raw interactions: {len(rows):,}")
    rows = kcore_filter(rows, args.min_user_inter, args.min_item_inter)
    print(f"After k-core: {len(rows):,}")

    by_user = deduplicate_sort(rows)
    by_user = {u: seq for u, seq in by_user.items() if len(seq) >= 3}
    user2id, item2id, id2user, id2item = build_mappings(by_user)
    print(f"Users: {len(user2id):,}; Items: {len(item2id):,}")
    raw_item_ids = list(item2id.keys())
    amazon_like_ratio = sum(is_amazon_asin(x) for x in raw_item_ids[:min(len(raw_item_ids), 2000)]) / max(1, min(len(raw_item_ids), 2000))
    print(f"Amazon-like ASIN ratio among sampled item ids: {amazon_like_ratio:.4f}")
    if args.require_amazon_asin and amazon_like_ratio < 0.8:
        raise RuntimeError(
            "Most item ids do not look like Amazon ASINs. Check --reviews_path. "
            "The sample may be Yelp/business data rather than Amazon 5-core."
        )

    (
        train_seq, val_item, test_item,
        train_reviews_by_item, train_review_records_by_item,
        train_reviews_by_user, train_ratings_by_item,
    ) = make_splits(by_user, user2id, item2id)
    num_users, num_items = len(user2id), len(item2id)
    mask_id = num_items + 1

    print("Loading metadata...")
    meta_raw = load_meta(args.meta_path)
    dataset_type = detect_dataset_type(list(item2id.keys()), meta_raw, args.dataset_type)
    print(f"Detected/selected dataset type: {dataset_type}")
    meta_coverage = sum(1 for x in item2id.keys() if x in meta_raw) / max(1, len(item2id))
    print(f"Metadata coverage over observed items: {meta_coverage:.4f}")
    if args.meta_path and meta_coverage < 0.2:
        print("[WARN] Low metadata coverage. Title/Category/Brand will be mostly missing. "
              "Check whether --meta_path matches --reviews_path and item id fields.")

    if args.export_llm_payload_path:
        export_llm_payload(
            out_path=args.export_llm_payload_path,
            id2item=id2item,
            meta_raw=meta_raw,
            train_review_records_by_item=train_review_records_by_item,
            train_ratings_by_item=train_ratings_by_item,
            dataset_type=dataset_type,
            top_review_sentences=args.top_review_sentences,
            top_keywords=args.top_keywords,
            max_items=args.export_llm_max_items,
        )
        if args.export_only:
            print("Export-only mode: skip text embedding and prior construction.")
            # still save processed split for reproducibility
            processed = {
                "num_users": num_users,
                "num_items": num_items,
                "pad_id": 0,
                "mask_id": mask_id,
                "train_seq": train_seq,
                "val_item": val_item,
                "test_item": test_item,
                "user2id": user2id,
                "item2id": item2id,
                "id2user": id2user,
                "id2item": id2item,
                "args": vars(args),
            }
            with open(os.path.join(args.out_dir, "processed.pkl"), "wb") as f:
                pickle.dump(processed, f)
            return

    llm_profiles = load_llm_item_profiles(args.llm_item_profile_path, dataset_type, args.max_text_tokens)
    if args.llm_item_profile_path:
        cov = sum(1 for x in item2id.keys() if x in llm_profiles) / max(1, len(item2id))
        print(f"LLM item profile coverage over observed items: {cov:.4f}")

    print("Building item text corpus...")
    item_texts = [""] * (num_items + 2)  # 0 PAD, 1..num_items, mask
    for iid in range(1, num_items + 1):
        asin = id2item[iid]
        meta = meta_raw.get(asin, {})
        reviews = train_reviews_by_item.get(iid, [])[:args.max_item_reviews]
        review_records = train_review_records_by_item.get(iid, [])[:args.max_item_reviews]
        avg_rating = np.mean(train_ratings_by_item[iid]) if iid in train_ratings_by_item else 0.0
        if asin in llm_profiles:
            item_texts[iid] = llm_profiles[asin]
        elif args.text_profile_mode == "raw":
            rev_text = " ".join(reviews)
            item_texts[iid] = limit_tokens(
                f"{format_meta_text(meta)} Average training rating: {avg_rating:.2f}. Training reviews: {rev_text}",
                args.max_text_tokens,
            )
        else:
            item_texts[iid] = build_item_profile_text(
                meta=meta,
                review_records=review_records,
                avg_rating=avg_rating,
                top_review_sentences=args.top_review_sentences,
                top_keywords=args.top_keywords,
                max_text_tokens=args.max_text_tokens,
                dataset_type=dataset_type,
                allow_review_product_type=args.allow_review_product_type,
                include_review_sentences=args.include_review_sentences,
            )
    item_texts[mask_id] = "[MASK] unknown item"

    # Save a small sample for checking whether the text profile is compact and informative.
    sample_path = os.path.join(args.out_dir, "item_texts_sample.txt")
    with open(sample_path, "w", encoding="utf-8") as f:
        for iid in range(1, min(num_items, 50) + 1):
            f.write(f"===== Item {iid} / Raw ID {id2item[iid]} =====\n")
            f.write(item_texts[iid] + "\n\n")
    print(f"Saved item text sample to: {sample_path}")

    item_tsv_path = os.path.join(args.out_dir, "item_texts.tsv")
    with open(item_tsv_path, "w", encoding="utf-8") as f:
        for iid in range(1, num_items + 1):
            text = item_texts[iid].replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()
            f.write(f"{iid}\t{text}\n")
    print(f"Saved v9 item text TSV to: {item_tsv_path}")

    print("Encoding item texts...")
    text_emb = build_text_embeddings(item_texts, dim=args.text_dim, encoder=args.text_encoder, sentence_model=args.sentence_model)
    if text_emb.shape[0] != num_items + 2:
        raise RuntimeError("Unexpected item text embedding shape")
    text_emb[0] = 0.0
    text_emb[mask_id] = 0.0

    print("Building user review priors q_rev top-M...")
    prior_topm = topm_priors(train_seq, text_emb, top_m=args.prior_topm)

    processed = {
        "num_users": num_users,
        "num_items": num_items,
        "pad_id": 0,
        "mask_id": mask_id,
        "train_seq": train_seq,
        "val_item": val_item,
        "test_item": test_item,
        "user2id": user2id,
        "item2id": item2id,
        "id2user": id2user,
        "id2item": id2item,
        "args": vars(args),
    }

    with open(os.path.join(args.out_dir, "processed.pkl"), "wb") as f:
        pickle.dump(processed, f)
    np.save(os.path.join(args.out_dir, "item_text_emb.npy"), text_emb.astype(np.float32))
    np.save(os.path.join(args.out_dir, "user_prior_topm.npy"), prior_topm.astype(np.int64))

    stats = {
        "interactions_after_kcore": len(rows),
        "num_users": num_users,
        "num_items": num_items,
        "avg_train_seq_len": float(np.mean([len(v) for v in train_seq.values()])),
        "min_user_inter": args.min_user_inter,
        "min_item_inter": args.min_item_inter,
        "min_rating": args.min_rating,
        "prior_topm": int(prior_topm.shape[1]),
        "dataset_type": dataset_type,
        "text_profile_mode": args.text_profile_mode,
        "max_text_tokens": args.max_text_tokens,
        "top_review_sentences": args.top_review_sentences,
        "top_keywords": args.top_keywords,
        "metadata_coverage": float(meta_coverage),
        "amazon_like_asin_ratio_sampled": float(amazon_like_ratio),
        "allow_review_product_type": bool(args.allow_review_product_type),
        "include_review_sentences": bool(args.include_review_sentences),
        "llm_item_profile_path": args.llm_item_profile_path or "",
        "llm_profile_coverage": float(sum(1 for x in item2id.keys() if x in (llm_profiles if 'llm_profiles' in locals() else {})) / max(1, len(item2id))),
    }
    with open(os.path.join(args.out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2))
    print(f"Saved processed files to: {args.out_dir}")


if __name__ == "__main__":
    main()
