#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Steam data preprocessing for RDSBRec / RPFRec / SB-Flow recommendation.

Beauty-style profile version: Steam reviews are compressed into compact item profiles
with fields analogous to the Amazon Beauty preprocessing: Title, Category, Brand,
Product type, Average rating, Key attributes, Positive aspects, Negative aspects.

This script is designed for the UCSD McAuley Steam dataset:
  https://cseweb.ucsd.edu/~jmcauley/datasets.html#steam_data

Supported input formats:
  1) Version 2 review data, e.g. australian_user_reviews.json.gz
     Each line is a Python-literal/JSON dict:
       {
         'user_id': '...',
         'reviews': [
           {'posted': 'Posted November 5, 2011.', 'item_id': '1250',
            'recommend': True, 'review': '...'}, ...]
       }
  2) Flat JSONL/GZ review rows with fields:
       user_id/user, item_id/id, recommend/rating, review/text, posted/date/timestamp
  3) Steam item metadata, e.g. steam_games.json.gz
       id, app_name/title, genres, tags, specs, developer, publisher, price, release_date

Outputs compatible with the V5/V6/V7 training code:
  - processed.pkl
  - item_text_emb.npy
  - user_prior_topm.npy
  - item_texts_sample.txt
  - stats.json

Leakage control:
  - item profile text uses only training reviews plus item metadata.
  - user review prior q_rev uses only each user's training sequence.
  - validation/test target reviews are not used to build user priors.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import html
import json
import math
import os
import pickle
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np


# -----------------------------------------------------------------------------
# Basic IO and parsing
# -----------------------------------------------------------------------------

def open_maybe_gz(path: str):
    if path.endswith('.gz'):
        return gzip.open(path, 'rt', encoding='utf-8', errors='ignore')
    return open(path, 'r', encoding='utf-8', errors='ignore')


def parse_obj_line(line: str) -> Dict[str, Any] | None:
    line = line.strip()
    if not line:
        return None
    try:
        return json.loads(line)
    except Exception:
        try:
            return ast.literal_eval(line)
        except Exception:
            return None


def iter_objs(path: str) -> Iterable[Dict[str, Any]]:
    with open_maybe_gz(path) as f:
        for line in f:
            obj = parse_obj_line(line)
            if isinstance(obj, dict):
                yield obj


def normalize_text(x: Any) -> str:
    if x is None:
        return ''
    if isinstance(x, dict):
        # For tags dict: keep keys with positive counts / truthy values.
        vals = []
        for k, v in x.items():
            if v in (None, False, '', 0, '0', 'false', 'False'):
                continue
            vals.append(str(k))
        x = ', '.join(vals)
    elif isinstance(x, (list, tuple, set)):
        vals = []
        for v in x:
            if isinstance(v, dict):
                vals.extend(str(k) for k, vv in v.items() if vv)
            elif isinstance(v, (list, tuple, set)):
                vals.extend(map(str, v))
            else:
                vals.append(str(v))
        x = ', '.join(vals)
    text = html.unescape(str(x))
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def clean_review_text(text: str) -> str:
    text = normalize_text(text)
    text = re.sub(r'\[[^\]]*\]', ' ', text)
    text = re.sub(r'\{[^\}]*\}', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


_MONTH_FORMATS = [
    '%B %d, %Y', '%b %d, %Y',
    '%B %d %Y', '%b %d %Y',
    '%Y-%m-%d', '%Y/%m/%d',
]


def parse_steam_time(x: Any, fallback: int = 0) -> int:
    """Parse Steam 'posted' strings or numeric timestamps into seconds.

    Steam review strings often look like 'Posted November 5, 2011.'; some rows
    may miss the year. If parsing fails, we use fallback order to keep a stable
    chronological sequence.
    """
    if x in (None, ''):
        return fallback
    if isinstance(x, (int, float)):
        return int(x)
    text = str(x).strip()
    try:
        return int(float(text))
    except Exception:
        pass
    text = text.replace('Posted', '').replace('posted', '').strip()
    text = text.replace('.', '').strip()
    text = re.sub(r'\s+', ' ', text)
    for fmt in _MONTH_FORMATS:
        try:
            return int(datetime.strptime(text, fmt).timestamp())
        except Exception:
            continue
    # Some Steam rows may be like 'November 5' without a year.
    for fmt in ('%B %d', '%b %d'):
        try:
            dt = datetime.strptime(text, fmt).replace(year=2016)
            return int(dt.timestamp())
        except Exception:
            continue
    return fallback


# -----------------------------------------------------------------------------
# Steam data loading
# -----------------------------------------------------------------------------

def load_steam_reviews(
    reviews_path: str,
    positive_only: bool = True,
    max_review_chars: int = 700,
) -> List[Tuple[str, str, float, int, str]]:
    """Return (raw_user, raw_item, rating_like, timestamp, review_text)."""
    rows: List[Tuple[str, str, float, int, str]] = []
    order = 0

    for obj in iter_objs(reviews_path):
        # Nested australian_user_reviews format.
        if isinstance(obj.get('reviews'), list):
            user = obj.get('user_id') or obj.get('user') or obj.get('steam_id')
            if user is None:
                continue
            for r in obj.get('reviews') or []:
                if not isinstance(r, dict):
                    continue
                item = r.get('item_id') or r.get('id') or r.get('appid') or r.get('app_id')
                if item is None:
                    continue
                rec = r.get('recommend', True)
                # Keep only liked/recommended games by default for implicit next-item recommendation.
                if positive_only and rec is not True and str(rec).lower() not in {'true', '1', 'yes'}:
                    order += 1
                    continue
                rating = 1.0 if str(rec).lower() in {'true', '1', 'yes'} else 0.0
                ts = parse_steam_time(r.get('posted') or r.get('date') or r.get('timestamp'), fallback=order)
                review = clean_review_text(r.get('review') or r.get('text') or '')[:max_review_chars]
                rows.append((str(user), str(item), rating, ts, review))
                order += 1
            continue

        # Flat row format.
        user = obj.get('user_id') or obj.get('reviewerID') or obj.get('user') or obj.get('steam_id')
        item = obj.get('item_id') or obj.get('id') or obj.get('appid') or obj.get('app_id') or obj.get('item')
        if user is None or item is None:
            continue
        rec = obj.get('recommend', obj.get('recommended', True))
        if positive_only and rec is not True and str(rec).lower() not in {'true', '1', 'yes'}:
            order += 1
            continue
        try:
            rating = float(obj.get('rating', 1.0 if str(rec).lower() in {'true', '1', 'yes'} else 0.0))
        except Exception:
            rating = 1.0
        ts = parse_steam_time(obj.get('posted') or obj.get('date') or obj.get('timestamp') or obj.get('unixReviewTime'), fallback=order)
        review = clean_review_text(obj.get('review') or obj.get('text') or obj.get('reviewText') or '')[:max_review_chars]
        rows.append((str(user), str(item), rating, ts, review))
        order += 1
    return rows


def load_steam_meta(meta_path: str | None) -> Dict[str, Dict[str, str]]:
    if not meta_path:
        return {}
    meta: Dict[str, Dict[str, str]] = {}
    for obj in iter_objs(meta_path):
        item = obj.get('id') or obj.get('item_id') or obj.get('appid') or obj.get('app_id')
        if item is None:
            # Some dumps store id as a string in url, but usually id exists.
            url = normalize_text(obj.get('url') or obj.get('reviews_url'))
            m = re.search(r'/app/(\d+)', url)
            item = m.group(1) if m else None
        if item is None:
            continue
        title = normalize_text(obj.get('app_name') or obj.get('title') or obj.get('name'))
        genres = normalize_text(obj.get('genres') or obj.get('genre'))
        tags = normalize_text(obj.get('tags'))
        specs = normalize_text(obj.get('specs'))
        developer = normalize_text(obj.get('developer'))
        publisher = normalize_text(obj.get('publisher'))
        price = normalize_text(obj.get('price') or obj.get('discount_price'))
        release_date = normalize_text(obj.get('release_date'))
        meta[str(item)] = {
            'title': title,
            'genres': genres,
            'tags': tags,
            'specs': specs,
            'developer': developer,
            'publisher': publisher,
            'price': price,
            'release_date': release_date,
        }
    return meta


# -----------------------------------------------------------------------------
# Splits and mappings
# -----------------------------------------------------------------------------

def kcore_filter(rows, min_user_inter: int, min_item_inter: int):
    if min_user_inter <= 1 and min_item_inter <= 1:
        return rows
    changed = True
    while changed:
        changed = False
        uc = Counter(r[0] for r in rows)
        ic = Counter(r[1] for r in rows)
        new_rows = [r for r in rows if uc[r[0]] >= min_user_inter and ic[r[1]] >= min_item_inter]
        if len(new_rows) != len(rows):
            rows = new_rows
            changed = True
    return rows


def build_user_sequences(rows, dedup_user_item: bool = True):
    by_user_raw: Dict[str, List[Tuple[str, float, int, str]]] = defaultdict(list)
    for u, i, r, ts, review in rows:
        by_user_raw[u].append((i, r, ts, review))

    by_user: Dict[str, List[Tuple[str, float, int, str]]] = {}
    for u, seq in by_user_raw.items():
        seq.sort(key=lambda x: (x[2], x[0]))
        if dedup_user_item:
            seen = set()
            deduped = []
            for item, rating, ts, review in seq:
                if item in seen:
                    continue
                seen.add(item)
                deduped.append((item, rating, ts, review))
            seq = deduped
        if len(seq) >= 3:
            by_user[u] = seq
    return by_user


def build_mappings(by_user):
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
    train_review_records_by_item: Dict[int, List[Tuple[str, float]]] = defaultdict(list)
    train_reviews_by_item: Dict[int, List[str]] = defaultdict(list)
    train_ratings_by_item: Dict[int, List[float]] = defaultdict(list)

    for u_raw, seq in by_user.items():
        if len(seq) < 3:
            continue
        uid = user2id[u_raw]
        ids = [item2id[i] for i, _, _, _ in seq]
        train_seq[uid] = ids[:-2]
        val_item[uid] = ids[-2]
        test_item[uid] = ids[-1]
        for raw_i, rating, _, review in seq[:-2]:
            iid = item2id[raw_i]
            if review:
                train_reviews_by_item[iid].append(review)
                train_review_records_by_item[iid].append((review, rating))
            train_ratings_by_item[iid].append(rating)
    return train_seq, val_item, test_item, train_reviews_by_item, train_review_records_by_item, train_ratings_by_item


# -----------------------------------------------------------------------------
# Text profile and encoders
# -----------------------------------------------------------------------------

STEAM_STOPWORDS = {
    'game', 'games', 'play', 'played', 'playing', 'player', 'players', 'steam', 'really', 'very', 'just',
    'much', 'many', 'more', 'most', 'good', 'great', 'best', 'bad', 'fun', 'nice', 'awesome', 'love',
    'like', 'get', 'got', 'gets', 'getting', 'would', 'could', 'should', 'will', 'can', 'cant', "can't",
    'dont', "don't", 'doesnt', "doesn't", 'didnt', "didn't", 'one', 'thing', 'stuff', 'time', 'hours',
    'recommend', 'recommended', 'worth', 'buy', 'bought', 'money', 'price', 'better', 'still', 'even',
    'also', 'make', 'makes', 'made', 'lot', 'lots', 'bit', 'little', 'try', 'tried', 'using', 'used',
    'new', 'old', 'ever', 'every', 'anything', 'something', 'everything', 'people', 'friends', 'server',
    'servers', 'version', 'update', 'updates', 'early', 'access'
}

GAME_DOMAIN_TERMS = {
    'action', 'adventure', 'rpg', 'role', 'strategy', 'simulation', 'simulator', 'casual', 'indie', 'sports',
    'racing', 'shooter', 'fps', 'tps', 'mmo', 'mmorpg', 'roguelike', 'roguelite', 'survival', 'horror',
    'zombie', 'zombies', 'puzzle', 'platformer', 'sandbox', 'open-world', 'open', 'world', 'story', 'campaign',
    'singleplayer', 'single-player', 'multiplayer', 'co-op', 'coop', 'pvp', 'pve', 'online', 'offline',
    'combat', 'gunplay', 'shooting', 'weapons', 'crafting', 'building', 'base', 'loot', 'grinding', 'progression',
    'leveling', 'levels', 'quests', 'mission', 'missions', 'graphics', 'visuals', 'art', 'soundtrack', 'music',
    'atmosphere', 'controls', 'controller', 'keyboard', 'mouse', 'difficulty', 'hard', 'challenging', 'replayability',
    'replayable', 'modding', 'mods', 'workshop', 'optimization', 'performance', 'bugs', 'buggy', 'crash', 'crashes',
    'lag', 'pay-to-win', 'microtransactions', 'dlc', 'storyline', 'characters', 'anime', 'turn-based', 'real-time',
    'tactical', 'stealth', 'parkour', 'vr', 'card', 'deck', 'management', 'economy', 'city', 'colony', 'space',
    'fantasy', 'sci-fi', 'medieval', 'war', 'military', 'naval', 'driving', 'flight', 'rhythm'
}

POS_MARKERS = {
    'addictive', 'replayable', 'immersive', 'polished', 'smooth', 'balanced', 'challenging', 'creative',
    'atmospheric', 'beautiful', 'funny', 'relaxing', 'deep', 'strategic', 'satisfying', 'responsive',
    'stable', 'optimized', 'cooperative', 'engaging', 'unique', 'well-written', 'moddable'
}

NEG_MARKERS = {
    'buggy', 'broken', 'crashes', 'crash', 'laggy', 'lag', 'grindy', 'repetitive', 'boring', 'unbalanced',
    'clunky', 'unfinished', 'empty', 'toxic', 'overpriced', 'pay-to-win', 'p2w', 'poorly', 'badly',
    'frustrating', 'confusing', 'shallow', 'short', 'dated', 'unoptimized', 'microtransactions'
}


def limit_tokens(text: str, max_tokens: int) -> str:
    toks = re.findall(r'\S+', text)
    if len(toks) <= max_tokens:
        return text.strip()
    return ' '.join(toks[:max_tokens]).strip()


def split_sentences(text: str) -> List[str]:
    text = clean_review_text(text)
    parts = re.split(r'(?<=[.!?])\s+|\n+|\s{2,}', text)
    out = []
    for s in parts:
        s = s.strip(' -*_#\t\r\n')
        words = re.findall(r"[A-Za-z][A-Za-z0-9'\-]*", s)
        if 5 <= len(words) <= 42:
            out.append(s)
    return out


def tokenize(text: str) -> List[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9'\-]*", text)]


def clean_phrase(words: List[str]) -> str:
    words = [w.lower().strip("'\"") for w in words if w]
    words = [w for w in words if len(w) > 2 and w not in STEAM_STOPWORDS]
    if not words or len(words) > 4:
        return ''
    if not any(w in GAME_DOMAIN_TERMS or w in POS_MARKERS or w in NEG_MARKERS for w in words):
        return ''
    return ' '.join(words)


def extract_aspects(review_records: List[Tuple[str, float]], top_k: int = 10, positive: bool = True) -> List[str]:
    if top_k <= 0:
        return []
    cnt = Counter()
    marker = POS_MARKERS if positive else NEG_MARKERS
    for review, rating in review_records:
        for sent in split_sentences(review):
            toks = tokenize(sent)
            if not toks:
                continue
            # Sentence polarity: explicit markers or all positive records by default.
            has_pos = any(t in POS_MARKERS for t in toks)
            has_neg = any(t in NEG_MARKERS for t in toks)
            if positive and has_neg and not has_pos:
                continue
            if (not positive) and not has_neg:
                continue
            # Unigrams.
            for t in toks:
                if t in GAME_DOMAIN_TERMS or t in marker:
                    phrase = clean_phrase([t])
                    if phrase:
                        cnt[phrase] += 2
            # Bigrams/trigrams around domain terms.
            for n in (2, 3):
                for i in range(len(toks) - n + 1):
                    phrase = clean_phrase(toks[i:i+n])
                    if phrase:
                        cnt[phrase] += 1
    # Prefer concrete multi-word terms, then frequency.
    items = sorted(cnt.items(), key=lambda x: (-(x[1] + 0.15 * len(x[0].split())), x[0]))
    out = []
    for p, _ in items:
        if p not in out:
            out.append(p)
        if len(out) >= top_k:
            break
    return out




def infer_game_type(meta: Dict[str, str]) -> str:
    """Infer a compact game/product type from Steam genres and tags.

    This mirrors the Beauty preprocessor's product_type field, but uses Steam
    genres/tags instead of Amazon category tails. The result is intentionally
    short and stable, e.g., "fps shooter", "puzzle platformer", "open-world rpg".
    """
    title = normalize_text(meta.get('title', ''))
    genres = normalize_text(meta.get('genres', ''))
    tags = normalize_text(meta.get('tags', ''))
    text = f"{title} {genres} {tags}".lower()
    priority = [
        ('visual novel', ['visual novel']),
        ('tower defense', ['tower defense']),
        ('turn-based strategy', ['turn-based strategy', 'turn based strategy']),
        ('real-time strategy', ['real-time strategy', 'rts']),
        ('fps shooter', ['fps', 'first-person', 'first person', 'shooter']),
        ('third-person shooter', ['third-person shooter', 'third person shooter']),
        ('puzzle platformer', ['puzzle-platformer', 'puzzle platformer']),
        ('platformer', ['platformer']),
        ('open-world rpg', ['open world', 'rpg']),
        ('action rpg', ['action rpg']),
        ('role-playing game', ['rpg', 'role-playing', 'role playing']),
        ('survival horror', ['survival horror']),
        ('survival game', ['survival']),
        ('sandbox game', ['sandbox']),
        ('simulation game', ['simulation', 'simulator']),
        ('strategy game', ['strategy']),
        ('racing game', ['racing']),
        ('sports game', ['sports']),
        ('casual puzzle game', ['casual', 'puzzle']),
        ('adventure game', ['adventure']),
        ('action game', ['action']),
        ('indie game', ['indie']),
    ]
    for label, keys in priority:
        if all(k in text for k in keys[:1]) and any(k in text for k in keys):
            return label
    # Fallback: first non-generic genre.
    parts = [x.strip() for x in re.split(r',|>|;', genres) if x.strip()]
    for g in parts:
        low = g.lower()
        if low not in {'indie', 'casual', 'free to play', 'early access'}:
            return g[:80]
    return parts[0][:80] if parts else ''


def unique_keep_order(items: List[str], max_n: int) -> List[str]:
    out = []
    for x in items:
        x = normalize_text(x).strip().strip(',').lower()
        if not x or x in out:
            continue
        if x in STEAM_STOPWORDS or len(x) < 3:
            continue
        out.append(x)
        if len(out) >= max_n:
            break
    return out

def build_game_profile_text(
    meta: Dict[str, str],
    review_records: List[Tuple[str, float]],
    avg_like: float,
    top_keywords: int,
    max_text_tokens: int,
    include_review_sentences: bool = False,
    steam_profile_style: str = 'beauty',
) -> str:
    pos_aspects = extract_aspects(review_records, top_k=top_keywords, positive=True)
    neg_aspects = extract_aspects(review_records, top_k=max(3, top_keywords // 2), positive=False)

    lines = []
    def add(name: str, value: str):
        value = normalize_text(value)
        if value and value.lower() not in {'nan', 'none', 'null', 'unknown'}:
            lines.append(f'{name}: {value}.')

    if steam_profile_style == 'beauty':
        # Beauty-style compact profile.  This is intentionally aligned with the
        # Amazon Beauty preprocessor: Title / Category / Brand / Product type /
        # Average rating / Key attributes / Positive aspects / Negative aspects.
        product_type = infer_game_type(meta)
        tags = [x.strip() for x in normalize_text(meta.get('tags', '')).split(',') if x.strip()]
        genres = [x.strip() for x in normalize_text(meta.get('genres', '')).split(',') if x.strip()]
        key_attrs = unique_keep_order([product_type] + tags[:8] + genres[:4] + pos_aspects[:6], max(6, min(10, top_keywords)))
        dev_pub = ', '.join(x for x in [normalize_text(meta.get('developer', '')), normalize_text(meta.get('publisher', ''))] if x)

        add('Title', meta.get('title', ''))
        add('Category', meta.get('genres', '') or meta.get('tags', ''))
        add('Brand', dev_pub)
        add('Product type', product_type)
        lines.append(f'Average rating: {avg_like:.2f}.')
        if key_attrs:
            lines.append('Key attributes: ' + ', '.join(key_attrs) + '.')
        if pos_aspects:
            lines.append('Positive aspects: ' + ', '.join(pos_aspects[:top_keywords]) + '.')
        if neg_aspects:
            lines.append('Negative aspects: ' + ', '.join(neg_aspects[:max(3, top_keywords // 2)]) + '.')
    else:
        # Original Steam-style profile.
        add('Game title', meta.get('title', ''))
        add('Genres', meta.get('genres', ''))
        add('Tags', meta.get('tags', ''))
        add('Specs', meta.get('specs', ''))
        add('Developer', meta.get('developer', ''))
        add('Publisher', meta.get('publisher', ''))
        add('Release date', meta.get('release_date', ''))
        add('Price', meta.get('price', ''))
        lines.append(f'Average train recommend score: {avg_like:.2f}.')
        if pos_aspects:
            lines.append('Positive gameplay aspects: ' + ', '.join(pos_aspects[:top_keywords]) + '.')
        if neg_aspects:
            lines.append('Negative gameplay aspects: ' + ', '.join(neg_aspects[:max(3, top_keywords // 2)]) + '.')

    if include_review_sentences:
        # For debugging only; long raw reviews often hurt retrieval quality.
        sample = []
        for review, _ in review_records[:3]:
            sents = split_sentences(review)
            if sents:
                sample.append(limit_tokens(sents[0], 20))
        if sample:
            lines.append('Representative reviews: ' + ' | '.join(sample) + '.')

    if len(lines) <= 1 and review_records:
        # Fallback when metadata is missing and aspects are sparse.
        text = ' '.join(r for r, _ in review_records[:8])
        lines.append('Review text: ' + limit_tokens(text, 80) + '.')
    return limit_tokens(' '.join(lines), max_text_tokens)


# Encoders are copied in lightweight form from the existing dataprocess pipeline.

def stable_hash(text: str, seed: int = 2025) -> int:
    import hashlib
    h = hashlib.blake2b(f'{seed}:{text}'.encode('utf-8'), digest_size=8).digest()
    return int.from_bytes(h, byteorder='little', signed=False)


def simple_hash_embeddings(texts: List[str], dim: int = 256, seed: int = 2025) -> np.ndarray:
    out = np.zeros((len(texts), dim), dtype=np.float32)
    token_re = re.compile(r'[A-Za-z0-9_\-]+')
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
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
    return out


def semantic_hash_embeddings(texts: List[str], dim: int = 256, seed: int = 2025) -> np.ndarray:
    try:
        from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
        from sklearn.decomposition import TruncatedSVD
        from scipy.sparse import hstack
        word_vec = HashingVectorizer(
            n_features=2**18, alternate_sign=True, norm=None,
            analyzer='word', ngram_range=(1, 3), stop_words='english', lowercase=True,
        )
        char_vec = HashingVectorizer(
            n_features=2**18, alternate_sign=True, norm=None,
            analyzer='char_wb', ngram_range=(3, 5), lowercase=True,
        )
        X_word = word_vec.transform(texts)
        X_char = char_vec.transform(texts) * 0.25
        X = hstack([X_word, X_char], format='csr')
        X = TfidfTransformer(norm='l2', sublinear_tf=True).fit_transform(X)
        n_comp = min(dim, max(2, min(X.shape) - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=seed)
        emb = svd.fit_transform(X).astype(np.float32)
        if n_comp < dim:
            emb = np.concatenate([emb, np.zeros((emb.shape[0], dim - n_comp), dtype=np.float32)], axis=1)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
        return emb
    except Exception as e:
        print(f'[WARN] semantic_hash failed: {e}. Falling back to simple hash.')
        return simple_hash_embeddings(texts, dim=dim, seed=seed)


def tfidf_embeddings(texts: List[str], dim: int = 256, seed: int = 2025) -> np.ndarray:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        vec = TfidfVectorizer(max_features=80000, min_df=2, stop_words='english', ngram_range=(1, 2))
        X = vec.fit_transform(texts)
        n_comp = min(dim, max(2, min(X.shape) - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=seed)
        emb = svd.fit_transform(X).astype(np.float32)
        if n_comp < dim:
            emb = np.concatenate([emb, np.zeros((emb.shape[0], dim - n_comp), dtype=np.float32)], axis=1)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
        return emb
    except Exception as e:
        print(f'[WARN] tfidf failed: {e}. Falling back to semantic_hash.')
        return semantic_hash_embeddings(texts, dim=dim, seed=seed)


def sentence_transformer_embeddings(texts: List[str], dim: int, sentence_model: str | None, seed: int = 2025) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(sentence_model or 'sentence-transformers/all-MiniLM-L6-v2')
        emb = model.encode(texts, batch_size=128, show_progress_bar=True, normalize_embeddings=True)
        emb = np.asarray(emb, dtype=np.float32)
        if emb.shape[1] != dim:
            rng = np.random.default_rng(seed)
            proj = rng.normal(0, 1.0 / math.sqrt(emb.shape[1]), size=(emb.shape[1], dim)).astype(np.float32)
            emb = emb @ proj
            emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
        return emb.astype(np.float32)
    except Exception as e:
        print(f'[WARN] sentence-transformers failed: {e}. Falling back to tfidf.')
        return tfidf_embeddings(texts, dim=dim, seed=seed)


def build_text_embeddings(texts: List[str], dim: int, encoder: str, sentence_model: str | None, seed: int = 2025) -> np.ndarray:
    encoder = encoder.lower()
    if encoder == 'sentence-transformers':
        return sentence_transformer_embeddings(texts, dim=dim, sentence_model=sentence_model, seed=seed)
    if encoder == 'tfidf':
        return tfidf_embeddings(texts, dim=dim, seed=seed)
    if encoder == 'semantic_hash':
        return semantic_hash_embeddings(texts, dim=dim, seed=seed)
    return simple_hash_embeddings(texts, dim=dim, seed=seed)


def topm_priors(train_seq: Dict[int, List[int]], item_emb: np.ndarray, top_m: int, batch_users: int = 256) -> np.ndarray:
    num_users = max(train_seq.keys())
    num_items = item_emb.shape[0] - 2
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
                v /= np.linalg.norm(v) + 1e-12
            else:
                v = np.zeros((item_emb.shape[1],), dtype=np.float32)
            uvecs.append(v)
        U = np.vstack(uvecs).astype(np.float32)
        scores = U @ valid_item_emb.T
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


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reviews_path', required=True, help='Path to Steam review JSON/JSON.GZ, e.g. australian_user_reviews.json.gz')
    ap.add_argument('--meta_path', default=None, help='Optional Steam metadata JSON/JSON.GZ, e.g. steam_games.json.gz')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--min_user_inter', type=int, default=5)
    ap.add_argument('--min_item_inter', type=int, default=5)
    ap.add_argument('--include_not_recommended', action='store_true', help='Default keeps recommend=True only. Enable this to keep false recommendations as interactions.')
    ap.add_argument('--max_review_chars', type=int, default=700)
    ap.add_argument('--max_item_reviews', type=int, default=30)
    ap.add_argument('--max_text_tokens', type=int, default=128)
    ap.add_argument('--top_keywords', type=int, default=10)
    ap.add_argument('--include_review_sentences', action='store_true', help='Include raw representative review snippets in item text; normally keep off.')
    ap.add_argument('--steam_profile_style', choices=['beauty', 'steam'], default='beauty', help='beauty: align profile fields with Amazon Beauty preprocessing; steam: original Steam labels.')
    ap.add_argument('--debug_review_items', type=int, default=50, help='Number of items to dump with raw training review snippets for inspection only.')
    ap.add_argument('--text_encoder', choices=['hash', 'semantic_hash', 'tfidf', 'sentence-transformers'], default='tfidf')
    ap.add_argument('--sentence_model', default=None)
    ap.add_argument('--text_dim', type=int, default=256)
    ap.add_argument('--prior_topm', type=int, default=200)
    ap.add_argument('--seed', type=int, default=2025)
    ap.add_argument('--no_dedup_user_item', action='store_true', help='Do not deduplicate repeated games in a user sequence.')
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    print('Loading Steam reviews...')
    rows = load_steam_reviews(
        args.reviews_path,
        positive_only=not args.include_not_recommended,
        max_review_chars=args.max_review_chars,
    )
    print(f'Raw interactions: {len(rows):,}')
    rows = kcore_filter(rows, args.min_user_inter, args.min_item_inter)
    print(f'After k-core: {len(rows):,}')

    by_user = build_user_sequences(rows, dedup_user_item=not args.no_dedup_user_item)
    # Apply k-core again after user-item dedup because sequence lengths may shrink.
    rows2 = []
    for u, seq in by_user.items():
        for item, rating, ts, review in seq:
            rows2.append((u, item, rating, ts, review))
    rows2 = kcore_filter(rows2, args.min_user_inter, args.min_item_inter)
    by_user = build_user_sequences(rows2, dedup_user_item=not args.no_dedup_user_item)

    user2id, item2id, id2user, id2item = build_mappings(by_user)
    train_seq, val_item, test_item, train_reviews_by_item, train_review_records_by_item, train_ratings_by_item = make_splits(by_user, user2id, item2id)
    num_users, num_items = len(user2id), len(item2id)
    mask_id = num_items + 1
    print(f'Users: {num_users:,}; Items: {num_items:,}')

    print('Loading Steam metadata...')
    meta_raw = load_steam_meta(args.meta_path)
    meta_coverage = sum(1 for raw in item2id.keys() if raw in meta_raw) / max(1, len(item2id))
    print(f'Metadata coverage over observed items: {meta_coverage:.4f}')
    if args.meta_path and meta_coverage < 0.2:
        print('[WARN] Metadata coverage is low. Check whether --meta_path matches Steam game ids.')

    print('Building Steam item profile corpus...')
    item_texts = [''] * (num_items + 2)
    for iid in range(1, num_items + 1):
        raw = id2item[iid]
        meta = meta_raw.get(raw, {})
        records = train_review_records_by_item.get(iid, [])[:args.max_item_reviews]
        avg_like = float(np.mean(train_ratings_by_item[iid])) if iid in train_ratings_by_item else 0.0
        item_texts[iid] = build_game_profile_text(
            meta=meta,
            review_records=records,
            avg_like=avg_like,
            top_keywords=args.top_keywords,
            max_text_tokens=args.max_text_tokens,
            include_review_sentences=args.include_review_sentences,
        )
    item_texts[mask_id] = '[MASK] unknown game'

    sample_path = os.path.join(args.out_dir, 'item_texts_sample.txt')
    with open(sample_path, 'w', encoding='utf-8') as f:
        for iid in range(1, min(num_items, 50) + 1):
            f.write(f'===== Item {iid} / Raw ID {id2item[iid]} =====\n')
            f.write(item_texts[iid] + '\n\n')
    print(f'Saved item text sample to: {sample_path}')

    item_tsv_path = os.path.join(args.out_dir, 'item_texts.tsv')
    with open(item_tsv_path, 'w', encoding='utf-8') as f:
        for iid in range(1, num_items + 1):
            text = item_texts[iid].replace('\t', ' ').replace('\r', ' ').replace('\n', ' ').strip()
            f.write(f'{iid}\t{text}\n')
    print(f'Saved v9 item text TSV to: {item_tsv_path}')

    # This file is for inspection only. It shows raw TRAINING review snippets used
    # to extract aspects, without adding them to item_text_emb unless
    # --include_review_sentences is explicitly enabled.
    review_debug_path = os.path.join(args.out_dir, 'item_reviews_debug_sample.txt')
    with open(review_debug_path, 'w', encoding='utf-8') as f:
        for iid in range(1, min(num_items, args.debug_review_items) + 1):
            f.write(f'===== Item {iid} / Raw ID {id2item[iid]} =====\n')
            meta = meta_raw.get(id2item[iid], {})
            title = normalize_text(meta.get('title', ''))
            if title:
                f.write(f'Game title: {title}\n')
            records = train_review_records_by_item.get(iid, [])[:5]
            if not records:
                f.write('[No training review text for this item after leave-one-out/k-core filtering.]\n\n')
                continue
            for ridx, (review, rating) in enumerate(records, start=1):
                review_short = limit_tokens(clean_review_text(review), 60)
                f.write(f'Review {ridx} | recommend_score={rating:.1f}: {review_short}\n')
            f.write('\n')
    print(f'Saved raw review debug sample to: {review_debug_path}')

    print('Encoding item texts...')
    text_emb = build_text_embeddings(item_texts, dim=args.text_dim, encoder=args.text_encoder, sentence_model=args.sentence_model, seed=args.seed)
    if text_emb.shape[0] != num_items + 2:
        raise RuntimeError(f'Unexpected embedding shape: {text_emb.shape}, expected {num_items + 2}')
    text_emb[0] = 0.0
    text_emb[mask_id] = 0.0

    print('Building user review priors q_rev top-M...')
    prior_topm = topm_priors(train_seq, text_emb, top_m=args.prior_topm)

    processed = {
        'num_users': num_users,
        'num_items': num_items,
        'pad_id': 0,
        'mask_id': mask_id,
        'train_seq': train_seq,
        'val_item': val_item,
        'test_item': test_item,
        'user2id': user2id,
        'item2id': item2id,
        'id2user': id2user,
        'id2item': id2item,
        'args': vars(args),
    }
    with open(os.path.join(args.out_dir, 'processed.pkl'), 'wb') as f:
        pickle.dump(processed, f)
    np.save(os.path.join(args.out_dir, 'item_text_emb.npy'), text_emb.astype(np.float32))
    np.save(os.path.join(args.out_dir, 'user_prior_topm.npy'), prior_topm.astype(np.int64))

    seq_lens = [len(v) for v in train_seq.values()]
    density = len(rows2) / max(1, num_users * num_items)
    stats = {
        'dataset': 'steam',
        'interactions_after_kcore_and_dedup': len(rows2),
        'num_users': num_users,
        'num_items': num_items,
        'avg_train_seq_len': float(np.mean(seq_lens)) if seq_lens else 0.0,
        'avg_full_seq_len_before_loo': float(np.mean([len(v) for v in by_user.values()])) if by_user else 0.0,
        'density': float(density),
        'min_user_inter': args.min_user_inter,
        'min_item_inter': args.min_item_inter,
        'positive_only': not args.include_not_recommended,
        'metadata_coverage': float(meta_coverage),
        'text_encoder': args.text_encoder,
        'text_dim': args.text_dim,
        'prior_topm': int(prior_topm.shape[1]),
        'max_text_tokens': args.max_text_tokens,
        'top_keywords': args.top_keywords,
    }
    with open(os.path.join(args.out_dir, 'stats.json'), 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f'Saved processed files to: {args.out_dir}')


if __name__ == '__main__':
    main()
