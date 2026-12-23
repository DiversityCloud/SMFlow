#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build LLM/Semantic features for LLM-guided SB/FM Rec.

Outputs:
- item_sem_emb.npy: normalized semantic item embeddings, shape [num_items+1, d]
- user_sem_emb.npy: normalized user intent embeddings from train_seq only, shape [num_users+1, d]
- user_prior_topm_llm.npy: top-M semantic source anchors for each user, shape [num_users+1, topm]

Input item text formats supported:
1) TSV: item_id<TAB>text
2) JSONL: {"item_id": 123, "text": "..."}
3) Plain TXT: item_id text ...  (first whitespace-separated token is item_id)

Optional user intent text JSONL/TSV can be provided if you already used an LLM to summarize each user's training history.
Otherwise user_sem_emb is the mean of training-history item embeddings.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from typing import Dict, List, Optional

import numpy as np
from tqdm import tqdm


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def load_processed(data_dir: str) -> dict:
    with open(os.path.join(data_dir, "processed.pkl"), "rb") as f:
        return pickle.load(f)


def read_text_map(path: Optional[str], id_key: str = "item_id") -> Dict[int, str]:
    if not path:
        return {}
    out: Dict[int, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                obj = json.loads(line)
                iid = int(obj.get(id_key, obj.get("id", obj.get("user_id"))))
                text = str(obj.get("text", obj.get("summary", obj.get("description", ""))))
            elif "\t" in line:
                a, b = line.split("\t", 1)
                iid, text = int(a), b
            else:
                parts = line.split(maxsplit=1)
                if len(parts) == 1:
                    continue
                iid, text = int(parts[0]), parts[1]
            out[iid] = text
    return out


def encode_texts_sentence_transformer(texts: List[str], model_name: str, batch_size: int) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    emb = model.encode(texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
    return np.asarray(emb, dtype=np.float32)


def encode_texts_tfidf(texts: List[str], dim: int) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=1)
    x = vec.fit_transform(texts)
    dim = min(int(dim), max(2, min(x.shape) - 1))
    svd = TruncatedSVD(n_components=dim, random_state=2025)
    emb = svd.fit_transform(x).astype(np.float32)
    return l2_normalize(emb)


def encode_texts(texts: List[str], backend: str, model_name: str, batch_size: int, tfidf_dim: int) -> np.ndarray:
    if backend == "sentence_transformer":
        return encode_texts_sentence_transformer(texts, model_name, batch_size)
    if backend == "tfidf":
        return encode_texts_tfidf(texts, tfidf_dim)
    raise ValueError(backend)


def build_user_sem_from_history(train_seq: Dict[int, List[int]], item_emb: np.ndarray, num_users: int, max_history: int) -> np.ndarray:
    dim = item_emb.shape[1]
    user_emb = np.zeros((num_users + 1, dim), dtype=np.float32)
    for u, seq in tqdm(train_seq.items(), desc="build user intent from train history"):
        hist = [int(x) for x in seq[-max_history:] if 1 <= int(x) < item_emb.shape[0]]
        if hist:
            # Recent items receive slightly larger weights.
            w = np.linspace(0.5, 1.0, num=len(hist), dtype=np.float32)
            emb = item_emb[np.asarray(hist, dtype=np.int64)]
            user_emb[int(u)] = (emb * w[:, None]).sum(axis=0) / max(w.sum(), 1e-12)
    return l2_normalize(user_emb)


def build_topm(user_emb: np.ndarray, item_emb: np.ndarray, train_seq: Dict[int, List[int]], topm: int, exclude_train_seen: bool, block_size: int = 1024) -> np.ndarray:
    num_users = user_emb.shape[0] - 1
    num_items = item_emb.shape[0] - 1
    topm = min(int(topm), num_items)
    out = np.zeros((num_users + 1, topm), dtype=np.int64)
    item_mat = item_emb[1:]
    for start in tqdm(range(1, num_users + 1, block_size), desc="semantic topM prior"):
        end = min(num_users + 1, start + block_size)
        scores = user_emb[start:end] @ item_mat.T
        if exclude_train_seen:
            for row, u in enumerate(range(start, end)):
                for it in train_seq.get(u, []):
                    it = int(it)
                    if 1 <= it <= num_items:
                        scores[row, it - 1] = -1e9
        idx = np.argpartition(-scores, kth=topm - 1, axis=1)[:, :topm]
        row_scores = np.take_along_axis(scores, idx, axis=1)
        order = np.argsort(-row_scores, axis=1)
        idx = np.take_along_axis(idx, order, axis=1) + 1
        out[start:end] = idx.astype(np.int64)
    # user 0 is padding; fill with popular-like simple ids.
    out[0] = np.arange(1, topm + 1, dtype=np.int64)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--item_text_path", required=True)
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--user_intent_text_path", default=None,
                    help="Optional JSONL/TSV of user_id -> LLM summary text. If omitted, user intent is mean train-history item embeddings.")
    ap.add_argument("--backend", choices=["sentence_transformer", "tfidf"], default="sentence_transformer")
    ap.add_argument("--model_name", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--tfidf_dim", type=int, default=256)
    ap.add_argument("--topm", type=int, default=100)
    ap.add_argument("--max_history", type=int, default=50)
    ap.add_argument("--exclude_train_seen", action="store_true")
    args = ap.parse_args()

    output_dir = args.output_dir or args.data_dir
    os.makedirs(output_dir, exist_ok=True)
    processed = load_processed(args.data_dir)
    num_items = int(processed["num_items"])
    num_users = int(processed["num_users"])
    train_seq = processed["train_seq"]

    item_text_map = read_text_map(args.item_text_path, id_key="item_id")
    item_texts = ["[PAD]"] + [item_text_map.get(i, f"item {i}") for i in range(1, num_items + 1)]
    item_emb_raw = encode_texts(item_texts, args.backend, args.model_name, args.batch_size, args.tfidf_dim)
    item_emb = l2_normalize(item_emb_raw)
    np.save(os.path.join(output_dir, "item_sem_emb.npy"), item_emb)

    if args.user_intent_text_path:
        user_text_map = read_text_map(args.user_intent_text_path, id_key="user_id")
        user_texts = ["[PAD]"] + [user_text_map.get(u, "") for u in range(1, num_users + 1)]
        # Empty users fall back to item-history text.
        for u in range(1, num_users + 1):
            if not user_texts[u].strip():
                hist = train_seq.get(u, [])[-args.max_history:]
                user_texts[u] = " ".join(item_text_map.get(int(i), f"item {int(i)}") for i in hist)
        user_emb = l2_normalize(encode_texts(user_texts, args.backend, args.model_name, args.batch_size, args.tfidf_dim))
    else:
        user_emb = build_user_sem_from_history(train_seq, item_emb, num_users, args.max_history)
    np.save(os.path.join(output_dir, "user_sem_emb.npy"), user_emb)

    prior = build_topm(user_emb, item_emb, train_seq, args.topm, args.exclude_train_seen)
    np.save(os.path.join(output_dir, "user_prior_topm_llm.npy"), prior)

    meta = {
        "backend": args.backend,
        "model_name": args.model_name,
        "num_users": num_users,
        "num_items": num_items,
        "topm": args.topm,
        "max_history": args.max_history,
        "exclude_train_seen": args.exclude_train_seen,
        "outputs": ["item_sem_emb.npy", "user_sem_emb.npy", "user_prior_topm_llm.npy"],
    }
    with open(os.path.join(output_dir, "llm_bridge_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Saved semantic SB/FM features to {output_dir}")


if __name__ == "__main__":
    main()
