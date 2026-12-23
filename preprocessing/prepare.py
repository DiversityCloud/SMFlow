"""Prepare TextFM splits, item profiles and semantic features."""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
from pathlib import Path

import numpy as np

import build_llm_bridge_features as bridge


ROOT = Path(__file__).resolve().parents[1]
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CORES = {"video": 5, "movies": 5, "yelp": 9, "steam": 11}
INPUTS = ("processed.pkl", "item_texts.tsv")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=CORES)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reviews", type=Path, help="Review records, one per line, optionally gzip")
    mode.add_argument("--features-only", type=Path, metavar="DIR",
                      help="Read a trusted processed.pkl and item_texts.tsv from DIR")
    p.add_argument("--metadata", type=Path, help="Product, business or game metadata")
    p.add_argument("--model-dir", type=Path, help="Offline all-MiniLM-L6-v2 snapshot (CPU)")
    p.add_argument("--profiles-only", action="store_true",
                   help="Stop after the split and profiles, before running MiniLM")
    p.add_argument("--output-dir", type=Path, help="New directory for all generated files")
    a = p.parse_args()
    a.output_dir = a.output_dir or ROOT / "data" / "processed" / f"{a.dataset}_v9"
    if a.output_dir.exists() or a.output_dir.is_symlink():
        p.error(f"Refusing to overwrite {a.output_dir}. Choose a new --output-dir.")
    if a.features_only:
        if a.metadata or a.profiles_only:
            p.error("--features-only does not accept --metadata or --profiles-only")
        files = [a.features_only / name for name in INPUTS]
    else:
        if not a.metadata:
            p.error("--reviews requires the matching --metadata")
        files = [a.reviews, a.metadata]
    if a.model_dir:
        if a.profiles_only:
            p.error("--profiles-only does not require --model-dir")
        files += [a.model_dir / name for name in ("config.json", "model.safetensors", "tokenizer.json")]
    for file in files:
        if not file.is_file():
            p.error(f"Required file missing: {file}")
    if not a.profiles_only and not a.model_dir:
        from importlib.util import find_spec
        if find_spec("sentence_transformers") is None:
            p.error("Provide --model-dir for offline encoding or install sentence-transformers.")
    return a


def load_histories(a, core):
    """Use the original loaders and retain their user iteration order."""
    if a.dataset == "steam":
        import dataprocess_steam_beauty_style as module
        rows = module.load_steam_reviews(str(a.reviews), positive_only=True, max_review_chars=700)
        rows = module.kcore_filter(rows, core, core)
        histories = module.build_user_sequences(rows, dedup_user_item=True)
        del rows
        # The second k-core pass removes users/items that fall below 11 after deduplication.
        rows = [(user, *event) for user, events in histories.items() for event in events]
        del histories
        rows = module.kcore_filter(rows, core, core)
        return module, module.build_user_sequences(rows, dedup_user_item=True)
    import dataprocess_review_profile_universal as module
    threshold = 4.0 if a.dataset == "yelp" else 0.0
    rows = module.load_interactions(str(a.reviews), threshold, max_review_chars=500)
    rows = module.kcore_filter(rows, core, core)
    return module, module.deduplicate_sort(rows)


def make_profiles(a):
    core = CORES[a.dataset]
    steam = a.dataset == "steam"
    kind = a.dataset if a.dataset in {"yelp", "steam"} else "amazon"
    print(f"Reading {a.dataset} reviews and applying the {core}-core filter", flush=True)
    mod, histories = load_histories(a, core)
    if not histories:
        raise ValueError(f"No histories remain after filtering. Check the {a.dataset} release and schema.")
    users, items, id2user, id2item = mod.build_mappings(histories)
    parts = mod.make_splits(histories, users, items)
    train, val, test = parts[:3]
    records, ratings = parts[4], parts[-1]
    del histories, parts
    n_users, n_items = len(users), len(items)
    settings = dict(dataset=a.dataset, dataset_type=kind, min_user_inter=core, min_item_inter=core,
                    max_item_reviews=30 if steam else 20, max_review_chars=700 if steam else 500,
                    top_keywords=10 if steam else 8, max_text_tokens=128)
    if steam:
        settings.update(positive_only=True, dedup_user_item=True)
    else:
        settings["min_rating"] = 4 if kind == "yelp" else 0
    data = dict(num_users=n_users, num_items=n_items, pad_id=0, mask_id=n_items + 1,
                user2id=users, item2id=items, id2user=id2user, id2item=id2item,
                train_seq=train, val_item=val, test_item=test, args=settings)
    meta = (mod.load_steam_meta if steam else mod.load_meta)(str(a.metadata))
    matched = sum(key in meta for key in items)
    print(f"{n_users} users, {n_items} items, metadata coverage {matched / n_items:.2%}", flush=True)
    if not matched:
        raise ValueError("No metadata IDs match the filtered items. Check the dataset and release.")
    with (a.output_dir / "item_texts.tsv").open("x", encoding="utf-8", newline="\n") as f:
        for iid in range(1, n_items + 1):
            fields = dict(meta=meta.get(id2item[iid], {}),
                          review_records=records.get(iid, [])[:settings["max_item_reviews"]],
                          top_keywords=settings["top_keywords"], max_text_tokens=128)
            avg = float(np.mean(ratings[iid])) if iid in ratings else 0.0
            if steam:
                text = mod.build_game_profile_text(**fields, avg_like=avg)
            else:
                text = mod.build_item_profile_text(**fields, avg_rating=avg, dataset_type=kind,
                                                   top_review_sentences=0)
            clean = text.replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()
            if not clean:
                raise ValueError(f"Empty text for item {iid}. Check metadata coverage.")
            f.write(f"{iid}\t{clean}\n")
    with (a.output_dir / "processed.pkl").open("xb") as f:
        pickle.dump(data, f, protocol=4)
    return data


class SplitReader(pickle.Unpickler):
    """The native split format uses only primitive Python values and containers."""
    def find_class(self, module, name):
        raise pickle.UnpicklingError("Unexpected class in processed.pkl")


def read_profiles(folder, data):
    n_users, n_items = data["num_users"], data["num_items"]
    if min(n_users, n_items) < 1:
        raise ValueError("An empty split cannot be encoded.")
    train, val, test = (data[key] for key in ("train_seq", "val_item", "test_item"))
    for rows in (train, val, test):
        if len(rows) != n_users or any(i not in rows for i in range(1, n_users + 1)):
            raise ValueError("User IDs must run from 1 to num_users in every split.")
    for uid, history in train.items():
        if not history or not all(1 <= i <= n_items for i in (*history, val[uid], test[uid])):
            raise ValueError(f"Empty training history or invalid item ID for user {uid}.")
    texts = ["[PAD]"]
    with (folder / "item_texts.tsv").open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            key, _, text = line.partition("\t")
            if key != str(i) or not text.strip():
                raise ValueError(f"Expected an ordered item ID and profile on line {i}.")
            texts.append(text.strip())
    if len(texts) != n_items + 1:
        raise ValueError("Item count in processed.pkl and item_texts.tsv differs.")
    return texts


def make_features(a, data, texts):
    if a.model_dir:
        from offline_minilm import encode_items
        raw = encode_items(texts, a.model_dir)
    else:
        raw = bridge.encode_texts_sentence_transformer(texts, MODEL, batch_size=64)
    item = bridge.l2_normalize(raw)
    del raw
    if item.shape != (len(texts), 384) or not np.allclose(np.linalg.norm(item, axis=1), 1):
        raise ValueError("Invalid MiniLM vector dimensions or norms.")
    train, n_users = data["train_seq"], data["num_users"]
    user = bridge.build_user_sem_from_history(train, item, n_users, max_history=50)
    prior = bridge.build_topm(user, item, train, topm=100, exclude_train_seen=False, block_size=192)
    if not np.isfinite(user).all() or prior.min() < 1 or prior.max() > data["num_items"]:
        raise ValueError("User vectors or candidate IDs failed validation.")
    outputs = {"item_sem_emb.npy": item, "user_sem_emb.npy": user, "user_prior_topm_llm.npy": prior}
    for name, values in outputs.items():
        with (a.output_dir / name).open("xb") as f:
            np.save(f, values, allow_pickle=False)
    info = dict(dataset=a.dataset, model_name=MODEL, num_users=n_users, num_items=data["num_items"],
                backend="offline_cpu" if a.model_dir else "sentence_transformers",
                topm=prior.shape[1], max_history=50, exclude_train_seen=False, item_dim=384,
                outputs=list(outputs))
    with (a.output_dir / "llm_bridge_meta.json").open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


def main():
    a = parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=False)
    if a.features_only:
        for name in INPUTS:
            with (a.features_only / name).open("rb") as src, (a.output_dir / name).open("xb") as dst:
                shutil.copyfileobj(src, dst)
        with (a.output_dir / "processed.pkl").open("rb") as f:
            data = SplitReader(f).load()
        if data.get("args", {}).get("dataset", a.dataset) != a.dataset:
            raise ValueError("The supplied split belongs to another dataset.")
    else:
        data = make_profiles(a)
    texts = read_profiles(a.output_dir, data)
    if not a.profiles_only:
        make_features(a, data, texts)
    print(f"Prepared {a.dataset} in {a.output_dir}")


if __name__ == "__main__":
    main()
