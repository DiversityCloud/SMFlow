# Preparing the TextFM datasets

Run `python preprocessing/prepare.py --help` from the repository root. Each command creates a **new** directory. The default is `data/processed/{dataset}_v9`. If that path already exists, pass a fresh `--output-dir`. This also applies to retries after an interruption. Only use a completed run for training.

## From reviews and metadata

Each input contains one record per line. The loaders accept plain or gzip-compressed files and support the Python dictionary literals used by older metadata releases. Replace the example paths with local files. Use the same release for both inputs.

```sh
python preprocessing/prepare.py --dataset video --reviews data/raw/reviews_Video_Games_5.json.gz --metadata data/raw/meta_Video_Games.json.gz --model-dir models/all-MiniLM-L6-v2
python preprocessing/prepare.py --dataset movies --reviews data/raw/reviews_Movies_and_TV_5.json.gz --metadata data/raw/meta_Movies_and_TV.json.gz --model-dir models/all-MiniLM-L6-v2
python preprocessing/prepare.py --dataset yelp --reviews data/raw/yelp_academic_dataset_review.json --metadata data/raw/yelp_academic_dataset_business.json --model-dir models/all-MiniLM-L6-v2
python preprocessing/prepare.py --dataset steam --reviews data/raw/steam_11core_reviews.json.gz --metadata data/raw/steam_games.json.gz --model-dir models/all-MiniLM-L6-v2
```

| Dataset | Input and rating policy | Minimum events per user and per item | Review characters / reviews per item / keywords |
| --- | --- | ---: | ---: |
| video | Amazon 2014 Video Games 5-core, all ratings | 5 | 500 / 20 / 8 |
| movies | Amazon 2014 Movies and TV 5-core, all ratings | 5 | 500 / 20 / 8 |
| yelp | Yelp academic review and business files, at least four stars | 9 | 500 / 20 / 8 |
| steam | Steam review and game records, positive recommendations | 11 | 700 / 30 / 10 |

The loaders apply the user and item thresholds iteratively. Steam keeps the earliest positive interaction for each user and game, then applies the thresholds again. Supply explicit recommendation flags because the Steam loader treats an absent flag as positive. Other Steam releases may yield different counts.

The code sorts raw user and item IDs lexicographically and numbers each set from 1. Histories are ordered by timestamp and then raw item ID. The final interaction is held out for testing, the penultimate interaction for validation. Profiles combine metadata with training reviews. The rating average uses all training ratings for the item. The aspect extractor reads up to the indicated number of nonempty reviews in the original training traversal order. Profiles are capped at 128 whitespace-delimited tokens.

## From a split and item profiles

To separate text preparation from encoding, create the two intermediate files first. If you already have a trusted pair of files, run just the second command with their parent directory as `--features-only`.

```sh
python preprocessing/prepare.py --dataset video --reviews data/raw/reviews_Video_Games_5.json.gz --metadata data/raw/meta_Video_Games.json.gz --profiles-only --output-dir work/video_profiles
python preprocessing/prepare.py --dataset video --features-only work/video_profiles --model-dir models/all-MiniLM-L6-v2 --output-dir work/video_ready
```

This second command copies only `processed.pkl` and `item_texts.tsv` into a new directory and builds three feature arrays there. The input directory is unchanged. Use a trusted native split containing plain Python values. The TSV must be headerless UTF-8, with one ascending integer ID, one tab and one nonempty profile per row. Both files must use the same item mapping. Checking counts and ID ranges alone cannot establish this correspondence.

## Encoder options and resources

Use Python 3.10 or newer with NumPy and tqdm. For offline CPU encoding, install PyTorch 2.0 or newer, tokenizers and safetensors. Point `--model-dir` at a local `sentence-transformers/all-MiniLM-L6-v2` snapshot containing `config.json`, `tokenizer.json` and `model.safetensors`. The offline encoder uses six transformer layers, at most 256 wordpieces including special tokens, masked mean pooling and L2 normalization. It has no network dependency. Omitting `--model-dir` uses the original sentence-transformers backend and may download the model if it is absent from the cache. That option requires the sentence-transformers package.

**Memory use.** The original review loaders retain filtered review strings and interaction tuples in RAM. Sorting, splitting and loading metadata can require several additional gigabytes, particularly for Yelp and Movies. Run one dataset at a time. On a smaller machine, use `--features-only` with an existing split and profiles. The offline encoder processes 512 profiles at a time and candidate retrieval scores 192 users per block.

## Output contract

For \(U\) users and \(I\) items, row 0 is reserved for padding. The user representation is a normalized weighted average over the last 50 training items. Weights increase linearly from 0.5 to 1.0 with recency. The candidate ranking uses cosine similarity and retains previously seen items. Tied scores may produce different candidate orders across numerical backends.

| File | Contents |
| --- | --- |
| `processed.pkl` | ID maps and per-user training, validation and test splits |
| `item_texts.tsv` | Ordered item IDs and profiles |
| `item_sem_emb.npy` | float32 item vectors of shape `(I+1, 384)`, including the encoded `[PAD]` text |
| `user_sem_emb.npy` | float32 user vectors of shape `(U+1, 384)` |
| `user_prior_topm_llm.npy` | int64 candidate IDs of shape `(U+1, min(100, I))` |
| `llm_bridge_meta.json` | Encoder settings and dimensions |

The unified entry point calls the dataset-specific parsing, filtering and profile functions directly. It skips the separate legacy TF-IDF feature stage. The three semantic arrays above are the ones used by the training pipeline. The output files may contain dataset identifiers and derived text. Follow the data provider's redistribution terms when sharing them.
