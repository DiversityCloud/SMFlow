"""Paths and shared checks for the four released TextFM configurations."""

import json
from datetime import datetime, timezone
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATASETS = ("video", "movies", "yelp", "steam")
INPUTS = ("processed.pkl", "item_texts.tsv", "item_sem_emb.npy",
          "user_sem_emb.npy", "user_prior_topm_llm.npy")

# The released parser omits these historical ablation options. Only inactive
# settings can be dropped without changing the behavior of the main model.
INACTIVE = {
    "source_aware_midpoint": False, "soft_midpoint_bridge": False,
    "midpoint_strength": 1.0, "source_rerank_recent": False,
    "source_rerank_gamma": 0.5, "dynamic_recent_source": False,
    "dynamic_source_gamma": 0.5, "dynamic_source_topm": 100,
    "late_fusion": False, "late_fusion_alpha": 0.2,
}


def add_dataset_options(parser):
    parser.add_argument("--dataset", choices=DATASETS, type=str.lower, required=True)
    parser.add_argument("--data-dir", type=Path,
                        help="Folder containing the five input files. Relative overrides "
                             "are resolved from the caller's working directory.")


def configuration(options):
    path = ROOT / "configs" / f"{options.dataset}.json"
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    for name, default in INACTIVE.items():
        if config.pop(name, default) != default:
            raise ValueError(f"Unsupported ablation setting: {name}")
    if (config["item_sem_file"], config["user_sem_file"], config["source_prior_file"]) != INPUTS[2:]:
        raise ValueError("The released model requires the standard semantic filenames")
    folder = (options.data_dir.expanduser() if options.data_dir is not None
              else ROOT / "data" / "processed" / f"{options.dataset}_v9").resolve()
    missing = [name for name in INPUTS if not (folder / name).is_file()
               or not (folder / name).stat().st_size]
    if missing:
        raise ValueError(f"Missing or empty files under {folder}: {', '.join(missing)}")
    config["data_dir"] = str(folder)
    config["semantic_dir"] = None
    return config


def new_output(dataset, purpose, *, create=True):
    """Reserve an unused directory. Never reuse a run or follow redirected outputs."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    location = ROOT / "outputs" / dataset / f"{purpose}_{stamp}_{uuid4().hex[:8]}"
    if location.resolve() != location or location.exists():
        raise ValueError("Output directory exists or contains a redirected path")
    if create:
        location.mkdir(parents=True, exist_ok=False)
    return location
