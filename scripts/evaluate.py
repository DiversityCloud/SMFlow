#!/usr/bin/env python3
"""Evaluate a TextFM checkpoint using the original test split and ranking protocol.

    python scripts/evaluate.py --dataset video --checkpoint PATH --smoke
    python scripts/evaluate.py --dataset steam --checkpoint PATH --data-dir /path/to/steam_v9

Smoke mode evaluates four test users on the CPU and prints a diagnostic only.
Full runs save test_metrics.json in a new directory under outputs/<dataset>/.
"""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
from _common import INACTIVE, add_dataset_options, configuration, new_output


def run(options, config):
    import torch
    from torch.utils.data import DataLoader
    from model import RDSBRec
    from train import EvalDataset, eval_collate, evaluate, load_data, set_seed

    if options.smoke:
        torch.set_num_threads(1)
    checkpoint = torch.load(options.checkpoint, map_location="cpu", weights_only=True)
    # Both archived and newly trained checkpoints contain the model and arguments.
    # Do not restore the original machine's data or output paths.
    saved = checkpoint.get("args", {})
    for key, default in INACTIVE.items():
        if saved.get(key, default) != default:
            raise ValueError(f"Unsupported checkpoint ablation: {key}")
    for key in config:
        if key not in {"data_dir", "output_dir", "semantic_dir", "source_prior_file",
                       "item_sem_file", "user_sem_file", "device"} and key in saved:
            config[key] = saved[key]
    args = SimpleNamespace(**config)
    if (args.sequence_only or args.bridge_type != "semantic_midpoint"
            or args.midpoint_mode != "semantic" or not args.recent_sem_midpoint
            or args.no_semantic_condition):
        raise ValueError("Expected a recent-semantic TextFM main-model checkpoint")
    device = torch.device(args.device if not options.smoke and torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    bundle = load_data(args)
    data = bundle.processed
    users, items = int(data["num_users"]), int(data["num_items"])
    item_sem = bundle.item_sem_emb
    user_sem = bundle.user_sem_emb
    prior = bundle.source_prior_topm
    if (item_sem is None or user_sem is None or item_sem.ndim != 2
            or item_sem.shape[0] != items + 1 or user_sem.shape != (users + 1, item_sem.shape[1])
            or prior.ndim != 2 or prior.shape[0] != users + 1 or prior.shape[1] < args.eval_num_sources):
        raise ValueError("Input dimensions do not match the processed dataset")
    model = RDSBRec(num_items=items, hidden_dim=args.hidden_dim, max_seq_len=args.max_seq_len,
                    num_heads=args.num_heads, num_layers=args.num_layers, dropout=args.dropout,
                    tie_output=not args.no_tie_output, sem_dim=item_sem.shape[1],
                    use_flow_head=True, use_semantic_condition=True, use_semantic_midpoint=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    history = data["train_seq"]
    if options.smoke:
        selected = sorted(history)[:4]
        history = {u: history[u] for u in selected}
    test = EvalDataset(history, data["val_item"], data["test_item"], "test", args.max_seq_len)
    expected = min(users, 4) if options.smoke else users
    if not expected or len(test) != expected:
        raise ValueError(f"Expected {expected} test users but found {len(test)}")
    loader = DataLoader(test, batch_size=min(args.eval_batch_size, len(test)), shuffle=False,
                        num_workers=0, pin_memory=device.type == "cuda", collate_fn=eval_collate)
    # train.evaluate implements the original target filtering, source aggregation,
    # recent semantic weighting, history masking and full-catalog ranks.
    with torch.inference_mode():
        metrics = evaluate(model, loader, prior, device, args, user_sem_tensor=None,
                           item_sem_tensor=torch.as_tensor(item_sem, dtype=torch.float32, device=device))
    return {"dataset": options.dataset, "mode": "smoke" if options.smoke else "full",
            "split": "test", "users": len(test), "device": str(device),
            "best_epoch": checkpoint.get("epoch"), "best_val": checkpoint.get("best_metric"),
            "test": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_options(parser)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Path to best_model.pt")
    parser.add_argument("--smoke", action="store_true", help="Test only the first four users")
    options = parser.parse_args()
    try:
        config = configuration(options)
        options.checkpoint = options.checkpoint.expanduser().resolve(strict=True)
        result = run(options, config)
        report = json.dumps(result, indent=2, allow_nan=False)
        if not options.smoke:
            target = new_output(options.dataset, "eval") / "test_metrics.json"
            with target.open("x", encoding="utf-8") as handle:
                handle.write(report + "\n")
            print("Saved evaluation:", target, file=sys.stderr)
        print(report)
    except (OSError, KeyError, ValueError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
