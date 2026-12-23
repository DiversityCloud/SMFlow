"""Check archived validation logs and test summaries without requiring data, torch or a GPU."""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("video", "movies", "yelp", "steam")


def rows():
    for ds in DATASETS:
        cfg = json.loads((ROOT / "configs" / (ds+".json")).read_text(encoding="utf-8"))
        folder = ROOT / "results" / ds
        log = [json.loads(line) for line in (folder / "train_log.jsonl").read_text().splitlines() if line.strip()]
        summary = json.loads((folder / "test_metrics.json").read_text())
        if [r["epoch"] for r in log] != list(range(1, len(log)+1)):
            raise ValueError(f"{ds}: unexpected epoch sequence")
        best = max(log, key=lambda r: r["Val_"+cfg["main_metric"]])
        if best["epoch"] != summary["best_epoch"] or not math.isclose(
            best["Val_"+cfg["main_metric"]], summary["best_val"], rel_tol=1e-10
        ):
            raise ValueError(f"{ds}: checkpoint selection disagrees with the log")
        scores = summary["test"]
        for k in cfg["ks"]:
            hr, ndcg, mrr = [scores[f"{metric}@{k}"] for metric in ("HR", "NDCG", "MRR")]
            if not 0 <= mrr <= ndcg <= hr <= 1:
                raise ValueError(f"{ds}: invalid single-target ranking scores at {k}")
            yield [ds, str(best["epoch"]), str(k), *[f"{x*100:.4f}" for x in (hr, ndcg, mrr)]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Write a new CSV without changing the supplied records")
    args = parser.parse_args()
    table = [["dataset", "selected_epoch", "cutoff", "HR_percent", "NDCG_percent", "MRR_percent"], *rows()]
    if args.export:
        with args.export.open("x", encoding="utf-8", newline="") as out:
            csv.writer(out, lineterminator="\n").writerows(table)
        print("Exported", args.export)
    else:
        with (ROOT / "results" / "summary.csv").open(encoding="utf-8", newline="") as f:
            if table != list(csv.reader(f)):
                raise ValueError("Summary CSV differs from the archived test JSON files")
        print("PASS: four validation histories and 16 test rows agree with the archived summaries.")


if __name__ == "__main__":
    main()

