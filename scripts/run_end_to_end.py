"""Run the full FGTR pipeline (schema -> cell) over a dataset and report metrics.

Usage:
    python scripts/run_end_to_end.py --dataset bird --limit 100
"""
import _bootstrap  # noqa: F401

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from fgtr import FGTR
from fgtr.config import load_config
from fgtr.datasets import db_path_for, load_questions
from fgtr.eval import evaluate_cells, evaluate_schema


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="bird")
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    items = load_questions(cfg, args.dataset)
    if args.limit:
        items = items[: args.limit]

    fgtr = FGTR(cfg)
    out_path = Path(args.out) if args.out else cfg.resolve(
        f"{cfg['paths']['output_dir']}/{args.dataset}_end2end.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for item in tqdm(items, desc=f"e2e[{args.dataset}]"):
        db_path = db_path_for(cfg, args.dataset, item["db_id"])
        try:
            res = fgtr.run(item, db_path)
            res["gold_subtable"] = item.get("gold_subtable")  # if available, for cell eval
            results.append(res)
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {item.get('db_id')}: {e}")
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Schema Retrieval (augmented) ===")
    print({k: (round(v, 2) if isinstance(v, float) else v)
           for k, v in evaluate_schema(results, "augmented_columns", "gold_columns").items()})
    cell_metrics = evaluate_cells(results)
    if cell_metrics["n"]:
        print("=== Cell Retrieval (rows) ===")
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in cell_metrics.items()})
    else:
        print("(cell eval skipped: no gold_subtable in dataset)")
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
