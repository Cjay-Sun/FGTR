"""Run Stage 1 (schema retrieval) over a dataset and report R/P/F2/SR.

Usage:
    python scripts/run_schema_retrieval.py --dataset bird --limit 100
"""
import _bootstrap  # noqa: F401  (sys.path)

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from fgtr.config import load_config
from fgtr.datasets import db_path_for, load_questions
from fgtr.eval import evaluate_schema
from fgtr.schema_retrieval import SchemaRetriever


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="bird")
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None, help="max questions")
    ap.add_argument("--out", default=None, help="output json path")
    args = ap.parse_args()

    cfg = load_config(args.config)
    items = load_questions(cfg, args.dataset)
    if args.limit:
        items = items[: args.limit]

    retriever = SchemaRetriever(cfg)
    out_path = Path(args.out) if args.out else cfg.resolve(
        f"{cfg['paths']['output_dir']}/{args.dataset}_schema.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for item in tqdm(items, desc=f"schema[{args.dataset}]"):
        db_path = db_path_for(cfg, args.dataset, item["db_id"])
        try:
            results.append(retriever.retrieve(item, db_path=db_path))
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {item.get('db_id')}: {e}")
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics = evaluate_schema(results, pred_field="augmented_columns", gold_field="gold_columns")
    print("\n=== Schema Retrieval (augmented) ===")
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in metrics.items()})
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
