"""Run Stage 2 (cell retrieval) over predicted schema output.

Consumes the JSON produced by ``run_schema_retrieval.py`` (each item carries
``augmented_columns``) and runs range parsing + cell mapping + merge.

Usage:
    python scripts/run_cell_retrieval.py --dataset bird --input outputs/bird_schema.json
"""
import _bootstrap  # noqa: F401

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from fgtr.cell_retrieval import CellRetriever
from fgtr.config import load_config
from fgtr.datasets import db_path_for


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="bird")
    ap.add_argument("--config", default=None)
    ap.add_argument("--input", required=True, help="schema-prediction json (with augmented_columns)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    items = json.loads(Path(args.input).read_text(encoding="utf-8"))

    retriever = CellRetriever(cfg)
    out_path = Path(args.out) if args.out else cfg.resolve(
        f"{cfg['paths']['output_dir']}/{args.dataset}_cell.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for item in tqdm(items, desc=f"cell[{args.dataset}]"):
        db_path = db_path_for(cfg, args.dataset, item["db_id"])
        try:
            cell = retriever.retrieve(
                question=item["question"],
                augmented_columns=item.get("augmented_columns", []),
                db_path=db_path,
                db_name=item["db_id"],
                evidence=item.get("evidence", "") or "",
            )
            results.append({**item, **cell})
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {item.get('db_id')}: {e}")
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()
