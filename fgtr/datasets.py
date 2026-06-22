"""Dataset helpers: locate a SQLite DB and load the question file for a dataset."""
from __future__ import annotations

import json
from typing import Any, Dict, List

from .config import Config


def db_path_for(cfg: Config, dataset: str, db_id: str) -> str:
    """Resolve ``<db_dir>/<db_id>/<db_id>.sqlite`` for a dataset."""
    db_dir = cfg.resolve(cfg["datasets"][dataset]["db_dir"])
    return str(db_dir / db_id / f"{db_id}.sqlite")


def load_questions(cfg: Config, dataset: str) -> List[Dict[str, Any]]:
    """Load the dataset's question list (JSON array)."""
    path = cfg.resolve(cfg["datasets"][dataset]["questions"])
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
