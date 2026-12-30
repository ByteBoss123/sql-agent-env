"""Load Spider questions as tasks. Databases in the dev split never appear in train."""
from __future__ import annotations
import json
from pathlib import Path
from . import db
from .env import Task


def load_spider(root, split: str, min_rows: int = 1) -> tuple[list[Task], dict]:
    """Return (tasks, dropped counts). Tasks whose reference answer is empty are dropped, because
    any query that returns nothing would score as correct."""
    root = Path(root)
    items = json.loads((root / {"train": "train_spider.json", "dev": "dev.json"}[split]).read_text())
    tasks, dropped = [], {"reference_fails": 0, "reference_empty": 0}
    for i, x in enumerate(items):
        p = root / "database" / x["db_id"] / f"{x['db_id']}.sqlite"
        try:
            _, rows = db.execute(p, x["query"], timeout=10)
        except db.QueryError:
            dropped["reference_fails"] += 1
            continue
        if len(rows) < min_rows or all(v is None for r in rows for v in r):
            dropped["reference_empty"] += 1
            continue
        tasks.append(Task(f"{split}-{i}", x["db_id"], str(p), x["question"], x["query"]))
    return tasks, dropped
