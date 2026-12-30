"""Read-only, time-limited SQLite execution and result comparison."""
from __future__ import annotations
import re, sqlite3, time
from collections import Counter
from pathlib import Path

MAX_FETCH = 20_000


class QueryError(Exception):
    pass


def execute(path, sql: str, timeout: float = 2.0, limit: int = MAX_FETCH, must_read: bool = False):
    """Run one read-only statement. Returns (columns, rows). Raises QueryError.

    must_read rejects queries that touch no table, such as `SELECT 5`."""
    con = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro&immutable=1", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", "replace")
    ok = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, getattr(sqlite3, "SQLITE_RECURSIVE", 33)}
    seen = []

    def allow(act, a, *rest):
        if act == sqlite3.SQLITE_READ and not str(a).startswith("sqlite_"):
            seen.append(a)
        return sqlite3.SQLITE_OK if act in ok else sqlite3.SQLITE_DENY

    con.set_authorizer(allow)
    end = time.monotonic() + timeout
    con.set_progress_handler(lambda: 1 if time.monotonic() > end else 0, 2000)
    try:
        cur = con.execute(sql)
        if cur.description is None:
            raise QueryError("statement returned no result set")
        if must_read and not seen:
            raise QueryError("query does not read any table")
        rows = cur.fetchmany(limit + 1)
        if len(rows) > limit:
            raise QueryError(f"more than {limit} rows")
        return [d[0] for d in cur.description], rows
    except (sqlite3.Error, sqlite3.Warning, ValueError) as e:
        raise QueryError(str(e)) from None
    finally:
        con.close()


def schema(path) -> dict[str, list[tuple[str, str]]]:
    con = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro&immutable=1", uri=True)
    try:
        names = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
        return {n: [(c[1], c[2]) for c in con.execute(f'PRAGMA table_info("{n}")')] for n in names}
    finally:
        con.close()


def _norm(v):
    if isinstance(v, float):
        return int(v) if v.is_integer() else round(v, 6)
    return v


def has_outer_order(sql: str) -> bool:
    depth, out = 0, []
    for ch in re.sub(r"'[^']*'|\"[^\"]*\"", "x", sql):
        depth += (ch == "(") - (ch == ")")
        if depth == 0:
            out.append(ch)
    return bool(re.search(r"\border\s+by\b", "".join(out), re.I))


def same_result(gold_rows, rows, ordered: bool) -> bool:
    """Same values, same column order, same duplicates; row order only if `ordered`."""
    g = [tuple(_norm(v) for v in r) for r in gold_rows]
    p = [tuple(_norm(v) for v in r) for r in rows]
    return g == p if ordered else Counter(g) == Counter(p)
