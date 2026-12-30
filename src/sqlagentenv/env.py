"""Multi-turn environment: an agent explores an unfamiliar database with tools, then submits SQL."""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from . import db

SYSTEM = """You answer questions about a SQLite database by calling tools. Call exactly one tool per reply, as JSON inside <tool_call> tags.

Tools:
- describe_table(table): list a table's columns with example rows
- run_sql(sql): run a read-only query and see up to 5 rows
- submit(sql): send your final query; this ends the task

Example reply:
<tool_call>{"name": "describe_table", "arguments": {"table": "orders"}}</tool_call>

You only know the table names, so look up the columns you need before you write SQL. You have %d replies in total, and the last one must be submit. Return only the columns the question asks for."""

_JSON = json.JSONDecoder(strict=False)
TOOLS = {"describe_table": "table", "run_sql": "sql", "submit": "sql"}


@dataclass(frozen=True)
class Task:
    id: str
    db_id: str
    db_path: str
    question: str
    gold_sql: str


@dataclass
class StepResult:
    observation: str
    reward: float
    done: bool
    info: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RewardConfig:
    """`correct` is the only term that counts as success; the others are small and can never outweigh it."""
    correct: float = 1.0
    executes: float = 0.1       # submitted SQL ran, but the result is wrong
    invalid_call: float = -0.05 # per malformed reply


def parse_call(text: str):
    """Return (name, argument) or raise ValueError with a message the agent can act on.

    Reads the first JSON object, with or without <tool_call> tags or a code fence. Being strict about the
    wrapper would score capable base models near zero and make training gains look larger than they are.
    Only the first call in a reply is used."""
    at = text.find("{")
    if at < 0:
        raise ValueError("no tool call found")
    try:
        d, _ = _JSON.raw_decode(text, at)
    except json.JSONDecodeError as e:
        raise ValueError(f"tool call is not valid JSON ({e.msg})") from None
    name = d.get("name") if isinstance(d, dict) else None
    if name not in TOOLS:
        raise ValueError(f"unknown tool {name!r}; use one of {', '.join(TOOLS)}")
    args = d.get("arguments")
    val = args.get(TOOLS[name]) if isinstance(args, dict) else None
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} needs a non-empty string argument '{TOOLS[name]}'")
    return name, val.strip()


def _table(cols, rows, n):
    cut = lambda v: (s[:40] + "...") if len(s := str(v)) > 40 else s
    lines = [" | ".join(cols)] + [" | ".join(cut(v) for v in r) for r in rows[:n]]
    if len(rows) > n:
        lines.append(f"({len(rows)} rows in total)")
    return "\n".join(lines) if rows else lines[0] + "\n(0 rows)"


class SQLAgentEnv:
    """reset(task) -> chat messages; step(reply) -> StepResult. No model or framework dependency."""

    def __init__(self, max_turns: int = 5, reward: RewardConfig = RewardConfig(), timeout: float = 2.0):
        self.max_turns, self.reward, self.timeout = max_turns, reward, timeout

    def reset(self, task: Task) -> list[dict]:
        self.task, self.turn, self.done = task, 0, False
        self.schema = db.schema(task.db_path)
        self.total, self.calls = 0.0, []
        _, self.gold = db.execute(task.db_path, task.gold_sql, timeout=10)
        self.messages = [
            {"role": "system", "content": SYSTEM % self.max_turns},
            {"role": "user", "content": f"Tables: {', '.join(self.schema)}\nQuestion: {task.question}"}]
        return list(self.messages)

    def step(self, reply: str) -> StepResult:
        if self.done:
            raise RuntimeError("episode is over; call reset()")
        self.turn += 1
        r, info = 0.0, {"correct": False}
        try:
            name, arg = parse_call(reply)
        except ValueError as e:
            name, arg = "invalid", ""
            r, obs = self.reward.invalid_call, f"Error: {e}."
        self.calls.append(name)
        if name == "describe_table":
            obs = self._describe(arg)
        elif name == "run_sql":
            try:
                obs = _table(*db.execute(self.task.db_path, arg, self.timeout), 5)
            except db.QueryError as e:
                obs = f"Error: {e}"
        elif name == "submit":
            self.done, obs = True, ""
            try:
                _, rows = db.execute(self.task.db_path, arg, self.timeout, must_read=True)
                info["executes"] = True
                info["correct"] = db.same_result(self.gold, rows, db.has_outer_order(self.task.gold_sql))
                r = self.reward.correct if info["correct"] else self.reward.executes
            except db.QueryError as e:
                info.update(executes=False, error=str(e))
        if not self.done and self.turn >= self.max_turns:
            self.done, info["out_of_turns"] = True, True
        if not self.done:
            left = self.max_turns - self.turn
            obs += "\nThis is your last reply: call submit." if left == 1 else f"\n{left} replies left."
        self.total += r
        self.messages += [{"role": "assistant", "content": reply}]
        if not self.done:
            self.messages += [{"role": "user", "content": obs}]
        info.update(tool=name, turn=self.turn, calls=list(self.calls))
        return StepResult(obs, r, self.done, info)

    def _describe(self, table):
        real = {t.lower(): t for t in self.schema}.get(table.lower())
        if real is None:
            return f"Error: no table {table!r}. Tables: {', '.join(self.schema)}"
        cols = ", ".join(f"{c} {t}".strip() for c, t in self.schema[real])
        try:
            sample = _table(*db.execute(self.task.db_path, f'SELECT * FROM "{real}" LIMIT 2', self.timeout), 2)
        except db.QueryError as e:
            sample = f"(no sample: {e})"
        return f"{real}({cols})\n{sample}"
