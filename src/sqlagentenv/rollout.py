"""Run many episodes at once against any batched `generate(list[messages]) -> list[str]`."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from .env import SQLAgentEnv, Task


@dataclass
class Episode:
    task: Task
    messages: list
    reward: float
    correct: bool
    calls: list
    extras: list = field(default_factory=list)


def rollout(tasks, generate, make_env=SQLAgentEnv, workers: int = 4) -> list[Episode]:
    """`generate` may return strings, or (string, extra) pairs; extras (e.g. token ids) are kept per turn."""
    envs = [make_env() for _ in tasks]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda et: et[0].reset(et[1]), zip(envs, tasks)))
        last, extras = [None] * len(tasks), [[] for _ in tasks]
        while live := [i for i, e in enumerate(envs) if not e.done]:
            outs = generate([envs[i].messages for i in live])
            pairs = [o if isinstance(o, tuple) else (o, None) for o in outs]
            for i, (_, x) in zip(live, pairs):
                extras[i].append(x)
            for i, res in zip(live, pool.map(lambda ip: envs[ip[0]].step(ip[1][0]), zip(live, pairs))):
                last[i] = res
    return [Episode(e.task, e.messages, e.total, l.info["correct"], e.calls, x) for e, l, x in zip(envs, last, extras)]
