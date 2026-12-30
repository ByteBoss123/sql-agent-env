"""Compare test_before.jsonl and test_after.jsonl; writes results/report.json. Standard library only."""
import json, math, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
load = lambda n: {r["id"]: r for r in map(json.loads, (out / n).read_text().splitlines())}
a, b = load("test_before.jsonl"), load("test_after.jsonl")
assert a.keys() == b.keys()
ids = sorted(a)


def final_sql(r):
    if r["calls"][-1] != "submit":
        return ""
    sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
    from sqlagentenv import parse_call
    return parse_call(r["replies"][-1])[1]


def looks_constant(r):
    """Submitted answer selects only literals while the reference does not: a hard-coded answer, not a query."""
    m = re.match(r"\s*select\s+(distinct\s+)?(.*?)\s+from\b", final_sql(r), re.I | re.S)
    return bool(m) and all(re.fullmatch(r"\s*('[^']*'|-?[\d.]+)(\s+as\s+\w+)?\s*", c, re.I) for c in m.group(2).split(","))


gain = [int(b[i]["correct"]) - int(a[i]["correct"]) for i in ids]
by_db = defaultdict(list)
for i, g in zip(ids, gain):
    by_db[a[i]["db_id"]].append(g)
rng, keys = random.Random(0), sorted(by_db)
boot = []
for _ in range(10_000):
    s = [g for k in rng.choices(keys, k=len(keys)) for g in by_db[k]]
    boot.append(sum(s) / len(s))
boot.sort()
fixed, broke = gain.count(1), gain.count(-1)
n = fixed + broke
p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(fixed, broke) + 1)) / 2 ** n) if n else 1.0


def side(d):
    r = list(d.values())
    N = len(r)
    return dict(correct=sum(x["correct"] for x in r), accuracy=round(sum(x["correct"] for x in r) / N, 4),
                submitted=round(sum("submit" in x["calls"] for x in r) / N, 4),
                invalid_calls_per_task=round(sum(x["calls"].count("invalid") for x in r) / N, 3),
                turns=round(sum(len(x["calls"]) for x in r) / N, 2), first_call=dict(Counter(x["calls"][0] for x in r)),
                described=round(sum("describe_table" in x["calls"] for x in r) / N, 4),
                ran_sql_before_submit=round(sum("run_sql" in x["calls"] for x in r) / N, 4),
                correct_but_hard_coded=sum(x["correct"] and looks_constant(x) for x in r))


rep = dict(test_tasks=len(ids), databases=len(keys), before=side(a), after=side(b),
           gain_points=round(100 * sum(gain) / len(gain), 1), ci95_by_database=[round(100 * boot[250], 1), round(100 * boot[9749], 1)],
           fixed=fixed, broke=broke, mcnemar_exact_p=p,
           databases_better=sum(sum(v) > 0 for v in by_db.values()), databases_worse=sum(sum(v) < 0 for v in by_db.values()))
# tasks where the base model already managed to submit: gain that is not just about finishing in time
sub = [i for i in ids if a[i]["calls"][-1] == "submit"]
rep["when_base_submitted"] = dict(n=len(sub), before=round(sum(a[i]["correct"] for i in sub) / max(1, len(sub)), 4),
                                  after=round(sum(b[i]["correct"] for i in sub) / max(1, len(sub)), 4))
(out / "report.json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
