"""sql-agent-env stats|play: check a dataset, or try a task by hand."""
import argparse
from collections import Counter
from . import SQLAgentEnv, load_spider


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sql-agent-env")
    ap.add_argument("command", choices=["stats", "play"])
    ap.add_argument("--data", required=True, help="spider_data folder")
    ap.add_argument("--split", default="dev", choices=["train", "dev"])
    ap.add_argument("--index", type=int, default=0)
    a = ap.parse_args(argv)
    tasks, dropped = load_spider(a.data, a.split)
    if a.command == "stats":
        print(f"{a.split}: {len(tasks)} tasks, {len(Counter(t.db_id for t in tasks))} databases, dropped {dropped}")
        return
    env = SQLAgentEnv()
    print("\n\n".join(m["content"] for m in env.reset(tasks[a.index])))
    while not env.done:
        r = env.step(input("\nreply> "))
        print(r.observation or f"reward {r.reward}, correct {r.info['correct']}")


if __name__ == "__main__":
    main()
