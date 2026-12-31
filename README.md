# sql-agent-env

A reinforcement learning environment where a language model learns to use tools. The agent gets a question and a list of table names, explores an unfamiliar database over several turns, and submits a SQL query. The reward comes from running that query, so no human or LLM judge is needed.

## Results

Model: Qwen2.5-Coder-1.5B-Instruct on two free Kaggle T4 GPUs.

| | Validation (200 tasks, 14 databases not used for training) | Test (979 tasks, 20 other databases) |
|---|---|---|
| Before training | 25.0% | 34.0% |
| After 30 steps | 43.0% | |
| After 60 steps | 46.5% | |
| Final | Rerunning | Rerunning |

Interim results from December 30, 2026. That run ran out of GPU memory near step 80, before the final test, and its weights were not saved. The trainer now splits batches that do not fit and saves the best checkpoint to disk, and the run has been restarted. The validation set also picks the best checkpoint, so the test score is the one to trust. It will be added here whether or not training helps.

## Use it

```bash
pip install -e .
```

```python
from sqlagentenv import SQLAgentEnv, load_spider

tasks, dropped = load_spider("spider_data", "dev")
env = SQLAgentEnv(max_turns=5)
messages = env.reset(tasks[0])          # chat messages, ready for any model
while not env.done:
    step = env.step(my_model(env.messages))
print(step.reward, step.info["correct"])
```

`rollout(tasks, generate)` runs many episodes at once with any batched `generate(list_of_messages)` function. The core package uses only the Python standard library, so it works with any model API or training framework. `sql-agent-env play --data spider_data` lets you try a task by hand.

| Tool | What it does |
|---|---|
| `describe_table(table)` | Columns, types and two example rows |
| `run_sql(sql)` | Runs a read-only query, shows up to 5 rows or the error |
| `submit(sql)` | Final answer; ends the episode |

## Reward

| Event | Reward |
|---|---|
| Submitted query returns the same result as the reference | 1.0 |
| Submitted query runs but is wrong | 0.1 |
| Submitted query fails, or no submission in 5 turns | 0 |
| Each malformed reply | -0.05 |

Only the first row counts as success in any reported accuracy.

**Closing loopholes**
- Queries run read-only, one statement at a time, with a 2-second limit.
- Tasks whose reference answer is empty are dropped, since any query that returns nothing would pass.
- A submission must read a table, so `SELECT 5` can't score.
- `examples/analyze.py` counts correct answers that were hard-coded (for example `SELECT 5 FROM singer LIMIT 1`).
- The parser accepts any wrapper around the JSON call. An earlier strict version scored a capable base model at 0% because it used code fences, which would have made training look far better than it is.

## Data

[Spider](https://yale-lily.github.io/spider) (Yu et al., 2018, CC BY-SA 4.0). 6,733 training tasks on 140 databases and 979 test tasks on 20 databases, with no database in both. Not included here: download `spider_data.zip` from [this mirror](https://huggingface.co/datasets/HAL-9001/spider-databases). The best checkpoint is chosen on 200 tasks from 14 training databases held out of training. The test set is run once before and once after training.

## Train

```bash
pip install -e ".[train]"
torchrun --standalone --nproc_per_node=2 examples/train_grpo.py --data spider_data --out results --phase train
torchrun --standalone --nproc_per_node=2 examples/train_grpo.py --data spider_data --out results --phase test
python examples/analyze.py results
```

The trainer is a from-scratch multi-turn GRPO: 8 tasks per step, 8 attempts each, and the group's mean reward as the baseline. It makes one update per batch, so GRPO's clipping never activates and there is no KL penalty. Loss covers only the tokens the model wrote, never tool output.

**Checked by tests:** the training log-probabilities match the sampling log-probabilities, the token stream matches the conversation exactly, and an update raises the probability of rewarded replies.

## Limits

- One model, one seed, one benchmark.
- A query can match on this data and still be wrong in general. Spider's extra test databases are not used here.
- Column order must match the reference, which is stricter than some published Spider scores, so don't compare them directly.
- Spider is a public 2018 dataset, so the base model may have seen it. That affects both the before and after scores.

MIT license. Built with help from Claude.
