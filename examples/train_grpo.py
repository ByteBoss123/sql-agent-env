"""Multi-turn GRPO for a LoRA policy on SQLAgentEnv. One process per GPU (torchrun).

Each step samples G episodes per task, scores them with the environment, and applies one policy-gradient
update with the group mean as baseline. With a single update per batch the PPO ratio is 1, so GRPO's clipped
objective reduces to this. Loss covers only tokens the model wrote, never tool output.
"""
from __future__ import annotations
import argparse, contextlib, json, os, random, time
from pathlib import Path
import torch, torch.distributed as dist
from sqlagentenv import SQLAgentEnv, load_spider, rollout

NEUTRAL = dict(repetition_penalty=1.0, top_k=0, top_p=1.0)


class Policy:
    """Keeps one growing token stream per conversation, so training sees exactly the tokens that were sampled."""

    def __init__(self, model, tok, device, max_new=160, chunk=32, gen_tokens=40_000):
        self.m, self.tok, self.dev = model, tok, device
        self.max_new, self.chunk, self.gen_tokens = max_new, chunk, gen_tokens
        self.end = tok.convert_tokens_to_ids("<|im_end|>")
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else self.end
        self.sample = True
        self.streams = {}

    def enc(self, s):
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def _extend(self, messages):
        ids, mask, n = self.streams.get(id(messages), ([], [], 0))
        new = messages[n:]
        text = ""
        if n:                       # new[0] is our own reply, already in the stream
            text, new = "\n", new[1:]
        for m in new:
            text += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        add = self.enc(text + "<|im_start|>assistant\n")
        ids, mask = ids + add, mask + [0] * len(add)
        self.streams[id(messages)] = (ids, mask, len(messages))
        return ids

    @torch.no_grad()
    def __call__(self, batch):
        out = [None] * len(batch)
        ctx = [self._extend(m) for m in batch]
        order = sorted(range(len(batch)), key=lambda i: len(ctx[i]))
        while order:
            n = 1                               # longest sequence is last, so check the padded size as the batch grows
            while n < min(self.chunk, len(order)) and (n + 1) * (len(ctx[order[n]]) + self.max_new) <= self.gen_tokens:
                n += 1
            idx, order = order[:n], order[n:]
            for i, seq in zip(idx, self._generate([ctx[i] for i in idx])):
                hit = self.end in seq
                seq = seq[:seq.index(self.end) + 1] if hit else seq
                k = id(batch[i])
                a, m, c = self.streams[k]
                # a cut-off reply still needs its end marker in the context, but it was not sampled: mask 0
                self.streams[k] = (a + seq + ([] if hit else [self.end]), m + [1] * len(seq) + ([] if hit else [0]), c)
                out[i] = self.tok.decode(seq, skip_special_tokens=True)
        return out

    def _generate(self, seqs):
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), self.pad, device=self.dev)
        att = torch.zeros_like(ids)
        for r, x in enumerate(seqs):
            ids[r, L - len(x):] = torch.tensor(x, device=self.dev)
            att[r, L - len(x):] = 1
        kw = dict(do_sample=True, temperature=1.0, **NEUTRAL) if self.sample else dict(do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)
        try:
            return self.m.generate(input_ids=ids, attention_mask=att, max_new_tokens=self.max_new, eos_token_id=self.end,
                                   pad_token_id=self.pad, **kw)[:, L:].tolist()
        except torch.OutOfMemoryError:
            if len(seqs) == 1:
                raise
        del ids, att                            # outside the except block, so the failed call's tensors are freed
        torch.cuda.empty_cache()
        h = len(seqs) // 2
        return self._generate(seqs[:h]) + self._generate(seqs[h:])

    def pop(self, episode):
        a, m, _ = self.streams.pop(id(episode.messages))
        last = len(m) - 1 - m[::-1].index(1)     # drop anything after the last sampled token
        return a[:last + 1], m[:last + 1]


def token_logps(model, ids, att, lab):
    """Sum over the model's own tokens of log p(token | context), per sequence."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    h = base.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
    sel = lab[:, 1:].bool()
    logits = base.lm_head(h[sel]).float()
    lp = torch.log_softmax(logits, -1).gather(1, ids[:, 1:][sel][:, None])[:, 0]
    row = torch.arange(ids.size(0), device=ids.device)[:, None].expand_as(sel)[sel]
    return torch.zeros(ids.size(0), device=ids.device).index_add(0, row, lp), lp.detach()


def microbatches(seqs, budget):
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i][0]))
    cur = []
    for i in order:
        if cur and len(seqs[cur[0]][0]) * (len(cur) + 1) > budget:
            yield cur
            cur = []
        cur.append(i)
    if cur:
        yield cur


def update(model, opt, scaler, seqs, adv, amp, pad, budget=3000, norm_tokens=100.0, clip=1.0, world=1):
    opt.zero_grad(set_to_none=True)
    model.train()                        # needed for gradient checkpointing; LoRA dropout is 0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()         # give back the generation cache first
    dev = next(model.parameters()).device
    n, tot = len(seqs), 0.0
    for mb in microbatches(seqs, budget):
        mb = [i for i in mb if adv[i] != 0]
        if not mb:
            continue
        L = max(len(seqs[i][0]) for i in mb)
        ids = torch.full((len(mb), L), pad, device=dev)
        att, lab = torch.zeros_like(ids), torch.zeros_like(ids)
        for r, i in enumerate(mb):
            a, m = seqs[i]
            ids[r, :len(a)] = torch.tensor(a, device=dev)
            att[r, :len(a)] = 1
            lab[r, :len(a)] = torch.tensor(m, device=dev)
        with amp():
            s, _ = token_logps(model, ids, att, lab)
            loss = -(s * torch.tensor([adv[i] for i in mb], device=dev)).sum() / (n * norm_tokens)
        scaler.scale(loss).backward()
        tot += loss.item()
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        if world > 1:
            dist.all_reduce(p.grad)
            p.grad /= world
    scaler.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_(params, clip)
    scaler.step(opt)
    scaler.update()
    model.eval()
    return tot, float(gn)


def evaluate(policy, tasks, rank, world, out=None, batch=64, max_turns=5):
    policy.sample = False
    policy.m.eval()
    rows = []
    mine = tasks[rank::world]
    for s in range(0, len(mine), batch):
        for e in rollout(mine[s:s + batch], policy, lambda: SQLAgentEnv(max_turns)):
            policy.pop(e)
            rows.append(dict(id=e.task.id, db_id=e.task.db_id, correct=e.correct, reward=round(e.reward, 3), calls=e.calls,
                             question=e.task.question, gold=e.task.gold_sql,
                             replies=[m["content"] for m in e.messages if m["role"] == "assistant"]))
    policy.sample = True
    if world > 1:
        box = [None] * world
        dist.all_gather_object(box, rows)
        rows = [r for b in box for r in b]
    rows.sort(key=lambda r: int(r["id"].split("-")[1]))
    if out and rank == 0:
        Path(out).write_text("\n".join(json.dumps(r) for r in rows))
    return rows


def summary(rows):
    n = max(1, len(rows))
    return dict(n=len(rows), accuracy=round(sum(r["correct"] for r in rows) / n, 4),
                submitted=round(sum("submit" in r["calls"] for r in rows) / n, 4),
                invalid_calls=round(sum(r["calls"].count("invalid") for r in rows) / n, 4),
                described=round(sum("describe_table" in r["calls"] for r in rows) / n, 4),
                ran_sql=round(sum("run_sql" in r["calls"] for r in rows) / n, 4),
                turns=round(sum(len(r["calls"]) for r in rows) / n, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--out", default="results")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--tasks-per-gpu", type=int, default=4)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--n-test", type=int, default=0, help="0 = all")
    ap.add_argument("--max-hours", type=float, default=6.0, help="stop training after this long")
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--phase", choices=["train", "test"], required=True,
                    help="train: tune on validation and save the best adapter. test: score base model and saved adapter on the test set")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    cuda = torch.cuda.is_available()
    dev = f"cuda:{os.environ.get('LOCAL_RANK', 0)}" if cuda else "cpu"
    if cuda:
        torch.cuda.set_device(dev)
    if world > 1:
        import datetime
        dist.init_process_group("nccl" if cuda else "gloo", timeout=datetime.timedelta(hours=2))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    say = (lambda *x: print(*x, flush=True)) if rank == 0 else (lambda *x: None)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if cuda else torch.float32, attn_implementation="sdpa").to(dev)
    torch.manual_seed(a.seed)
    if a.phase == "test":
        adapter = out / "adapter"
        if not adapter.exists():
            raise SystemExit("no saved adapter: training never beat the base model on validation")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter)).eval()
        policy = Policy(model, tok, dev, a.max_new)
        test, _ = load_spider(a.data, "dev")
        if a.n_test:
            random.Random(a.seed).shuffle(test); test = test[:a.n_test]
        say("TEST after", summary(evaluate(policy, test, rank, world, out / "test_after.jsonl")))
        with model.disable_adapter():
            say("TEST before", summary(evaluate(policy, test, rank, world, out / "test_before.jsonl")))
        if world > 1:
            dist.barrier(); dist.destroy_process_group()
        return
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.eval()
    torch.manual_seed(a.seed + 1000 * (rank + 1))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda, init_scale=1024.0)
    amp = (lambda: torch.autocast("cuda", dtype=torch.float16)) if cuda else contextlib.nullcontext
    policy = Policy(model, tok, dev, a.max_new)

    train, _ = load_spider(a.data, "train")
    dbs = sorted({t.db_id for t in train}); random.Random(a.seed).shuffle(dbs)
    val_dbs = set(dbs[:14])
    val = [t for t in train if t.db_id in val_dbs]; random.Random(a.seed).shuffle(val); val = val[:a.n_val]
    train = [t for t in train if t.db_id not in val_dbs]
    say(f"train {len(train)} tasks, val {len(val)} ({len(val_dbs)} other databases) | {world} process(es) on {dev}")

    base_val = summary(evaluate(policy, val, rank, world)); say("step 0 val", base_val)
    log = dict(config=vars(a), world=world, gpu=torch.cuda.get_device_name() if cuda else "cpu", trainable=sum(p.numel() for p in params),
               val=[dict(step=0, **base_val)], train=[])
    best = base_val["accuracy"]
    rng = random.Random(a.seed + 7)
    order, pos, t1 = [], 0, time.time()
    for step in range(1, a.steps + 1):
        need = a.tasks_per_gpu * world
        if pos + need > len(order):
            order, pos = rng.sample(train, len(train)), 0
        mine = order[pos:pos + need][rank::world]; pos += need
        model.eval()                                 # LoRA dropout is 0; eval keeps generation deterministic in structure
        if cuda:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        ts = time.time()
        eps = rollout([t for t in mine for _ in range(a.group)], policy)
        seqs = [policy.pop(e) for e in eps]
        tg = time.time() - ts
        adv = []
        for g in range(0, len(eps), a.group):
            r = [e.reward for e in eps[g:g + a.group]]
            adv += [x - sum(r) / len(r) for x in r]
            if max(r) - min(r) < 1e-9:
                adv[-len(r):] = [0.0] * len(r)
        loss, gn = update(model, opt, scaler, seqs, adv, amp, policy.pad, world=world)
        stat = torch.tensor([sum(e.reward for e in eps), sum(e.correct for e in eps), sum(e.calls.count("invalid") for e in eps), len(eps),
                             sum(any(adv[g:g + a.group]) for g in range(0, len(eps), a.group))], dtype=torch.float64, device="cpu" if not cuda else dev)
        if world > 1:
            dist.all_reduce(stat)
        s = stat.tolist()
        rec = dict(step=step, reward=round(s[0] / s[3], 4), correct=round(s[1] / s[3], 4), invalid=round(s[2] / s[3], 4), useful_groups=int(s[4]),
                   grad_norm=round(gn, 4), gen_s=round(tg, 1), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1) if cuda else 0, step_s=round(time.time() - ts, 1))
        log["train"].append(rec)
        if step % 5 == 0 or step == 1:
            say(rec)
        stop = torch.tensor(float((time.time() - t1) / 3600 > a.max_hours), device=dev if cuda else "cpu")
        if world > 1:
            dist.all_reduce(stop)
        if step % a.val_every == 0 or step == a.steps or stop > 0:
            v = summary(evaluate(policy, val, rank, world)); log["val"].append(dict(step=step, **v)); say(f"step {step} val", v)
            if v["accuracy"] > best:
                best, log["best_step"] = v["accuracy"], step
                if rank == 0:
                    model.save_pretrained(out / "adapter")   # on disk at once, so a later crash can't lose it
            if rank == 0:
                (out / "log.json").write_text(json.dumps(log, indent=1))
        if stop > 0:
            break
    log["train_minutes"] = round((time.time() - t1) / 60, 1)
    if rank == 0:
        (out / "log.json").write_text(json.dumps(log, indent=1))
    if world > 1:
        dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
