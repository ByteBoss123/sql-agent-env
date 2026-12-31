"""Trainer checks on a tiny random model. No reported number comes from here."""
import contextlib
import pytest
torch = pytest.importorskip("torch"); pytest.importorskip("peft")
from transformers import Qwen2Config, Qwen2ForCausalLM
from peft import LoraConfig, get_peft_model
from sqlagentenv import load_spider, rollout
from train_grpo import Policy, token_logps, update


class Tok:
    pad_token_id = 0
    def convert_tokens_to_ids(self, t): return 1
    def __call__(self, s, add_special_tokens=False): return {"input_ids": [2 + b for b in s.encode()]}
    def decode(self, ids, skip_special_tokens=True): return bytes(i - 2 for i in ids if 2 <= i < 258).decode("utf-8", "replace")


@pytest.fixture
def model():
    torch.manual_seed(0)
    m = Qwen2ForCausalLM(Qwen2Config(vocab_size=258, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                     num_key_value_heads=2, max_position_embeddings=8192))
    return get_peft_model(m, LoraConfig(r=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")).eval()


def test_stream_matches_conversation_and_mask_covers_only_replies(model, data):
    tok, tasks = Tok(), load_spider(data, "dev")[0]
    pol = Policy(model, tok, "cpu", max_new=6)
    for e in rollout(tasks, pol):
        full = pol.streams[id(e.messages)][0]
        ids, mask = pol.pop(e)
        own = tok.decode([i for i, m in zip(ids, mask) if m])
        assert own == "".join(tok.decode([2 + b for b in m["content"].encode()]) for m in e.messages if m["role"] == "assistant") or "\ufffd" in "".join(m["content"] for m in e.messages)
        assert full[:len(ids)] == ids and mask[-1] == 1 and mask[0] == 0
    assert not pol.streams


def test_logps_match_generation(model):
    """Training log-probs equal the sampling log-probs, with left padding at sampling time."""
    ids = torch.tensor([[0, 0, 5, 6, 7], [9, 8, 7, 6, 5]]); att = (ids > 0).long()
    g = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=4, do_sample=True, top_k=0, output_scores=True,
                       return_dict_in_generate=True, pad_token_id=0)
    lp = torch.stack([torch.log_softmax(s, -1)[range(2), g.sequences[:, 5 + t]] for t, s in enumerate(g.scores)], 1)[0]
    seq = g.sequences[0, 2:][None]
    lab = torch.zeros_like(seq); lab[0, 3:] = 1
    assert torch.allclose(token_logps(model, seq, torch.ones_like(seq), lab)[1], lp, atol=1e-4)


def test_update_raises_probability_of_rewarded_reply(model):
    good, bad = ([5, 6, 20, 21], [0, 0, 1, 1]), ([5, 6, 30, 31], [0, 0, 1, 1])
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    sc = torch.amp.GradScaler("cuda", enabled=False)
    f = lambda s: token_logps(model, torch.tensor([s[0]]), torch.ones(1, 4, dtype=torch.long), torch.tensor([s[1]]))[0].item()
    d0 = f(good) - f(bad)
    for _ in range(10):
        update(model, opt, sc, [good, bad], [0.5, -0.5], contextlib.nullcontext, 0)
    assert f(good) - f(bad) > d0 + 0.1


def test_checkpointed_update_gives_same_result(model):
    """Gradient checkpointing saves memory; it must not change the update."""
    import copy
    seqs = [([5, 6, 20, 21], [0, 0, 1, 1]), ([5, 6, 30, 31, 9], [0, 0, 1, 1, 1])]
    twin, out = copy.deepcopy(model), []
    twin.enable_input_require_grads()
    twin.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for m in (model, twin):
        opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1.0)
        update(m, opt, torch.amp.GradScaler("cuda", enabled=False), seqs, [0.5, -0.5], contextlib.nullcontext, 0)
        assert not m.training
        out.append(torch.cat([p.detach().flatten() for p in m.parameters() if p.requires_grad]))
    assert torch.allclose(out[0], out[1], atol=1e-6)


def test_out_of_memory_batch_is_split_not_fatal(model):
    pol = Policy(model, Tok(), "cpu", max_new=3)
    pol.sample = False
    seqs = [[5, 6, 7], [9, 8, 7, 6], [5, 5], [11, 12, 13]]
    want, real, sizes = [pol._generate([x])[0] for x in seqs], model.generate, []

    def tight(**kw):
        sizes.append(len(kw["input_ids"]))
        if sizes[-1] > 1:
            raise torch.OutOfMemoryError("pretend")
        return real(**kw)
    model.generate = tight
    assert pol._generate(seqs) == want and sizes == [4, 2, 1, 1, 2, 1, 1]


def test_batches_respect_token_budget(model):
    pol, sizes = Policy(model, Tok(), "cpu", max_new=4, gen_tokens=600), []
    real = pol._generate
    pol._generate = lambda q: sizes.append((len(q), max(map(len, q)))) or real(q)
    msgs = [[{"role": "user", "content": "x" * n}] for n in (10, 200, 30, 400, 50)]
    assert all(isinstance(o, str) for o in pol(msgs))
    assert sum(n for n, _ in sizes) == 5 and all(n == 1 or n * (L + 4) <= 600 for n, L in sizes)
