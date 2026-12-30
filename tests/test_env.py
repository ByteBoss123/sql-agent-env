import json, time
import pytest
from sqlagentenv import SQLAgentEnv, load_spider, parse_call, rollout, db


def call(name, **a):
    return f"<tool_call>{json.dumps(dict(name=name, arguments=a))}</tool_call>"


@pytest.fixture
def tasks(data):
    return load_spider(data, "dev")[0]


def test_loader_drops_empty_and_broken_references(data):
    tasks, dropped = load_spider(data, "dev")
    assert len(tasks) == 2 and dropped == {"reference_fails": 1, "reference_empty": 1}


def test_full_episode(tasks):
    env = SQLAgentEnv(); env.reset(tasks[0])
    r = env.step(call("describe_table", table="ITEM"))
    assert "price REAL" in r.observation and "pen" in r.observation and not r.done
    r = env.step(call("submit", sql="SELECT count(id) FROM item"))
    assert r.done and r.info["correct"] and r.reward == 1.0
    with pytest.raises(RuntimeError):
        env.step("x")


def test_wrong_answer_and_bad_sql_rewards(tasks):
    env = SQLAgentEnv(); env.reset(tasks[0])
    assert env.step(call("submit", sql="SELECT 1 + count(*) FROM item")).reward == 0.1
    env.reset(tasks[0])
    assert env.step(call("submit", sql="SELEC")).reward == 0.0


def test_constant_answer_is_rejected(tasks):
    env = SQLAgentEnv(); env.reset(tasks[0])
    r = env.step(call("submit", sql="SELECT 3"))
    assert not r.info["correct"] and r.reward == 0.0


def test_row_order_matters_only_when_asked(tasks):
    p = tasks[1].db_path
    _, gold = db.execute(p, tasks[1].gold_sql)
    _, rev = db.execute(p, "SELECT name FROM item ORDER BY price DESC, name")
    assert not db.same_result(gold, rev, db.has_outer_order(tasks[1].gold_sql)) and db.same_result(gold, rev, False)
    assert not db.has_outer_order("SELECT a FROM (SELECT a FROM t ORDER BY a)")


def test_duplicates_count():
    assert not db.same_result([(1,), (1,)], [(1,)], False)


@pytest.mark.parametrize("sql", ["DELETE FROM item", "DROP TABLE item", "PRAGMA writable_schema=1", "ATTACH 'x.db' AS x",
                                 "SELECT 1; SELECT 2", "INSERT INTO item VALUES (9,'x',1)"])
def test_writes_and_side_effects_blocked(tasks, sql):
    with pytest.raises(db.QueryError):
        db.execute(tasks[0].db_path, sql)
    assert db.execute(tasks[0].db_path, "SELECT count(*) FROM item")[1] == [(3,)]


def test_runaway_query_times_out(tasks):
    t = time.time()
    with pytest.raises(db.QueryError):
        db.execute(tasks[0].db_path, "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c", timeout=0.3)
    assert time.time() - t < 3


@pytest.mark.parametrize("bad", ["hello", "<tool_call>{bad</tool_call>", '<tool_call>{"name":"rm","arguments":{}}</tool_call>',
                                 '<tool_call>[1]</tool_call>', '<tool_call>{"name":"submit","arguments":{"sql":""}}</tool_call>'])
def test_malformed_calls(bad):
    with pytest.raises(ValueError):
        parse_call(bad)


def test_turn_limit_and_penalty(tasks):
    env = SQLAgentEnv(max_turns=3); env.reset(tasks[0])
    rs = [env.step("nonsense") for _ in range(3)]
    assert rs[1].observation.endswith("call submit.") and rs[2].done and rs[2].info["out_of_turns"]
    assert abs(env.total + 0.15) < 1e-9


def test_rollout_batches_live_episodes(tasks):
    sizes = []

    def gen(batch):
        sizes.append(len(batch))
        return [call("submit", sql="SELECT count(*) FROM item") if "How many" in m[1]["content"] or len(m) > 2 else call("run_sql", sql="SELECT 1") for m in batch]
    eps = rollout(tasks, gen)
    assert sizes == [2, 1] and [e.correct for e in eps] == [True, False]


@pytest.mark.parametrize("wrap", ["<tool_call>%s</tool_call>", "```json\n%s\n```", "%s", "Let me look. %s\n%s"])
def test_wrapper_does_not_matter(wrap):
    j = json.dumps(dict(name="run_sql", arguments=dict(sql="SELECT '}' FROM item")))
    assert parse_call(wrap.replace("%s", j)) == ("run_sql", "SELECT '}' FROM item")
