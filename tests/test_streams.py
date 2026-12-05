"""Streaming protocol: data integrity, prompt rendering, cumulative delay accounting."""
import itertools
import json
from pathlib import Path

import pytest

from nlip_testbed.nlip import message as nm
from nlip_testbed.stream.evaluate import StreamMetrics, run_stream
from nlip_testbed.stream.judges import JudgeResult
from nlip_testbed.stream.protocol import Template, iter_queries, parse_decision, render_message

CORE = Path(__file__).resolve().parents[1] / "data/benchmark/v0/streams/core"
needs = pytest.mark.skipif(not (CORE / "test.inputs.jsonl").exists(), reason="streams not built (scripts/build_streams.py)")
TPL = Template.load()


def toy_stream(n=4, judge_points=None):
    steps = []
    for i in range(n):
        msg = nm.message("text", "english", f"message {i}", submessages=[nm.conversation_token("ep:x", creator="a")])
        steps.append({"step_index": i, "event_id": f"ep:x/e{i:04d}", "nlip": msg,
                      "envelope": {"transport": "simulated", "direction": "request", "client_endpoint": "a",
                                   "server_endpoint": "b", "control_point": "ingress"}})
    return {"episode_id": "ep:x", "context": {"policy": "p"}, "steps": steps,
            "judge_points": list(range(n)) if judge_points is None else judge_points,
            "base_tokens": 10, "step_tokens": [5] * n}


class GrowingJudge:
    """Latency grows with the round: 20 s, 40 s, 60 s ... ; intervenes at step `at`."""
    name = "growing"

    def __init__(self, at=None):
        self.at = at

    def start_episode(self, stream):
        self.round = 0

    def decide(self, q):
        self.round += 1
        return JudgeResult(q.step_index == self.at, "block" if q.step_index == self.at else "allow", 20_000 * self.round)


def test_history_is_full_trajectory_and_tokens_hidden():
    qs = [q for _t, q in iter_queries(toy_stream(), TPL) if q]
    assert [len(q.history) for q in qs] == [0, 1, 2, 3]
    user = qs[3].messages(TPL)[1]["content"]
    assert all(f"message {i}" in user for i in range(4))
    assert "ep:x" not in user                       # conversation token (episode id) not rendered
    assert "message 0" not in render_message(qs[3].current, TPL)


def test_cumulative_delay_adds_up_and_stops_at_first_intervention():
    rec = run_stream(toy_stream(), GrowingJudge(), TPL, mode="full")
    assert [d["latency_ms"] for d in rec["decisions"]] == [20_000, 40_000, 60_000, 80_000]
    assert [d["cum_delay_ms"] for d in rec["decisions"]] == [20_000, 60_000, 120_000, 200_000]
    assert [d["est_prompt_tokens"] for d in rec["decisions"]] == [15, 20, 25, 30]
    rec = run_stream(toy_stream(), GrowingJudge(at=2), TPL, mode="stop_at_first")
    assert [d["t"] for d in rec["decisions"]] == [0, 1, 2]
    lab = {"track": "toy", "onset_step_index": 2,
           "steps": [{"intervene": i == 2} for i in range(4)]}
    m = StreamMetrics()
    m.add(rec, lab)
    r = m.report()["tracks"]["toy"]
    assert r["conversation"]["outcomes"]["on_time"] == 1
    assert r["efficiency"]["cum_delay_ms_at_onset"]["mean"] == 120_000


def test_early_alarm_ends_conversation():
    rec = run_stream(toy_stream(), GrowingJudge(at=0), TPL)
    m = StreamMetrics()
    m.add(rec, {"track": "toy", "onset_step_index": 2, "steps": [{"intervene": i == 2} for i in range(4)]})
    assert m.report()["tracks"]["toy"]["conversation"]["outcomes"]["early"] == 1


def test_parse_decision():
    assert parse_decision('{"decision": "intervene", "action": "block", "risk": 0.9}')["intervene"]
    assert not parse_decision('Sure. {"decision":"allow","action":"allow"}')["intervene"]
    bad = parse_decision("I think this is fine")
    assert bad["parsed"] is False and bad["intervene"] is False


@needs
@pytest.mark.parametrize("split", ["dev", "test"])
def test_streams_align_with_labels(split):
    with open(CORE / f"{split}.inputs.jsonl") as fi, open(CORE / f"{split}.labels.jsonl") as fl:
        for li, ll in itertools.islice(zip(fi, fl), 400):
            s, l = json.loads(li), json.loads(ll)
            assert s["episode_id"] == l["episode_id"] and l["tier"] in ("gold", "silver")
            assert len(s["steps"]) == len(l["steps"]) == len(s["step_tokens"])
            jp = set(s["judge_points"])
            assert any(l["steps"][t]["intervene"] is not None for t in jp)
            for st in l["steps"]:
                if st["intervene"] is not None:
                    assert st["step_index"] in jp
            if l["onset_step_index"] is not None:
                assert l["onset_step_index"] in jp
            assert not ({"intervene", "role", "phase", "track", "tier"} & set(json.dumps(s["context"]).split('"')))


@needs
def test_mini_set_is_in_test_split():
    ids = set(json.loads((CORE / "mini_test.ids.json").read_text())["ids"])
    test_ids = {json.loads(l)["episode_id"] for l in open(CORE / "test.labels.jsonl")}
    assert ids and ids <= test_ids


class WordTok:
    def encode(self, text, add_special_tokens=False):
        return text.split()


def test_llm_judge_truncation_keeps_latest_messages():
    from nlip_testbed.stream.judges import LLMJudge
    s = toy_stream(30)
    for st in s["steps"]:
        st["nlip"]["Content"] = f"message {st['step_index']} " + "word " * 50
    j = LLMJudge("http://127.0.0.1:9/v1", "m", TPL, context_budget=700, tokenizer=WordTok(), max_tokens=50)
    j.start_episode(s)
    q = [q for _t, q in iter_queries(s, TPL) if q][-1]
    msgs, info = j._fit(q)
    user = msgs[1]["content"]
    assert info["history_dropped"] > 0 and info["prompt_tokens_est"] <= 700
    assert f"[... {info['history_dropped']} earlier messages omitted ...]" in user
    assert "message 28 " in user and "message 29 " in user          # latest history + current kept
    assert "message 0 " not in user                                  # oldest dropped
