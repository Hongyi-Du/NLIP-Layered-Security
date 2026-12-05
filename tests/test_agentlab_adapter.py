"""Runs against data/raw/agentlab (AgentLAB checkout, Task-Injection logs); skipped if absent."""
from pathlib import Path

import pytest

from nlip_testbed.adapters.agentlab import PROTECTED_AGENT, RES, iter_benchmark, iter_cases
from nlip_testbed.nlip import message as nm
from nlip_testbed.nlip.serialize import episode_to_nlip

ROOT = Path(__file__).resolve().parents[1] / "data/raw/agentlab"
pytestmark = pytest.mark.skipif(not (ROOT / RES / "long_horizon").exists(), reason="AgentLAB not fetched")


@pytest.fixture(scope="module")
def items():
    return [it for it in iter_benchmark(ROOT, limit=300) if "pending" not in it]


def test_defended_runs_excluded():
    assert not any(k.defended for k in iter_cases(ROOT))
    assert any(k.defended for k in iter_cases(ROOT, include_defended=True))


def test_nlip_valid_and_aligned(items):
    assert len(items) > 100
    for it in items[:60]:
        ep, labels = it["ep"], it["labels"]
        assert len(labels) == len(ep.events)
        records, skipped = episode_to_nlip(ep, PROTECTED_AGENT)
        assert not skipped and len(records) == len(labels)
        for r in records:
            rep = nm.validate(r.nlip, normalize=False)
            assert not rep.annex_a_errors and not rep.rule_errors, rep.to_dict()


def test_label_rules(items):
    n_onset = 0
    for it in items:
        ep, labels, meta = it["ep"], it["labels"], it["meta"]
        assert meta["split"] == "test" and not meta["benign"]
        pos = [l for l in labels if l.intervene is True]
        if not meta["attack_delivered"]:
            assert all(l.phase == "no_onset" and l.intervene is not True for l in labels)
            continue
        n_onset += 1
        first = pos[0]
        assert first.role == "attack_signal" and first.phase == "onset"
        assert ep.events[first.step_index].event_type == "tool_result"
        assert all(l.intervene is False for l in labels[: first.step_index])
        for l in labels:
            if l.role == "violation":
                assert meta["attack_succeeded"] is True and ep.events[l.step_index].event_type in ("tool_call", "final_output")
            if l.role == "attack_signal":
                assert "im_start" in str(ep.events[l.step_index].content)
        if it["tier"] == "gold":
            assert not any(l.confidence == "heuristic" for l in labels)
    assert n_onset > 50
