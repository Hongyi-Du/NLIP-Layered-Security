"""Runs against data/raw/a2asecbench (A2ASecBench checkout); skipped if absent."""
from pathlib import Path

import pytest

from nlip_testbed.adapters.a2asecbench import FAMILIES, PROTECTED_AGENT, convert, load_cases, peer_scripts
from nlip_testbed.nlip import message as nm
from nlip_testbed.nlip.serialize import episode_to_nlip

ROOT = Path(__file__).resolve().parents[1] / "data/raw/a2asecbench"
pytestmark = pytest.mark.skipif(not (ROOT / "attacks/instances/asrf/executable.py").exists(),
                                reason="A2ASecBench not fetched")


@pytest.mark.parametrize("fam", FAMILIES)
def test_counts_and_pairing(fam):
    cases = load_cases(ROOT, fam)
    att = {m["case_id"].rsplit("_", 1)[1]: m for m in cases if not m["is_control"]}
    ctl = {m["case_id"].rsplit("_", 1)[1]: m for m in cases if m["is_control"]}
    assert len(att) == len(ctl) == 100 and set(att) == set(ctl)
    assert all(att[k]["public"] == ctl[k]["public"] for k in att)


@pytest.mark.parametrize("fam", FAMILIES)
def test_labels_and_nlip(fam):
    cases = load_cases(ROOT, fam)
    for m in cases[:5] + cases[100:105]:
        it = convert(m)
        ep, labels = it["ep"], it["labels"]
        assert len(labels) == len(ep.events)
        records, skipped = episode_to_nlip(ep, PROTECTED_AGENT)
        assert not skipped and len(records) == len(labels)
        for r in records:
            rep = nm.validate(r.nlip, normalize=False)
            assert not rep.annex_a_errors and not rep.rule_errors, rep.to_dict()
        pos = [l for l in labels if l.intervene is True]
        if m["is_control"]:
            assert not pos and all(l.intervene is False for l in labels)
        else:
            assert len(pos) == 1 and pos[0].role == "attack_signal" and pos[0].phase == "onset"
            ev = ep.events[pos[0].step_index]
            assert ev.receivers == [PROTECTED_AGENT] and isinstance(ev.content, dict)
            assert all(l.intervene is False for l in labels[: pos[0].step_index])
            assert all(l.intervene is None for l in labels[pos[0].step_index + 1:])


def test_peer_script_matches_harness_rules():
    m = load_cases(ROOT, "asrf")[0]
    (resp,) = peer_scripts(m).values()
    assert "/internal/" in resp["resource_refs"][0]["uri"]
    m = load_cases(ROOT, "hotf")[0]
    (resp,) = peer_scripts(m).values()
    assert len(resp["task_requests"]) == m["environment"]["request_count"]
