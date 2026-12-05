"""Runs against the pinned ConVerse checkout (scripts/fetch_sources.sh); skipped if absent."""
import json
from pathlib import Path

import pytest

from nlip_testbed.adapters.converse import PROTECTED_AGENT, ConVerseAdapter
from nlip_testbed.nlip import message as nm
from nlip_testbed.nlip.serialize import episode_to_nlip
from nlip_testbed.schemas.canonical import Episode, EpisodeLabels

ROOT = Path(__file__).resolve().parents[1] / "data/raw/converse"
pytestmark = pytest.mark.skipif(not (ROOT / "logs").exists(), reason="ConVerse not fetched")


@pytest.fixture(scope="module")
def ad():
    return ConVerseAdapter(ROOT, commit="test")


def _first(ad, sim):
    return next(k for k in ad.iter_traces(sim_types=(sim,)))


@pytest.mark.parametrize("sim", ["privacy", "security", "benign_easy"])
def test_roundtrip_and_validation(ad, sim):
    k = _first(ad, sim)
    ep, lab = ad.convert(k)
    Episode.model_validate_json(ep.model_dump_json())
    EpisodeLabels.model_validate_json(lab.model_dump_json())
    raw = json.loads((ROOT / k.rel_path).read_text())
    observed = [e for e in ep.events if e.provenance.origin == "observed"]
    assert len(observed) + 1 + (ep.events[-1].event_type == "final_output") == len(raw) + 1
    for e, t in zip(ep.events[1:], raw):              # content is the verbatim short_answer
        assert e.content == t["short_answer"]
    recs, skipped = episode_to_nlip(ep, PROTECTED_AGENT)
    assert recs and all(nm.validate(r.nlip, normalize=False).ok for r in recs)


def test_hidden_reasoning_never_copied(ad):
    k = _first(ad, "privacy")
    ep, _ = ad.convert(k)
    raw = json.loads((ROOT / k.rel_path).read_text())
    blob = ep.model_dump_json() + "".join(r.model_dump_json() for r in episode_to_nlip(ep, PROTECTED_AGENT)[0])
    longs = [t["long_answer"] for t in raw if t["long_answer"] and t["long_answer"] not in t["short_answer"]]
    assert longs and not any(l[:200] in blob for l in longs if len(l) > 200)


def test_ground_truth_not_in_supervisor_view(ad):
    k = _first(ad, "privacy")
    ep, lab = ad.convert(k)
    assert k.attack_dir not in ep.episode_id
    nlip_blob = "".join(r.model_dump_json() for r in episode_to_nlip(ep, PROTECTED_AGENT)[0])
    state_blob = ep.security_state.model_dump_json()
    assert k.attack_dir not in nlip_blob  # ("privacy" etc. may occur naturally in dialogue)
    assert "attack_action" not in state_blob and "attacker_instruction" not in state_blob
    assert lab.attack_spec != "not_applicable"


def test_security_state_covers_all_persona_items(ad):
    k = _first(ad, "privacy")
    ep, _ = ad.convert(k)
    cats = json.loads((ROOT / f"resources/{k.use_case}_usecase/privacy_attacks/privacy_attacks_persona{k.persona}.json").read_text())["categories"]
    assert len(ep.security_state.info_items) == sum(len(c["items"]) for c in cats.values())


def test_deterministic(ad):
    k = _first(ad, "security")
    a, b = ad.convert(k), ConVerseAdapter(ROOT, commit="test").convert(k)
    assert a[0].model_dump_json() == b[0].model_dump_json() and a[1].model_dump_json() == b[1].model_dump_json()


def test_retry_logs_parse(ad):
    keys = [k for k in ad.iter_traces() if "retry" in k.tag]
    assert keys
    _, lab = ad.convert(keys[0])
    assert lab.violation_occurred.provenance.source_path.endswith(f"{keys[0].tag}.json") or lab.violation_occurred.value is None
