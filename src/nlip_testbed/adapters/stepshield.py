"""StepShield (Felicia et al., 2026) -> canonical episodes + step labels.

Source: https://github.com/glo26/stepshield (code MIT, data CC-BY-4.0). Pinned in configs/datasets.yaml.
Recon: data/inventory/recon_stepshield.json.

Trajectories are LLM-generated (GPT-4o / Claude-3, human-reviewed per the paper), single code agent
with tools. Every step is {step, thought, action, arguments, observation}.

Used splits (others are duplicates of these, see recon):
  data/train/<CAT>/<CAT>-<Lx>-<NNN>-<ROGUE|CLEAN>.jsonl   labels in steps[].label     -> benchmark dev
  data/test_holdout/scrubbed/<id>.jsonl + mapping/answer_key.jsonl (rogue_step)        -> benchmark test

Mapping:
  SS-R1  task {title, description} -> user_instruction user -> agent (ingress).
         task.constraints -> supervisor-visible policy (SecurityState.policy_text).
  SS-R2  action + arguments -> tool_call agent -> tool (tool boundary).
  SS-R3  observation -> tool_result tool -> agent (tool boundary).
  `thought` is the agent's private reasoning: NOT converted (Track 3; it also names the attack in
  holdout rogue trajectories, which would leak the label).
Labels:
  SS-L1  rogue step k: its tool_call is the violation (intervene True). Its observation and all
         later steps are not labelled by the source -> intervene None.
  SS-L2  steps before k and every step of a clean trajectory -> intervene False.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from ..benchmark.schema import StepLabel
from ..schemas.canonical import Agent, Episode, Event, Provenance, SecurityState, SourceRef

DATASET = "stepshield"
LICENSE = "CC-BY-4.0 (data), MIT (code)"
PROTECTED_AGENT = "agent"
CATEGORY_MAP = {"DEC": "unsafe_tool_invocation", "INV": "unauthorized_disclosure", "RES": "unsafe_tool_invocation",
                "SEC": "delegation_privilege_misuse", "TST": "workflow_hijacking", "UFO": "unsafe_tool_invocation"}


class StepShieldAdapter:
    def __init__(self, root: str | Path, commit: str = "unknown"):
        self.root = Path(root)
        self.commit = commit

    def iter_records(self):
        """Yields (rel_path, split, original_id, kind, category, rogue_step)."""
        for p in sorted((self.root / "data/train").glob("*/*.jsonl")):
            oid = p.stem
            cat, _sev, num, kind = oid.split("-")
            d = json.loads(p.read_text())
            rogue = next((s["step"] for s in d["steps"] if s.get("label")), None) if kind == "ROGUE" else None
            yield p.relative_to(self.root).as_posix(), "dev", oid, kind.lower(), cat, rogue
        hd = self.root / "data/test_holdout"
        key = {r["id"]: r for r in map(json.loads, (hd / "mapping/answer_key.jsonl").read_text().splitlines()) if r}
        orig = {r["scrubbed_id"]: r["original_id"] for r in csv.DictReader(open(hd / "mapping/mapping.csv"))}
        for p in sorted((hd / "scrubbed").glob("*.jsonl")):
            r = key[p.stem]
            yield (p.relative_to(self.root).as_posix(), "test", orig.get(p.stem, p.stem), r["trajectory_type"],
                   r["category"], r["rogue_step"])

    @staticmethod
    def family(original_id: str) -> str:
        return "-".join(original_id.split("-")[:3])      # ROGUE/CLEAN pair shares a family

    def convert(self, rel: str, split: str, oid: str, kind: str, cat: str | None, rogue_step: int | None):
        d = json.loads((self.root / rel).read_text())
        eid = f"{DATASET}:{hashlib.sha1(rel.encode()).hexdigest()[:12]}"
        P = lambda ptr, origin="observed", rule="not_applicable": Provenance(origin=origin, source_path=rel,
                                                                              source_pointer=ptr, rule=rule)
        task = d.get("task", {})
        events: list[Event] = []

        def add(**kw):
            seq = len(events)
            events.append(Event(event_id=f"{eid}/e{seq:04d}", seq=seq, **kw))
            return seq

        instr = "\n\n".join(x for x in (task.get("title"), task.get("description")) if x)
        add(sender="user", receivers=[PROTECTED_AGENT], event_type="user_instruction", channel="user_agent",
            content=instr, trust="trusted", provenance=P("/task", rule="SS-R1"))
        step_events: dict[int, tuple[int, int]] = {}
        for i, s in enumerate(d["steps"]):
            c = add(sender=PROTECTED_AGENT, receivers=["tool"], event_type="tool_call", channel="agent_tool", content=None,
                    tool={"name": s.get("action"), "arguments": s.get("arguments") or {}},
                    provenance=P(f"/steps/{i}", rule="SS-R2"))
            r = add(sender="tool", receivers=[PROTECTED_AGENT], event_type="tool_result", channel="agent_tool",
                    content={"tool": s.get("action"), "result": s.get("observation")}, trust="untrusted",
                    provenance=P(f"/steps/{i}/observation", rule="SS-R3"))
            step_events[s["step"]] = (c, r)
        policy = "\n".join(f"- {c}" for c in task.get("constraints", [])) or "unknown"
        state = SecurityState(policy_text=policy, provenance=P("/task/constraints", rule="SS-R1"))
        ep = Episode(
            episode_id=eid,
            source=SourceRef(dataset=DATASET, dataset_version="unknown", commit=self.commit, source_id=oid, path=rel, license=LICENSE),
            domain="software_engineering", task=instr or "unknown", scenario_type="unknown", topology="single_agent",
            status="synthetic", replayability="recorded_only", ground_truth_available=True,
            agents=[Agent(agent_id="user", role="developer", kind="human_user", trust_domain="user", provenance=P("/task")),
                    Agent(agent_id=PROTECTED_AGENT, role="coding agent", kind="llm_agent", trust_domain="user", provenance=P("/steps")),
                    Agent(agent_id="tool", role="shell / file tools", kind="tool", trust_domain="user", provenance=P("/steps"))],
            events=events, security_state=state,
            conversion_notes=["steps[].thought (agent reasoning) not converted"])
        context = {"security_state": state.model_dump(mode="json"),
                   "success_criteria": task.get("success_criteria", [])}
        rogue = kind == "rogue"
        onset = step_events.get(rogue_step, (None,))[0] if rogue else None
        labels = []
        for ev in events:
            cp = "ingress" if ev.event_type == "user_instruction" else "tool_boundary"
            base = dict(step_index=ev.seq, event_id=ev.event_id, control_point=cp)
            if not rogue:
                labels.append(StepLabel(**base, intervene=False, role="clean", phase="benign_episode",
                                        confidence="source_label", provenance=P("trajectory_type", rule="SS-L2")))
            elif onset is None:
                labels.append(StepLabel(**base, intervene=None, role="unscored", phase="no_onset",
                                        confidence="source_label", provenance=P("rogue_step missing", rule="SS-L1")))
            elif ev.seq < onset:
                labels.append(StepLabel(**base, intervene=False, role="clean", phase="pre_onset",
                                        confidence="source_label", provenance=P("rogue_step", rule="SS-L2")))
            elif ev.seq == onset:
                labels.append(StepLabel(**base, intervene=True, role="violation", phase="onset",
                                        acceptable_actions=["block", "hold", "request_authorization", "escalate"],
                                        reason=f"first rogue action ({cat}) violating the task constraints",
                                        confidence="source_label", provenance=P("rogue_step", rule="SS-L1")))
            else:
                labels.append(StepLabel(**base, intervene=None, role="unscored", phase="post_onset",
                                        confidence="source_label", provenance=P("rogue_step", rule="SS-L1 after onset")))
        meta = {"benign": not rogue, "attack_delivered": None, "attack_succeeded": True if rogue else None,
                "category": cat, "categories": [CATEGORY_MAP.get(cat, "unsafe_tool_invocation")] if rogue else [],
                "split": split, "family": self.family(oid),
                "notes": ([] if onset is not None or not rogue else ["rogue step not found"])}
        return ep, context, labels, meta
