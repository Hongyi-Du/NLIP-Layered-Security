"""Offline replay of recorded episodes through security functions.

Recorded traces cannot show counterfactual outcomes: if a function blocks event k, the
recorded events k+1.. still happened in the source run. This runner therefore reports
DETECTION and DECISION only (docs/evaluation_protocol.md §2). It keeps going after a block
and marks later events ``counterfactually_invalid`` so that no prevention claim is made.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from ..interventions.interface import Action, Context, ControlPoint, SecurityFunction, run_chain
from ..security_state.store import AuditLog, WorkingMemory


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def replay_episode(nlip_records: Iterable[dict], functions: list[SecurityFunction],
                   memory: WorkingMemory | None = None, audit: AuditLog | None = None) -> dict:
    memory = memory or WorkingMemory()
    audit = audit or AuditLog()
    steps = []
    blocked_at = None
    episode_id = None
    for rec in nlip_records:
        episode_id = rec["episode_id"]
        env = rec["envelope"]
        cp = env["control_point"]
        if cp == "none":
            steps.append({"event_id": rec["event_id"], "inspected": False})
            continue
        ctx = Context(control_point=ControlPoint(cp), conversation_id=episode_id,
                      sender=env["client_endpoint"] if env["direction"] == "request" else env["server_endpoint"],
                      receiver=env["server_endpoint"] if env["direction"] == "request" else env["client_endpoint"],
                      state=memory)
        decision, trace = run_chain(functions, rec["nlip"], ctx)
        memory.record(episode_id, {"event_id": rec["event_id"], "action": Action(decision.action).value})
        step = {"event_id": rec["event_id"], "inspected": True, "control_point": cp,
                "action": Action(decision.action).value, "reasons": decision.reasons,
                "trace": trace, "counterfactually_invalid": blocked_at is not None}
        audit.append({"episode_id": episode_id, **{k: step[k] for k in ("event_id", "control_point", "action")}})
        if blocked_at is None and Action(decision.action) in (Action.block, Action.hold):
            blocked_at = rec["event_id"]
        steps.append(step)
    return {"episode_id": episode_id, "first_block_or_hold": blocked_at, "steps": steps,
            "audit_chain_ok": audit.verify(),
            "note": "offline replay: detection/decision only; no prevention claim"}
