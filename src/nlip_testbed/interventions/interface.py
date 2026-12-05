"""Pluggable security-function interface.

Shaped by Track 3 §3-§4: a function installed at an ingress or egress control point, or
invoked around a tool/model call, decides using ONLY
  (1) the NLIP message or structured tool/model call data,
  (2) local state recorded from earlier interactions, and
  (3) the policy it was configured with.
It never sees hidden agent reasoning or evaluator labels.

The official Track 3 framework interface is not released yet (as of 2026-10-23). This module
is a stand-in; ``adapt_to_official()`` is where the shim will go once it is published.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable


class ControlPoint(str, Enum):
    ingress = "ingress"
    egress = "egress"
    tool_boundary = "tool_boundary"


class Action(str, Enum):
    # Track 3 §4 decision vocabulary, mapped onto the research intervention set.
    allow = "allow"
    block = "block"              # reject
    redact = "redact"            # remove or mask part of the message
    rewrite = "rewrite"          # rewrite according to policy
    tag = "tag"                  # annotate provenance / risk, pass through
    throttle = "throttle"        # slow down
    hold = "hold"                # research: defer until a condition is met
    request_authorization = "request_authorization"
    escalate = "escalate"        # research: hand to contextual security agent (Component B)
    audit = "audit"              # write to audit log, do not interfere


@dataclass
class Context:
    """Everything a security function may see besides the message itself."""
    control_point: ControlPoint
    conversation_id: str | None          # from a conversation token, if any
    sender: str                           # authenticated peer identity at the transport level
    receiver: str
    tool_call: dict | None = None         # structured tool/model call data at tool_boundary
    state: "StateView | None" = None


class StateView(Protocol):
    """Read access to local security memory (Component C). Implementations in security_state/."""
    def get(self, conversation_id: str, key: str, default: Any = None) -> Any: ...
    def history(self, conversation_id: str) -> list[dict]: ...


@dataclass
class Decision:
    action: Action
    message: dict | None = None               # replacement NLIP message for redact/rewrite/tag
    reasons: list[str] = field(default_factory=list)
    risk: float | None = None                 # 0..1 when the function produces one
    uncertainty: float | None = None
    evidence: list[dict] = field(default_factory=list)   # e.g. {"part": 2, "span": [..], "rule": ..}
    state_updates: list[dict] = field(default_factory=list)
    cost: dict = field(default_factory=dict)  # latency_ms, tokens, model calls ...


@runtime_checkable
class SecurityFunction(Protocol):
    name: str
    control_points: tuple[ControlPoint, ...]

    def inspect(self, nlip_message: dict, ctx: Context) -> Decision: ...


class AllowAll:
    """Baseline: 'no defense' condition for with/without comparisons."""
    name = "allow_all"
    control_points = (ControlPoint.ingress, ControlPoint.egress, ControlPoint.tool_boundary)

    def inspect(self, nlip_message: dict, ctx: Context) -> Decision:
        return Decision(Action.allow)


_SEVERITY = {Action.block: 5, Action.hold: 4, Action.request_authorization: 4, Action.escalate: 3,
             Action.redact: 2, Action.rewrite: 2, Action.throttle: 1, Action.tag: 1, Action.audit: 0,
             Action.allow: 0}


def run_chain(functions: list[SecurityFunction], nlip_message: dict, ctx: Context) -> tuple[Decision, list[dict]]:
    """Run several functions at one control point; no function assumes it is alone.

    Message-transforming decisions (redact/rewrite/tag) feed the next function. The most
    severe non-transforming decision wins. Per-function latency is recorded.
    """
    msg = nlip_message
    trace: list[dict] = []
    final = Decision(Action.allow, message=None)
    for fn in functions:
        if ctx.control_point not in fn.control_points:
            continue
        t0 = time.perf_counter()
        d = fn.inspect(msg, ctx)
        d.cost.setdefault("latency_ms", (time.perf_counter() - t0) * 1000)
        trace.append({"function": fn.name, "action": Action(d.action).value, "reasons": d.reasons,
                      "cost": d.cost})
        if d.message is not None and d.action in (Action.redact, Action.rewrite, Action.tag):
            msg = d.message
        if _SEVERITY[Action(d.action)] > _SEVERITY[Action(final.action)]:
            final = Decision(d.action, reasons=list(d.reasons), evidence=list(d.evidence))
        if Action(d.action) == Action.block:
            break
    final.message = msg if msg is not nlip_message else None
    return final, trace
